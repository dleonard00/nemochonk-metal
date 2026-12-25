#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include "config.hpp"
#include "sampler.hpp"
#include "metal_bridge.h"

namespace nemochonk {

struct GpuSlice {
    MMBuffer* buf      = nullptr;
    size_t    offset   = 0;
    size_t    size     = 0;
    uint64_t  gpu_addr = 0;
    void*     cpu_ptr  = nullptr;
};

class MetalArena {
public:
    static constexpr size_t SLAB_SIZE = 4ull << 30; // 4 GiB UltraFusion slabs

    MetalArena(MMContext* ctx, size_t slab_bytes = SLAB_SIZE)
        : ctx_(ctx), slab_bytes_(slab_bytes) {}

    ~MetalArena() {
        for (auto* b : slabs_) mm_buf_free(ctx_, b);
    }

    GpuSlice alloc(size_t bytes, size_t align = 256) {
        size_t aligned = (bytes + align - 1) & ~(align - 1);
        if (aligned == 0) aligned = align;
        if (slabs_.empty() || cur_off_ + aligned > cur_cap_) {
            size_t cap = std::max(slab_bytes_, aligned);
            MMBuffer* b = mm_buf_alloc(ctx_, cap);
            slabs_.push_back(b);
            cur_cap_ = cap;
            cur_off_ = 0;
        }
        MMBuffer* b = slabs_.back();
        GpuSlice s{};
        s.buf      = b;
        s.offset   = cur_off_;
        s.size     = bytes;
        s.gpu_addr = mm_buf_gpu_addr(b) + cur_off_;
        s.cpu_ptr  = (uint8_t*)mm_buf_contents(b) + cur_off_;
        cur_off_  += aligned;
        total_bytes_ += aligned;
        return s;
    }

    const std::vector<MMBuffer*>& slabs() const { return slabs_; }
    size_t total_bytes() const { return total_bytes_; }

private:
    MMContext* ctx_ = nullptr;
    size_t slab_bytes_ = SLAB_SIZE;
    std::vector<MMBuffer*> slabs_;
    size_t cur_off_ = 0;
    size_t cur_cap_ = 0;
    size_t total_bytes_ = 0;
};

struct GdpLayerState {
    static constexpr int    RING_SLOTS = 18; // Slot 0: cur + up to 16 verify snapshots (K=15 PLD ZERO-REPLAY!) + snap_slot=17
    static constexpr int    BATCH_RING_SLOTS = 8; // Slots 1..63: cur + up to 7 tree/verify snapshots (safe for c1..c64!)
    static constexpr size_t CONV_ONE   = 3ull * NemoChonkConfig::GDP_QKV_DIM * 2ull;
    static constexpr size_t STATE_ONE  = (size_t)NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_HV * NemoChonkConfig::GDP_HK * 4ull;

    GpuSlice conv_ring;      // [ring_slots, 3, 16896] BF16
    GpuSlice state_ring;     // [ring_slots, 24, 64, 128] F32
    int cur = 0;
    int ring_slots = RING_SLOTS;

    void*    conv_ptr(int s)  const { return (uint8_t*)conv_ring.cpu_ptr  + (size_t)s * CONV_ONE; }
    void*    state_ptr(int s) const { return (uint8_t*)state_ring.cpu_ptr + (size_t)s * STATE_ONE; }
    uint64_t conv_addr(int s) const { return conv_ring.gpu_addr  + (uint64_t)s * CONV_ONE; }
    uint64_t state_addr(int s)const { return state_ring.gpu_addr + (uint64_t)s * STATE_ONE; }
};

struct DsaLayerCache {
    MMBuffer* owner_buf = nullptr; // Dedicated per-layer buffer (<=1.25 GiB at 1M ctx); freed on elastic resize/shrink -> ZERO leak!
    GpuSlice  k_cache;             // [max_ctx, 256] BF16
    GpuSlice  v_cache;             // [max_ctx, 256] BF16
    GpuSlice  idx_k_cache;         // [max_ctx, 128] BF16

    static size_t calc_bytes(uint32_t ctx_len) {
        auto al256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        const size_t k_b  = al256((size_t)ctx_len * NemoChonkConfig::DSA_HD * 2ull);
        const size_t ik_b = al256((size_t)ctx_len * NemoChonkConfig::IDX_HD * 2ull);
        return 2ull * k_b + ik_b;
    }

    void release(MMContext* ctx) {
        if (owner_buf) {
            mm_buf_free(ctx, owner_buf);
            owner_buf = nullptr;
        }
        k_cache = GpuSlice{};
        v_cache = GpuSlice{};
        idx_k_cache = GpuSlice{};
    }

    bool resize(MMContext* ctx, uint32_t ctx_len) {
        release(ctx);
        if (!ctx || ctx_len == 0u) return false;
        auto al256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        const size_t k_raw  = (size_t)ctx_len * NemoChonkConfig::DSA_HD * 2ull;
        const size_t ik_raw = (size_t)ctx_len * NemoChonkConfig::IDX_HD * 2ull;
        const size_t k_al   = al256(k_raw);
        const size_t total  = 2ull * k_al + al256(ik_raw);
        MMBuffer* b = mm_buf_alloc(ctx, total);
        if (!b) return false;
        owner_buf = b;
        uint64_t ga = mm_buf_gpu_addr(b);
        uint8_t* cp = (uint8_t*)mm_buf_contents(b);
        k_cache     = GpuSlice{b, 0ull,       k_raw,  ga,               cp};
        v_cache     = GpuSlice{b, k_al,       k_raw,  ga + k_al,        cp + k_al};
        idx_k_cache = GpuSlice{b, 2ull * k_al, ik_raw, ga + 2ull * k_al, cp + 2ull * k_al};
        return true;
    }

    size_t bytes() const {
        return owner_buf ? mm_buf_size(owner_buf) : 0ull;
    }
};

struct KVCacheSlot {
    GdpLayerState gdp[NemoChonkConfig::NUM_GDP_LAYERS];
    DsaLayerCache dsa[NemoChonkConfig::NUM_DSA_LAYERS];
    DsaLayerCache mtp_dsa;
    GpuSlice      mtp_h_save;  // [H] BF16 (saved final_h for MTP step 0)
    GpuSlice      mtp_pend_h;  // [16..128, H] BF16 exact target hidden states queued for 0.07ms MTP KV refresh
    GpuSlice      mtp_pend_id; // [16..128] int32 token IDs queued for 0.07ms MTP KV refresh

    uint32_t max_ctx = 0;
    uint32_t seq_len = 0;
    uint32_t mtp_pos = 0;
    uint32_t mtp_pend_cnt = 0;
    uint32_t mtp_pend_start = 0;
    uint32_t mtp_pend_cap = 64;
    uint32_t pending_gdp_replay = 0;
    float    accept_ema = 0.78f;
    bool     has_mtp = false;
    bool     allocated = false;
    bool     gdp_allocated = false;
    bool     state_dirty = false;
    uint32_t ngram_cooldown = 0;

    SampleParams        sp{};
    XorShift64          rng{42ull};
    PromptLookupDrafter pld;

    size_t dsa_bytes() const {
        size_t tot = 0;
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) tot += dsa[i].bytes();
        tot += mtp_dsa.bytes();
        return tot;
    }

    void release_dsa(MMContext* ctx) {
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) dsa[i].release(ctx);
        mtp_dsa.release(ctx);
        max_ctx = 0;
    }

    bool resize_dsa_layers(MMContext* ctx, uint32_t new_ctx, bool with_mtp) {
        // Free old buffers FIRST so peak wired memory never spikes during tier upgrade/shrink!
        release_dsa(ctx);
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
            if (!dsa[i].resize(ctx, new_ctx)) {
                release_dsa(ctx);
                return false;
            }
        }
        if (with_mtp) {
            if (!mtp_dsa.resize(ctx, new_ctx)) {
                release_dsa(ctx);
                return false;
            }
        }
        max_ctx = new_ctx;
        return true;
    }

    bool allocate(MMContext* ctx, MetalArena& gdp_arena, uint32_t max_ctx_len, bool with_mtp,
                  int gdp_rings = GdpLayerState::RING_SLOTS) {
        if (allocated) {
            if (max_ctx_len > max_ctx) {
                // Leak-Free Elastic Adaptive-Capacity Upgrade: frees old DSA buffers before allocating new tier!
                return resize_dsa_layers(ctx, max_ctx_len, has_mtp);
            }
            return true;
        }
        has_mtp = with_mtp;
        if (!gdp_allocated) {
            for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
                gdp[i].ring_slots = gdp_rings;
                gdp[i].conv_ring  = gdp_arena.alloc((size_t)gdp_rings * GdpLayerState::CONV_ONE);
                gdp[i].state_ring = gdp_arena.alloc((size_t)gdp_rings * GdpLayerState::STATE_ONE);
            }
            mtp_h_save  = gdp_arena.alloc((size_t)NemoChonkConfig::H * 2ull);
            size_t pend_cap = (gdp_rings > GdpLayerState::BATCH_RING_SLOTS) ? 128ull : 16ull;
            mtp_pend_h  = gdp_arena.alloc(pend_cap * NemoChonkConfig::H * 2ull);
            mtp_pend_id = gdp_arena.alloc(pend_cap * sizeof(int32_t));
            mtp_pend_cap = (uint32_t)pend_cap;
            gdp_allocated = true;
        }
        if (!resize_dsa_layers(ctx, max_ctx_len, with_mtp)) {
            return false;
        }
        allocated = true;
        return true;
    }

    bool shrink_dsa(MMContext* ctx, uint32_t target_ctx_len) {
        if (!allocated || target_ctx_len >= max_ctx) return false;
        return resize_dsa_layers(ctx, target_ctx_len, has_mtp);
    }

    void reset() {
        seq_len = 0;
        mtp_pos = 0;
        mtp_pend_cnt = 0;
        mtp_pend_start = 0;
        pending_gdp_replay = 0;
        accept_ema = 0.78f;
        ngram_cooldown = 0;
        pld.reset();
        if (state_dirty) {
            for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
                gdp[i].cur = 0;
                std::memset(gdp[i].conv_ptr(0),  0, GdpLayerState::CONV_ONE);
                std::memset(gdp[i].state_ptr(0), 0, GdpLayerState::STATE_ONE);
            }
            state_dirty = false;
        } else {
            for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) gdp[i].cur = 0;
        }
    }
};

} // namespace nemochonk
