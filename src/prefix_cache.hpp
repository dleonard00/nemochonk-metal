#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <list>
#include <algorithm>
#include "config.hpp"
#include "kv_cache.hpp"
#include "metal_bridge.h"

namespace nemochonk {

// Pre-Allocated GPU-Resident Hot Prefix Pool (4 x <=24K = 1.16 GiB fixed cold RSS)
// + Chunked Dynamic Long-Context Prefix Cache (<=1.25 GiB/MTLBuffer, strictly budgeted up to 1M ctx!)
// Zero mm_buf_alloc() / mm_residency_commit() on hot <=24K TTFT path + Zero-Split In-Pass Snapshots!
class PrefixCache {
public:
    static constexpr uint32_t POOL_SLOTS       = 4u;
    static constexpr uint32_t HOT_POOL_MAX_CTX = 24576u;

    struct PoolSlot {
        MMBuffer* buf = nullptr;
        size_t cap_bytes = 0;
        bool in_use = false;
    };

    struct Entry {
        std::vector<int32_t> tokens;
        uint32_t kv_len = 0; // == tokens.size() for normal/prefix entries, or tokens.size()+keep_m for post-step1 exact-repeat!
        uint32_t mtp_pos = 0;
        uint32_t n_exact_toks = 0;
        int32_t  exact_toks[4] = {-1, -1, -1, -1};
        float    exact_accept_ema = 0.72f;
        int      pool_idx = -1;

        // Single pre-allocated buffer when pool_idx >= 0
        MMBuffer* buf = nullptr;
        size_t off_gdp_conv  = 0;
        size_t off_gdp_state = 0;
        size_t off_dsa_kv    = 0;
        size_t off_mtp_kv    = 0;
        size_t off_mtp_h     = 0;

        // Per-layer chunked buffers when pool_idx < 0 (each <= 1.25 GiB even at 1M ctx!)
        MMBuffer* dyn_gdp_buf = nullptr;
        MMBuffer* dyn_dsa_buf[NemoChonkConfig::NUM_DSA_LAYERS] = {};
        MMBuffer* dyn_mtp_buf = nullptr;

        size_t bytes = 0;
    };

    explicit PrefixCache(size_t max_dyn_bytes = 12ull << 30) : max_dyn_bytes_(max_dyn_bytes) {}

    ~PrefixCache() { clear(); }

    void attach_context(MMContext* ctx, uint32_t max_ctx = 1048576u, size_t max_dyn_bytes = 12ull << 30) {
        ctx_ = ctx;
        max_ctx_ = max_ctx;
        hot_pool_ctx_ = std::min(max_ctx, HOT_POOL_MAX_CTX);
        max_dyn_bytes_ = max_dyn_bytes;
        if (!ctx_ || pool_init_) return;
        // Pre-allocate POOL_SLOTS fixed buffers sized for hot_pool_ctx_ (<=24K = 1.16 GiB total)
        // so hot <=24K save() NEVER calls mm_buf_alloc / mm_residency_commit and cold RSS stays flat!
        const size_t slot_sz = calc_entry_bytes(hot_pool_ctx_, true);
        for (uint32_t i = 0; i < POOL_SLOTS; ++i) {
            pool_[i].buf = mm_buf_alloc(ctx_, slot_sz);
            pool_[i].cap_bytes = pool_[i].buf ? slot_sz : 0;
            pool_[i].in_use = false;
        }
        pool_init_ = true;
    }

    uint32_t hot_pool_ctx() const { return hot_pool_ctx_; }
    size_t dyn_bytes() const { return dyn_bytes_; }

    void clear() {
        for (auto& e : entries_) {
            release_entry_buffers(e);
        }
        entries_.clear();
        dyn_bytes_ = 0;
        if (pool_init_ && ctx_) {
            for (uint32_t i = 0; i < POOL_SLOTS; ++i) {
                if (pool_[i].buf) { mm_buf_free(ctx_, pool_[i].buf); pool_[i].buf = nullptr; }
                pool_[i].cap_bytes = 0;
                pool_[i].in_use = false;
            }
            pool_init_ = false;
        }
    }

    // Find longest exact prefix strictly shorter than or equal to prompt_len
    bool has_hit(const int32_t* toks, size_t len) const {
        if (!ctx_ || len < 32u) return false;
        for (const auto& e : entries_) {
            size_t n = e.tokens.size();
            if (n > 0u && n <= len && std::memcmp(e.tokens.data(), toks, n * sizeof(int32_t)) == 0) return true;
        }
        return false;
    }

    // Move 37 R10: Zero-Wait Async Exact-Repeat Greedy Restore (< 1 ms TTFT, 100% Bit-Exact!)
    uint32_t restore_exact_greedy_async(const std::vector<int32_t>& prompt, KVCacheSlot& dst,
                                        int32_t* out_toks, uint32_t& out_n_toks,
                                        uint64_t& out_ticket) {
        out_ticket = 0;
        out_n_toks = 0;
        if (!ctx_ || prompt.size() < 32u) return 0u;
        auto hit_it = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->n_exact_toks > 0u && it->kv_len <= dst.max_ctx &&
                it->tokens.size() == prompt.size() &&
                std::memcmp(it->tokens.data(), prompt.data(), prompt.size() * sizeof(int32_t)) == 0) {
                hit_it = it;
                break;
            }
        }
        if (hit_it == entries_.end()) return 0u;
        if (hit_it != entries_.begin()) entries_.splice(entries_.begin(), entries_, hit_it);
        const Entry& e = entries_.front();
        const uint32_t kvl = e.kv_len;

        const size_t conv_one  = GdpLayerState::CONV_ONE;
        const size_t state_one = GdpLayerState::STATE_ONE;
        const size_t k_bytes   = (size_t)kvl * NemoChonkConfig::DSA_HD * 2ull;
        const size_t ik_bytes  = (size_t)kvl * NemoChonkConfig::IDX_HD * 2ull;
        const size_t dsa_one   = 2ull * k_bytes + ik_bytes;
        MMBuffer* gdp_b = (e.pool_idx >= 0) ? e.buf : e.dyn_gdp_buf;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
            dst.gdp[i].cur = 0;
            mm_enc_copy_buf(ctx_, gdp_b, e.off_gdp_conv  + i * conv_one,  dst.gdp[i].conv_ring.buf,  dst.gdp[i].conv_ring.offset,  conv_one);
            mm_enc_copy_buf(ctx_, gdp_b, e.off_gdp_state + i * state_one, dst.gdp[i].state_ring.buf, dst.gdp[i].state_ring.offset, state_one);
        }
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
            MMBuffer* db = (e.pool_idx >= 0) ? e.buf : e.dyn_dsa_buf[i];
            size_t base  = (e.pool_idx >= 0) ? (e.off_dsa_kv + i * dsa_one) : 0ull;
            mm_enc_copy_buf(ctx_, db, base,                  dst.dsa[i].k_cache.buf,     dst.dsa[i].k_cache.offset,     k_bytes);
            mm_enc_copy_buf(ctx_, db, base + k_bytes,        dst.dsa[i].v_cache.buf,     dst.dsa[i].v_cache.offset,     k_bytes);
            mm_enc_copy_buf(ctx_, db, base + 2ull * k_bytes, dst.dsa[i].idx_k_cache.buf, dst.dsa[i].idx_k_cache.offset, ik_bytes);
        }
        if (dst.has_mtp && e.mtp_pos > 0) {
            MMBuffer* mb = (e.pool_idx >= 0) ? e.buf : e.dyn_mtp_buf;
            size_t mbase = (e.pool_idx >= 0) ? e.off_mtp_kv : 0ull;
            size_t mk_b  = (size_t)e.mtp_pos * NemoChonkConfig::DSA_HD * 2ull;
            size_t mik_b = (size_t)e.mtp_pos * NemoChonkConfig::IDX_HD * 2ull;
            mm_enc_copy_buf(ctx_, mb,    mbase,               dst.mtp_dsa.k_cache.buf,     dst.mtp_dsa.k_cache.offset,     mk_b);
            mm_enc_copy_buf(ctx_, mb,    mbase + mk_b,        dst.mtp_dsa.v_cache.buf,     dst.mtp_dsa.v_cache.offset,     mk_b);
            mm_enc_copy_buf(ctx_, mb,    mbase + 2ull * mk_b, dst.mtp_dsa.idx_k_cache.buf, dst.mtp_dsa.idx_k_cache.offset, mik_b);
            mm_enc_copy_buf(ctx_, gdp_b, e.off_mtp_h,         dst.mtp_h_save.buf,          dst.mtp_h_save.offset,          dst.mtp_h_save.size);
            dst.mtp_pos = e.mtp_pos;
        } else {
            dst.mtp_pos = 0;
        }
        mm_enc_end(ctx_);
        out_ticket = mm_cmd_submit_event(ctx_);

        dst.seq_len = kvl;
        dst.pending_gdp_replay = 0;
        dst.mtp_pend_cnt = 0;
        dst.accept_ema = e.exact_accept_ema;
        out_n_toks = e.n_exact_toks;
        for (uint32_t i = 0; i < e.n_exact_toks && i < 4u; ++i) out_toks[i] = e.exact_toks[i];
        return (uint32_t)e.tokens.size();
    }

    uint32_t restore_longest(const std::vector<int32_t>& prompt, KVCacheSlot& dst, bool allow_exact = true) {
        if (!ctx_) return 0u;
        auto best_it = entries_.end();
        size_t best_len = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            size_t n = it->tokens.size();
            // Never restore a post-t0 (kv_len == n+1) entry as a prefix of a longer prompt or T>0 exact prompt!
            if (it->kv_len != n || it->kv_len > dst.max_ctx) continue;
            bool len_ok = allow_exact ? (n <= prompt.size()) : (n < prompt.size());
            if (n > best_len && len_ok &&
                std::memcmp(it->tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0) {
                best_len = n;
                best_it = it;
            }
        }
        if (best_it == entries_.end()) return 0u;

        if (best_it != entries_.begin()) entries_.splice(entries_.begin(), entries_, best_it);
        const Entry& e = entries_.front();
        const uint32_t n = (uint32_t)e.tokens.size();

        const size_t conv_one  = GdpLayerState::CONV_ONE;
        const size_t state_one = GdpLayerState::STATE_ONE;
        const size_t k_bytes   = (size_t)n * NemoChonkConfig::DSA_HD * 2ull;
        const size_t ik_bytes  = (size_t)n * NemoChonkConfig::IDX_HD * 2ull;
        const size_t dsa_one   = 2ull * k_bytes + ik_bytes;
        MMBuffer* gdp_b = (e.pool_idx >= 0) ? e.buf : e.dyn_gdp_buf;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
            dst.gdp[i].cur = 0;
            mm_enc_copy_buf(ctx_, gdp_b, e.off_gdp_conv  + i * conv_one,  dst.gdp[i].conv_ring.buf,  dst.gdp[i].conv_ring.offset,  conv_one);
            mm_enc_copy_buf(ctx_, gdp_b, e.off_gdp_state + i * state_one, dst.gdp[i].state_ring.buf, dst.gdp[i].state_ring.offset, state_one);
        }
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
            MMBuffer* db = (e.pool_idx >= 0) ? e.buf : e.dyn_dsa_buf[i];
            size_t base  = (e.pool_idx >= 0) ? (e.off_dsa_kv + i * dsa_one) : 0ull;
            mm_enc_copy_buf(ctx_, db, base,                  dst.dsa[i].k_cache.buf,     dst.dsa[i].k_cache.offset,     k_bytes);
            mm_enc_copy_buf(ctx_, db, base + k_bytes,        dst.dsa[i].v_cache.buf,     dst.dsa[i].v_cache.offset,     k_bytes);
            mm_enc_copy_buf(ctx_, db, base + 2ull * k_bytes, dst.dsa[i].idx_k_cache.buf, dst.dsa[i].idx_k_cache.offset, ik_bytes);
        }
        if (dst.has_mtp && e.mtp_pos > 0) {
            MMBuffer* mb = (e.pool_idx >= 0) ? e.buf : e.dyn_mtp_buf;
            size_t mbase = (e.pool_idx >= 0) ? e.off_mtp_kv : 0ull;
            size_t mk_b  = (size_t)e.mtp_pos * NemoChonkConfig::DSA_HD * 2ull;
            size_t mik_b = (size_t)e.mtp_pos * NemoChonkConfig::IDX_HD * 2ull;
            mm_enc_copy_buf(ctx_, mb,    mbase,               dst.mtp_dsa.k_cache.buf,     dst.mtp_dsa.k_cache.offset,     mk_b);
            mm_enc_copy_buf(ctx_, mb,    mbase + mk_b,        dst.mtp_dsa.v_cache.buf,     dst.mtp_dsa.v_cache.offset,     mk_b);
            mm_enc_copy_buf(ctx_, mb,    mbase + 2ull * mk_b, dst.mtp_dsa.idx_k_cache.buf, dst.mtp_dsa.idx_k_cache.offset, mik_b);
            mm_enc_copy_buf(ctx_, gdp_b, e.off_mtp_h,         dst.mtp_h_save.buf,          dst.mtp_h_save.offset,          dst.mtp_h_save.size);
            dst.mtp_pos = e.mtp_pos;
        } else {
            dst.mtp_pos = 0;
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        dst.seq_len = n;
        dst.pending_gdp_replay = 0;
        dst.mtp_pend_cnt = 0;
        return n;
    }

    // Save exact checkpoint at length `n` (with kv_len = n or n+keep_m for post-step1 exact-repeat!)
    void save_internal(const int32_t* toks, uint32_t n, uint32_t kv_len, const KVCacheSlot& src,
                       int gdp_slot_override, uint32_t mtp_pos_override,
                       MMBuffer* mtp_h_buf, size_t mtp_h_off, const void* mtp_h_cpu = nullptr,
                       const int32_t* ex_toks = nullptr, uint32_t n_ex_toks = 0u, float ex_ema = 0.72f) {
        if (!ctx_ || n < 32u || kv_len == 0u || src.pending_gdp_replay > 0u) return;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->tokens.size() == n && it->kv_len == kv_len &&
                std::memcmp(it->tokens.data(), toks, n * sizeof(int32_t)) == 0) {
                if (n_ex_toks > 0u && it->n_exact_toks == 0u) {
                    it->n_exact_toks = std::min(n_ex_toks, 4u);
                    for (uint32_t i = 0; i < it->n_exact_toks; ++i) it->exact_toks[i] = ex_toks[i];
                    it->exact_accept_ema = ex_ema;
                }
                entries_.splice(entries_.begin(), entries_, it);
                return;
            }
        }
        const size_t conv_one  = GdpLayerState::CONV_ONE;
        const size_t state_one = GdpLayerState::STATE_ONE;
        const size_t k_bytes   = (size_t)kv_len * NemoChonkConfig::DSA_HD * 2ull;
        const size_t ik_bytes  = (size_t)kv_len * NemoChonkConfig::IDX_HD * 2ull;
        const size_t dsa_one   = 2ull * k_bytes + ik_bytes;

        auto align256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        Entry e;
        e.tokens.assign(toks, toks + n);
        e.kv_len = kv_len;
        e.n_exact_toks = (ex_toks && n_ex_toks > 0u) ? std::min(n_ex_toks, 4u) : 0u;
        for (uint32_t i = 0; i < e.n_exact_toks; ++i) e.exact_toks[i] = ex_toks[i];
        e.exact_accept_ema = ex_ema;

        uint32_t mp = (mtp_pos_override > 0u) ? mtp_pos_override : src.mtp_pos;
        if (src.has_mtp && mp > 0u && mp <= kv_len) e.mtp_pos = mp;

        const size_t gdp_conv_b  = align256(NemoChonkConfig::NUM_GDP_LAYERS * conv_one);
        const size_t gdp_state_b = align256(NemoChonkConfig::NUM_GDP_LAYERS * state_one);
        const size_t dsa_all_b   = align256(NemoChonkConfig::NUM_DSA_LAYERS * dsa_one);
        const size_t mtp_kv_b    = (e.mtp_pos > 0u) ? align256((size_t)e.mtp_pos * (2ull * NemoChonkConfig::DSA_HD + NemoChonkConfig::IDX_HD) * 2ull) : 0ull;
        const size_t mtp_h_b     = (e.mtp_pos > 0u) ? align256(src.mtp_h_save.size) : 0ull;
        const size_t total_pool_bytes = gdp_conv_b + gdp_state_b + dsa_all_b + mtp_kv_b + mtp_h_b;

        // 1. Try pre-allocated hot-pool slot (<=24K: ZERO mm_buf_alloc / residency stall!)
        int pslot = -1;
        for (uint32_t i = 0; i < POOL_SLOTS; ++i) {
            if (!pool_[i].in_use && pool_[i].buf && pool_[i].cap_bytes >= total_pool_bytes) {
                pslot = (int)i;
                break;
            }
        }
        if (pslot < 0 && !entries_.empty()) {
            for (auto it = std::prev(entries_.end()); ; --it) {
                if (it->pool_idx >= 0 && pool_[it->pool_idx].cap_bytes >= total_pool_bytes) {
                    pslot = it->pool_idx;
                    pool_[pslot].in_use = false;
                    entries_.erase(it);
                    break;
                }
                if (it == entries_.begin()) break;
            }
        }

        if (pslot >= 0) {
            pool_[pslot].in_use = true;
            e.pool_idx = pslot;
            e.buf = pool_[pslot].buf;
            size_t off = 0;
            e.off_gdp_conv  = off; off += gdp_conv_b;
            e.off_gdp_state = off; off += gdp_state_b;
            e.off_dsa_kv    = off; off += dsa_all_b;
            if (e.mtp_pos > 0u) {
                e.off_mtp_kv = off; off += mtp_kv_b;
                e.off_mtp_h  = off; off += mtp_h_b;
            }
            e.bytes = off;
        } else {
            // 2. Dynamic chunked long-context entry (each MTLBuffer <= 1.25 GiB even at 1M ctx!)
            const size_t dyn_gdp_bytes = gdp_conv_b + gdp_state_b + mtp_h_b;
            const size_t dyn_dsa_bytes = align256(dsa_one);
            const size_t dyn_mtp_bytes = mtp_kv_b;
            const size_t dyn_total     = dyn_gdp_bytes + NemoChonkConfig::NUM_DSA_LAYERS * dyn_dsa_bytes + dyn_mtp_bytes;
            if (max_dyn_bytes_ == 0ull || dyn_total > max_dyn_bytes_) return;

            // Evict oldest dynamic entries FIRST and commit residency so peak wired memory stays minimal!
            bool evicted = false;
            while (dyn_bytes_ + dyn_total > max_dyn_bytes_ && evict_oldest_dynamic()) {
                evicted = true;
            }
            if (evicted) mm_residency_commit(ctx_);

            e.pool_idx = -1;
            e.off_gdp_conv  = 0ull;
            e.off_gdp_state = gdp_conv_b;
            e.off_mtp_h     = (e.mtp_pos > 0u) ? (gdp_conv_b + gdp_state_b) : 0ull;
            e.bytes = dyn_total;

            bool alloc_ok = true;
            e.dyn_gdp_buf = mm_buf_alloc(ctx_, dyn_gdp_bytes);
            if (!e.dyn_gdp_buf) alloc_ok = false;
            for (uint32_t i = 0; alloc_ok && i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
                e.dyn_dsa_buf[i] = mm_buf_alloc(ctx_, dyn_dsa_bytes);
                if (!e.dyn_dsa_buf[i]) alloc_ok = false;
            }
            if (alloc_ok && e.mtp_pos > 0u) {
                e.dyn_mtp_buf = mm_buf_alloc(ctx_, dyn_mtp_bytes);
                if (!e.dyn_mtp_buf) alloc_ok = false;
            }
            if (!alloc_ok) {
                release_entry_buffers(e);
                mm_residency_commit(ctx_);
                return;
            }
            mm_residency_commit(ctx_);
            dyn_bytes_ += e.bytes;
        }

        MMBuffer* gdp_b = (e.pool_idx >= 0) ? e.buf : e.dyn_gdp_buf;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
            size_t c = (gdp_slot_override >= 0) ? (size_t)gdp_slot_override : (size_t)src.gdp[i].cur;
            mm_enc_copy_buf(ctx_, src.gdp[i].conv_ring.buf,  src.gdp[i].conv_ring.offset  + c * conv_one,  gdp_b, e.off_gdp_conv  + i * conv_one,  conv_one);
            mm_enc_copy_buf(ctx_, src.gdp[i].state_ring.buf, src.gdp[i].state_ring.offset + c * state_one, gdp_b, e.off_gdp_state + i * state_one, state_one);
        }
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
            MMBuffer* db = (e.pool_idx >= 0) ? e.buf : e.dyn_dsa_buf[i];
            size_t base  = (e.pool_idx >= 0) ? (e.off_dsa_kv + i * dsa_one) : 0ull;
            mm_enc_copy_buf(ctx_, src.dsa[i].k_cache.buf,     src.dsa[i].k_cache.offset,     db, base,                  k_bytes);
            mm_enc_copy_buf(ctx_, src.dsa[i].v_cache.buf,     src.dsa[i].v_cache.offset,     db, base + k_bytes,        k_bytes);
            mm_enc_copy_buf(ctx_, src.dsa[i].idx_k_cache.buf, src.dsa[i].idx_k_cache.offset, db, base + 2ull * k_bytes, ik_bytes);
        }
        if (e.mtp_pos > 0u) {
            MMBuffer* mb = (e.pool_idx >= 0) ? e.buf : e.dyn_mtp_buf;
            size_t mbase = (e.pool_idx >= 0) ? e.off_mtp_kv : 0ull;
            size_t mk_b  = (size_t)e.mtp_pos * NemoChonkConfig::DSA_HD * 2ull;
            size_t mik_b = (size_t)e.mtp_pos * NemoChonkConfig::IDX_HD * 2ull;
            mm_enc_copy_buf(ctx_, src.mtp_dsa.k_cache.buf,     src.mtp_dsa.k_cache.offset,     mb, mbase,               mk_b);
            mm_enc_copy_buf(ctx_, src.mtp_dsa.v_cache.buf,     src.mtp_dsa.v_cache.offset,     mb, mbase + mk_b,        mk_b);
            mm_enc_copy_buf(ctx_, src.mtp_dsa.idx_k_cache.buf, src.mtp_dsa.idx_k_cache.offset, mb, mbase + 2ull * mk_b, mik_b);
            if (!mtp_h_cpu) {
                MMBuffer* hb = mtp_h_buf ? mtp_h_buf : src.mtp_h_save.buf;
                size_t    ho = mtp_h_buf ? mtp_h_off : src.mtp_h_save.offset;
                mm_enc_copy_buf(ctx_, hb, ho, gdp_b, e.off_mtp_h, src.mtp_h_save.size);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (e.mtp_pos > 0u && mtp_h_cpu) {
            std::memcpy((uint8_t*)mm_buf_contents(gdp_b) + e.off_mtp_h, mtp_h_cpu, src.mtp_h_save.size);
        }

        entries_.push_front(std::move(e));
    }

    void save(const int32_t* toks, uint32_t n, const KVCacheSlot& src,
              const int32_t* ex_toks = nullptr, uint32_t n_ex_toks = 0u) {
        save_internal(toks, n, n, src, -1, 0u, nullptr, 0, nullptr, ex_toks, n_ex_toks, src.accept_ema);
    }

    void save_from_snap(const int32_t* toks, uint32_t n, const KVCacheSlot& src,
                        int gdp_snap_slot, MMBuffer* mtp_h_buf, size_t mtp_h_off,
                        const void* mtp_h_cpu = nullptr, const int32_t* ex_toks = nullptr, uint32_t n_ex_toks = 0u) {
        uint32_t mp = (src.has_mtp && n > 1u) ? (n - 1u) : 0u;
        save_internal(toks, n, n, src, gdp_snap_slot, mp, mtp_h_buf, mtp_h_off, mtp_h_cpu, ex_toks, n_ex_toks, src.accept_ema);
    }

    void save_exact_post_step1(const int32_t* prompt_toks, uint32_t prompt_len, const KVCacheSlot& src,
                               const int32_t* ex_toks, uint32_t n_ex_toks) {
        save_internal(prompt_toks, prompt_len, src.seq_len, src, -1, src.mtp_pos, nullptr, 0, nullptr,
                      ex_toks, n_ex_toks, src.accept_ema);
    }

private:
    void release_entry_buffers(Entry& e) {
        if (e.pool_idx >= 0) {
            pool_[e.pool_idx].in_use = false;
            e.buf = nullptr;
            e.pool_idx = -1;
            return;
        }
        if (ctx_) {
            if (e.dyn_gdp_buf) { mm_buf_free(ctx_, e.dyn_gdp_buf); e.dyn_gdp_buf = nullptr; }
            for (uint32_t i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
                if (e.dyn_dsa_buf[i]) { mm_buf_free(ctx_, e.dyn_dsa_buf[i]); e.dyn_dsa_buf[i] = nullptr; }
            }
            if (e.dyn_mtp_buf) { mm_buf_free(ctx_, e.dyn_mtp_buf); e.dyn_mtp_buf = nullptr; }
        }
    }

    bool evict_oldest_dynamic() {
        if (entries_.empty()) return false;
        for (auto it = std::prev(entries_.end()); ; --it) {
            if (it->pool_idx < 0) {
                if (dyn_bytes_ >= it->bytes) dyn_bytes_ -= it->bytes;
                else dyn_bytes_ = 0;
                release_entry_buffers(*it);
                entries_.erase(it);
                return true;
            }
            if (it == entries_.begin()) break;
        }
        return false;
    }

    static size_t calc_entry_bytes(uint32_t n, bool with_mtp) {
        auto align256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        const size_t conv_one  = GdpLayerState::CONV_ONE;
        const size_t state_one = GdpLayerState::STATE_ONE;
        const size_t k_bytes   = (size_t)n * NemoChonkConfig::DSA_HD * 2ull;
        const size_t ik_bytes  = (size_t)n * NemoChonkConfig::IDX_HD * 2ull;
        const size_t dsa_one   = 2ull * k_bytes + ik_bytes;
        size_t off = 0;
        off += align256(NemoChonkConfig::NUM_GDP_LAYERS * conv_one);
        off += align256(NemoChonkConfig::NUM_GDP_LAYERS * state_one);
        off += align256(NemoChonkConfig::NUM_DSA_LAYERS * dsa_one);
        if (with_mtp) {
            off += align256(2ull * k_bytes + ik_bytes);
            off += align256((size_t)NemoChonkConfig::H * 2ull);
        }
        return off;
    }

    MMContext* ctx_ = nullptr;
    uint32_t max_ctx_ = 1048576u;
    uint32_t hot_pool_ctx_ = HOT_POOL_MAX_CTX;
    size_t max_dyn_bytes_;
    size_t dyn_bytes_ = 0;
    bool pool_init_ = false;
    PoolSlot pool_[POOL_SLOTS];
    std::list<Entry> entries_;
};

} // namespace nemochonk
