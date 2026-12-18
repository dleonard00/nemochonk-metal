#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <list>
#include <thread>
#include <algorithm>
#include "config.hpp"
#include "kv_cache.hpp"

namespace nemochonk {

// Exact LRU Prefix Cache for NemoChonk (32 GDP conv+state + 8 DSA KV+idx + 1 MTP DSA KV+idx)
// Parallel 8-thread save/restore -> < 4 ms for 4K prefix!
class PrefixCache {
public:
    struct Entry {
        std::vector<int32_t> tokens;
        uint32_t mtp_pos = 0;
        std::vector<uint8_t> gdp_conv;    // 32 * 3 * 16896 * 2 B = 3.24 MB
        std::vector<uint8_t> gdp_state;   // 32 * 24 * 64 * 128 * 4 B = 25.17 MB
        std::vector<uint8_t> dsa_kv;      // 8 * len * (256+256+128) * 2 B
        std::vector<uint8_t> mtp_kv;      // mtp_pos * (256+256+128) * 2 B
        std::vector<uint8_t> mtp_h;       // 3072 * 2 B
        size_t bytes = 0;
    };

    explicit PrefixCache(size_t max_bytes = 4ull << 30) : max_bytes_(max_bytes) {}

    void clear() { entries_.clear(); cur_bytes_ = 0; }

    // Find longest exact prefix strictly shorter than prompt_len (leaves >= 1 token to compute logits)
    uint32_t restore_longest(const std::vector<int32_t>& prompt, KVCacheSlot& dst) {
        auto best_it = entries_.end();
        size_t best_len = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            size_t n = it->tokens.size();
            if (n > best_len && n < prompt.size() &&
                std::memcmp(it->tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0) {
                best_len = n;
                best_it = it;
            }
        }
        if (best_it == entries_.end()) return 0u;

        // Touch LRU
        if (best_it != entries_.begin()) entries_.splice(entries_.begin(), entries_, best_it);
        const Entry& e = entries_.front();
        const uint32_t n = (uint32_t)e.tokens.size();

        const size_t conv_one  = 3ull * NemoChonkConfig::GDP_QKV_DIM * 2ull;
        const size_t state_one = (size_t)NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_HV * NemoChonkConfig::GDP_HK * 4ull;
        const size_t k_bytes   = (size_t)n * NemoChonkConfig::DSA_HD * 2ull;
        const size_t ik_bytes  = (size_t)n * NemoChonkConfig::IDX_HD * 2ull;
        const size_t dsa_one   = 2ull * k_bytes + ik_bytes;

        constexpr int NT = 8;
        std::vector<std::thread> th;
        th.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            th.emplace_back([&, t]() {
                for (uint32_t i = (uint32_t)t; i < NemoChonkConfig::NUM_GDP_LAYERS; i += NT) {
                    dst.gdp[i].cur = 0;
                    std::memcpy(dst.gdp[i].conv_ptr(0),  e.gdp_conv.data()  + i * conv_one,  conv_one);
                    std::memcpy(dst.gdp[i].state_ptr(0), e.gdp_state.data() + i * state_one, state_one);
                }
                for (uint32_t i = (uint32_t)t; i < NemoChonkConfig::NUM_DSA_LAYERS; i += NT) {
                    const uint8_t* src = e.dsa_kv.data() + i * dsa_one;
                    std::memcpy(dst.dsa[i].k_cache.cpu_ptr,     src,                   k_bytes);
                    std::memcpy(dst.dsa[i].v_cache.cpu_ptr,     src + k_bytes,         k_bytes);
                    std::memcpy(dst.dsa[i].idx_k_cache.cpu_ptr, src + 2ull * k_bytes,  ik_bytes);
                }
            });
        }
        for (auto& x : th) x.join();

        dst.seq_len = n;
        dst.pending_gdp_replay = 0;
        dst.mtp_pend_cnt = 0;
        if (dst.has_mtp && e.mtp_pos > 0 && !e.mtp_kv.empty()) {
            size_t mk_b  = (size_t)e.mtp_pos * NemoChonkConfig::DSA_HD * 2ull;
            size_t mik_b = (size_t)e.mtp_pos * NemoChonkConfig::IDX_HD * 2ull;
            std::memcpy(dst.mtp_dsa.k_cache.cpu_ptr,     e.mtp_kv.data(),              mk_b);
            std::memcpy(dst.mtp_dsa.v_cache.cpu_ptr,     e.mtp_kv.data() + mk_b,       mk_b);
            std::memcpy(dst.mtp_dsa.idx_k_cache.cpu_ptr, e.mtp_kv.data() + 2ull*mk_b,  mik_b);
            std::memcpy(dst.mtp_h_save.cpu_ptr,          e.mtp_h.data(),               e.mtp_h.size());
            dst.mtp_pos = e.mtp_pos;
        } else {
            dst.mtp_pos = 0;
        }
        return n;
    }

    void save(const int32_t* toks, uint32_t n, const KVCacheSlot& src) {
        if (n < 32u || src.pending_gdp_replay > 0u) return;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->tokens.size() == n && std::memcmp(it->tokens.data(), toks, n * sizeof(int32_t)) == 0) {
                entries_.splice(entries_.begin(), entries_, it);
                return;
            }
        }
        const size_t conv_one  = 3ull * NemoChonkConfig::GDP_QKV_DIM * 2ull;
        const size_t state_one = (size_t)NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_HV * NemoChonkConfig::GDP_HK * 4ull;
        const size_t k_bytes   = (size_t)n * NemoChonkConfig::DSA_HD * 2ull;
        const size_t ik_bytes  = (size_t)n * NemoChonkConfig::IDX_HD * 2ull;
        const size_t dsa_one   = 2ull * k_bytes + ik_bytes;

        Entry e;
        e.tokens.assign(toks, toks + n);
        e.gdp_conv.resize(NemoChonkConfig::NUM_GDP_LAYERS * conv_one);
        e.gdp_state.resize(NemoChonkConfig::NUM_GDP_LAYERS * state_one);
        e.dsa_kv.resize(NemoChonkConfig::NUM_DSA_LAYERS * dsa_one);

        constexpr int NT = 8;
        std::vector<std::thread> th;
        th.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            th.emplace_back([&, t]() {
                for (uint32_t i = (uint32_t)t; i < NemoChonkConfig::NUM_GDP_LAYERS; i += NT) {
                    int c = src.gdp[i].cur;
                    std::memcpy(e.gdp_conv.data()  + i * conv_one,  src.gdp[i].conv_ptr(c),  conv_one);
                    std::memcpy(e.gdp_state.data() + i * state_one, src.gdp[i].state_ptr(c), state_one);
                }
                for (uint32_t i = (uint32_t)t; i < NemoChonkConfig::NUM_DSA_LAYERS; i += NT) {
                    uint8_t* dstp = e.dsa_kv.data() + i * dsa_one;
                    std::memcpy(dstp,                  src.dsa[i].k_cache.cpu_ptr,     k_bytes);
                    std::memcpy(dstp + k_bytes,        src.dsa[i].v_cache.cpu_ptr,     k_bytes);
                    std::memcpy(dstp + 2ull * k_bytes, src.dsa[i].idx_k_cache.cpu_ptr, ik_bytes);
                }
            });
        }
        for (auto& x : th) x.join();

        if (src.has_mtp && src.mtp_pos > 0 && src.mtp_pos <= n) {
            e.mtp_pos = src.mtp_pos;
            size_t mk_b  = (size_t)e.mtp_pos * NemoChonkConfig::DSA_HD * 2ull;
            size_t mik_b = (size_t)e.mtp_pos * NemoChonkConfig::IDX_HD * 2ull;
            e.mtp_kv.resize(2ull * mk_b + mik_b);
            std::memcpy(e.mtp_kv.data(),             src.mtp_dsa.k_cache.cpu_ptr,     mk_b);
            std::memcpy(e.mtp_kv.data() + mk_b,      src.mtp_dsa.v_cache.cpu_ptr,     mk_b);
            std::memcpy(e.mtp_kv.data() + 2ull*mk_b, src.mtp_dsa.idx_k_cache.cpu_ptr, mik_b);
            e.mtp_h.resize(src.mtp_h_save.size);
            std::memcpy(e.mtp_h.data(), src.mtp_h_save.cpu_ptr, e.mtp_h.size());
        }

        e.bytes = e.gdp_conv.size() + e.gdp_state.size() + e.dsa_kv.size() + e.mtp_kv.size() + e.mtp_h.size();
        while (cur_bytes_ + e.bytes > max_bytes_ && !entries_.empty()) {
            cur_bytes_ -= entries_.back().bytes;
            entries_.pop_back();
        }
        cur_bytes_ += e.bytes;
        entries_.push_front(std::move(e));
    }

private:
    size_t max_bytes_;
    size_t cur_bytes_ = 0;
    std::list<Entry> entries_;
};

} // namespace nemochonk
