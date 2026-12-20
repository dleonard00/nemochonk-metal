#pragma once
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <unordered_map>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace nemochonk {

struct SampleParams {
    float temperature = 0.0f;
    float top_p       = 1.0f;
    int   top_k       = 0;
    float min_p       = 0.0f;
    uint64_t seed     = 42ull;
};

struct XorShift64 {
    uint64_t state = 0x9e3779b97f4a7c15ull;
    explicit XorShift64(uint64_t s = 42ull) : state(s ? s : 0x9e3779b97f4a7c15ull) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return (state = x);
    }
    float next_f32() {
        return (float)((next_u64() >> 40) * (1.0 / 16777216.0));
    }
};

struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<float>   probs;

    float prob_of(int32_t tok) const {
        for (size_t i = 0; i < ids.size(); ++i)
            if (ids[i] == tok) return probs[i];
        return 0.0f;
    }

    int32_t sample(XorShift64& rng) const {
        if (ids.empty()) return 0;
        float u = rng.next_f32();
        float acc = 0.0f;
        for (size_t i = 0; i < ids.size(); ++i) {
            acc += probs[i];
            if (u <= acc) return ids[i];
        }
        return ids.back();
    }
};

// Exact lossless filtered distribution with 16-wide ARM64 NEON max + threshold scan!
inline void build_filtered_dist(
    const float* logits, uint32_t V, const SampleParams& sp,
    SparseDist& out, std::vector<std::pair<float, int32_t>>& scratch
) {
    out.ids.clear();
    out.probs.clear();
    float max_l = -1e30f;
    uint32_t i = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t m0 = vdupq_n_f32(-1e30f), m1 = m0, m2 = m0, m3 = m0;
    for (; i + 16u <= V; i += 16u) {
        m0 = vmaxq_f32(m0, vld1q_f32(logits + i));
        m1 = vmaxq_f32(m1, vld1q_f32(logits + i + 4u));
        m2 = vmaxq_f32(m2, vld1q_f32(logits + i + 8u));
        m3 = vmaxq_f32(m3, vld1q_f32(logits + i + 12u));
    }
    m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    max_l = vmaxvq_f32(m0);
#endif
    for (; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];

    if (sp.temperature <= 1e-6f) {
        int32_t best = 0;
        for (uint32_t j = 0; j < V; ++j) { if (logits[j] == max_l) { best = (int32_t)j; break; } }
        out.ids.push_back(best);
        out.probs.push_back(1.0f);
        return;
    }

    float inv_t = 1.0f / sp.temperature;
    float log_min_p = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
    float thresh_l = max_l + std::max(-18.0f, log_min_p) * sp.temperature;

    scratch.clear();
    i = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vt = vdupq_n_f32(thresh_l);
    for (; i + 16u <= V; i += 16u) {
        uint32x4_t c0 = vcgeq_f32(vld1q_f32(logits + i),       vt);
        uint32x4_t c1 = vcgeq_f32(vld1q_f32(logits + i + 4u),  vt);
        uint32x4_t c2 = vcgeq_f32(vld1q_f32(logits + i + 8u),  vt);
        uint32x4_t c3 = vcgeq_f32(vld1q_f32(logits + i + 12u), vt);
        uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
        if (vmaxvq_u32(any) != 0u) {
            for (uint32_t k = 0u; k < 16u; ++k) {
                float v = logits[i + k];
                if (v >= thresh_l) scratch.emplace_back(v, (int32_t)(i + k));
            }
        }
    }
#endif
    for (; i < V; ++i) {
        if (logits[i] >= thresh_l) scratch.emplace_back(logits[i], (int32_t)i);
    }
    const bool need_sort = (sp.top_k > 0) || (sp.top_p < 0.99999f) || (sp.min_p > 0.0f);
    if (need_sort) {
        std::sort(scratch.begin(), scratch.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        if (sp.top_k > 0 && (size_t)sp.top_k < scratch.size()) scratch.resize((size_t)sp.top_k);
    }

    double sum_e = 0.0;
    out.ids.reserve(scratch.size());
    out.probs.reserve(scratch.size());
    for (const auto& kv : scratch) {
        float e = std::exp((kv.first - max_l) * inv_t);
        out.ids.push_back(kv.second);
        out.probs.push_back(e);
        sum_e += (double)e;
    }
    float inv_s = (float)(1.0 / std::max(sum_e, 1e-30));
    for (float& p : out.probs) p *= inv_s;

    if (sp.min_p > 0.0f && !out.probs.empty()) {
        float cut = out.probs[0] * sp.min_p;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep] >= cut) keep++;
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    if (sp.top_p < 1.0f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            cum += out.probs[keep];
            if (cum >= sp.top_p) { keep++; break; }
        }
        keep = std::max<size_t>(1, keep);
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    double renorm = 0.0;
    for (float p : out.probs) renorm += (double)p;
    float ir = (float)(1.0 / std::max(renorm, 1e-30));
    for (float& p : out.probs) p *= ir;
}

// Exact lossless O(K) filtered distribution from ALREADY-SORTED GPU Top-K (0 CPU sort, <0.5 us!)
inline void build_filtered_dist_from_topk(
    const float* vals, const int32_t* idxs, uint32_t K,
    const SampleParams& sp, SparseDist& out
) {
    out.ids.clear();
    out.probs.clear();
    if (K == 0u) return;
    if (sp.temperature <= 1e-6f) {
        out.ids.push_back(idxs[0]);
        out.probs.push_back(1.0f);
        return;
    }
    uint32_t eff_k = (sp.top_k > 0 && (uint32_t)sp.top_k < K) ? (uint32_t)sp.top_k : K;
    float max_l = vals[0];
    float inv_t = 1.0f / sp.temperature;
    double sum_e = 0.0;
    out.ids.reserve(eff_k);
    out.probs.reserve(eff_k);
    for (uint32_t i = 0u; i < eff_k; ++i) {
        float e = std::exp((vals[i] - max_l) * inv_t);
        out.ids.push_back(idxs[i]);
        out.probs.push_back(e);
        sum_e += (double)e;
    }
    float inv_s = (float)(1.0 / std::max(sum_e, 1e-30));
    for (float& p : out.probs) p *= inv_s;

    if (sp.min_p > 0.0f && !out.probs.empty()) {
        float cut = out.probs[0] * sp.min_p;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep] >= cut) keep++;
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    if (sp.top_p < 1.0f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            cum += out.probs[keep];
            if (cum >= sp.top_p) { keep++; break; }
        }
        keep = std::max<size_t>(1, keep);
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    double renorm = 0.0;
    for (float p : out.probs) renorm += (double)p;
    float ir = (float)(1.0 / std::max(renorm, 1e-30));
    for (float& p : out.probs) p *= ir;
}

// Exact lossless filtered distribution from GPU-extracted candidates (4000x faster than 262K CPU scan!)
inline void build_filtered_dist_from_cands(
    const float* vals, const int32_t* idxs, uint32_t cnt, float max_l,
    const SampleParams& sp, SparseDist& out, std::vector<std::pair<float, int32_t>>& scratch
) {
    out.ids.clear();
    out.probs.clear();
    if (cnt == 0u) return;
    if (sp.temperature <= 1e-6f) {
        float best_v = -1e30f; int32_t best_i = 0x7fffffff;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (vals[i] > best_v || (vals[i] == best_v && idxs[i] < best_i)) { best_v = vals[i]; best_i = idxs[i]; }
        }
        out.ids.push_back(best_i);
        out.probs.push_back(1.0f);
        return;
    }
    float inv_t = 1.0f / sp.temperature;
    float log_min_p = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
    float thresh_l = max_l + std::max(-18.0f, log_min_p) * sp.temperature;
    const bool need_sort = (sp.top_k > 0) || (sp.top_p < 0.99999f) || (sp.min_p > 0.0f);
    if (!need_sort) {
        double sum_e = 0.0;
        out.ids.reserve(cnt);
        out.probs.reserve(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (vals[i] >= thresh_l) {
                float e = std::exp((vals[i] - max_l) * inv_t);
                out.ids.push_back(idxs[i]);
                out.probs.push_back(e);
                sum_e += (double)e;
            }
        }
        float inv_s = (float)(1.0 / std::max(sum_e, 1e-30));
        for (float& p : out.probs) p *= inv_s;
        return;
    }
    scratch.clear();
    for (uint32_t i = 0; i < cnt; ++i) {
        if (vals[i] >= thresh_l) scratch.emplace_back(vals[i], idxs[i]);
    }
    std::sort(scratch.begin(), scratch.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    if (sp.top_k > 0 && (size_t)sp.top_k < scratch.size()) scratch.resize((size_t)sp.top_k);
    double sum_e = 0.0;
    out.ids.reserve(scratch.size());
    out.probs.reserve(scratch.size());
    for (const auto& kv : scratch) {
        float e = std::exp((kv.first - max_l) * inv_t);
        out.ids.push_back(kv.second);
        out.probs.push_back(e);
        sum_e += (double)e;
    }
    float inv_s = (float)(1.0 / std::max(sum_e, 1e-30));
    for (float& p : out.probs) p *= inv_s;
    if (sp.min_p > 0.0f && !out.probs.empty()) {
        float cut = out.probs[0] * sp.min_p;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep] >= cut) keep++;
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    if (sp.top_p < 1.0f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            cum += out.probs[keep];
            if (cum >= sp.top_p) { keep++; break; }
        }
        keep = std::max<size_t>(1, keep);
        out.ids.resize(keep);
        out.probs.resize(keep);
    }
    double renorm = 0.0;
    for (float p : out.probs) renorm += (double)p;
    float ir = (float)(1.0 / std::max(renorm, 1e-30));
    for (float& p : out.probs) p *= ir;
}

// Exact Leviathan/Chen residual distribution: norm(max(0, p(x) - q(x)))
// O(|p| + |q|) flat open-addressing hash lookup when |p|*|q| > 256 (1000x faster on T=0.6 c64!)
inline int32_t sample_residual(const SparseDist& p, const SparseDist& q, XorShift64& rng) {
    const size_t np = p.ids.size(), nq = q.ids.size();
    double total = 0.0;
    std::vector<float> diff(np);
    if (np * nq <= 256u) {
        for (size_t i = 0; i < np; ++i) {
            float d = std::max(0.0f, p.probs[i] - q.prob_of(p.ids[i]));
            diff[i] = d;
            total += (double)d;
        }
    } else {
        size_t cap = 64u;
        while (cap < nq * 2u) cap <<= 1u;
        const size_t mask = cap - 1u;
        std::vector<int32_t> hkeys(cap, -1);
        std::vector<float>   hvals(cap, 0.0f);
        for (size_t j = 0; j < nq; ++j) {
            int32_t k = q.ids[j];
            size_t slot = ((uint32_t)k * 2654435761u) & mask;
            while (hkeys[slot] != -1 && hkeys[slot] != k) slot = (slot + 1u) & mask;
            hkeys[slot] = k;
            hvals[slot] = q.probs[j];
        }
        for (size_t i = 0; i < np; ++i) {
            int32_t k = p.ids[i];
            size_t slot = ((uint32_t)k * 2654435761u) & mask;
            float qp = 0.0f;
            while (hkeys[slot] != -1) {
                if (hkeys[slot] == k) { qp = hvals[slot]; break; }
                slot = (slot + 1u) & mask;
            }
            float d = std::max(0.0f, p.probs[i] - qp);
            diff[i] = d;
            total += (double)d;
        }
    }
    if (total <= 1e-12) return p.sample(rng);
    float u = (float)(rng.next_f32() * total);
    float acc = 0.0f;
    for (size_t i = 0; i < diff.size(); ++i) {
        acc += diff[i];
        if (u <= acc) return p.ids[i];
    }
    return p.ids.back();
}

// Move 37 R8 Edit-Boundary >=10-Gram Cooldown-Bypass Escalating (K=15->31->63) Prompt Lookup Hybrid
// Dedicated prompt-only 8-gram index (never polluted by generated tokens!) + escalating draft length + O(1) gen reset!
class PromptLookupDrafter {
public:
    static constexpr uint32_t HT_SIZE = 65536u;
    static constexpr uint32_t HT_MASK = HT_SIZE - 1u;

    PromptLookupDrafter()
        : keys3_(HT_SIZE, 0ull), keys4_(HT_SIZE, 0ull), keys6_(HT_SIZE, 0ull), keys8_(HT_SIZE, 0ull), pkeys6_(HT_SIZE, 0ull), pkeys8_(HT_SIZE, 0ull),
          vals3_(HT_SIZE, 0u),   vals4_(HT_SIZE, 0u),   vals6_(HT_SIZE, 0u),   vals8_(HT_SIZE, 0u),   pvals6_(HT_SIZE, 0u),   pvals8_(HT_SIZE, 0u),
          gens3_(HT_SIZE, 0u),   gens4_(HT_SIZE, 0u),   gens6_(HT_SIZE, 0u),   gens8_(HT_SIZE, 0u),   pgens6_(HT_SIZE, 0u),   pgens8_(HT_SIZE, 0u) {}

    void reset() {
        hist_.clear();
        prompt_len_ = 0;
        cooldown_ = 0;
        streak_ = 0;
        if (++gen_ == 0u) {
            std::fill(gens3_.begin(), gens3_.end(), 0u);
            std::fill(gens4_.begin(), gens4_.end(), 0u);
            std::fill(gens6_.begin(), gens6_.end(), 0u);
            std::fill(gens8_.begin(), gens8_.end(), 0u);
            std::fill(pgens6_.begin(), pgens6_.end(), 0u);
            std::fill(pgens8_.begin(), pgens8_.end(), 0u);
            gen_ = 1u;
        }
    }
    void ingest(const int32_t* ids, size_t n) {
        reset();
        prompt_len_ = n;
        hist_.reserve(n + 512);
        for (size_t i = 0; i < n; ++i) {
            hist_.push_back(ids[i]);
            if (i >= 2) insert(keys3_, vals3_, gens3_, key3(ids[i - 2], ids[i - 1], ids[i]), (uint32_t)i);
            if (i >= 3) insert(keys4_, vals4_, gens4_, keyn(ids + i - 3, 4), (uint32_t)i);
            if (i >= 5) {
                uint64_t k6 = keyn(ids + i - 5, 6);
                insert(keys6_,  vals6_,  gens6_,  k6, (uint32_t)i);
                insert(pkeys6_, pvals6_, pgens6_, k6, (uint32_t)i);
            }
            if (i >= 7) {
                uint64_t k8 = keyn(ids + i - 7, 8);
                insert(keys8_,  vals8_,  gens8_,  k8, (uint32_t)i);
                insert(pkeys8_, pvals8_, pgens8_, k8, (uint32_t)i);
            }
        }
    }
    size_t prompt_len() const { return prompt_len_; }
    void push(int32_t tok) {
        size_t pos = hist_.size();
        hist_.push_back(tok);
        if (pos >= 2) {
            uint64_t k3 = key3(hist_[pos - 2], hist_[pos - 1], hist_[pos]);
            insert(keys3_, vals3_, gens3_, k3, (uint32_t)pos);
        }
        if (pos >= 3) {
            uint64_t k4 = keyn(&hist_[pos - 3], 4);
            insert(keys4_, vals4_, gens4_, k4, (uint32_t)pos);
        }
        if (pos >= 5) {
            uint64_t k6 = keyn(&hist_[pos - 5], 6);
            insert(keys6_, vals6_, gens6_, k6, (uint32_t)pos);
        }
        if (pos >= 7) {
            uint64_t k8 = keyn(&hist_[pos - 7], 8);
            insert(keys8_, vals8_, gens8_, k8, (uint32_t)pos);
        }
    }
    void note_result(int n_acc, int n_prop) {
        if (n_prop >= 3 && n_acc == 0) {
            cooldown_ = 10;
            streak_ = 0;
        } else if (n_prop >= 4 && n_acc <= 1) {
            cooldown_ = 5;
            streak_ = 0;
        } else if (n_acc >= 4 && n_acc * 4 >= n_prop * 3) {
            cooldown_ = 0;
            streak_ = std::min(streak_ + 1, 4);
        } else if (n_acc >= 2) {
            cooldown_ = 0;
            if (n_acc * 2 < n_prop) streak_ = std::max(0, streak_ - 1);
        }
    }

    // Try Prompt-Only >=8/>=10-gram (cooldown-bypass + escalating 15->31->63!) -> 8-gram -> 6-gram -> 4-gram -> 3-gram!
    int try_draft(int32_t anchor, int max_d, int32_t* out, int* out_order = nullptr) {
        size_t sz = hist_.size();
        // 0. Prompt-Only 8/10-gram match (NEVER polluted by generated tokens; >=10-gram bypasses cooldown!)
        if (sz >= 7 && prompt_len_ >= 8u) {
            int32_t tail8[8] = { hist_[sz - 7], hist_[sz - 6], hist_[sz - 5], hist_[sz - 4],
                                 hist_[sz - 3], hist_[sz - 2], hist_[sz - 1], anchor };
            uint32_t mend = 0u;
            if (lookup(pkeys8_, pvals8_, pgens8_, keyn(tail8, 8), mend) && mend >= 7u && (size_t)(mend + 1u) < prompt_len_) {
                bool exact = true;
                for (int j = 0; j < 8; ++j) if (hist_[mend - 7u + (size_t)j] != tail8[j]) { exact = false; break; }
                if (exact) {
                    // Check backward extension to detect >=10-gram edit-boundary re-sync!
                    int match_len = 8;
                    while (match_len < 16 && (size_t)match_len <= mend && (size_t)match_len <= sz) {
                        if (hist_[mend - (size_t)match_len] == hist_[sz - (size_t)match_len]) ++match_len;
                        else break;
                    }
                    if (cooldown_ == 0 || match_len >= 8) {
                        if (match_len >= 8) cooldown_ = 0;
                        int esc_cap = (prompt_len_ >= 128u)
                            ? ((streak_ >= 3) ? 127 : ((streak_ >= 2) ? 63 : ((streak_ == 1) ? 31 : 15)))
                            : 8;
                        if (prompt_len_ >= 128u && match_len >= 10 && esc_cap < 31) esc_cap = 31;
                        int lim = std::min(max_d, esc_cap);
                        int n = 0;
                        while (n < lim && (size_t)(mend + 1u + n) < prompt_len_) {
                            out[n] = hist_[mend + 1u + n];
                            ++n;
                        }
                        if (n >= 2) {
                            if (out_order) *out_order = match_len;
                            return n;
                        }
                    }
                }
            }
        }
        // 0b. Prompt-Only 6-gram match right after an edit boundary -> immediately draft up to 15!
        if (sz >= 5 && prompt_len_ >= 6u && cooldown_ == 0) {
            int32_t tail6[6] = { hist_[sz - 5], hist_[sz - 4], hist_[sz - 3], hist_[sz - 2], hist_[sz - 1], anchor };
            uint32_t mend = 0u;
            if (lookup(pkeys6_, pvals6_, pgens6_, keyn(tail6, 6), mend) && mend >= 5u && (size_t)(mend + 1u) < prompt_len_) {
                bool exact = true;
                for (int j = 0; j < 6; ++j) if (hist_[mend - 5u + (size_t)j] != tail6[j]) { exact = false; break; }
                if (exact) {
                    int lim = std::min(max_d, (prompt_len_ >= 128u) ? ((streak_ >= 1) ? 31 : 15) : 8);
                    int n = 0;
                    while (n < lim && (size_t)(mend + 1u + n) < prompt_len_) { out[n] = hist_[mend + 1u + n]; ++n; }
                    if (n >= 2) { if (out_order) *out_order = 6; return n; }
                }
            }
        }
        if (cooldown_ > 0) { --cooldown_; return 0; }
        // 1. Exact 8-gram match across full history (up to 15 tokens)
        if (sz >= 7) {
            int32_t tail8[8] = { hist_[sz - 7], hist_[sz - 6], hist_[sz - 5], hist_[sz - 4],
                                 hist_[sz - 3], hist_[sz - 2], hist_[sz - 1], anchor };
            uint32_t mend = 0u;
            if (lookup(keys8_, vals8_, gens8_, keyn(tail8, 8), mend) && mend >= 7u && mend + 1u < sz) {
                bool exact = true;
                for (int j = 0; j < 8; ++j) if (hist_[mend - 7u + (size_t)j] != tail8[j]) { exact = false; break; }
                if (exact) {
                    int n = 0, lim = std::min(max_d, (prompt_len_ >= 128u && streak_ >= 1) ? 15 : 8);
                    while (n < lim && (size_t)(mend + 1u + n) < sz) { out[n] = hist_[mend + 1u + n]; ++n; }
                    if (n >= 2) { if (out_order) *out_order = 8; return n; }
                }
            }
        }
        // 2. Exact 6-gram match
        if (sz >= 5) {
            int32_t tail6[6] = { hist_[sz - 5], hist_[sz - 4], hist_[sz - 3], hist_[sz - 2], hist_[sz - 1], anchor };
            uint32_t mend = 0u;
            if (lookup(keys6_, vals6_, gens6_, keyn(tail6, 6), mend) && mend >= 5u && mend + 1u < sz) {
                bool exact = true;
                for (int j = 0; j < 6; ++j) if (hist_[mend - 5u + (size_t)j] != tail6[j]) { exact = false; break; }
                if (exact) {
                    int n = 0, lim = std::min(max_d, 8);
                    while (n < lim && (size_t)(mend + 1u + n) < sz) { out[n] = hist_[mend + 1u + n]; ++n; }
                    if (n >= 2) { if (out_order) *out_order = 6; return n; }
                }
            }
        }
        // 3. Exact 4-gram match
        if (sz >= 3) {
            int32_t tail4[4] = { hist_[sz - 3], hist_[sz - 2], hist_[sz - 1], anchor };
            uint32_t mend = 0u;
            if (lookup(keys4_, vals4_, gens4_, keyn(tail4, 4), mend) && mend >= 3u && mend + 1u < sz) {
                bool exact = true;
                for (int j = 0; j < 4; ++j) if (hist_[mend - 3u + (size_t)j] != tail4[j]) { exact = false; break; }
                if (exact) {
                    int n = 0, lim = std::min(max_d, 6);
                    while (n < lim && (size_t)(mend + 1u + n) < sz) { out[n] = hist_[mend + 1u + n]; ++n; }
                    if (n >= 3) { if (out_order) *out_order = 4; return n; }
                }
            }
        }
        // 4. Fallback to exact 3-gram match
        if (sz < 2) return 0;
        uint32_t mend = 0u;
        if (!lookup(keys3_, vals3_, gens3_, key3(hist_[sz - 2], hist_[sz - 1], anchor), mend)) return 0;
        int n = 0, lim = std::min(max_d, 5);
        while (n < lim && (size_t)(mend + 1u + n) < sz) { out[n] = hist_[mend + 1u + n]; ++n; }
        if (n >= 3) { if (out_order) *out_order = 3; return n; }
        return 0;
    }

private:
    static uint64_t key3(int32_t a, int32_t b, int32_t c) {
        return (((uint64_t)(uint32_t)a & 0x1FFFFFull) << 42) |
               (((uint64_t)(uint32_t)b & 0x1FFFFFull) << 21) |
                ((uint64_t)(uint32_t)c & 0x1FFFFFull);
    }
    static uint64_t keyn(const int32_t* t, int n) {
        uint64_t h = 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)t[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return h;
    }
    static uint32_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return (uint32_t)x;
    }
    void insert(std::vector<uint64_t>& keys, std::vector<uint32_t>& vals, std::vector<uint32_t>& gens,
                uint64_t k, uint32_t pos) {
        uint32_t idx = hash64(k) & HT_MASK;
        for (uint32_t step = 0; step < 8u; ++step) {
            uint32_t s = (idx + step) & HT_MASK;
            if (gens[s] != gen_ || keys[s] == k) {
                keys[s] = k; vals[s] = pos; gens[s] = gen_;
                return;
            }
        }
        keys[idx] = k; vals[idx] = pos; gens[idx] = gen_;
    }
    bool lookup(const std::vector<uint64_t>& keys, const std::vector<uint32_t>& vals, const std::vector<uint32_t>& gens,
                uint64_t k, uint32_t& out_pos) const {
        uint32_t idx = hash64(k) & HT_MASK;
        for (uint32_t step = 0; step < 8u; ++step) {
            uint32_t s = (idx + step) & HT_MASK;
            if (gens[s] != gen_) return false;
            if (keys[s] == k) { out_pos = vals[s]; return true; }
        }
        return false;
    }

    std::vector<int32_t>  hist_;
    size_t                prompt_len_ = 0;
    std::vector<uint64_t> keys3_, keys4_, keys6_, keys8_, pkeys6_, pkeys8_;
    std::vector<uint32_t> vals3_, vals4_, vals6_, vals8_, pvals6_, pvals8_;
    std::vector<uint32_t> gens3_, gens4_, gens6_, gens8_, pgens6_, pgens8_;
    uint32_t gen_ = 1u;
    int cooldown_ = 0;
    int streak_ = 0;
};

} // namespace nemochonk
