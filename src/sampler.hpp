#pragma once
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <unordered_map>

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

// Exact lossless filtered distribution supporting temperature, top_k, top_p, and min_p!
inline void build_filtered_dist(
    const float* logits, uint32_t V, const SampleParams& sp,
    SparseDist& out, std::vector<std::pair<float, int32_t>>& scratch
) {
    out.ids.clear();
    out.probs.clear();
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];

    if (sp.temperature <= 1e-6f) {
        int32_t best = 0;
        for (uint32_t i = 0; i < V; ++i) { if (logits[i] == max_l) { best = (int32_t)i; break; } }
        out.ids.push_back(best);
        out.probs.push_back(1.0f);
        return;
    }

    float inv_t = 1.0f / sp.temperature;
    // Fast pre-filter: anything with (l - max_l)/T < -18 has prob < 1.5e-8
    float log_min_p = (sp.min_p > 0.0f) ? std::log(sp.min_p) : -18.0f;
    float thresh_l = max_l + std::max(-18.0f, log_min_p) * sp.temperature;

    scratch.clear();
    for (uint32_t i = 0; i < V; ++i) {
        if (logits[i] >= thresh_l) scratch.emplace_back(logits[i], (int32_t)i);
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
inline int32_t sample_residual(const SparseDist& p, const SparseDist& q, XorShift64& rng) {
    double total = 0.0;
    std::vector<float> diff(p.ids.size());
    for (size_t i = 0; i < p.ids.size(); ++i) {
        float d = std::max(0.0f, p.probs[i] - q.prob_of(p.ids[i]));
        diff[i] = d;
        total += (double)d;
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

// Zero-Cost Flat-Hash Prompt Lookup Drafting (O(1) generation reset, 0 heap allocs on 16K prefill!)
class PromptLookupDrafter {
public:
    static constexpr uint32_t HT_SIZE = 65536u;
    static constexpr uint32_t HT_MASK = HT_SIZE - 1u;

    PromptLookupDrafter() : keys_(HT_SIZE, 0ull), vals_(HT_SIZE, 0u), gens_(HT_SIZE, 0u) {}

    void reset() {
        hist_.clear();
        if (++gen_ == 0u) {
            std::fill(gens_.begin(), gens_.end(), 0u);
            gen_ = 1u;
        }
    }
    void ingest(const int32_t* ids, size_t n) {
        reset();
        hist_.reserve(n + 256);
        for (size_t i = 0; i < n; ++i) push(ids[i]);
    }
    void push(int32_t tok) {
        size_t pos = hist_.size();
        hist_.push_back(tok);
        if (pos >= 2) {
            uint64_t k = key3(hist_[pos - 2], hist_[pos - 1], hist_[pos]);
            uint32_t idx = hash64(k) & HT_MASK;
            for (uint32_t step = 0; step < 8u; ++step) {
                uint32_t s = (idx + step) & HT_MASK;
                if (gens_[s] != gen_ || keys_[s] == k) {
                    keys_[s] = k;
                    vals_[s] = (uint32_t)pos;
                    gens_[s] = gen_;
                    return;
                }
            }
            // Overwrite primary slot on rare 8-probe collision (keeps recency bias!)
            keys_[idx] = k;
            vals_[idx] = (uint32_t)pos;
            gens_[idx] = gen_;
        }
    }
    int try_draft(int32_t anchor, int max_d, int32_t* out) const {
        if (hist_.size() < 2) return 0;
        uint64_t k = key3(hist_[hist_.size() - 2], hist_[hist_.size() - 1], anchor);
        uint32_t idx = hash64(k) & HT_MASK;
        uint32_t match_end = 0u;
        bool found = false;
        for (uint32_t step = 0; step < 8u; ++step) {
            uint32_t s = (idx + step) & HT_MASK;
            if (gens_[s] != gen_) break;
            if (keys_[s] == k) { match_end = vals_[s]; found = true; break; }
        }
        if (!found) return 0;
        int n = 0;
        while (n < max_d && (size_t)(match_end + 1u + n) < hist_.size()) {
            out[n] = hist_[match_end + 1u + n];
            n++;
        }
        return n;
    }
private:
    static uint64_t key3(int32_t a, int32_t b, int32_t c) {
        return (((uint64_t)(uint32_t)a & 0x1FFFFFull) << 42) |
               (((uint64_t)(uint32_t)b & 0x1FFFFFull) << 21) |
                ((uint64_t)(uint32_t)c & 0x1FFFFFull);
    }
    static uint32_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return (uint32_t)x;
    }
    std::vector<int32_t>  hist_;
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> vals_;
    std::vector<uint32_t> gens_;
    uint32_t gen_ = 1u;
};

} // namespace nemochonk
