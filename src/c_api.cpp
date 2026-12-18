#include "engine.hpp"
#include <cstring>
#include <vector>

extern "C" {

void* nemochonk_init(const char* model_dir, const char* metallib_path,
                     uint32_t max_ctx, int load_mtp, uint32_t num_slots) {
    auto* eng = new nemochonk::NemoChonkEngine();
    if (!eng->init(model_dir, metallib_path, max_ctx, load_mtp != 0, num_slots)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void nemochonk_destroy(void* handle) {
    delete static_cast<nemochonk::NemoChonkEngine*>(handle);
}

int32_t nemochonk_prefill_slot(void* handle, uint32_t slot,
                               const int32_t* ids, uint32_t n_ids,
                               float temp, float top_p, int top_k, float min_p, uint64_t seed,
                               int prime_mtp, int use_cache, int save_cache,
                               uint32_t* out_cached) {
    auto* eng = static_cast<nemochonk::NemoChonkEngine*>(handle);
    std::vector<int32_t> v(ids, ids + n_ids);
    nemochonk::SampleParams sp{temp, top_p, top_k, min_p, seed};
    auto res = eng->prefill_slot(slot, v, sp, prime_mtp != 0, use_cache != 0, save_cache != 0);
    if (out_cached) *out_cached = res.cached_tokens;
    return res.first_token;
}

int32_t nemochonk_step_c1(void* handle, uint32_t slot, int32_t anchor,
                          int max_depth, int use_q4_head, int enable_pld,
                          int32_t* out_toks, int32_t* out_cnt) {
    auto* eng = static_cast<nemochonk::NemoChonkEngine*>(handle);
    std::vector<int32_t> emitted;
    emitted.reserve(8);
    int32_t bonus = eng->step_c1_spec(slot, anchor, max_depth, use_q4_head != 0, emitted, enable_pld != 0);
    int32_t n = (int32_t)std::min<size_t>(emitted.size(), 8);
    for (int32_t i = 0; i < n; ++i) out_toks[i] = emitted[(size_t)i];
    if (out_cnt) *out_cnt = n;
    return bonus;
}

void nemochonk_step_batch_ar(void* handle, const uint32_t* slots, const int32_t* anchors,
                             uint32_t n_slots, int32_t* out_tok0, int32_t* out_cnt) {
    static_cast<nemochonk::NemoChonkEngine*>(handle)->step_batch_ar(slots, anchors, n_slots, out_tok0, out_cnt);
}

void nemochonk_step_batch_k1(void* handle, const uint32_t* slots, const int32_t* anchors,
                             uint32_t n_slots, int use_q4_head,
                             int32_t* out_tok0, int32_t* out_tok1, int32_t* out_cnt) {
    static_cast<nemochonk::NemoChonkEngine*>(handle)->step_batch_k1_mtp(
        slots, anchors, n_slots, use_q4_head != 0, out_tok0, out_tok1, out_cnt);
}

void nemochonk_step_batch_mtp_k(void* handle, const uint32_t* slots, const int32_t* anchors,
                                uint32_t n_slots, int req_k, int use_q4_head,
                                int32_t* out_toks_flat, int32_t* out_cnt) {
    static_cast<nemochonk::NemoChonkEngine*>(handle)->step_batch_mtp_k(
        slots, anchors, n_slots, req_k, use_q4_head != 0, out_toks_flat, out_cnt);
}

void nemochonk_get_stats(void* handle, uint64_t* cycles, double* accept_pct, double* mean_emit, uint64_t* pld_hits) {
    const auto& st = static_cast<nemochonk::NemoChonkEngine*>(handle)->mtp_stats();
    if (cycles)     *cycles     = st.cycles;
    if (accept_pct) *accept_pct = st.accept_pct();
    if (mean_emit)  *mean_emit  = st.mean_emit();
    if (pld_hits)   *pld_hits   = st.pld_hits;
}

void nemochonk_set_qos_interactive() {
    mm_set_qos_interactive();
}

} // extern "C"
