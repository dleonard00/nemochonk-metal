#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <initializer_list>
#include "config.hpp"
#include "weights.hpp"
#include "kv_cache.hpp"
#include "sampler.hpp"
#include "prefix_cache.hpp"
#include "metal_bridge.h"

namespace nemochonk {

inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct MtpStats {
    uint64_t cycles = 0, proposed = 0, accepted = 0, emitted = 0, pld_hits = 0;
    double draft_ms = 0.0, verify_ms = 0.0;
    void reset() { cycles = proposed = accepted = emitted = pld_hits = 0; draft_ms = verify_ms = 0.0; }
    double accept_pct() const { return proposed ? (100.0 * (double)accepted / (double)proposed) : 0.0; }
    double mean_emit()  const { return cycles   ? ((double)emitted / (double)cycles) : 0.0; }
};

struct PrefillResult {
    int32_t  first_token = 0;
    uint32_t cached_tokens = 0;
    uint32_t prompt_tokens = 0;
};

class NemoChonkEngine {
public:
    static constexpr uint32_t MAX_SLOTS = 4u;
    static constexpr uint32_t MAX_CHUNK = 2048u;

    ~NemoChonkEngine() { shutdown(); }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              uint32_t max_ctx = 24576u, bool load_mtp = true, uint32_t num_slots = 4u) {
        double t0 = now_s();
        max_ctx_   = max_ctx;
        num_slots_ = std::min(std::max(1u, num_slots), MAX_SLOTS);

        mm_set_qos_interactive();
        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) { fprintf(stderr, "[engine] FATAL: mm_init failed\n"); return false; }

        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        fprintf(stderr, "[engine] Metal 4.1 device: %s (%.1f GiB RAM, metal4=%u, slots=%u)\n",
                di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0), di.supports_metal4, num_slots_);

        auto mk = [&](const char* fn) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, fn);
            if (!p) fprintf(stderr, "[engine] FATAL: missing Metal kernel '%s'\n", fn);
            return p;
        };

        pso_first_touch_   = mk("first_touch_pages");
        pso_embed_wide_    = mk("embed_wide_init");
        pso_wide_wr_       = mk("wide_res_write_read_norm");
        pso_rms_           = mk("rms_norm_bf16");
        pso_rms_res_       = mk("rms_norm_res_add_bf16");
        pso_rms_res2_      = mk("rms_norm_res_add2_bf16");
        pso_mtp_cat_       = mk("mtp_norm_concat_bf16");
        pso_relu2_         = mk("clamped_relu2_bf16");
        pso_vec_add_       = mk("vec_add_bf16");
        pso_bf16_b1_       = mk("gemv_bf16_b1");
        pso_bf16_mb_       = mk("gemv_bf16_mb");
        pso_bf16_mb8_      = mk("gemv_bf16_mb_8");
        pso_q4_head_       = mk("gemv_q4_draft_head");
        pso_router_        = mk("router_topk_nemochonk");
        pso_moe_w1_b1_     = mk("moe_mxfp4_w1_relu2_b1");
        pso_moe_w2_b1_     = mk("moe_mxfp4_w2_b1");
        pso_moe_comb_      = mk("moe_combine_norm_latent");
        pso_gdp_conv_      = mk("gdp_conv1d_silu");
        pso_gdp_conv_pf_   = mk("gdp_conv1d_silu_prefill");
        pso_gdp_conv_tail_ = mk("gdp_conv1d_save_tail");
        pso_gdp_delta_     = mk("gdp_delta_h3_step");
        pso_gdp_delta_4dv_ = mk("gdp_delta_h3_4dv");
        pso_gdp_onorm_     = mk("gdp_onorm_gated");
        pso_dsa_kvw_       = mk("dsa_kv_write");
        pso_ln_            = mk("layer_norm_bf16");
        pso_idx_kw_        = mk("dsa_indexer_k_write");
        pso_idx_score_     = mk("dsa_indexer_score");
        pso_idx_topk_      = mk("dsa_indexer_topk");
        pso_dsa_sdpa_      = mk("dsa_sdpa_mqa");
        pso_argmax1_       = mk("argmax_f32_stage1");
        pso_argmax2_       = mk("argmax_f32_stage2");
        pso_top2_1_        = mk("top2_conf_f32_stage1");
        pso_top2_2_        = mk("top2_conf_f32_stage2");
        pso_bf16_nax_      = mk("gemm_bf16_nax");
        pso_bf16_nax_m16_  = mk("gemm_bf16_nax_m16");
        pso_bf16_nax_m32_  = mk("gemm_bf16_nax_m32");
        pso_moe_bkt_       = mk("moe_build_buckets_512");
        pso_router_bkt_    = mk("router_topk_and_bucket_512");
        pso_moe_ver_w1_    = mk("moe_mxfp4_verify_w1_relu2");
        pso_moe_ver_w2_    = mk("moe_mxfp4_verify_w2");
        pso_moe_nax_w1_    = mk("moe_mxfp4_bucket_w1_relu2_nax");
        pso_moe_nax_w2_    = mk("moe_mxfp4_bucket_w2_nax");
        pso_dsa_pf_nax_    = mk("dsa_sdpa_prefill_nax");

        if (!pso_first_touch_ || !pso_embed_wide_ || !pso_wide_wr_ || !pso_rms_ || !pso_rms_res_ || !pso_rms_res2_ ||
            !pso_mtp_cat_ || !pso_relu2_ || !pso_vec_add_ || !pso_bf16_b1_ || !pso_bf16_mb_ || !pso_bf16_mb8_ ||
            !pso_q4_head_ || !pso_router_ || !pso_moe_w1_b1_ || !pso_moe_w2_b1_ || !pso_moe_comb_ ||
            !pso_gdp_conv_ || !pso_gdp_conv_pf_ || !pso_gdp_conv_tail_ || !pso_gdp_delta_ || !pso_gdp_delta_4dv_ || !pso_gdp_onorm_ || !pso_dsa_kvw_ || !pso_ln_ ||
            !pso_idx_kw_ || !pso_idx_score_ || !pso_idx_topk_ || !pso_dsa_sdpa_ || !pso_argmax1_ ||
            !pso_argmax2_ || !pso_top2_1_ || !pso_top2_2_ || !pso_bf16_nax_ || !pso_bf16_nax_m16_ || !pso_bf16_nax_m32_ || !pso_moe_bkt_ || !pso_router_bkt_ || !pso_moe_ver_w1_ || !pso_moe_ver_w2_ ||
            !pso_moe_nax_w1_ || !pso_moe_nax_w2_ || !pso_dsa_pf_nax_) {
            return false;
        }
        if (const char* ea = std::getenv("NEMOCHONK_C1_ADAPT")) c1_adapt_ = (std::atoi(ea) != 0);
        if (const char* et = std::getenv("NEMOCHONK_C1_TREE"))  c1_tree_  = (std::atoi(et) != 0);
        if (const char* el = std::getenv("NEMOCHONK_C1_LEAF"))  c1_leaf_  = (std::atoi(el) != 0);

        at_ = mm_argtable_create(ctx_, 16);
        weight_arena_ = new MetalArena(ctx_, MetalArena::SLAB_SIZE);
        if (!w_.load(model_dir, *weight_arena_, ctx_, pso_first_touch_, load_mtp)) {
            fprintf(stderr, "[engine] FATAL: weight load failed\n");
            return false;
        }

        kv_arena_ = new MetalArena(ctx_, 2ull << 30);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            kv_[s].allocate(*kv_arena_, max_ctx_, w_.mtp.loaded);
        }
        alloc_scratch(*kv_arena_, max_ctx_);
        mm_residency_commit(ctx_);

        double dt = now_s() - t0;
        fprintf(stderr, "[engine] Ready in %.2fs (weights=%.2f GiB, kv+scratch=%.2f GiB, mtp=%d)\n",
                dt, (double)weight_arena_->total_bytes() / (1024.0*1024.0*1024.0),
                (double)kv_arena_->total_bytes() / (1024.0*1024.0*1024.0), w_.mtp.loaded ? 1 : 0);
        return true;
    }

    void shutdown() {
        if (ctx_) mm_residency_release(ctx_);
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        delete kv_arena_;     kv_arena_ = nullptr;
        delete weight_arena_; weight_arena_ = nullptr;
        if (ctx_) { mm_destroy(ctx_); ctx_ = nullptr; }
    }

    bool has_mtp() const { return w_.mtp.loaded; }
    MtpStats& mtp_stats() { return mtp_stats_; }
    KVCacheSlot& slot(uint32_t s) { return kv_[s]; }
    const float* last_logits(uint32_t row = 0) const {
        return (const float*)s_logits_.cpu_ptr + (size_t)row * NemoChonkConfig::VOCAB_SIZE;
    }

    void reset_slot(uint32_t s) { kv_[s].reset(); }
    void set_slot_sampling(uint32_t s, const SampleParams& sp) {
        kv_[s].sp = sp;
        kv_[s].rng = XorShift64(sp.seed);
    }

    // ---- Single-Slot Prefill (with Exact Prefix Cache + Optional MTP Priming) ----
    PrefillResult prefill_slot(uint32_t slot, const std::vector<int32_t>& prompt_ids,
                               const SampleParams& sp, bool prime_mtp = true,
                               bool use_prefix_cache = true, bool save_prefix_cache = true) {
        auto& kv = kv_[slot];
        kv.reset();
        kv.sp = sp;
        kv.rng = XorShift64(sp.seed);
        kv.pld.ingest(prompt_ids.data(), prompt_ids.size());

        PrefillResult res{};
        res.prompt_tokens = (uint32_t)prompt_ids.size();
        if (prompt_ids.empty()) return res;

        uint32_t cached = 0u;
        if (use_prefix_cache && prompt_ids.size() >= 32) {
            cached = prefix_cache_.restore_longest(prompt_ids, kv);
            res.cached_tokens = cached;
        }

        const uint32_t total = (uint32_t)prompt_ids.size();
        uint32_t pos = cached;

        // Near-end checkpoint for warm prefix cache (only ~28 suffix tokens on next turn!)
        uint32_t save_pt = 0u;
        if (save_prefix_cache && total >= 64u) {
            uint32_t cand = (total > 32u) ? (total - 28u) : 0u;
            if (cand > cached + 16u && cand < total) save_pt = cand;
        }

        while (pos < total) {
            uint32_t chunk = std::min(MAX_CHUNK, total - pos);
            if (save_pt > pos && pos + chunk > save_pt) chunk = save_pt - pos;
            bool is_last = (pos + chunk == total);

            forward_tokens_slot(slot, prompt_ids.data() + pos, chunk, is_last, false, false);

            // Prime MTP on target hidden states (only if long chunk or no cache hit, or always for exactness!)
            if (prime_mtp && w_.mtp.loaded) {
                if (pos == 0u && chunk > 1u) {
                    // Pair (prompt_ids[1..chunk-1], final_h[0..chunk-2])
                    prime_mtp_chunk(slot, prompt_ids.data() + 1, chunk - 1u, 0u, 0u);
                } else if (pos > 0u) {
                    // Pair (prompt_ids[pos], kv.mtp_h_save) at pos-1, then (prompt_ids[pos+1..pos+chunk-1], final_h[0..chunk-2])
                    if (kv.mtp_pos == pos - 1u) {
                        prime_mtp_one_from_saved(slot, prompt_ids[pos], pos - 1u);
                        if (chunk > 1u) prime_mtp_chunk(slot, prompt_ids.data() + pos + 1, chunk - 1u, pos, 0u);
                    }
                }
                std::memcpy(kv.mtp_h_save.cpu_ptr,
                            (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(chunk - 1u) * NemoChonkConfig::H * 2ull,
                            (size_t)NemoChonkConfig::H * 2ull);
            }
            pos += chunk;

            if (save_pt > 0u && pos == save_pt) {
                prefix_cache_.save(prompt_ids.data(), save_pt, kv);
            }
        }

        if (sp.temperature <= 1e-6f) {
            res.first_token = ((const int32_t*)s_out_tok_.cpu_ptr)[0];
        } else {
            SparseDist dist;
            build_filtered_dist(last_logits(0), NemoChonkConfig::VOCAB_SIZE, sp, dist, sample_scratch_);
            res.first_token = dist.sample(kv.rng);
        }
        return res;
    }

    // Simple wrapper for test_main.cpp
    int32_t prefill(const std::vector<int32_t>& prompt_ids, bool prime_mtp = true) {
        SampleParams sp{};
        return prefill_slot(0u, prompt_ids, sp, prime_mtp, false, false).first_token;
    }

    // ---- Single-Slot AR Step ----
    int32_t step_ar_slot(uint32_t slot, int32_t tok) {
        auto& kv = kv_[slot];
        forward_tokens_slot(slot, &tok, 1u, true, false, false);
        if (kv.sp.temperature <= 1e-6f) return ((const int32_t*)s_out_tok_.cpu_ptr)[0];
        SparseDist dist;
        build_filtered_dist(last_logits(0), NemoChonkConfig::VOCAB_SIZE, kv.sp, dist, sample_scratch_);
        return dist.sample(kv.rng);
    }

    struct Top2ConfHost {
        int32_t id1;
        int32_t id2;
        float   p1;
        float   p2;
    };

    // ---- Single-Slot 100% Lossless Adaptive MTP + 2-Branch Speculative Tree + Zero-Cost PLD (Greedy & Leviathan/Chen T>0!) ----
    int32_t step_c1_spec(uint32_t slot, int32_t anchor, int max_depth, bool use_q4_head,
                         std::vector<int32_t>& emitted_out, bool enable_pld = true) {
        auto& kv = kv_[slot];
        bool is_greedy = (kv.sp.temperature <= 1e-6f);
        const size_t H_BYTES = (size_t)NemoChonkConfig::H * 2ull;

        int32_t verify_ids[8];
        verify_ids[0] = anchor;
        int n_draft = 0;
        uint32_t br0_len = 0u; // >0 ONLY in 2-branch tree mode ([anchor, a1..a_d0, b1..b_d1])
        int br1_len = 0;
        bool used_pld = false;
        if (is_greedy && enable_pld) {
            int pld_d = kv.pld.try_draft(anchor, 5, verify_ids + 1);
            if (pld_d >= 3) {
                n_draft = pld_d;
                used_pld = true;
                mtp_stats_.pld_hits++;
            }
        }
        kv.pld.push(anchor);

        std::vector<SparseDist> q_dists;
        SparseDist q_b2; // Branch 1 step-1 distribution for T>0 tree mode
        if (!used_pld) {
            double t_d0 = now_s();
            uint32_t mp = kv.mtp_pos;
            if (is_greedy && !c1_adapt_ && !c1_tree_) {
                // Static Single-CB linear draft (A/B baseline mode)
                int depth = std::min(max_depth, 4);
                if (depth >= 3 && kv.accept_ema < 0.30f) depth = 2;
                n_draft = depth;
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.mtp_pend_cnt > 0u) {
                    encode_mtp_kv_refresh(slot);
                    kv.mtp_pend_cnt = 0u;
                }
                for (int k = 0; k < n_draft; ++k) {
                    uint64_t tok_addr = (k == 0)
                        ? s_mtp_toks_.gpu_addr
                        : (s_mtp_draft_ids_.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t));
                    uint64_t h_in = (k == 0) ? kv.mtp_h_save.gpu_addr : s_mtp_h_out_.gpu_addr;
                    encode_mtp_one_step(slot, h_in, tok_addr, mp + (uint32_t)k, use_q4_head,
                                        s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t), true);
                }
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                std::memcpy(verify_ids + 1, s_mtp_draft_ids_.cpu_ptr, (size_t)n_draft * sizeof(int32_t));
            } else if (is_greedy) {
                // Move 37 Greedy: Step 0 gets exact Top-2 + Softmax (p1, p2) in ~0.85 ms!
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.mtp_pend_cnt > 0u) {
                    encode_mtp_kv_refresh(slot);
                    kv.mtp_pend_cnt = 0u;
                }
                encode_mtp_body(slot, kv.mtp_h_save.gpu_addr, s_mtp_toks_.gpu_addr, 1u, mp);
                if (use_q4_head && w_.draft_head_q4.loaded) {
                    encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, 1u);
                } else {
                    encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                                       1u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                }
                mm_enc_barrier(ctx_);
                encode_top2_conf(s_logits_.gpu_addr, s_top2_out_.gpu_addr, 1u);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);

                const Top2ConfHost t0 = ((const Top2ConfHost*)s_top2_out_.cpu_ptr)[0];
                int32_t a1 = t0.id1, b1 = t0.id2;
                float p1 = t0.p1, p2 = t0.p2;

                if (c1_tree_ && p1 < 0.72f && p2 >= 0.12f && b1 != a1 && max_depth >= 2) {
                    // 2-Branch Batched MTP Tree: [anchor, a1, a2, b1, b2] (B=5, ONLY 1 extra Q4 head read!)
                    std::memcpy(s_mtp_h_tmp_.cpu_ptr, s_mtp_h_out_.cpu_ptr, H_BYTES);
                    std::memcpy((uint8_t*)s_mtp_h_tmp_.cpu_ptr + H_BYTES, s_mtp_h_out_.cpu_ptr, H_BYTES);
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a1;
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[1] = b1;
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    encode_mtp_body(slot, s_mtp_h_tmp_.gpu_addr, s_mtp_toks_.gpu_addr, 2u, mp + 1u,
                                    1u, mp + 1u, mp + 2u);
                    if (use_q4_head && w_.draft_head_q4.loaded) {
                        encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, 2u);
                    } else {
                        encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                                           2u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                    }
                    mm_enc_barrier(ctx_);
                    encode_argmax(s_logits_.gpu_addr, s_mtp_draft_ids_.gpu_addr, 2u);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);

                    int32_t a2 = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[0];
                    int32_t b2 = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[1];
                    verify_ids[1] = a1;
                    verify_ids[2] = a2;
                    verify_ids[3] = b1;
                    verify_ids[4] = b2;
                    br0_len = 3u;
                    br1_len = 2;
                    n_draft = 4; // total non-anchor tokens verified = 4 (B = 5)
                } else {
                    // Adaptive Bayes-optimal linear depth d in {2, 3, 4, 5}!
                    int target_d = std::min(max_depth, 3);
                    if (c1_adapt_) {
                        if (p1 >= 0.94f && kv.accept_ema >= 0.78f)      target_d = std::min(max_depth + 2, 5);
                        else if (p1 >= 0.85f && kv.accept_ema >= 0.62f) target_d = std::min(max_depth + 1, 4);
                        else if (p1 < 0.45f && kv.accept_ema < 0.35f)   target_d = 2;
                        else                                             target_d = std::min(max_depth, 3);
                    }
                    n_draft = std::max(1, target_d);
                    verify_ids[1] = a1;
                    if (n_draft > 1) {
                        ((int32_t*)s_mtp_draft_ids_.cpu_ptr)[0] = a1;
                        mm_cmd_begin(ctx_);
                        mm_enc_begin(ctx_);
                        for (int k = 1; k < n_draft; ++k) {
                            uint64_t tok_addr = s_mtp_draft_ids_.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t);
                            encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, tok_addr, mp + (uint32_t)k, use_q4_head,
                                                s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t), true);
                        }
                        mm_enc_end(ctx_);
                        mm_cmd_submit_and_wait(ctx_, nullptr);
                        std::memcpy(verify_ids + 2, (const int32_t*)s_mtp_draft_ids_.cpu_ptr + 1,
                                    (size_t)(n_draft - 1) * sizeof(int32_t));
                    }
                    // Zero-extra-draft-cost alt leaf b1 when mildly uncertain (0.72 <= p1 < 0.86, p2 >= 0.10)!
                    if (c1_leaf_ && c1_tree_ && n_draft <= 4 && p1 < 0.86f && p2 >= 0.10f && b1 != a1) {
                        br0_len = (uint32_t)(n_draft + 1);
                        verify_ids[br0_len] = b1;
                        br1_len = 1;
                        n_draft += 1;
                    }
                }
            } else {
                // Stochastic T > 0: Exact Leviathan/Chen with Adaptive Depth + 2-Branch Tree!
                q_dists.reserve(6);
                // Step 0 (B=1)
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.mtp_pend_cnt > 0u) {
                    encode_mtp_kv_refresh(slot);
                    kv.mtp_pend_cnt = 0u;
                }
                encode_mtp_one_step(slot, kv.mtp_h_save.gpu_addr, s_mtp_toks_.gpu_addr, mp, use_q4_head,
                                    s_mtp_draft_ids_.gpu_addr, false);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);

                SparseDist q0;
                build_filtered_dist(last_logits(0), NemoChonkConfig::VOCAB_SIZE, kv.sp, q0, sample_scratch_);
                int32_t a1 = q0.sample(kv.rng);
                float p_a1 = q0.prob_of(a1);
                int32_t b1 = a1;
                float p_b1 = 0.0f;
                for (size_t idx = 0; idx < q0.ids.size(); ++idx) {
                    if (q0.ids[idx] != a1 && q0.probs[idx] > p_b1) { p_b1 = q0.probs[idx]; b1 = q0.ids[idx]; }
                }
                q_dists.push_back(std::move(q0));

                if (c1_tree_ && p_a1 < 0.72f && p_b1 >= 0.12f && b1 != a1 && max_depth >= 2) {
                    // 2-Branch Batched MTP Tree for T > 0: [anchor, a1, a2, b1, b2] (B=5!)
                    std::memcpy(s_mtp_h_tmp_.cpu_ptr, s_mtp_h_out_.cpu_ptr, H_BYTES);
                    std::memcpy((uint8_t*)s_mtp_h_tmp_.cpu_ptr + H_BYTES, s_mtp_h_out_.cpu_ptr, H_BYTES);
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a1;
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[1] = b1;
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    encode_mtp_body(slot, s_mtp_h_tmp_.gpu_addr, s_mtp_toks_.gpu_addr, 2u, mp + 1u,
                                    1u, mp + 1u, mp + 2u);
                    if (use_q4_head && w_.draft_head_q4.loaded) {
                        encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, 2u);
                    } else {
                        encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                                           2u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);

                    SparseDist qa2;
                    build_filtered_dist(last_logits(0), NemoChonkConfig::VOCAB_SIZE, kv.sp, qa2, sample_scratch_);
                    int32_t a2 = qa2.sample(kv.rng);
                    q_dists.push_back(std::move(qa2));
                    build_filtered_dist(last_logits(1), NemoChonkConfig::VOCAB_SIZE, kv.sp, q_b2, sample_scratch_);
                    int32_t b2 = q_b2.sample(kv.rng);

                    verify_ids[1] = a1;
                    verify_ids[2] = a2;
                    verify_ids[3] = b1;
                    verify_ids[4] = b2;
                    br0_len = 3u;
                    br1_len = 2;
                    n_draft = 4;
                } else {
                    int target_d = std::min(max_depth, 3);
                    if (c1_adapt_) {
                        if (p_a1 >= 0.90f && kv.accept_ema >= 0.65f) target_d = std::min(max_depth + 1, 4);
                        else if (p_a1 < 0.35f)                       target_d = 2;
                    }
                    verify_ids[1] = a1;
                    n_draft = 1;
                    int32_t cur_tok = a1;
                    float cum_p = p_a1;
                    for (int k = 1; k < target_d; ++k) {
                        if (c1_adapt_ && k >= 2 && cum_p < 0.18f) break;
                        *(int32_t*)s_mtp_toks_.cpu_ptr = cur_tok;
                        mm_cmd_begin(ctx_);
                        mm_enc_begin(ctx_);
                        encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, s_mtp_toks_.gpu_addr, mp + (uint32_t)k, use_q4_head,
                                            s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t), false);
                        mm_enc_end(ctx_);
                        mm_cmd_submit_and_wait(ctx_, nullptr);
                        SparseDist qk;
                        build_filtered_dist(last_logits(0), NemoChonkConfig::VOCAB_SIZE, kv.sp, qk, sample_scratch_);
                        cur_tok = qk.sample(kv.rng);
                        cum_p *= qk.prob_of(cur_tok);
                        q_dists.push_back(std::move(qk));
                        verify_ids[k + 1] = cur_tok;
                        n_draft++;
                    }
                }
            }
            mtp_stats_.draft_ms += (now_s() - t_d0) * 1000.0;
        }

        // Verify pass on target (100% exact BF16 output.weight, optional 2-branch tree mask!)
        uint32_t S = (uint32_t)(n_draft + 1);
        uint32_t old_seq = kv.seq_len;
        double t_v0 = now_s();
        forward_tokens_slot(slot, verify_ids, S, true, true, true, br0_len);
        mtp_stats_.verify_ms += (now_s() - t_v0) * 1000.0;

        int n_acc = 0;
        int32_t bonus = 0;
        int win_br = 0;
        int lin_d = (br0_len > 0u) ? (int)(br0_len - 1u) : n_draft;
        if (is_greedy) {
            const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
            for (int i = 0; i < lin_d; ++i) {
                if (tgt[i] == verify_ids[i + 1]) {
                    emitted_out.push_back(verify_ids[i + 1]);
                    kv.pld.push(verify_ids[i + 1]);
                    n_acc++;
                } else break;
            }
            bonus = tgt[n_acc];
            // Check Branch 1 hit if Branch 0 rejected at position 0!
            if (br0_len > 0u && n_acc == 0 && br1_len > 0 && bonus == verify_ids[br0_len]) {
                win_br = 1;
                emitted_out.push_back(bonus); // b1 is accepted!
                kv.pld.push(bonus);
                n_acc = 1;
                for (int j = 1; j < br1_len; ++j) {
                    int32_t pred = tgt[br0_len + (uint32_t)(j - 1)];
                    if (pred == verify_ids[br0_len + (uint32_t)j]) {
                        emitted_out.push_back(pred);
                        kv.pld.push(pred);
                        n_acc++;
                    } else break;
                }
                bonus = tgt[br0_len + (uint32_t)(n_acc - 1)];
            }
        } else {
            SparseDist p_dist;
            bool rejected = false;
            for (int i = 0; i < lin_d; ++i) {
                build_filtered_dist(last_logits((uint32_t)i), NemoChonkConfig::VOCAB_SIZE, kv.sp, p_dist, sample_scratch_);
                int32_t x = verify_ids[i + 1];
                float px = p_dist.prob_of(x);
                float qx = q_dists[(size_t)i].prob_of(x);
                float alpha = (qx > 0.0f) ? std::min(1.0f, px / qx) : ((px > 0.0f) ? 1.0f : 0.0f);
                if (kv.rng.next_f32() < alpha) {
                    emitted_out.push_back(x);
                    kv.pld.push(x);
                    n_acc++;
                } else {
                    bonus = sample_residual(p_dist, q_dists[(size_t)i], kv.rng);
                    rejected = true;
                    // Exact Leviathan-Chen Branch 1 recovery when a1 rejected and residual drew b1!
                    if (br0_len > 0u && i == 0 && br1_len >= 2 && bonus == verify_ids[br0_len]) {
                        win_br = 1;
                        emitted_out.push_back(bonus); // b1 is exact from target!
                        kv.pld.push(bonus);
                        n_acc = 1;
                        SparseDist pb1;
                        build_filtered_dist(last_logits(br0_len), NemoChonkConfig::VOCAB_SIZE, kv.sp, pb1, sample_scratch_);
                        int32_t x2 = verify_ids[br0_len + 1u];
                        float px2 = pb1.prob_of(x2);
                        float qx2 = q_b2.prob_of(x2);
                        float a2 = (qx2 > 0.0f) ? std::min(1.0f, px2 / qx2) : ((px2 > 0.0f) ? 1.0f : 0.0f);
                        if (kv.rng.next_f32() < a2) {
                            emitted_out.push_back(x2);
                            kv.pld.push(x2);
                            n_acc = 2;
                            SparseDist pb2;
                            build_filtered_dist(last_logits(br0_len + 1u), NemoChonkConfig::VOCAB_SIZE, kv.sp, pb2, sample_scratch_);
                            bonus = pb2.sample(kv.rng);
                        } else {
                            bonus = sample_residual(pb1, q_b2, kv.rng);
                        }
                    }
                    break;
                }
            }
            if (!rejected) {
                build_filtered_dist(last_logits((uint32_t)lin_d), NemoChonkConfig::VOCAB_SIZE, kv.sp, p_dist, sample_scratch_);
                bonus = p_dist.sample(kv.rng);
            }
        }
        emitted_out.push_back(bonus);
        uint32_t keep_m = (uint32_t)(n_acc + 1);
        kv.seq_len = old_seq + keep_m;

        // If Branch 1 won, copy the <=2 accepted Branch-1 DSA KV+idx rows from (old_seq + br0_len) -> (old_seq + 1) (< 8 KB!)
        if (win_br == 1) {
            const size_t kv_bytes = (size_t)n_acc * NemoChonkConfig::DSA_HD * 2ull;
            const size_t ik_bytes = (size_t)n_acc * NemoChonkConfig::IDX_HD * 2ull;
            for (uint32_t di = 0; di < NemoChonkConfig::NUM_DSA_LAYERS; ++di) {
                auto& d = kv.dsa[di];
                std::memcpy((uint8_t*)d.k_cache.cpu_ptr + (size_t)(old_seq + 1u) * NemoChonkConfig::DSA_HD * 2ull,
                            (uint8_t*)d.k_cache.cpu_ptr + (size_t)(old_seq + br0_len) * NemoChonkConfig::DSA_HD * 2ull, kv_bytes);
                std::memcpy((uint8_t*)d.v_cache.cpu_ptr + (size_t)(old_seq + 1u) * NemoChonkConfig::DSA_HD * 2ull,
                            (uint8_t*)d.v_cache.cpu_ptr + (size_t)(old_seq + br0_len) * NemoChonkConfig::DSA_HD * 2ull, kv_bytes);
                std::memcpy((uint8_t*)d.idx_k_cache.cpu_ptr + (size_t)(old_seq + 1u) * NemoChonkConfig::IDX_HD * 2ull,
                            (uint8_t*)d.idx_k_cache.cpu_ptr + (size_t)(old_seq + br0_len) * NemoChonkConfig::IDX_HD * 2ull, ik_bytes);
            }
        }

        // Queue exact target hidden states for 0.07 ms MTP DSA KV refresh so mtp_dsa NEVER drifts!
        if (!used_pld) {
            float rate = (float)n_acc / (float)std::max(1, lin_d);
            kv.accept_ema = 0.75f * kv.accept_ema + 0.25f * std::min(1.0f, rate);
            if (n_acc > 0) {
                kv.mtp_pend_start = kv.mtp_pos + 1u;
                kv.mtp_pend_cnt = (uint32_t)n_acc;
                int32_t* pids = (int32_t*)kv.mtp_pend_id.cpu_ptr;
                if (win_br == 0) {
                    for (int j = 0; j < n_acc; ++j) pids[j] = verify_ids[j + 1];
                    std::memcpy(kv.mtp_pend_h.cpu_ptr, s_final_h_.cpu_ptr, (size_t)n_acc * H_BYTES);
                } else {
                    // Branch 1 won: (b1, h_0), (b2, h_{br0_len}), ...
                    pids[0] = verify_ids[br0_len];
                    std::memcpy(kv.mtp_pend_h.cpu_ptr, s_final_h_.cpu_ptr, H_BYTES);
                    for (int j = 1; j < n_acc; ++j) {
                        pids[j] = verify_ids[br0_len + (uint32_t)j];
                        std::memcpy((uint8_t*)kv.mtp_pend_h.cpu_ptr + (size_t)j * H_BYTES,
                                    (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(br0_len + (uint32_t)(j - 1)) * H_BYTES,
                                    H_BYTES);
                    }
                }
            } else {
                kv.mtp_pend_cnt = 0u;
            }
            kv.mtp_pos += keep_m;
        } else {
            if (kv.mtp_pend_cnt + keep_m > 16u) {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                encode_mtp_kv_refresh(slot);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                kv.mtp_pend_cnt = 0u;
            }
            if (kv.mtp_pend_cnt == 0u) kv.mtp_pend_start = kv.mtp_pos;
            uint32_t off = kv.mtp_pend_cnt;
            int32_t* pids = (int32_t*)kv.mtp_pend_id.cpu_ptr;
            uint8_t* ph   = (uint8_t*)kv.mtp_pend_h.cpu_ptr;
            pids[off] = anchor;
            std::memcpy(ph + (size_t)off * H_BYTES, kv.mtp_h_save.cpu_ptr, H_BYTES);
            for (int j = 0; j < n_acc; ++j) pids[off + 1u + (uint32_t)j] = verify_ids[j + 1];
            if (n_acc > 0) {
                std::memcpy(ph + (size_t)(off + 1u) * H_BYTES, s_final_h_.cpu_ptr, (size_t)n_acc * H_BYTES);
            }
            kv.mtp_pend_cnt += keep_m;
            kv.mtp_pos += keep_m;
        }
        uint32_t last_h_row = (win_br == 0) ? (keep_m - 1u) : (br0_len + (uint32_t)(n_acc - 1));
        std::memcpy(kv.mtp_h_save.cpu_ptr,
                    (const uint8_t*)s_final_h_.cpu_ptr + (size_t)last_h_row * H_BYTES,
                    H_BYTES);

        // Zero-Replay O(1) GDP ring pointer commit (0.000 ms for EITHER branch!)
        int ring_adv = (win_br == 0) ? (int)keep_m : ((int)br0_len + n_acc);
        for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
            kv.gdp[i].cur = (kv.gdp[i].cur + ring_adv) % GdpLayerState::RING_SLOTS;
        }
        kv.pending_gdp_replay = 0u;

        mtp_stats_.cycles++;
        mtp_stats_.proposed += (uint64_t)lin_d;
        mtp_stats_.accepted += (uint64_t)n_acc;
        mtp_stats_.emitted  += keep_m;
        return bonus;
    }

    // ---- Multi-Slot `c2..c4` Pure Batched AR (K=0, B=n_slots) ----
    void step_batch_ar(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                       int32_t* out_tok0, int32_t* out_cnt) {
        if (n_slots == 0u) return;
        forward_batch_slots(slots, n_slots, anchors, 1u, false);
        const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            int32_t tok;
            if (kv.sp.temperature <= 1e-6f) {
                tok = tgt[i];
            } else {
                SparseDist p_dist;
                build_filtered_dist(last_logits(i), NemoChonkConfig::VOCAB_SIZE, kv.sp, p_dist, sample_scratch_);
                tok = p_dist.sample(kv.rng);
            }
            out_tok0[i] = tok;
            out_cnt[i] = 1;
            kv.seq_len += 1u;
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_final_h_.cpu_ptr + (size_t)i * NemoChonkConfig::H * 2ull,
                        (size_t)NemoChonkConfig::H * 2ull);
        }
    }

    // ---- Multi-Slot `c2..c4` Batched K=1..3 (or Adaptive K*) MTP (B_tot = n_slots*(K+1) <= 16, exact greedy & Leviathan/Chen T>0!) ----
    void step_batch_mtp_k(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                          int req_k, bool use_q4_head, int32_t* out_toks_flat, int32_t* out_cnt) {
        if (n_slots == 0u) return;
        bool all_greedy = true;
        float ema_sum = 0.0f;
        for (uint32_t i = 0; i < n_slots; ++i) {
            if (kv_[slots[i]].sp.temperature > 1e-6f) all_greedy = false;
            ema_sum += kv_[slots[i]].accept_ema;
        }
        int K;
        if (req_k >= 1) {
            K = std::min(std::max(1, req_k), 4);
        } else {
            // Adaptive Bayes-optimal K* in {1, 2, 3} from live slot accept_ema!
            float a = std::clamp(ema_sum / (float)n_slots, 0.15f, 0.96f);
            double best_rate = -1.0;
            K = 2;
            for (int ck = 1; ck <= 3; ++ck) {
                uint32_t btot = n_slots * (uint32_t)(ck + 1);
                if (btot > 20u) break;
                double e_tok = 1.0, p = 1.0;
                for (int j = 0; j < ck; ++j) { p *= a; e_tok += p; }
                double t_d = (all_greedy ? 0.85 : 1.05) * (double)ck + 0.15;
                // Empirically calibrated M5 Ultra B_tot verify curve (B=4:14.3, B=8:19.4, B=12:23.0, B=16:25.5)
                double t_v = 11.2 + 0.90 * (double)btot;
                double rate = e_tok / (t_d + t_v);
                if (rate > best_rate) { best_rate = rate; K = ck; }
            }
        }
        while (K > 1 && n_slots * (uint32_t)(K + 1) > 20u) --K;

        // 1. Batched K-step MTP Drafting across all active slots (Single-CB for greedy!)
        int32_t draft_toks[MAX_SLOTS][4];
        SparseDist q_dists[MAX_SLOTS][4];
        double t_d0 = now_s();
        for (uint32_t i = 0; i < n_slots; ++i) {
            ((int32_t*)s_mtp_toks_.cpu_ptr)[i] = anchors[i];
            std::memcpy((uint8_t*)s_final_h_.cpu_ptr + (size_t)i * NemoChonkConfig::H * 2ull,
                        kv_[slots[i]].mtp_h_save.cpu_ptr, (size_t)NemoChonkConfig::H * 2ull);
        }
        if (all_greedy) {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            for (uint32_t i = 0; i < n_slots; ++i) {
                if (kv_[slots[i]].mtp_pend_cnt > 0u) {
                    encode_mtp_kv_refresh(slots[i]);
                    kv_[slots[i]].mtp_pend_cnt = 0u;
                }
            }
            for (int d = 0; d < K; ++d) {
                uint64_t tok_addr = (d == 0)
                    ? s_mtp_toks_.gpu_addr
                    : (s_mtp_draft_ids_.gpu_addr + (uint64_t)(d - 1) * MAX_SLOTS * sizeof(int32_t));
                uint64_t h_in = (d == 0) ? s_final_h_.gpu_addr : s_mtp_h_out_.gpu_addr;
                uint64_t out_id = s_mtp_draft_ids_.gpu_addr + (uint64_t)d * MAX_SLOTS * sizeof(int32_t);
                encode_mtp_batch_step(slots, n_slots, h_in, tok_addr, (uint32_t)d, use_q4_head, out_id, true);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            const int32_t* d_ids = (const int32_t*)s_mtp_draft_ids_.cpu_ptr;
            for (int d = 0; d < K; ++d) {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    draft_toks[i][d] = d_ids[(size_t)d * MAX_SLOTS + i];
                }
            }
        } else {
            for (int d = 0; d < K; ++d) {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (d == 0) {
                    for (uint32_t i = 0; i < n_slots; ++i) {
                        if (kv_[slots[i]].mtp_pend_cnt > 0u) {
                            encode_mtp_kv_refresh(slots[i]);
                            kv_[slots[i]].mtp_pend_cnt = 0u;
                        }
                    }
                }
                uint64_t h_in = (d == 0) ? s_final_h_.gpu_addr : s_mtp_h_out_.gpu_addr;
                encode_mtp_batch_step(slots, n_slots, h_in, s_mtp_toks_.gpu_addr, (uint32_t)d,
                                      use_q4_head, s_mtp_draft_ids_.gpu_addr, false);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                for (uint32_t i = 0; i < n_slots; ++i) {
                    auto& kv = kv_[slots[i]];
                    int32_t dt;
                    if (kv.sp.temperature <= 1e-6f) {
                        const float* lg = last_logits(i);
                        float mv = -1e30f; int32_t mi = 0;
                        for (uint32_t v = 0; v < NemoChonkConfig::VOCAB_SIZE; ++v) {
                            if (lg[v] > mv) { mv = lg[v]; mi = (int32_t)v; }
                        }
                        dt = mi;
                    } else {
                        build_filtered_dist(last_logits(i), NemoChonkConfig::VOCAB_SIZE, kv.sp, q_dists[i][d], sample_scratch_);
                        dt = q_dists[i][d].sample(kv.rng);
                    }
                    draft_toks[i][d] = dt;
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[i] = dt;
                }
            }
        }
        mtp_stats_.draft_ms += (now_s() - t_d0) * 1000.0;

        // 2. Single-Pass Batched Target Verify (B_tot = n_slots * (K + 1) <= 20!)
        uint32_t S = (uint32_t)(K + 1);
        int32_t verify_ids[MAX_SLOTS * 5u];
        for (uint32_t i = 0; i < n_slots; ++i) {
            verify_ids[i * S + 0u] = anchors[i];
            for (int d = 0; d < K; ++d) verify_ids[i * S + 1u + (uint32_t)d] = draft_toks[i][d];
        }
        double t_v0 = now_s();
        forward_batch_slots(slots, n_slots, verify_ids, S, true);
        mtp_stats_.verify_ms += (now_s() - t_v0) * 1000.0;

        // 3. Exact Lossless Per-Slot Verification & Zero-Replay O(1) Commit!
        const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
        const size_t H_BYTES = (size_t)NemoChonkConfig::H * 2ull;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            uint32_t row_base = i * S;
            int32_t* dst = out_toks_flat + i * 8u;
            int n_acc = 0;
            int32_t bonus = 0;
            if (kv.sp.temperature <= 1e-6f) {
                for (int d = 0; d < K; ++d) {
                    if (tgt[row_base + (uint32_t)d] == draft_toks[i][d]) {
                        dst[n_acc++] = draft_toks[i][d];
                    } else break;
                }
                bonus = tgt[row_base + (uint32_t)n_acc];
            } else {
                SparseDist p_dist;
                bool rejected = false;
                for (int d = 0; d < K; ++d) {
                    build_filtered_dist(last_logits(row_base + (uint32_t)d), NemoChonkConfig::VOCAB_SIZE, kv.sp, p_dist, sample_scratch_);
                    int32_t x = draft_toks[i][d];
                    float px = p_dist.prob_of(x);
                    float qx = q_dists[i][d].prob_of(x);
                    float alpha = (qx > 0.0f) ? std::min(1.0f, px / qx) : ((px > 0.0f) ? 1.0f : 0.0f);
                    if (kv.rng.next_f32() < alpha) {
                        dst[n_acc++] = x;
                    } else {
                        bonus = sample_residual(p_dist, q_dists[i][d], kv.rng);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    build_filtered_dist(last_logits(row_base + (uint32_t)K), NemoChonkConfig::VOCAB_SIZE, kv.sp, p_dist, sample_scratch_);
                    bonus = p_dist.sample(kv.rng);
                }
            }
            dst[n_acc] = bonus;
            uint32_t keep_m = (uint32_t)(n_acc + 1);
            out_cnt[i] = (int32_t)keep_m;
            kv.seq_len += keep_m;

            float rate = (float)n_acc / (float)K;
            kv.accept_ema = 0.75f * kv.accept_ema + 0.25f * rate;
            if (n_acc > 0) {
                kv.mtp_pend_start = kv.mtp_pos + 1u;
                kv.mtp_pend_cnt = (uint32_t)n_acc;
                int32_t* pids = (int32_t*)kv.mtp_pend_id.cpu_ptr;
                for (int j = 0; j < n_acc; ++j) pids[j] = draft_toks[i][j];
                std::memcpy(kv.mtp_pend_h.cpu_ptr,
                            (const uint8_t*)s_final_h_.cpu_ptr + (size_t)row_base * H_BYTES,
                            (size_t)n_acc * H_BYTES);
            } else {
                kv.mtp_pend_cnt = 0u;
            }
            kv.mtp_pos += keep_m;
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(row_base + keep_m - 1u) * H_BYTES,
                        H_BYTES);
            for (uint32_t l = 0; l < NemoChonkConfig::NUM_GDP_LAYERS; ++l) {
                kv.gdp[l].cur = (kv.gdp[l].cur + (int)keep_m) % GdpLayerState::RING_SLOTS;
            }
            kv.pending_gdp_replay = 0u;
            mtp_stats_.proposed += (uint64_t)K;
            mtp_stats_.accepted += (uint64_t)n_acc;
            mtp_stats_.emitted  += keep_m;
        }
        mtp_stats_.cycles++;
    }

    // Backwards-compatible K=1 wrapper
    void step_batch_k1_mtp(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                           bool use_q4_head, int32_t* out_tok0, int32_t* out_tok1, int32_t* out_cnt) {
        int32_t flat[MAX_SLOTS * 8u];
        step_batch_mtp_k(slots, anchors, n_slots, 1, use_q4_head, flat, out_cnt);
        for (uint32_t i = 0; i < n_slots; ++i) {
            out_tok0[i] = flat[i * 8u + 0u];
            out_tok1[i] = (out_cnt[i] >= 2) ? flat[i * 8u + 1u] : 0;
        }
    }

    // ---- Stage-by-Stage GPU Profiler (B=1 AR & B=2048 Prefill) ----
    void profile_breakdown() {
        auto time_fn = [&](auto&& fn, int reps = 5) -> double {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };
        const auto& b_gdp   = w_.blocks[0]; // M-
        const auto& b_dsa   = w_.blocks[3]; // *E
        uint32_t pos = kv_[0].seq_len;
        double ms_wr    = time_fn([&]() { encode_wide_wr(b_gdp.attn_conn, b_gdp.attn_conn, b_gdp.attn_norm.gpu_addr, 1u, true, false, false, 0, 0); });
        double ms_gdp   = time_fn([&]() { encode_gdp_attn(b_gdp.gdp, kv_[0].gdp[0], 1u, false); });
        double ms_dsa   = time_fn([&]() { encode_dsa_attn(b_dsa.dsa, kv_[0].dsa[0], 1u, pos); });
        double ms_dense = time_fn([&]() { encode_dense_ffn(b_gdp.dense, 1u); });
        double ms_moe   = time_fn([&]() { encode_moe(b_dsa.moe, 1u); });
        double ms_head  = time_fn([&]() { encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 1u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u); });
        double ms_head2 = time_fn([&]() { encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 2u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u); });
        double ms_head4 = time_fn([&]() { encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 4u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u); });
        double ms_q4hd  = time_fn([&]() { encode_q4_draft_head(s_final_h_.gpu_addr, s_logits_.gpu_addr, 1u); });
        double est = ms_wr*72 + ms_gdp*32 + ms_dsa*8 + ms_dense*4 + ms_moe*28 + ms_head;
        printf("\n=== NemoChonk-Nano-95B B=1 GPU Breakdown (best of 5) ===\n");
        printf("  WideRes    x72 : %.2f ms (%.3f / call)\n", ms_wr*72, ms_wr);
        printf("  GDP (H=3)  x32 : %.2f ms (%.3f / L)\n", ms_gdp*32, ms_gdp);
        printf("  DSA MQA    x 8 : %.2f ms (%.3f / L)\n", ms_dsa*8, ms_dsa);
        printf("  Dense FFN  x 4 : %.2f ms (%.3f / L)\n", ms_dense*4, ms_dense);
        printf("  MoE (512)  x28 : %.2f ms (%.3f / L)\n", ms_moe*28, ms_moe);
        printf("  Target lm_head : %.2f ms (B=2: %.2f ms | B=4: %.2f ms | Q4 draft: %.2f ms)\n", ms_head, ms_head2, ms_head4, ms_q4hd);
        printf("  Estimated Sum  : %.2f ms (%.1f tok/s AR)\n\n", est, 1000.0 / est);

        // B=4 Verify Breakdown (hot path for c1 MTP d=3 & c4 AR!)
        double v4_wr    = time_fn([&]() { encode_wide_wr(b_gdp.attn_conn, b_gdp.attn_conn, b_gdp.attn_norm.gpu_addr, 4u, true, false, false, 0, 0); });
        double v4_gdp   = time_fn([&]() { encode_gdp_attn(b_gdp.gdp, kv_[0].gdp[0], 4u, false); });
        double v4_dsa   = time_fn([&]() { encode_dsa_attn(b_dsa.dsa, kv_[0].dsa[0], 4u, pos); });
        double v4_dense = time_fn([&]() { encode_dense_ffn(b_gdp.dense, 4u); });
        double v4_moe   = time_fn([&]() { encode_moe(b_dsa.moe, 4u); });
        double v4_head  = time_fn([&]() { encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 4u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u); });
        double ms_hd1_h = time_fn([&]() { encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 1u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u); });
        double v4_est   = v4_wr*72 + v4_gdp*32 + v4_dsa*8 + v4_dense*4 + v4_moe*28 + v4_head;
        printf("=== NemoChonk-Nano-95B B=4 Verify GPU Breakdown (best of 5) ===\n");
        printf("  WideRes    x72 : %.2f ms (%.3f / call)\n", v4_wr*72, v4_wr);
        printf("  GDP (H=3)  x32 : %.2f ms (%.3f / L)\n", v4_gdp*32, v4_gdp);
        printf("  DSA MQA    x 8 : %.2f ms (%.3f / L)\n", v4_dsa*8, v4_dsa);
        printf("  Dense FFN  x 4 : %.2f ms (%.3f / L)\n", v4_dense*4, v4_dense);
        printf("  MoE (512)  x28 : %.2f ms (%.3f / L)\n", v4_moe*28, v4_moe);
        printf("  Target lm_head : %.2f ms (hot B=1 right after: %.2f ms)\n", v4_head, ms_hd1_h);
        printf("  Estimated Sum  : %.2f ms (DRAM floor = 12.1 ms)\n\n", v4_est);

        // B=8 / B=12 / B=16 Verify Scaling Breakdown (hot path for c4 batched MTP K=1, K=2, K=3!)
        for (uint32_t vb : {8u, 12u, 16u}) {
            double bw  = time_fn([&]() { encode_wide_wr(b_gdp.attn_conn, b_gdp.attn_conn, b_gdp.attn_norm.gpu_addr, vb, true, false, false, 0, 0); });
            double bg  = time_fn([&]() { encode_gdp_attn(b_gdp.gdp, kv_[0].gdp[0], vb, false); });
            double bd  = time_fn([&]() { encode_dsa_attn(b_dsa.dsa, kv_[0].dsa[0], vb, pos); });
            double bf  = time_fn([&]() { encode_dense_ffn(b_gdp.dense, vb); });
            double bm  = time_fn([&]() { encode_moe(b_dsa.moe, vb); });
            double bh  = time_fn([&]() { encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, vb, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u); });
            double tot = bw*72 + bg*32 + bd*8 + bf*4 + bm*28 + bh;
            printf("  [B=%2u verify] WR=%.2f GDP=%.2f DSA=%.2f FFN=%.2f MoE=%.2f Head=%.2f -> SUM=%.2f ms\n",
                   vb, bw*72, bg*32, bd*8, bf*4, bm*28, bh, tot);
        }
        printf("\n");

        const uint32_t PB = 2048u;
        double pf_gdp   = time_fn([&]() { encode_gdp_attn(b_gdp.gdp, kv_[0].gdp[0], PB, false); }, 3);
        double pf_dsa   = time_fn([&]() { encode_dsa_attn(b_dsa.dsa, kv_[0].dsa[0], PB, 0u); }, 3);
        double pf_dense = time_fn([&]() { encode_dense_ffn(b_gdp.dense, PB); }, 3);
        double pf_moe   = time_fn([&]() { encode_moe(b_dsa.moe, PB); }, 3);
        double pf_sum   = pf_gdp*32 + pf_dsa*8 + pf_dense*4 + pf_moe*28;
        printf("=== NemoChonk-Nano-95B B=2048 Prefill Breakdown (best of 3) ===\n");
        printf("  GDP (H=3)  x32 : %6.1f ms (%5.2f / L)\n", pf_gdp*32, pf_gdp);
        printf("  DSA MQA    x 8 : %6.1f ms (%5.2f / L)\n", pf_dsa*8, pf_dsa);
        printf("  Dense FFN  x 4 : %6.1f ms (%5.2f / L)\n", pf_dense*4, pf_dense);
        printf("  MoE (512)  x28 : %6.1f ms (%5.2f / L)\n", pf_moe*28, pf_moe);
        printf("  Estimated Sum  : %6.1f ms -> %.1f tok/s\n\n", pf_sum, (double)PB * 1000.0 / pf_sum);
    }

private:
    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    MetalArena* weight_arena_ = nullptr;
    MetalArena* kv_arena_ = nullptr;
    uint32_t max_ctx_ = 24576u;
    uint32_t num_slots_ = MAX_SLOTS;
    NemoChonkWeights w_;
    KVCacheSlot kv_[MAX_SLOTS];
    PrefixCache prefix_cache_;
    MtpStats mtp_stats_;
    std::vector<std::pair<float, int32_t>> sample_scratch_;
    bool c1_adapt_ = true;
    bool c1_tree_  = true;
    bool c1_leaf_  = false;

    MMPipeline *pso_first_touch_=nullptr, *pso_embed_wide_=nullptr, *pso_wide_wr_=nullptr,
               *pso_rms_=nullptr, *pso_rms_res_=nullptr, *pso_rms_res2_=nullptr, *pso_mtp_cat_=nullptr,
               *pso_relu2_=nullptr, *pso_vec_add_=nullptr, *pso_bf16_b1_=nullptr,
               *pso_bf16_mb_=nullptr, *pso_bf16_mb8_=nullptr, *pso_q4_head_=nullptr, *pso_router_=nullptr,
               *pso_moe_w1_b1_=nullptr, *pso_moe_w2_b1_=nullptr, *pso_moe_comb_=nullptr,
               *pso_gdp_conv_=nullptr, *pso_gdp_conv_pf_=nullptr, *pso_gdp_conv_tail_=nullptr,
               *pso_gdp_delta_=nullptr, *pso_gdp_delta_4dv_=nullptr, *pso_gdp_onorm_=nullptr,
               *pso_dsa_kvw_=nullptr, *pso_ln_=nullptr, *pso_idx_kw_=nullptr,
               *pso_idx_score_=nullptr, *pso_idx_topk_=nullptr, *pso_dsa_sdpa_=nullptr,
               *pso_argmax1_=nullptr, *pso_argmax2_=nullptr, *pso_top2_1_=nullptr, *pso_top2_2_=nullptr,
               *pso_bf16_nax_=nullptr, *pso_bf16_nax_m16_=nullptr, *pso_bf16_nax_m32_=nullptr,
               *pso_moe_bkt_=nullptr, *pso_router_bkt_=nullptr, *pso_moe_ver_w1_=nullptr, *pso_moe_ver_w2_=nullptr,
               *pso_moe_nax_w1_=nullptr, *pso_moe_nax_w2_=nullptr, *pso_dsa_pf_nax_=nullptr;

    // Scratchpad slices (sized for MAX_CHUNK = 2048!)
    GpuSlice s_token_ids_, s_streams_, s_norm_attn_, s_norm_sc_, s_norm_ffn_;
    GpuSlice s_attn_out_, s_sh_h_, s_sh_out_, s_dense_h_, s_routed_out_, s_final_h_;
    GpuSlice s_gdp_qkvg_, s_gdp_qkv_c_, s_gdp_db_, s_gdp_y_;
    GpuSlice s_dsa_qkv_, s_dsa_o_, s_idx_qin_, s_idx_q_, s_idx_kw_, s_idx_w_, s_idx_scores_, s_idx_sel_;
    GpuSlice s_router_lg_, s_exp_ids_, s_exp_w_, s_lat_in_, s_moe_mid_, s_moe_out_, s_lat_out_;
    GpuSlice s_moe_offs_, s_moe_sorted_, s_moe_tiles_, s_moe_ind_w1_, s_moe_ind_w2_;
    GpuSlice s_mtp_toks_, s_mtp_emb_, s_mtp_cat_, s_mtp_res_, s_mtp_h_out_, s_mtp_h_tmp_, s_mtp_draft_ids_;
    GpuSlice s_logits_, s_am_val_, s_am_idx_, s_out_tok_, s_top2_blk_, s_top2_out_;

    void alloc_scratch(MetalArena& a, uint32_t max_ctx) {
        const size_t B = MAX_CHUNK;
        const size_t H = NemoChonkConfig::H;
        s_token_ids_  = a.alloc(B * sizeof(int32_t));
        s_streams_    = a.alloc(B * NemoChonkConfig::WIDE_H * 2ull);
        s_norm_attn_  = a.alloc(B * H * 2ull);
        s_norm_sc_    = a.alloc(B * H * 2ull);
        s_norm_ffn_   = a.alloc(B * H * 2ull);
        s_attn_out_   = a.alloc(B * H * 2ull);
        s_sh_h_       = a.alloc(B * NemoChonkConfig::SH_INTER * 2ull);
        s_sh_out_     = a.alloc(B * H * 2ull);
        s_dense_h_    = a.alloc(B * NemoChonkConfig::DENSE_INTER * 2ull);
        s_routed_out_ = a.alloc(B * H * 2ull);
        s_final_h_    = a.alloc(B * H * 2ull);

        s_gdp_qkvg_   = a.alloc(B * NemoChonkConfig::GDP_QKVG_DIM * 2ull);
        s_gdp_qkv_c_  = a.alloc(B * NemoChonkConfig::GDP_QKV_DIM  * 2ull);
        s_gdp_db_     = a.alloc(B * NemoChonkConfig::GDP_DB_DIM   * 2ull);
        s_gdp_y_      = a.alloc(B * NemoChonkConfig::GDP_OUT_DIM  * 2ull);

        s_dsa_qkv_    = a.alloc(B * NemoChonkConfig::DSA_QKV_DIM  * 2ull);
        s_dsa_o_      = a.alloc(B * NemoChonkConfig::DSA_Q_DIM    * 2ull);
        s_idx_qin_    = a.alloc(B * H * 2ull);
        s_idx_q_      = a.alloc(B * NemoChonkConfig::IDX_Q_DIM * 2ull);
        s_idx_kw_     = a.alloc(B * NemoChonkConfig::IDX_KW_DIM * 2ull);
        s_idx_w_      = a.alloc(B * NemoChonkConfig::IDX_HEADS * 4ull);
        s_idx_scores_ = a.alloc(B * (size_t)max_ctx * 4ull);
        s_idx_sel_    = a.alloc(B * NemoChonkConfig::DSA_TOPK * sizeof(int32_t));

        s_router_lg_  = a.alloc(B * NemoChonkConfig::NUM_EXPERTS * 4ull);
        s_exp_ids_    = a.alloc(B * NemoChonkConfig::TOP_K * sizeof(uint32_t));
        s_exp_w_      = a.alloc(B * NemoChonkConfig::TOP_K * 4ull);
        s_lat_in_     = a.alloc(B * NemoChonkConfig::LATENT_DIM * 2ull);
        s_moe_mid_    = a.alloc(B * NemoChonkConfig::TOP_K * NemoChonkConfig::MOE_INTER * 2ull);
        s_moe_out_    = a.alloc(B * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM * 2ull);
        s_lat_out_    = a.alloc(B * NemoChonkConfig::LATENT_DIM * 2ull);
        s_moe_offs_   = a.alloc((NemoChonkConfig::NUM_EXPERTS + 1u) * sizeof(uint32_t));
        s_moe_sorted_ = a.alloc(B * NemoChonkConfig::TOP_K * sizeof(uint32_t));
        s_moe_tiles_  = a.alloc((B * NemoChonkConfig::TOP_K + NemoChonkConfig::NUM_EXPERTS) * 8ull);
        s_moe_ind_w1_ = a.alloc(16);
        s_moe_ind_w2_ = a.alloc(16);

        s_mtp_toks_      = a.alloc(32 * sizeof(int32_t));
        s_mtp_emb_       = a.alloc(B * H * 2ull);
        s_mtp_cat_       = a.alloc(B * 2ull * H * 2ull);
        s_mtp_res_       = a.alloc(B * H * 2ull);
        s_mtp_h_out_     = a.alloc(B * H * 2ull);
        s_mtp_h_tmp_     = a.alloc(4ull * H * 2ull);
        s_mtp_draft_ids_ = a.alloc(32 * sizeof(int32_t));

        s_logits_   = a.alloc(24ull * NemoChonkConfig::VOCAB_SIZE * 4ull);
        s_am_val_   = a.alloc(24ull * 256ull * 4ull);
        s_am_idx_   = a.alloc(24ull * 256ull * sizeof(int32_t));
        s_out_tok_  = a.alloc(32 * sizeof(int32_t));
        s_top2_blk_ = a.alloc(8ull * 256ull * 24ull);
        s_top2_out_ = a.alloc(8ull * 16ull);
    }

    void bind_and_dispatch(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                           const void* params, size_t psize,
                           uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx) {
        mm_enc_set_pipeline(ctx_, pso);
        uint32_t idx = 0;
        for (uint64_t addr : bufs) mm_argtable_set_addr(at_, idx++, addr);
        if (params && psize > 0) {
            uint64_t pa = mm_push_constants(ctx_, params, psize);
            mm_argtable_set_addr(at_, idx, pa);
        }
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, gx, gy, gz, tx, 1, 1);
    }

    void bind_and_dispatch_indirect(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                                    const void* params, size_t psize,
                                    uint64_t ind_addr, uint32_t tx) {
        mm_enc_set_pipeline(ctx_, pso);
        uint32_t idx = 0;
        for (uint64_t addr : bufs) mm_argtable_set_addr(at_, idx++, addr);
        if (params && psize > 0) {
            uint64_t pa = mm_push_constants(ctx_, params, psize);
            mm_argtable_set_addr(at_, idx, pa);
        }
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg_indirect(ctx_, ind_addr, tx, 1, 1);
    }

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr,
                            uint32_t B, uint32_t N, uint32_t K, uint32_t out_f32 = 0u) {
        if (B >= 33u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            bind_and_dispatch(pso_bf16_nax_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 63u) >> 6, (B + 63u) >> 6, 1, 128);
            return;
        }
        if (B >= 17u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            bind_and_dispatch(pso_bf16_nax_m32_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 63u) >> 6, (B + 31u) >> 5, 1, 128);
            return;
        }
        if (B >= 9u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            bind_and_dispatch(pso_bf16_nax_m16_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 31u) >> 5, (B + 15u) >> 4, 1, 64);
            return;
        }
        struct { uint32_t B, N, K, flags; } p{B, N, K, out_f32};
        if (B == 1u) {
            bind_and_dispatch(pso_bf16_b1_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 128);
        } else if (B >= 5u) {
            bind_and_dispatch(pso_bf16_mb8_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, (B + 7u) >> 3, 1, 256);
        } else {
            bind_and_dispatch(pso_bf16_mb_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, (B + 7u) >> 3, 1, 128);
        }
    }

    void encode_q4_draft_head(uint64_t x_addr, uint64_t y_addr, uint32_t B) {
        struct { uint32_t B, N, K, flags; } p{B, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u};
        bind_and_dispatch(pso_q4_head_,
                          {x_addr, w_.draft_head_q4.w.gpu_addr, w_.draft_head_q4.s.gpu_addr, w_.draft_head_q4.b.gpu_addr, y_addr},
                          &p, sizeof(p), (NemoChonkConfig::VOCAB_SIZE + 7u) >> 3, 1, 1, 128);
    }

    void encode_wide_wr(const WideConnWeights& w_conn, const WideConnWeights& r1_conn, uint64_t norm1_w,
                        uint32_t B, bool do_write, bool has_extra, bool do_r2,
                        uint64_t r2_logit, uint64_t norm2_w,
                        uint64_t upd_addr = 0, uint64_t ext_addr = 0,
                        uint64_t out1_addr = 0, uint64_t out2_addr = 0) {
        uint32_t flags = (do_write ? 1u : 0u) | (has_extra ? 2u : 0u) | 4u | (do_r2 ? 8u : 0u);
        struct { uint32_t B, H, flags; float max_forget, eps; } p{
            B, NemoChonkConfig::H, flags, NemoChonkConfig::MAX_FORGET, NemoChonkConfig::RMS_EPS
        };
        uint64_t u  = upd_addr  ? upd_addr  : s_attn_out_.gpu_addr;
        uint64_t ex = ext_addr  ? ext_addr  : s_sh_out_.gpu_addr;
        uint64_t o1 = out1_addr ? out1_addr : s_norm_attn_.gpu_addr;
        uint64_t o2 = out2_addr ? out2_addr : s_norm_sc_.gpu_addr;
        uint64_t r2l = r2_logit ? r2_logit  : r1_conn.read_logit.gpu_addr;
        uint64_t n2w = norm2_w  ? norm2_w   : norm1_w;
        bind_and_dispatch(pso_wide_wr_,
                          {s_streams_.gpu_addr, u, ex,
                           w_conn.write_logit.gpu_addr, w_conn.retention_logit.gpu_addr,
                           r1_conn.read_logit.gpu_addr, norm1_w, o1,
                           r2l, n2w, o2},
                          &p, sizeof(p), B, 1, 1, 256);
    }

    void encode_gdp_attn(const GdpWeights& g, const GdpLayerState& c, uint32_t B, bool capture_verify, uint32_t tree_br0_len = 0u) {
        // 1. Fused wqkvg (18432x3072) + wdb (96x3072) in parallel!
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr,
                           B, NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wdb.gpu_addr, s_gdp_db_.gpu_addr,
                           B, NemoChonkConfig::GDP_DB_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);

        // 2. Depthwise Conv1d(k=4) + SiLU (parallel-in-L for prefill B>=32, Zero-Replay Ring Snapshots for decode/verify!)
        {
            struct { uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap, tree_br0_len; } cp{
                B, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM,
                (uint32_t)c.cur, (uint32_t)GdpLayerState::RING_SLOTS, capture_verify ? 1u : 0u, tree_br0_len
            };
            if (!capture_verify && B >= 32u) {
                bind_and_dispatch(pso_gdp_conv_pf_,
                                  {s_gdp_qkvg_.gpu_addr, s_gdp_qkv_c_.gpu_addr, g.conv1d.gpu_addr, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, (B + 15u) / 16u, 1, 64);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(pso_gdp_conv_tail_,
                                  {s_gdp_qkvg_.gpu_addr, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, 1, 64);
            } else {
                bind_and_dispatch(pso_gdp_conv_,
                                  {s_gdp_qkvg_.gpu_addr, s_gdp_qkv_c_.gpu_addr, g.conv1d.gpu_addr, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, 1, 64);
            }
            mm_enc_barrier(ctx_);
        }

        // 3. Register-resident Householder-3 Gated DeltaProduct recurrence (4dv for prefill B>=16, Ring Snapshots for decode/verify!)
        {
            struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, do_snap; float q_scale; uint32_t tree_br0_len; } dp{
                B, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_HH, (uint32_t)c.cur, (uint32_t)GdpLayerState::RING_SLOTS,
                capture_verify ? 1u : 0u, 1.0f / std::sqrt(128.0f), tree_br0_len
            };
            if (!capture_verify && B >= 16u) {
                bind_and_dispatch(pso_gdp_delta_4dv_,
                                  {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, g.A_log.gpu_addr, g.dt_bias.gpu_addr,
                                   c.state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                                  &dp, sizeof(dp), NemoChonkConfig::GDP_HV / 8u, NemoChonkConfig::GDP_HEADS, 1, 64);
            } else {
                bind_and_dispatch(pso_gdp_delta_,
                                  {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, g.A_log.gpu_addr, g.dt_bias.gpu_addr,
                                   c.state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                                  &dp, sizeof(dp), NemoChonkConfig::GDP_HV / 4u, NemoChonkConfig::GDP_HEADS, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }

        // 4. Exact RMSNormGated(norm_before_gate=False, group=64, silu) reading gate at +16896!
        {
            struct { uint32_t B, H, DV, gate_stride, gate_off; float eps; } op{
                B, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::RMS_EPS
            };
            bind_and_dispatch(pso_gdp_onorm_,
                              {s_gdp_y_.gpu_addr, s_gdp_qkvg_.gpu_addr, g.o_norm.gpu_addr},
                              &op, sizeof(op), NemoChonkConfig::GDP_HEADS, B, 1, NemoChonkConfig::GDP_HV);
            mm_enc_barrier(ctx_);
        }

        // 5. wo (3072 x 1536)
        encode_bf16_linear(s_gdp_y_.gpu_addr, g.wo.gpu_addr, s_attn_out_.gpu_addr,
                           B, NemoChonkConfig::H, NemoChonkConfig::GDP_OUT_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    void encode_gdp_attn_batch(const GdpWeights& g, int gi, const uint32_t* slots,
                               uint32_t n_slots, uint32_t k_per_slot, bool capture_verify) {
        uint32_t B_tot = n_slots * k_per_slot;
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr,
                           B_tot, NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wdb.gpu_addr, s_gdp_db_.gpu_addr,
                           B_tot, NemoChonkConfig::GDP_DB_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);

        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& c = kv_[slots[i]].gdp[gi];
            uint64_t qkvg_off = (uint64_t)i * k_per_slot * NemoChonkConfig::GDP_QKVG_DIM * 2ull;
            uint64_t qkvc_off = (uint64_t)i * k_per_slot * NemoChonkConfig::GDP_QKV_DIM  * 2ull;
            struct { uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap, tree_br0_len; } cp{
                k_per_slot, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM,
                (uint32_t)c.cur, (uint32_t)GdpLayerState::RING_SLOTS, capture_verify ? 1u : 0u, 0u
            };
            bind_and_dispatch(pso_gdp_conv_,
                              {s_gdp_qkvg_.gpu_addr + qkvg_off, s_gdp_qkv_c_.gpu_addr + qkvc_off,
                               g.conv1d.gpu_addr, c.conv_ring.gpu_addr},
                              &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, 1, 64);
        }
        mm_enc_barrier(ctx_);

        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& c = kv_[slots[i]].gdp[gi];
            uint64_t qkvc_off = (uint64_t)i * k_per_slot * NemoChonkConfig::GDP_QKV_DIM * 2ull;
            uint64_t db_off   = (uint64_t)i * k_per_slot * NemoChonkConfig::GDP_DB_DIM  * 2ull;
            uint64_t y_off    = (uint64_t)i * k_per_slot * NemoChonkConfig::GDP_OUT_DIM * 2ull;
            struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, do_snap; float q_scale; uint32_t tree_br0_len; } dp{
                k_per_slot, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_HH, (uint32_t)c.cur, (uint32_t)GdpLayerState::RING_SLOTS,
                capture_verify ? 1u : 0u, 1.0f / std::sqrt(128.0f), 0u
            };
            bind_and_dispatch(pso_gdp_delta_,
                              {s_gdp_qkv_c_.gpu_addr + qkvc_off, s_gdp_db_.gpu_addr + db_off,
                               g.A_log.gpu_addr, g.dt_bias.gpu_addr, c.state_ring.gpu_addr,
                               s_gdp_y_.gpu_addr + y_off},
                              &dp, sizeof(dp), NemoChonkConfig::GDP_HV / 4u, NemoChonkConfig::GDP_HEADS, 1, 128);
        }
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, H, DV, gate_stride, gate_off; float eps; } op{
                B_tot, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::RMS_EPS
            };
            bind_and_dispatch(pso_gdp_onorm_,
                              {s_gdp_y_.gpu_addr, s_gdp_qkvg_.gpu_addr, g.o_norm.gpu_addr},
                              &op, sizeof(op), NemoChonkConfig::GDP_HEADS, B_tot, 1, NemoChonkConfig::GDP_HV);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_gdp_y_.gpu_addr, g.wo.gpu_addr, s_attn_out_.gpu_addr,
                           B_tot, NemoChonkConfig::H, NemoChonkConfig::GDP_OUT_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    void encode_dsa_attn(const DsaWeights& d, const DsaLayerCache& c, uint32_t B, uint32_t start_pos,
                         uint32_t tree_br0_len = 0u, uint32_t tree_skip_lo = 0u, uint32_t tree_skip_hi = 0u) {
        // 1. Fused wqkv (4608x3072) + indexer wk_weights (132x3072) + q_input_norm in parallel!
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.wqkv.gpu_addr, s_dsa_qkv_.gpu_addr,
                           B, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.idx_wkw.gpu_addr, s_idx_kw_.gpu_addr,
                           B, NemoChonkConfig::IDX_KW_DIM, NemoChonkConfig::H, 0u);
        bool need_sparse = (start_pos + B > NemoChonkConfig::DSA_TOPK);
        if (need_sparse) {
            struct { uint32_t B, D; float eps; } lp{B, NemoChonkConfig::H, NemoChonkConfig::IDX_NORM_EPS};
            bind_and_dispatch(pso_ln_,
                              {s_norm_attn_.gpu_addr, d.idx_q_norm_w.gpu_addr, d.idx_q_norm_b.gpu_addr, s_idx_qin_.gpu_addr},
                              &lp, sizeof(lp), B, 1, 1, 256);
        }
        mm_enc_barrier(ctx_);

        // 2. Write K/V cache + indexer K cache (+ indexer q_proj if sparse!)
        {
            struct { uint32_t B, start_pos, qkv_stride; } kp{B, start_pos, NemoChonkConfig::DSA_QKV_DIM};
            bind_and_dispatch(pso_dsa_kvw_, {s_dsa_qkv_.gpu_addr, c.k_cache.gpu_addr, c.v_cache.gpu_addr},
                              &kp, sizeof(kp), B, 1, 1, 256);
        }
        {
            struct { uint32_t B, start_pos; float eps, w_scale; } ikp{
                B, start_pos, NemoChonkConfig::IDX_NORM_EPS,
                1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS)
            };
            bind_and_dispatch(pso_idx_kw_,
                              {s_idx_kw_.gpu_addr, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                               c.idx_k_cache.gpu_addr, s_idx_w_.gpu_addr},
                              &ikp, sizeof(ikp), B, 1, 1, 128);
        }
        if (need_sparse) {
            encode_bf16_linear(s_idx_qin_.gpu_addr, d.idx_wq_b.gpu_addr, s_idx_q_.gpu_addr,
                               B, NemoChonkConfig::IDX_Q_DIM, NemoChonkConfig::H, 0u);
        }
        mm_enc_barrier(ctx_);

        // 3. Lightning Indexer score + top-2048 (only when total_len > 2048!)
        uint32_t total_len = start_pos + B;
        if (need_sparse) {
            struct { uint32_t B, start_pos, total_len, tree_br0_len, tree_skip_lo, tree_skip_hi; } sp{
                B, start_pos, total_len, tree_br0_len, tree_skip_lo, tree_skip_hi
            };
            bind_and_dispatch(pso_idx_score_,
                              {s_idx_q_.gpu_addr, c.idx_k_cache.gpu_addr, s_idx_w_.gpu_addr, s_idx_scores_.gpu_addr},
                              &sp, sizeof(sp), (total_len + 63u) >> 6, B, 1, 128);
            mm_enc_barrier(ctx_);

            struct { uint32_t B, start_pos, total_len, topk; } tp{B, start_pos, total_len, NemoChonkConfig::DSA_TOPK};
            bind_and_dispatch(pso_idx_topk_, {s_idx_scores_.gpu_addr, s_idx_sel_.gpu_addr},
                              &tp, sizeof(tp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }

        // 4. MQA SDPA (NAX FlashAttention for prefill B>=64, split-KV online softmax for decode/verify!)
        if (B >= 64u && tree_br0_len == 0u) {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; } ap{
                B, start_pos, need_sparse ? NemoChonkConfig::DSA_TOPK : 0u,
                NemoChonkConfig::DSA_QKV_DIM, 1.0f / std::sqrt(256.0f)
            };
            bind_and_dispatch(pso_dsa_pf_nax_,
                              {s_dsa_qkv_.gpu_addr, c.k_cache.gpu_addr, c.v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr},
                              &ap, sizeof(ap), B, 1, 1, 128);
        } else {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; uint32_t tree_br0_len, tree_skip_lo, tree_skip_hi; } ap{
                B, start_pos, need_sparse ? NemoChonkConfig::DSA_TOPK : 0u,
                NemoChonkConfig::DSA_QKV_DIM, 1.0f / std::sqrt(256.0f),
                tree_br0_len, tree_skip_lo, tree_skip_hi
            };
            bind_and_dispatch(pso_dsa_sdpa_,
                              {s_dsa_qkv_.gpu_addr, c.k_cache.gpu_addr, c.v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr},
                              &ap, sizeof(ap), NemoChonkConfig::DSA_Q_HEADS, B, 1, 128);
        }
        mm_enc_barrier(ctx_);

        // 5. wo (3072 x 4096)
        encode_bf16_linear(s_dsa_o_.gpu_addr, d.wo.gpu_addr, s_attn_out_.gpu_addr,
                           B, NemoChonkConfig::H, NemoChonkConfig::DSA_Q_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    void encode_dsa_attn_batch(const DsaWeights& d, int di, const uint32_t* slots,
                               uint32_t n_slots, uint32_t k_per_slot, bool is_mtp, uint32_t mtp_pos_off = 0u) {
        uint32_t B_tot = n_slots * k_per_slot;
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.wqkv.gpu_addr, s_dsa_qkv_.gpu_addr,
                           B_tot, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.idx_wkw.gpu_addr, s_idx_kw_.gpu_addr,
                           B_tot, NemoChonkConfig::IDX_KW_DIM, NemoChonkConfig::H, 0u);
        bool any_sparse = false;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t sp = is_mtp ? (kv_[slots[i]].mtp_pos + mtp_pos_off) : kv_[slots[i]].seq_len;
            if (sp + k_per_slot > NemoChonkConfig::DSA_TOPK) any_sparse = true;
        }
        if (any_sparse) {
            struct { uint32_t B, D; float eps; } lp{B_tot, NemoChonkConfig::H, NemoChonkConfig::IDX_NORM_EPS};
            bind_and_dispatch(pso_ln_,
                              {s_norm_attn_.gpu_addr, d.idx_q_norm_w.gpu_addr, d.idx_q_norm_b.gpu_addr, s_idx_qin_.gpu_addr},
                              &lp, sizeof(lp), B_tot, 1, 1, 256);
        }
        mm_enc_barrier(ctx_);

        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& kv = kv_[slots[i]];
            const auto& c = is_mtp ? kv.mtp_dsa : kv.dsa[di];
            uint32_t sp = is_mtp ? (kv.mtp_pos + mtp_pos_off) : kv.seq_len;
            uint64_t qkv_off = (uint64_t)i * k_per_slot * NemoChonkConfig::DSA_QKV_DIM * 2ull;
            uint64_t kw_off  = (uint64_t)i * k_per_slot * NemoChonkConfig::IDX_KW_DIM  * 2ull;
            uint64_t w_off   = (uint64_t)i * k_per_slot * NemoChonkConfig::IDX_HEADS   * 4ull;
            struct { uint32_t B, start_pos, qkv_stride; } kp{k_per_slot, sp, NemoChonkConfig::DSA_QKV_DIM};
            bind_and_dispatch(pso_dsa_kvw_, {s_dsa_qkv_.gpu_addr + qkv_off, c.k_cache.gpu_addr, c.v_cache.gpu_addr},
                              &kp, sizeof(kp), k_per_slot, 1, 1, 256);
            struct { uint32_t B, start_pos; float eps, w_scale; } ikp{
                k_per_slot, sp, NemoChonkConfig::IDX_NORM_EPS,
                1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS)
            };
            bind_and_dispatch(pso_idx_kw_,
                              {s_idx_kw_.gpu_addr + kw_off, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                               c.idx_k_cache.gpu_addr, s_idx_w_.gpu_addr + w_off},
                              &ikp, sizeof(ikp), k_per_slot, 1, 1, 128);
        }
        if (any_sparse) {
            encode_bf16_linear(s_idx_qin_.gpu_addr, d.idx_wq_b.gpu_addr, s_idx_q_.gpu_addr,
                               B_tot, NemoChonkConfig::IDX_Q_DIM, NemoChonkConfig::H, 0u);
        }
        mm_enc_barrier(ctx_);

        if (any_sparse) {
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& kv = kv_[slots[i]];
                const auto& c = is_mtp ? kv.mtp_dsa : kv.dsa[di];
                uint32_t sp = is_mtp ? (kv.mtp_pos + mtp_pos_off) : kv.seq_len;
                uint32_t tl = sp + k_per_slot;
                if (tl <= NemoChonkConfig::DSA_TOPK) continue;
                uint64_t q_off   = (uint64_t)i * k_per_slot * NemoChonkConfig::IDX_Q_DIM * 2ull;
                uint64_t w_off   = (uint64_t)i * k_per_slot * NemoChonkConfig::IDX_HEADS * 4ull;
                uint64_t sc_off  = (uint64_t)i * k_per_slot * (uint64_t)max_ctx_ * 4ull;
                struct { uint32_t B, start_pos, total_len, tree_br0_len, tree_skip_lo, tree_skip_hi; } scp{k_per_slot, sp, tl, 0u, 0u, 0u};
                bind_and_dispatch(pso_idx_score_,
                                  {s_idx_q_.gpu_addr + q_off, c.idx_k_cache.gpu_addr, s_idx_w_.gpu_addr + w_off, s_idx_scores_.gpu_addr + sc_off},
                                  &scp, sizeof(scp), (tl + 63u) >> 6, k_per_slot, 1, 128);
            }
            mm_enc_barrier(ctx_);
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& kv = kv_[slots[i]];
                uint32_t sp = is_mtp ? (kv.mtp_pos + mtp_pos_off) : kv.seq_len;
                uint32_t tl = sp + k_per_slot;
                if (tl <= NemoChonkConfig::DSA_TOPK) continue;
                uint64_t sc_off  = (uint64_t)i * k_per_slot * (uint64_t)max_ctx_ * 4ull;
                uint64_t sel_off = (uint64_t)i * k_per_slot * NemoChonkConfig::DSA_TOPK * sizeof(int32_t);
                struct { uint32_t B, start_pos, total_len, topk; } tp{k_per_slot, sp, tl, NemoChonkConfig::DSA_TOPK};
                bind_and_dispatch(pso_idx_topk_, {s_idx_scores_.gpu_addr + sc_off, s_idx_sel_.gpu_addr + sel_off},
                                  &tp, sizeof(tp), k_per_slot, 1, 1, 256);
            }
            mm_enc_barrier(ctx_);
        }

        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& kv = kv_[slots[i]];
            const auto& c = is_mtp ? kv.mtp_dsa : kv.dsa[di];
            uint32_t sp = is_mtp ? (kv.mtp_pos + mtp_pos_off) : kv.seq_len;
            bool need_sp = (sp + k_per_slot > NemoChonkConfig::DSA_TOPK);
            uint64_t qkv_off = (uint64_t)i * k_per_slot * NemoChonkConfig::DSA_QKV_DIM * 2ull;
            uint64_t o_off   = (uint64_t)i * k_per_slot * NemoChonkConfig::DSA_Q_DIM   * 2ull;
            uint64_t sel_off = (uint64_t)i * k_per_slot * NemoChonkConfig::DSA_TOPK * sizeof(int32_t);
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; uint32_t tree_br0_len, tree_skip_lo, tree_skip_hi; } ap{
                k_per_slot, sp, need_sp ? NemoChonkConfig::DSA_TOPK : 0u,
                NemoChonkConfig::DSA_QKV_DIM, 1.0f / std::sqrt(256.0f), 0u, 0u, 0u
            };
            bind_and_dispatch(pso_dsa_sdpa_,
                              {s_dsa_qkv_.gpu_addr + qkv_off, c.k_cache.gpu_addr, c.v_cache.gpu_addr,
                               s_idx_sel_.gpu_addr + sel_off, s_dsa_o_.gpu_addr + o_off},
                              &ap, sizeof(ap), NemoChonkConfig::DSA_Q_HEADS, k_per_slot, 1, 128);
        }
        mm_enc_barrier(ctx_);

        encode_bf16_linear(s_dsa_o_.gpu_addr, d.wo.gpu_addr, s_attn_out_.gpu_addr,
                           B_tot, NemoChonkConfig::H, NemoChonkConfig::DSA_Q_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    void encode_dense_ffn(const DenseFfnWeights& f, uint32_t B) {
        // Fused w1 + clamped_relu2(16.0) (flags=2u -> ZERO extra dispatch/barrier!)
        encode_bf16_linear(s_norm_ffn_.gpu_addr, f.w1.gpu_addr, s_dense_h_.gpu_addr,
                           B, NemoChonkConfig::DENSE_INTER, NemoChonkConfig::H, 2u);
        mm_enc_barrier(ctx_);
        encode_bf16_linear(s_dense_h_.gpu_addr, f.w2.gpu_addr, s_sh_out_.gpu_addr,
                           B, NemoChonkConfig::H, NemoChonkConfig::DENSE_INTER, 0u);
        mm_enc_barrier(ctx_);
    }

    // Latent Shortcut MoE:
    //   Shared expert reads s_norm_ffn_ -> s_sh_out_
    //   Routed experts read s_norm_sc_  -> gate + down_proj(768) -> 512 MXFP4 experts -> combine+norm -> up_proj(3072) -> s_routed_out_!
    void encode_moe(const MoeWeights& m, uint32_t B) {
        // Launch gate(512), down_proj(768), and FUSED shared w1 + clamped_relu2(16.0) ALL IN PARALLEL!
        encode_bf16_linear(s_norm_sc_.gpu_addr,  m.gate_w.gpu_addr,    s_router_lg_.gpu_addr,
                           B, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::H, 1u);
        encode_bf16_linear(s_norm_sc_.gpu_addr,  m.down_proj.gpu_addr, s_lat_in_.gpu_addr,
                           B, NemoChonkConfig::LATENT_DIM,  NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_ffn_.gpu_addr, m.sh_w1.gpu_addr,     s_sh_h_.gpu_addr,
                           B, NemoChonkConfig::SH_INTER,    NemoChonkConfig::H, 2u);
        mm_enc_barrier(ctx_);

        if (B == 1u) {
            // Overlap sh_w2 (25 MB) with router_topk (1 TG) -> ZERO DRAM contention with MXFP4 routed experts!
            encode_bf16_linear(s_sh_h_.gpu_addr, m.sh_w2.gpu_addr, s_sh_out_.gpu_addr,
                               1u, NemoChonkConfig::H, NemoChonkConfig::SH_INTER, 0u);
            struct { uint32_t B, E, top_k; float scale; } rp{
                1u, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::TOP_K, NemoChonkConfig::ROUTED_SCALE
            };
            bind_and_dispatch(pso_router_,
                              {s_router_lg_.gpu_addr, m.router_biases.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr},
                              &rp, sizeof(rp), 1, 1, 1, 32);
            mm_enc_barrier(ctx_);

            struct { uint32_t B, top_k, N, K; float clamp_scale; } mp{
                1u, NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
            };
            bind_and_dispatch(pso_moe_w1_b1_,
                              {s_lat_in_.gpu_addr, s_exp_ids_.gpu_addr, m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                              &mp, sizeof(mp), (NemoChonkConfig::MOE_INTER + 7u) >> 3, NemoChonkConfig::TOP_K, 1, 128);
            mm_enc_barrier(ctx_);

            struct { uint32_t B, top_k, N, K; float clamp_scale; } dp{
                1u, NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
            };
            bind_and_dispatch(pso_moe_w2_b1_,
                              {s_moe_mid_.gpu_addr, s_exp_ids_.gpu_addr, m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                              &dp, sizeof(dp), (NemoChonkConfig::LATENT_DIM + 7u) >> 3, NemoChonkConfig::TOP_K, 1, 128);
            mm_enc_barrier(ctx_);
        } else {
            // Overlap sh_w2 (25 MB) with router_topk_and_bucket_512 (1 TG) -> ZERO DRAM contention with MXFP4 routed experts!
            encode_bf16_linear(s_sh_h_.gpu_addr, m.sh_w2.gpu_addr, s_sh_out_.gpu_addr,
                               B, NemoChonkConfig::H, NemoChonkConfig::SH_INTER, 0u);
            bool use_nax = (B >= 96u);
            if (!use_nax && B <= 16u) {
                // FUSED router top-10 + 512-expert bucket sort in ONE dispatch (ZERO barrier between router & bucket!)
                struct { uint32_t B, E, top_k, n_tiles_w1, n_tiles_w2, tile_m; float scale; } frp{
                    B, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::TOP_K,
                    NemoChonkConfig::MOE_INTER >> 3, NemoChonkConfig::LATENT_DIM >> 3, 16u,
                    NemoChonkConfig::ROUTED_SCALE
                };
                bind_and_dispatch(pso_router_bkt_,
                                  {s_router_lg_.gpu_addr, m.router_biases.gpu_addr,
                                   s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                   s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr},
                                  &frp, sizeof(frp), 1, 1, 1, 256);
                mm_enc_barrier(ctx_);
            } else {
                struct { uint32_t B, E, top_k; float scale; } rp{
                    B, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::TOP_K, NemoChonkConfig::ROUTED_SCALE
                };
                bind_and_dispatch(pso_router_,
                                  {s_router_lg_.gpu_addr, m.router_biases.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr},
                                  &rp, sizeof(rp), B, 1, 1, 32);
                mm_enc_barrier(ctx_);

                struct { uint32_t total_slots, num_experts, n_tiles_w1, n_tiles_w2, tile_m; } bp{
                    B * NemoChonkConfig::TOP_K,
                    NemoChonkConfig::NUM_EXPERTS,
                    use_nax ? (NemoChonkConfig::MOE_INTER >> 7)  : (NemoChonkConfig::MOE_INTER >> 3),
                    use_nax ? (NemoChonkConfig::LATENT_DIM >> 6) : (NemoChonkConfig::LATENT_DIM >> 3),
                    use_nax ? 64u : 16u
                };
                bind_and_dispatch(pso_moe_bkt_,
                                  {s_exp_ids_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr,
                                   s_moe_tiles_.gpu_addr, s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr},
                                  &bp, sizeof(bp), 1, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }

            struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
            };
            bind_and_dispatch_indirect(use_nax ? pso_moe_nax_w1_ : pso_moe_ver_w1_,
                                       {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                        m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                       &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, use_nax ? 256u : 128u);
            mm_enc_barrier(ctx_);

            struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
            };
            bind_and_dispatch_indirect(use_nax ? pso_moe_nax_w2_ : pso_moe_ver_w2_,
                                       {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                        m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                       &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 128u);
            mm_enc_barrier(ctx_);
        }

        // Combine 10 routed experts in latent space + routed_expert_norm(768)
        {
            struct { uint32_t B, top_k, N, K; float clamp_scale; } cp{
                B, NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, 0u, 0.0f
            };
            bind_and_dispatch(pso_moe_comb_,
                              {s_moe_out_.gpu_addr, s_exp_w_.gpu_addr, m.latent_norm.gpu_addr, s_lat_out_.gpu_addr},
                              &cp, sizeof(cp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }

        // Up-project latent (768 -> 3072) -> s_routed_out_
        encode_bf16_linear(s_lat_out_.gpu_addr, m.up_proj.gpu_addr, s_routed_out_.gpu_addr,
                           B, NemoChonkConfig::H, NemoChonkConfig::LATENT_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    void encode_argmax(uint64_t logits_addr, uint64_t out_tok_addr, uint32_t B) {
        struct { uint32_t B, V, n_blocks; } ap{B, NemoChonkConfig::VOCAB_SIZE, 256u};
        bind_and_dispatch(pso_argmax1_, {logits_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                          &ap, sizeof(ap), 256, B, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_argmax2_, {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, out_tok_addr},
                          &ap, sizeof(ap), B, 1, 1, 256);
    }

    void encode_top2_conf(uint64_t logits_addr, uint64_t out_conf_addr, uint32_t B) {
        struct { uint32_t B, V, n_blocks; } ap{B, NemoChonkConfig::VOCAB_SIZE, 256u};
        bind_and_dispatch(pso_top2_1_, {logits_addr, s_top2_blk_.gpu_addr},
                          &ap, sizeof(ap), 256, B, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_top2_2_, {s_top2_blk_.gpu_addr, out_conf_addr},
                          &ap, sizeof(ap), B, 1, 1, 256);
    }

    // ---- Single-Slot Forward Pass (Prefill / AR / Verify / 2-Branch Tree Verify) ----
    void forward_tokens_slot(uint32_t slot, const int32_t* ids, uint32_t B,
                             bool compute_logits, bool all_logits, bool capture_verify,
                             uint32_t tree_br0_len = 0u) {
        auto& kv = kv_[slot];
        std::memcpy(s_token_ids_.cpu_ptr, ids, B * sizeof(int32_t));
        uint32_t start_pos = kv.seq_len;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. Embed & replicate into 3 wide residual streams [B, 3, 3072]
        {
            struct { uint32_t B, H, num_streams; } ep{B, NemoChonkConfig::H, NemoChonkConfig::NUM_STREAMS};
            bind_and_dispatch(pso_embed_wide_, {s_token_ids_.gpu_addr, w_.tok_embeddings.gpu_addr, s_streams_.gpu_addr},
                              &ep, sizeof(ep), (NemoChonkConfig::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }

        // Initial read for Block 0
        {
            const auto& b0 = w_.blocks[0];
            bool sc0 = (b0.spec.ffn == FFN_MOE);
            encode_wide_wr(b0.attn_conn, b0.attn_conn, b0.attn_norm.gpu_addr, B, false, false, sc0,
                           sc0 ? b0.moe.sc_read_logit.gpu_addr : 0, sc0 ? b0.moe.sc_pre_norm.gpu_addr : 0);
            mm_enc_barrier(ctx_);
        }

        // 2. 40 Hybrid Blocks (fused cross-block Wide Residual write+read+RMSNorm!)
        for (uint32_t bi = 0; bi < NemoChonkConfig::NUM_BLOCKS; ++bi) {
            const auto& blk = w_.blocks[bi];

            if (blk.spec.mixer == MIXER_GDP) {
                encode_gdp_attn(blk.gdp, kv.gdp[blk.spec.gdp_idx], B, capture_verify, tree_br0_len);
            } else {
                uint32_t skip_lo = (tree_br0_len > 0u) ? (start_pos + 1u) : 0u;
                uint32_t skip_hi = (tree_br0_len > 0u) ? (start_pos + tree_br0_len) : 0u;
                encode_dsa_attn(blk.dsa, kv.dsa[blk.spec.dsa_idx], B, start_pos, tree_br0_len, skip_lo, skip_hi);
            }

            const WideConnWeights* last_wconn = &blk.attn_conn;
            uint64_t last_upd = s_attn_out_.gpu_addr;
            uint64_t last_ext = 0;
            bool     has_ext  = false;

            if (blk.spec.ffn != FFN_NONE) {
                // Write attention -> read FFN input
                encode_wide_wr(blk.attn_conn, blk.ffn_conn, blk.ffn_norm.gpu_addr, B,
                               true, false, false, 0, 0, s_attn_out_.gpu_addr, 0, s_norm_ffn_.gpu_addr, 0);
                mm_enc_barrier(ctx_);

                if (blk.spec.ffn == FFN_DENSE) {
                    encode_dense_ffn(blk.dense, B);
                    last_wconn = &blk.ffn_conn;
                    last_upd   = s_sh_out_.gpu_addr;
                } else {
                    encode_moe(blk.moe, B);
                    last_wconn = &blk.ffn_conn;
                    last_upd   = s_routed_out_.gpu_addr;
                    last_ext   = s_sh_out_.gpu_addr;
                    has_ext    = true;
                }
            }

            // Fused write of this block's final output + read of NEXT block (or final readout on block 39!)
            if (bi + 1u < NemoChonkConfig::NUM_BLOCKS) {
                const auto& nb = w_.blocks[bi + 1u];
                bool n_sc = (nb.spec.ffn == FFN_MOE);
                encode_wide_wr(*last_wconn, nb.attn_conn, nb.attn_norm.gpu_addr, B,
                               true, has_ext, n_sc,
                               n_sc ? nb.moe.sc_read_logit.gpu_addr : 0, n_sc ? nb.moe.sc_pre_norm.gpu_addr : 0,
                               last_upd, last_ext, s_norm_attn_.gpu_addr, s_norm_sc_.gpu_addr);
                mm_enc_barrier(ctx_);
            } else {
                WideConnWeights ro{};
                ro.read_logit = w_.wide_readout_logit;
                encode_wide_wr(*last_wconn, ro, w_.final_norm.gpu_addr, B,
                               true, has_ext, false, 0, 0,
                               last_upd, last_ext, s_final_h_.gpu_addr, 0);
                mm_enc_barrier(ctx_);
            }
        }

        // 3. Exact Full-BF16 Target LM-Head (FP32 logits) + Argmax!
        if (compute_logits) {
            uint32_t lb = all_logits ? B : 1u;
            uint64_t h_addr = all_logits
                ? s_final_h_.gpu_addr
                : (s_final_h_.gpu_addr + (uint64_t)(B - 1u) * NemoChonkConfig::H * 2ull);
            encode_bf16_linear(h_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                               lb, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
            mm_enc_barrier(ctx_);
            encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, lb);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (!capture_verify) kv.seq_len += B;
    }

    // ---- Multi-Slot Batched Forward Pass (c2..c4 AR or K=1 MTP Verify!) ----
    void forward_batch_slots(const uint32_t* slots, uint32_t n_slots,
                             const int32_t* ids, uint32_t k_per_slot, bool capture_verify) {
        uint32_t B_tot = n_slots * k_per_slot;
        std::memcpy(s_token_ids_.cpu_ptr, ids, B_tot * sizeof(int32_t));

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        {
            struct { uint32_t B, H, num_streams; } ep{B_tot, NemoChonkConfig::H, NemoChonkConfig::NUM_STREAMS};
            bind_and_dispatch(pso_embed_wide_, {s_token_ids_.gpu_addr, w_.tok_embeddings.gpu_addr, s_streams_.gpu_addr},
                              &ep, sizeof(ep), (NemoChonkConfig::H / 4u + 255u) / 256u, B_tot, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            const auto& b0 = w_.blocks[0];
            bool sc0 = (b0.spec.ffn == FFN_MOE);
            encode_wide_wr(b0.attn_conn, b0.attn_conn, b0.attn_norm.gpu_addr, B_tot, false, false, sc0,
                           sc0 ? b0.moe.sc_read_logit.gpu_addr : 0, sc0 ? b0.moe.sc_pre_norm.gpu_addr : 0);
            mm_enc_barrier(ctx_);
        }

        for (uint32_t bi = 0; bi < NemoChonkConfig::NUM_BLOCKS; ++bi) {
            const auto& blk = w_.blocks[bi];
            if (blk.spec.mixer == MIXER_GDP) {
                encode_gdp_attn_batch(blk.gdp, blk.spec.gdp_idx, slots, n_slots, k_per_slot, capture_verify);
            } else {
                encode_dsa_attn_batch(blk.dsa, blk.spec.dsa_idx, slots, n_slots, k_per_slot, false);
            }

            const WideConnWeights* last_wconn = &blk.attn_conn;
            uint64_t last_upd = s_attn_out_.gpu_addr;
            uint64_t last_ext = 0;
            bool     has_ext  = false;

            if (blk.spec.ffn != FFN_NONE) {
                encode_wide_wr(blk.attn_conn, blk.ffn_conn, blk.ffn_norm.gpu_addr, B_tot,
                               true, false, false, 0, 0, s_attn_out_.gpu_addr, 0, s_norm_ffn_.gpu_addr, 0);
                mm_enc_barrier(ctx_);
                if (blk.spec.ffn == FFN_DENSE) {
                    encode_dense_ffn(blk.dense, B_tot);
                    last_wconn = &blk.ffn_conn;
                    last_upd   = s_sh_out_.gpu_addr;
                } else {
                    encode_moe(blk.moe, B_tot);
                    last_wconn = &blk.ffn_conn;
                    last_upd   = s_routed_out_.gpu_addr;
                    last_ext   = s_sh_out_.gpu_addr;
                    has_ext    = true;
                }
            }

            if (bi + 1u < NemoChonkConfig::NUM_BLOCKS) {
                const auto& nb = w_.blocks[bi + 1u];
                bool n_sc = (nb.spec.ffn == FFN_MOE);
                encode_wide_wr(*last_wconn, nb.attn_conn, nb.attn_norm.gpu_addr, B_tot,
                               true, has_ext, n_sc,
                               n_sc ? nb.moe.sc_read_logit.gpu_addr : 0, n_sc ? nb.moe.sc_pre_norm.gpu_addr : 0,
                               last_upd, last_ext, s_norm_attn_.gpu_addr, s_norm_sc_.gpu_addr);
                mm_enc_barrier(ctx_);
            } else {
                WideConnWeights ro{};
                ro.read_logit = w_.wide_readout_logit;
                encode_wide_wr(*last_wconn, ro, w_.final_norm.gpu_addr, B_tot,
                               true, has_ext, false, 0, 0,
                               last_upd, last_ext, s_final_h_.gpu_addr, 0);
                mm_enc_barrier(ctx_);
            }
        }

        encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                           B_tot, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
        mm_enc_barrier(ctx_);
        encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, B_tot);

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // ---- Exact Megatron 1-Layer MTP (DSA + Shortcut Latent MoE, optional 2-branch tree mask!) ----
    void encode_mtp_body(uint32_t slot, uint64_t h_in_addr, uint64_t tok_ids_addr, uint32_t B, uint32_t start_pos,
                         uint32_t tree_br0_len = 0u, uint32_t tree_skip_lo = 0u, uint32_t tree_skip_hi = 0u) {
        const auto& m = w_.mtp;
        // 1. Embed token(s) -> s_mtp_emb_ [B, 3072]
        {
            struct { uint32_t B, H, num_streams; } ep{B, NemoChonkConfig::H, 1u};
            bind_and_dispatch(pso_embed_wide_, {tok_ids_addr, w_.tok_embeddings.gpu_addr, s_mtp_emb_.gpu_addr},
                              &ep, sizeof(ep), (NemoChonkConfig::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }
        // 2. [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> s_mtp_cat_ [B, 6144]
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_cat_,
                              {s_mtp_emb_.gpu_addr, h_in_addr, m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        // 3. mtp_linear (3072 x 6144) -> s_mtp_res_
        encode_bf16_linear(s_mtp_cat_.gpu_addr, m.mtp_linear.gpu_addr, s_mtp_res_.gpu_addr,
                           B, NemoChonkConfig::H, 2u * NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);

        // 4. input_layernorm & shortcut_moe_pre_norm BOTH read s_mtp_res_ in parallel!
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_res_.gpu_addr, m.attn_norm.gpu_addr, s_norm_attn_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            bind_and_dispatch(pso_rms_, {s_mtp_res_.gpu_addr, m.moe.sc_pre_norm.gpu_addr, s_norm_sc_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        // 5. MTP DSA Sparse MQA
        encode_dsa_attn(m.dsa, kv_[slot].mtp_dsa, B, start_pos, tree_br0_len, tree_skip_lo, tree_skip_hi);

        // 6. residual += attn_out; normed_ffn = RMSNorm(residual, ffn_norm)
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_res_, {s_attn_out_.gpu_addr, s_mtp_res_.gpu_addr, m.ffn_norm.gpu_addr, s_norm_ffn_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        // 7. MTP Shortcut Latent MoE
        encode_moe(m.moe, B);

        // 8. Fused residual += (routed_out + sh_out); h_out = RMSNorm(residual, mtp_norm)! (1 kernel, 1 barrier!)
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_res2_,
                              {s_routed_out_.gpu_addr, s_sh_out_.gpu_addr, s_mtp_res_.gpu_addr, m.final_norm.gpu_addr, s_mtp_h_out_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
    }

    // Ultra-fast KV-only MTP priming/refresh (embed + norm_cat + mtp_linear + attn_norm + wqkv/idx_wkw + kv_write; NO MoE/SDPA/Indexer!)
    void encode_mtp_kv_only(uint32_t slot, uint64_t h_in_addr, uint64_t tok_ids_addr, uint32_t B, uint32_t start_pos) {
        if (B == 0u || !w_.mtp.loaded) return;
        const auto& kv = kv_[slot];
        const auto& m = w_.mtp;
        {
            struct { uint32_t B, H, num_streams; } ep{B, NemoChonkConfig::H, 1u};
            bind_and_dispatch(pso_embed_wide_, {tok_ids_addr, w_.tok_embeddings.gpu_addr, s_mtp_emb_.gpu_addr},
                              &ep, sizeof(ep), (NemoChonkConfig::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_cat_,
                              {s_mtp_emb_.gpu_addr, h_in_addr, m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_cat_.gpu_addr, m.mtp_linear.gpu_addr, s_mtp_res_.gpu_addr,
                           B, NemoChonkConfig::H, 2u * NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_res_.gpu_addr, m.attn_norm.gpu_addr, s_norm_attn_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        const auto& d = m.dsa;
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.wqkv.gpu_addr, s_dsa_qkv_.gpu_addr,
                           B, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.idx_wkw.gpu_addr, s_idx_kw_.gpu_addr,
                           B, NemoChonkConfig::IDX_KW_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, start_pos, qkv_stride; } kp{B, start_pos, NemoChonkConfig::DSA_QKV_DIM};
            bind_and_dispatch(pso_dsa_kvw_,
                              {s_dsa_qkv_.gpu_addr, kv.mtp_dsa.k_cache.gpu_addr, kv.mtp_dsa.v_cache.gpu_addr},
                              &kp, sizeof(kp), B, 1, 1, 256);
            struct { uint32_t B, start_pos; float eps, w_scale; } ikp{
                B, start_pos, NemoChonkConfig::IDX_NORM_EPS,
                1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS)
            };
            bind_and_dispatch(pso_idx_kw_,
                              {s_idx_kw_.gpu_addr, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                               kv.mtp_dsa.idx_k_cache.gpu_addr, s_idx_w_.gpu_addr},
                              &ikp, sizeof(ikp), B, 1, 1, 128);
            mm_enc_barrier(ctx_);
        }
    }

    // Ultra-fast 0.07 ms exact MTP DSA KV-only refresh
    void encode_mtp_kv_refresh(uint32_t slot) {
        const auto& kv = kv_[slot];
        encode_mtp_kv_only(slot, kv.mtp_pend_h.gpu_addr, kv.mtp_pend_id.gpu_addr, kv.mtp_pend_cnt, kv.mtp_pend_start);
    }

    void encode_mtp_one_step(uint32_t slot, uint64_t h_in_addr, uint64_t tok_addr,
                             uint32_t pos, bool use_q4_head, uint64_t out_id_addr, bool do_argmax) {
        encode_mtp_body(slot, h_in_addr, tok_addr, 1u, pos);
        if (use_q4_head && w_.draft_head_q4.loaded) {
            encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, 1u);
        } else {
            encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                               1u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
        }
        mm_enc_barrier(ctx_);
        if (do_argmax) {
            encode_argmax(s_logits_.gpu_addr, out_id_addr, 1u);
            mm_enc_barrier(ctx_);
        }
    }

    // Batched 1-step MTP draft across n_slots (supports multi-step chaining in ONE command buffer!)
    void encode_mtp_batch_step(const uint32_t* slots, uint32_t n_slots,
                               uint64_t h_in_addr, uint64_t tok_ids_addr, uint32_t mtp_pos_off,
                               bool use_q4_head, uint64_t out_id_addr, bool do_argmax) {
        const auto& m = w_.mtp;
        {
            struct { uint32_t B, H, num_streams; } ep{n_slots, NemoChonkConfig::H, 1u};
            bind_and_dispatch(pso_embed_wide_, {tok_ids_addr, w_.tok_embeddings.gpu_addr, s_mtp_emb_.gpu_addr},
                              &ep, sizeof(ep), (NemoChonkConfig::H / 4u + 255u) / 256u, n_slots, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_cat_,
                              {s_mtp_emb_.gpu_addr, h_in_addr, m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_cat_.gpu_addr, m.mtp_linear.gpu_addr, s_mtp_res_.gpu_addr,
                           n_slots, NemoChonkConfig::H, 2u * NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_res_.gpu_addr, m.attn_norm.gpu_addr, s_norm_attn_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            bind_and_dispatch(pso_rms_, {s_mtp_res_.gpu_addr, m.moe.sc_pre_norm.gpu_addr, s_norm_sc_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_dsa_attn_batch(m.dsa, -1, slots, n_slots, 1u, true, mtp_pos_off);
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_res_, {s_attn_out_.gpu_addr, s_mtp_res_.gpu_addr, m.ffn_norm.gpu_addr, s_norm_ffn_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_moe(m.moe, n_slots);
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_res2_,
                              {s_routed_out_.gpu_addr, s_sh_out_.gpu_addr, s_mtp_res_.gpu_addr, m.final_norm.gpu_addr, s_mtp_h_out_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        if (use_q4_head && w_.draft_head_q4.loaded) {
            encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, n_slots);
        } else {
            encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                               n_slots, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
        }
        mm_enc_barrier(ctx_);
        if (do_argmax) {
            encode_argmax(s_logits_.gpu_addr, out_id_addr, n_slots);
            mm_enc_barrier(ctx_);
        }
    }

    void prime_mtp_chunk(uint32_t slot, const int32_t* tok_ids, uint32_t B, uint32_t start_pos, uint32_t h_row_offset) {
        std::memcpy(s_token_ids_.cpu_ptr, tok_ids, B * sizeof(int32_t));
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        // 100% lossless KV-only priming: skips MTP MoE, MTP SDPA, and MTP Indexer Score/TopK!
        encode_mtp_kv_only(slot, s_final_h_.gpu_addr + (uint64_t)h_row_offset * NemoChonkConfig::H * 2ull,
                           s_token_ids_.gpu_addr, B, start_pos);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        kv_[slot].mtp_pos = start_pos + B;
    }

    void prime_mtp_one_from_saved(uint32_t slot, int32_t tok_id, uint32_t pos) {
        *(int32_t*)s_mtp_toks_.cpu_ptr = tok_id;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_mtp_kv_only(slot, kv_[slot].mtp_h_save.gpu_addr, s_mtp_toks_.gpu_addr, 1u, pos);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        kv_[slot].mtp_pos = pos + 1u;
    }
};

} // namespace nemochonk
