#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <initializer_list>
#include <dispatch/dispatch.h>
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
    int32_t  exact_toks[4] = {0, 0, 0, 0};
    uint32_t n_exact_toks = 0;
    uint32_t cached_tokens = 0;
    uint32_t prompt_tokens = 0;
};

class NemoChonkEngine {
public:
    static constexpr uint32_t MAX_SLOTS = 64u;
    static constexpr uint32_t MAX_VERIFY_B = 256u;
    static constexpr uint32_t MAX_WY_B = 5120u;
    static constexpr uint32_t MAX_CHUNK = 8192u;
    static constexpr uint32_t HOT_SLOT0_INIT_CTX = 24576u;
    // Fixed 768 MiB DSA indexer score scratch inside u_pool (< sz_moe = 1.14 GiB -> 0.00 MiB extra RSS at 1M ctx!)
    static constexpr size_t   IDX_SCORE_CAP_ELEMS = (size_t)MAX_CHUNK * 24576ull;

    ~NemoChonkEngine() { shutdown(); }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              uint32_t max_ctx = 1048576u, bool load_mtp = true, uint32_t num_slots = 4u) {
        double t0 = now_s();
        max_ctx_   = max_ctx;
        num_slots_ = std::min(std::max(1u, num_slots), MAX_SLOTS);

        mm_set_qos_interactive();
        ctx_ = mm_init_device();
        if (!ctx_) { fprintf(stderr, "[engine] FATAL: mm_init_device failed\n"); return false; }

        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        fprintf(stderr, "[engine] Metal 4.1 device: %s (%.1f GiB RAM, metal4=%u, slots=%u)\n",
                di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0), di.supports_metal4, num_slots_);

        // Move 37 R8: Full 3-Way Overlapped Cold Start!
        // Runtime Metal 4.1 shader compile + 4-Thread Parallel PSO Creation OVERLAPPED with 56.1 GiB Safetensors Weight Load!
        struct PsoEntry { const char* name; MMPipeline** dst; };
        const PsoEntry pso_tbl[] = {
            {"first_touch_pages", &pso_first_touch_},
            {"embed_wide_init", &pso_embed_wide_},
            {"wide_res_write_read_norm", &pso_wide_wr_},
            {"rms_norm_bf16", &pso_rms_},
            {"rms_norm_res_add_bf16", &pso_rms_res_},
            {"rms_norm_res_add2_bf16", &pso_rms_res2_},
            {"mtp_norm_concat_bf16", &pso_mtp_cat_},
            {"clamped_relu2_bf16", &pso_relu2_},
            {"vec_add_bf16", &pso_vec_add_},
            {"gemv_bf16_b1", &pso_bf16_b1_},
            {"gemv_bf16_mb", &pso_bf16_mb_},
            {"gemv_bf16_mb_8", &pso_bf16_mb8_},
            {"gemv_q4_draft_head", &pso_q4_head_},
            {"router_topk_nemochonk", &pso_router_},
            {"moe_mxfp4_w1_relu2_b1", &pso_moe_w1_b1_},
            {"moe_mxfp4_w2_b1", &pso_moe_w2_b1_},
            {"moe_combine_norm_latent", &pso_moe_comb_},
            {"gdp_conv1d_silu", &pso_gdp_conv_},
            {"gdp_conv1d_silu_prefill", &pso_gdp_conv_pf_},
            {"gdp_conv1d_save_tail", &pso_gdp_conv_tail_},
            {"gdp_delta_h3_step", &pso_gdp_delta_},
            {"gdp_delta_h3_4dv", &pso_gdp_delta_4dv_},
            {"gdp_onorm_gated", &pso_gdp_onorm_},
            {"dsa_kv_write", &pso_dsa_kvw_},
            {"layer_norm_bf16", &pso_ln_},
            {"dsa_indexer_k_write", &pso_idx_kw_},
            {"dsa_indexer_score", &pso_idx_score_},
            {"dsa_indexer_topk", &pso_idx_topk_},
            {"dsa_sdpa_mqa", &pso_dsa_sdpa_},
            {"argmax_f32_stage1", &pso_argmax1_},
            {"argmax_f32_stage2", &pso_argmax2_},
            {"top2_conf_f32_stage1", &pso_top2_1_},
            {"top2_conf_f32_stage2", &pso_top2_2_},
            {"gemm_bf16_nax", &pso_bf16_nax_},
            {"gemm_bf16_nax_m16", &pso_bf16_nax_m16_},
            {"gemm_bf16_nax_m32", &pso_bf16_nax_m32_},
            {"moe_build_buckets_512", &pso_moe_bkt_},
            {"router_topk_and_bucket_512", &pso_router_bkt_},
            {"moe_mxfp4_verify_w1_relu2", &pso_moe_ver_w1_},
            {"moe_mxfp4_verify_w2", &pso_moe_ver_w2_},
            {"moe_mxfp4_bucket_w1_relu2_nax", &pso_moe_nax_w1_},
            {"moe_mxfp4_bucket_w2_nax", &pso_moe_nax_w2_},
            {"dsa_sdpa_prefill_nax", &pso_dsa_pf_nax_},
            {"gemv_bf16_m2", &pso_bf16_m2_},
            {"gemv_bf16_m3", &pso_bf16_m3_},
            {"gemv_bf16_m4", &pso_bf16_m4_},
            {"gemv_bf16_m5", &pso_bf16_m5_},
            {"gemv_bf16_m6", &pso_bf16_m6_},
            {"gemv_bf16_m7", &pso_bf16_m7_},
            {"gemv_bf16_m8", &pso_bf16_m8_},
            {"gemm_bf16_nax_m16_bn64", &pso_bf16_nax_m16_bn64_},
            {"gemm_bf16_nax_splitk_m16", &pso_bf16_splitk_m16_},
            {"gemm_bf16_nax_splitk_m32", &pso_bf16_splitk_m32_},
            {"splitk_reduce_bf16", &pso_splitk_reduce_},
            {"gemv_q4_draft_head_r3", &pso_q4_head_r3_},
            {"router_topk_and_bucket_512_r3", &pso_router_bkt_r3_},
            {"moe_build_buckets_512_r3", &pso_moe_bkt_r3_},
            {"moe_mxfp4_verify_w1_r3", &pso_moe_ver_w1_r3_},
            {"moe_mxfp4_verify_w2_r3", &pso_moe_ver_w2_r3_},
            {"moe_gather_sorted_x", &pso_moe_gather_},
            {"moe_mxfp4_w1_relu2_nax_sorted", &pso_moe_nax_w1_sorted_},
            {"moe_mxfp4_w2_nax_sorted", &pso_moe_nax_w2_sorted_},
            {"dsa_sdpa_prefill_nax_r3", &pso_dsa_pf_nax_r3_},
            {"dsa_indexer_score_nax", &pso_idx_score_nax_},
            {"filter_cand_max", &pso_filter_max_},
            {"filter_cand_extract", &pso_filter_ext_},
            {"top4_conf_f32_stage1", &pso_top4_1_},
            {"top4_conf_f32_stage2", &pso_top4_2_},
            {"gemv_bf16_m9", &pso_bf16_m9_},
            {"gemv_bf16_m10", &pso_bf16_m10_},
            {"gemv_bf16_m11", &pso_bf16_m11_},
            {"gemv_bf16_m12", &pso_bf16_m12_},
            {"gemv_bf16_m13", &pso_bf16_m13_},
            {"gemv_bf16_m14", &pso_bf16_m14_},
            {"gemv_bf16_m15", &pso_bf16_m15_},
            {"gemv_bf16_m16", &pso_bf16_m16_},
            {"dsa_sdpa_prefill_nax_splitkv", &pso_dsa_splitkv_},
            {"dsa_sdpa_splitkv_merge", &pso_dsa_splitkv_merge_},
            {"wide_res_write_read_norm_1pass", &pso_wide_wr_1p_},
            {"gdp_delta_h3_gram_db16", &pso_gdp_gram_db16_},
            {"gdp_delta_h3_gram_db8", &pso_gdp_gram_db8_},
            {"gdp_conv1d_save_tail_snap", &pso_gdp_tail_snap_},
            {"dsa_sdpa_prefill_nax_reg", &pso_dsa_pf_reg_},
            {"gemm_bf16_nax_128x64", &pso_bf16_nax_128x64_},
            {"gemm_bf16_nax_64x128", &pso_bf16_nax_64x128_},
            {"moe_mxfp4_w1_relu2_nax_sorted_r4", &pso_moe_w1_r4_},
            {"moe_mxfp4_w2_nax_sorted_bk128", &pso_moe_w2_bk128_},
            {"gdp_delta_h3_gram_db16_tb16", &pso_gdp_gram_tb16_},
            {"gdp_delta_h3_4dv_snap", &pso_gdp_4dv_snap_},
            {"gemm_bf16_nax_128x128", &pso_bf16_nax_128x128_},
            {"moe_mxfp4_w1_relu2_nax_bk128", &pso_moe_w1_bk128_},
            {"mtp_embed_norm_concat_bf16", &pso_mtp_emb_cat_},
            {"rms_norm2_bf16", &pso_rms2_},
            {"moe_mxfp4_w2_b1_r4", &pso_moe_w2_b1_r4_},
            {"gpu_sample_filtered_cand", &pso_gpu_samp_cand_},
            {"topk_f32_stage1", &pso_topk_s1_},
            {"topk_f32_stage2", &pso_topk_s2_},
            {"gpu_sample_topk", &pso_gpu_samp_topk_},
            {"gpu_sample_filtered_cand_r5", &pso_gpu_samp_cand_r5_},
            {"dsa_sdpa_prefill_nax_reg_sb64", &pso_dsa_pf_sb64_},
            {"moe_mxfp4_w1_relu2_r6", &pso_moe_w1_r6_},
            {"moe_mxfp4_w2_r6", &pso_moe_w2_r6_},
            {"gemv_q4_draft_head_r6_mb8", &pso_q4_head_r6_mb8_},
            {"moe_build_buckets_512_r6", &pso_moe_bkt_r6_},
            {"moe_mxfp4_w2_contig_r6", &pso_moe_w2_contig_r6_},
            {"moe_combine_inv_r6", &pso_moe_comb_inv_r6_},
            {"gather_last_rows_bf16", &pso_gather_rows_r6_},
            {"moe_mxfp4_w2_bn128_r6", &pso_moe_w2_bn128_r6_},
            {"gdp_wy48_prep_r7", &pso_gdp_wy48_prep_r7_},
            {"gdp_wy48_scan_nax_r7", &pso_gdp_wy48_scan_r7_},
            {"moe_rtr_bkt_split_r7", &pso_rtr_bkt_split_r7_},
            {"moe_mxfp4_nax16_db_w1", &pso_moe_nax16_db_w1_},
            {"moe_mxfp4_nax16_db_w2", &pso_moe_nax16_db_w2_},
            // R8 Kernels
            {"moe_mxfp4_w1_r8_4sg", &pso_moe_w1_r8_4sg_},
            {"moe_mxfp4_w2_contig_r8_4sg", &pso_moe_w2_contig_r8_4sg_},
            {"moe_mxfp4_w1_r8_4sg_m128", &pso_moe_w1_r8_4sg_m128_},
            {"moe_mxfp4_w2_contig_r8_4sg_m128", &pso_moe_w2_contig_r8_4sg_m128_},
            {"moe_mxfp4_w1_r8_db64", &pso_moe_w1_r8_db64_},
            {"moe_mxfp4_w2_contig_r8_db64", &pso_moe_w2_contig_r8_db64_},
            {"moe_rtr_bkt_3bkt_r8", &pso_rtr_bkt_3bkt_r8_},
            {"moe_mxfp4_nax64_r8_w1", &pso_moe_nax64_r8_w1_},
            {"moe_mxfp4_nax64_r8_w2", &pso_moe_nax64_r8_w2_},
            {"gemm_bf16_nax_m16_bn32_r8", &pso_bf16_m16_bn32_r8_},
            {"gemm_bf16_nax_m32_bn32_r8", &pso_bf16_m32_bn32_r8_},
            {"gemm_bf16_nax_m64_bn32_r8", &pso_bf16_m64_bn32_r8_},
            {"gdp_conv1d_silu_ragged_r8", &pso_gdp_conv_rag_r8_},
            {"gdp_delta_h3_ragged_r8", &pso_gdp_delta_rag_r8_},
            {"dsa_kv_idx_write_ragged_r8", &pso_dsa_kvw_rag_r8_},
            {"dsa_sdpa_mqa_ragged_r8", &pso_dsa_sdpa_rag_r8_},
            {"gdp_wy48_scan_nax_r8_dv16", &pso_gdp_wy48_scan_r8_dv16_},
            // R9 Kernels
            {"gemm_q4_draft_head_nax_r9", &pso_q4_head_nax_r9_},
            {"moe_mxfp4_w1_r9_m64_bk64", &pso_moe_w1_r9_m64_},
            {"moe_mxfp4_w2_contig_r9_m64_bk64", &pso_moe_w2_r9_m64_},
            // R10 Kernels
            {"gemm_bf16_lmhead_m128_r10", &pso_bf16_lmhead_m128_r10_},
            {"filter_cand_extract_r10", &pso_filter_ext_r10_},
            {"dsa_sdpa_mqa_g4_r10", &pso_dsa_sdpa_g4_r10_},
            {"gemm_bf16_nax_r10_m128_n64", &pso_bf16_nax_r10_m128_n64_},
            {"gdp_wy48_prep_r10", &pso_gdp_wy48_prep_r10_},
            {"dsa_indexer_topk_r10", &pso_idx_topk_r10_}
        };
        constexpr uint32_t N_PSO = (uint32_t)(sizeof(pso_tbl) / sizeof(pso_tbl[0]));
        std::vector<const char*> pso_names(N_PSO);
        std::vector<MMPipeline*> pso_out(N_PSO, nullptr);
        for (uint32_t i = 0; i < N_PSO; ++i) pso_names[i] = pso_tbl[i].name;
        int lib_rc = 0, pso_rc = 0;
        std::thread pso_thr([&]() {
            lib_rc = mm_load_libraries(ctx_, metallib_path.c_str());
            if (lib_rc == 0) {
                pso_rc = mm_pipelines_create_parallel(ctx_, pso_names.data(), pso_out.data(), N_PSO);
            }
        });

        if (const char* ea = std::getenv("NEMOCHONK_C1_ADAPT"))     c1_adapt_      = (std::atoi(ea) != 0);
        if (const char* et = std::getenv("NEMOCHONK_C1_TREE"))      c1_tree_       = (std::atoi(et) != 0);
        if (const char* el = std::getenv("NEMOCHONK_C1_LEAF"))      c1_leaf_       = (std::atoi(el) != 0);
        if (const char* ew = std::getenv("NEMOCHONK_WALD_TREE"))    wald_tree_     = (std::atoi(ew) != 0);
        if (const char* es = std::getenv("NEMOCHONK_DSA_SB64"))     use_dsa_sb64_  = (std::atoi(es) != 0);
        if (const char* er = std::getenv("NEMOCHONK_MOE_R6"))       use_moe_r6_        = (std::atoi(er) != 0);
        if (const char* ew2 = std::getenv("NEMOCHONK_MOE_W2_CONTIG")) use_moe_w2_contig_ = (std::atoi(ew2) != 0);
        if (const char* ebn = std::getenv("NEMOCHONK_MOE_W2_BN128"))  use_moe_w2_bn128_  = (std::atoi(ebn) != 0);
        if (const char* ehb = std::getenv("NEMOCHONK_HETERO_BATCH"))  hetero_batch_      = (std::atoi(ehb) != 0);
        if (const char* ebp = std::getenv("NEMOCHONK_BATCH_COLD_PF")) batch_cold_pf_     = (std::atoi(ebp) != 0);
        if (const char* em = std::getenv("NEMOCHONK_NAX_M16"))      use_nax_m16_   = (std::atoi(em) != 0);
        if (const char* ek = std::getenv("NEMOCHONK_SPLITK_M32"))   splitk_m32_    = (uint32_t)std::clamp(std::atoi(ek), 0, 4);
        if (const char* eb = std::getenv("NEMOCHONK_BATCH_BUDGET")) batch_budget_  = (uint32_t)std::clamp(std::atoi(eb), 0, 256);
        if (const char* ewy = std::getenv("NEMOCHONK_GDP_WY48"))    use_gdp_wy48_  = (std::atoi(ewy) != 0);
        if (const char* est = std::getenv("NEMOCHONK_MOE_SPLIT_THRESH")) moe_split_thresh_ = std::atoi(est);
        if (const char* esb = std::getenv("NEMOCHONK_MOE_SPLIT_MIN_B"))  moe_split_min_b_  = (uint32_t)std::max(2, std::atoi(esb));
        if (const char* em8 = std::getenv("NEMOCHONK_MOE_R8_MODE"))      moe_r8_mode_      = std::atoi(em8);
        if (const char* eb8 = std::getenv("NEMOCHONK_BF16_R8"))          use_bf16_r8_      = (std::atoi(eb8) != 0);
        if (const char* e3b = std::getenv("NEMOCHONK_MOE_3BKT_R8"))      use_3bkt_r8_      = (std::atoi(e3b) != 0);
        if (const char* er3 = std::getenv("NEMOCHONK_RAG3D_R8"))         use_rag3d_r8_     = (std::atoi(er3) != 0);
        if (const char* edv = std::getenv("NEMOCHONK_WY48_DV16"))        use_wy48_dv16_    = (std::atoi(edv) != 0);
        if (const char* ekv = std::getenv("NEMOCHONK_MTP_KV_SLICE"))     use_mtp_kv_slice_ = (std::atoi(ekv) != 0);
        if (const char* ebr = std::getenv("NEMOCHONK_BAT_MTP_REF"))      use_bat_mtp_ref_  = (std::atoi(ebr) != 0);
        if (const char* eq9 = std::getenv("NEMOCHONK_Q4_NAX_R9"))        use_q4_nax_r9_    = (std::atoi(eq9) != 0);
        if (const char* e3m = std::getenv("NEMOCHONK_3BKT_MAX_B"))       moe_3bkt_max_b_   = (uint32_t)std::clamp(std::atoi(e3m), 64, 256);
        if (const char* em6 = std::getenv("NEMOCHONK_BF16_M64_R9"))      use_bf16_m64_r9_  = (std::atoi(em6) != 0);
        if (const char* ecp = std::getenv("NEMOCHONK_C1_PLD_3BKT"))      use_c1_pld_3bkt_  = (std::atoi(ecp) != 0);
        if (const char* elh = std::getenv("NEMOCHONK_LMHEAD_R10"))       use_lmhead_r10_   = (std::atoi(elh) != 0);
        if (const char* efr = std::getenv("NEMOCHONK_FILTER_R10"))       use_filter_r10_   = (std::atoi(efr) != 0);
        if (const char* eps = std::getenv("NEMOCHONK_PAR_SAMPLE_R10"))   use_par_sample_r10_ = (std::atoi(eps) != 0);
        if (const char* eds = std::getenv("NEMOCHONK_DSA_SDPA_R10"))     dsa_sdpa_r10_mode_ = std::atoi(eds);
        if (const char* ebr = std::getenv("NEMOCHONK_BF16_PF_R10"))      bf16_pf_r10_mode_ = std::atoi(ebr);
        if (const char* ewy = std::getenv("NEMOCHONK_WY_PREP_R10"))      use_wy_prep_r10_  = (std::atoi(ewy) != 0);
        if (const char* eit = std::getenv("NEMOCHONK_IDX_TOPK_R10"))     use_idx_topk_r10_ = (std::atoi(eit) != 0);
        if (const char* ec = std::getenv("NEMOCHONK_MAX_CHUNK")) {
            int cv = std::atoi(ec);
            if (cv >= 1024 && (uint32_t)cv <= MAX_CHUNK) chunk_cap_ = ((uint32_t)cv) & ~15u;
        }
        if (const char* epc = std::getenv("NEMOCHONK_PREFIX_CACHE_GB")) {
            int gb = std::clamp(std::atoi(epc), 0, 128);
            prefix_dyn_bytes_ = (size_t)gb << 30;
        }
        if (const char* ekb = std::getenv("NEMOCHONK_KV_BUDGET_GB")) {
            int gb = std::clamp(std::atoi(ekb), 8, 384);
            kv_budget_bytes_ = (size_t)gb << 30;
        }

        at_ = mm_argtable_create(ctx_, 16);
        weight_arena_ = new MetalArena(ctx_, MetalArena::SLAB_SIZE);
        bool w_ok = w_.load(model_dir, *weight_arena_, nullptr, nullptr, load_mtp);

        // Allocate lazy Slot 0 (<=24K initial tier) + fixed scratch + 4x24K hot prefix pool while shader_thr finishes!
        // Cold RSS stays flat ~58.5 GiB even when max_ctx_ == 1,048,576!
        scratch_arena_ = new MetalArena(ctx_, 512ull << 20);
        kv_arena_      = new MetalArena(ctx_, 512ull << 20);
        if (w_ok) {
            uint32_t slot0_init = std::min(max_ctx_, HOT_SLOT0_INIT_CTX);
            if (!kv_[0].allocate(ctx_, *kv_arena_, slot0_init, w_.mtp.loaded, GdpLayerState::RING_SLOTS)) {
                fprintf(stderr, "[engine] FATAL: initial KV slot 0 allocation failed (ctx=%u)\n", slot0_init);
                w_ok = false;
            } else {
                alloc_scratch(*scratch_arena_);
                prefix_cache_.attach_context(ctx_, max_ctx_, prefix_dyn_bytes_);
            }
        }

        pso_thr.join();
        if (!w_ok) {
            fprintf(stderr, "[engine] FATAL: weight load failed\n");
            return false;
        }
        if (lib_rc != 0 || pso_rc != 0) {
            fprintf(stderr, "[engine] FATAL: parallel Metal library/PSO creation failed (lib=%d, pso=%d)\n", lib_rc, pso_rc);
            return false;
        }
        for (uint32_t i = 0; i < N_PSO; ++i) {
            *pso_tbl[i].dst = pso_out[i];
            if (!pso_out[i]) {
                fprintf(stderr, "[engine] FATAL: missing Metal kernel '%s'\n", pso_tbl[i].name);
                return false;
            }
        }
        mm_residency_commit(ctx_);

        // GPU first-touch all weight slabs to fault page tables into M5 Ultra GPU MMU!
        {
            MMBuffer* sink = mm_buf_alloc(ctx_, 256);
            mm_residency_commit(ctx_);
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            mm_enc_set_pipeline(ctx_, pso_first_touch_);
            for (MMBuffer* slab : weight_arena_->slabs()) {
                uint64_t n_pages = mm_buf_size(slab) / 16384ull;
                mm_argtable_set_addr(at_, 0, mm_buf_gpu_addr(slab));
                mm_argtable_set_addr(at_, 1, mm_buf_gpu_addr(sink));
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &n_pages, sizeof(n_pages)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 256, 1, 1, 256, 1, 1);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            mm_buf_free(ctx_, sink);
        }

        double dt = now_s() - t0;
        const size_t kv_tot_bytes = kv_arena_->total_bytes() + total_dsa_kv_bytes();
        fprintf(stderr, "[engine] Ready in %.2fs (weights=%.2f GiB, kv_init=%.2f GiB, scratch=%.2f GiB, max_ctx=%u, max_slots=%u, mtp=%d)\n",
                dt, (double)weight_arena_->total_bytes() / (1024.0*1024.0*1024.0),
                (double)kv_tot_bytes / (1024.0*1024.0*1024.0),
                (double)scratch_arena_->total_bytes() / (1024.0*1024.0*1024.0),
                max_ctx_, num_slots_, w_.mtp.loaded ? 1 : 0);
        return true;
    }

    void shutdown() {
        wait_pending_dma_cpu();
        prefix_cache_.clear();
        if (ctx_) {
            for (uint32_t s = 0; s < MAX_SLOTS; ++s) kv_[s].release_dsa(ctx_);
            mm_residency_release(ctx_);
        }
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        delete kv_arena_;      kv_arena_ = nullptr;
        delete scratch_arena_; scratch_arena_ = nullptr;
        delete weight_arena_;  weight_arena_ = nullptr;
        if (ctx_) { mm_destroy(ctx_); ctx_ = nullptr; }
    }

    bool has_mtp() const { return w_.mtp.loaded; }
    uint32_t max_ctx() const { return max_ctx_; }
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

    uint32_t round_kv_tier(uint32_t slot, uint32_t need_ctx) const {
        const uint32_t base_min = (slot == 0u) ? std::min(max_ctx_, HOT_SLOT0_INIT_CTX) : std::min(max_ctx_, 4096u);
        uint32_t req = std::min(max_ctx_, std::max(need_ctx, base_min));
        static constexpr uint32_t TIERS[] = {4096u, 24576u, 65536u, 131072u, 262144u, 524288u, 1048576u};
        for (uint32_t t : TIERS) {
            if (t >= req) return std::min(t, max_ctx_);
        }
        return max_ctx_;
    }

    size_t total_dsa_kv_bytes() const {
        size_t tot = 0;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) tot += kv_[s].dsa_bytes();
        return tot;
    }

    size_t kv_budget_bytes() const { return kv_budget_bytes_; }
    void commit_residency() { if (ctx_) mm_residency_commit(ctx_); }

    bool shrink_slot_to_base(uint32_t slot, bool commit_now = true) {
        if (slot >= MAX_SLOTS || !kv_[slot].allocated) return false;
        uint32_t base_ctx = (slot == 0u) ? std::min(max_ctx_, HOT_SLOT0_INIT_CTX) : std::min(max_ctx_, 4096u);
        if (kv_[slot].max_ctx <= base_ctx) return false;
        wait_pending_dma_cpu();
        bool ok = kv_[slot].shrink_dsa(ctx_, base_ctx);
        if (ok && commit_now) mm_residency_commit(ctx_);
        return ok;
    }

    bool ensure_slot_allocated(uint32_t slot, uint32_t need_ctx = 0u, bool commit_now = true) {
        if (slot >= MAX_SLOTS) return false;
        uint32_t target_ctx = round_kv_tier(slot, need_ctx);
        if (!kv_[slot].allocated || target_ctx > kv_[slot].max_ctx) {
            if (kv_[slot].allocated) wait_pending_dma_cpu();
            int rings = (slot == 0u) ? GdpLayerState::RING_SLOTS : GdpLayerState::BATCH_RING_SLOTS;
            if (!kv_[slot].allocate(ctx_, *kv_arena_, target_ctx, w_.mtp.loaded, rings)) {
                fprintf(stderr, "[engine] ERROR: KV allocation failed for slot=%u target_ctx=%u\n", slot, target_ctx);
                return false;
            }
            if (commit_now) mm_residency_commit(ctx_);
            return true;
        }
        return false;
    }

    uint32_t slot_capacity(uint32_t slot) const {
        return (slot < MAX_SLOTS && kv_[slot].allocated) ? kv_[slot].max_ctx : 0u;
    }

    bool has_prefix_hit(const std::vector<int32_t>& prompt_ids) const {
        return prefix_cache_.has_hit(prompt_ids.data(), prompt_ids.size());
    }

    void set_gdp_wy48(bool v) { use_gdp_wy48_ = v; }
    void set_moe_split_thresh(int t) { moe_split_thresh_ = t; }
    void set_moe_split_min_b(uint32_t b) { moe_split_min_b_ = b; }
    void set_moe_r8_mode(int m) { moe_r8_mode_ = m; }
    void set_bf16_r8(bool v) { use_bf16_r8_ = v; bf16_r8_active_ = v; }
    void set_3bkt_r8(bool v) { use_3bkt_r8_ = v; }
    void set_rag3d_r8(bool v) { use_rag3d_r8_ = v; }
    void set_wy48_dv16(bool v) { use_wy48_dv16_ = v; }
    void set_mtp_kv_slice(bool v) { use_mtp_kv_slice_ = v; }
    void set_bat_mtp_ref(bool v)  { use_bat_mtp_ref_  = v; }
    void set_q4_nax_r9(bool v)    { use_q4_nax_r9_    = v; }
    void set_3bkt_max_b(uint32_t b) { moe_3bkt_max_b_ = b; }
    void set_bf16_m64_r9(bool v)  { use_bf16_m64_r9_  = v; }
    void set_c1_pld_3bkt(bool v)  { use_c1_pld_3bkt_  = v; }
    void set_lmhead_r10(bool v)   { use_lmhead_r10_   = v; }
    void set_filter_r10(bool v)   { use_filter_r10_   = v; }
    void set_par_sample_r10(bool v) { use_par_sample_r10_ = v; }
    void set_dsa_sdpa_r10(int m)  { dsa_sdpa_r10_mode_ = m; }
    void set_bf16_pf_r10(int m)   { bf16_pf_r10_mode_ = m; }
    void set_wy_prep_r10(bool v)  { use_wy_prep_r10_  = v; }
    void set_idx_topk_r10(bool v) { use_idx_topk_r10_ = v; }

    void bench_q4_draft_head_ab(uint32_t B) {
        if (!w_.draft_head_q4.loaded || B == 0u || B > MAX_VERIFY_B) return;
        std::vector<float> ref_lg(B * 256u, 0.0f);
        int32_t ref_arg[64]{};
        auto run_one = [&](bool use_nax) -> double {
            set_q4_nax_r9(use_nax);
            auto go = [&]() {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                encode_q4_draft_head(s_final_h_.gpu_addr, s_logits_.gpu_addr, B);
                mm_enc_barrier(ctx_);
                encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, B);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            };
            go();
            double best = 1e9;
            for (int r = 0; r < 5; ++r) {
                double t0 = now_s(); go(); double ms = (now_s() - t0) * 1000.0;
                if (ms < best) best = ms;
            }
            return best;
        };
        double ms_mb8 = run_one(false);
        for (uint32_t b = 0; b < B; ++b) {
            std::memcpy(ref_lg.data() + b * 256u, last_logits(b), 256u * sizeof(float));
            if (b < 64u) ref_arg[b] = ((const int32_t*)s_out_tok_.cpu_ptr)[b];
        }
        double ms_nax = run_one(true);
        float max_d = 0.0f;
        int arg_eq = 0;
        for (uint32_t b = 0; b < B; ++b) {
            const float* lg = last_logits(b);
            for (uint32_t j = 0; j < 256u; ++j) max_d = std::max(max_d, std::fabs(lg[j] - ref_lg[b * 256u + j]));
            if (b < 64u && ((const int32_t*)s_out_tok_.cpu_ptr)[b] == ref_arg[b]) arg_eq++;
        }
        printf("  [Q4_head B=%2u] mb8=%5.2fms -> nax_r9=%5.2fms (%+6.1f%%) | max_diff=%.5f | argmax=%d/%u\n",
               B, ms_mb8, ms_nax, 100.0 * (ms_nax - ms_mb8) / ms_mb8, max_d, arg_eq, std::min(B, 64u));
        fflush(stdout);
    }

    void commit_pending_pld(uint32_t slot) {
        if (pend_pld_.valid && pend_pld_.slot == slot) {
            kv_[slot].pld.ingest(pend_pld_.tokens.data(), pend_pld_.tokens.size());
            pend_pld_.valid = false;
            if (pend_pld_.tokens.capacity() > 65536u) { pend_pld_.tokens.clear(); pend_pld_.tokens.shrink_to_fit(); }
        }
    }

    void commit_pending_prefix_snapshot(uint32_t slot, bool ingest_pld = true,
                                        bool save_post_step1_greedy = false,
                                        const int32_t* step1_emitted = nullptr,
                                        uint32_t n_step1_emitted = 0u) {
        if (ingest_pld) commit_pending_pld(slot);
        if (pend_snap_.valid && pend_snap_.slot == slot) {
            if (pend_snap_.gdp_snap_slot >= 0) {
                prefix_cache_.save_from_snap(pend_snap_.tokens.data(), pend_snap_.save_pt, kv_[slot],
                                             pend_snap_.gdp_snap_slot, nullptr, 0, pend_snap_.h_copy);
            } else {
                prefix_cache_.save(pend_snap_.tokens.data(), pend_snap_.save_pt, kv_[slot]);
            }
            pend_snap_.valid = false;
            if (pend_snap_.tokens.capacity() > 65536u) { pend_snap_.tokens.clear(); pend_snap_.tokens.shrink_to_fit(); }
        }
        if (pend_exact_.valid && pend_exact_.slot == slot) {
            if (save_post_step1_greedy && step1_emitted && n_step1_emitted >= 1u && n_step1_emitted <= 3u) {
                auto& kv = kv_[slot];
                if (kv.mtp_pend_cnt > 0u) {
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    encode_mtp_kv_refresh(slot);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    kv.mtp_pend_cnt = 0u;
                }
                int32_t toks[4];
                toks[0] = pend_exact_.t0_tok;
                for (uint32_t i = 0; i < n_step1_emitted; ++i) toks[1u + i] = step1_emitted[i];
                prefix_cache_.save_exact_post_step1(pend_exact_.tokens.data(), (uint32_t)pend_exact_.tokens.size(),
                                                    kv, toks, 1u + n_step1_emitted);
            } else {
                const int32_t* t0p = pend_exact_.is_greedy ? &pend_exact_.t0_tok : nullptr;
                prefix_cache_.save_from_snap(pend_exact_.tokens.data(), (uint32_t)pend_exact_.tokens.size(),
                                             kv_[slot], pend_exact_.t0_gdp_slot, nullptr, 0, pend_exact_.t0_h_copy,
                                             t0p, pend_exact_.is_greedy ? 1u : 0u);
            }
            pend_exact_.valid = false;
            if (pend_exact_.tokens.capacity() > 65536u) { pend_exact_.tokens.clear(); pend_exact_.tokens.shrink_to_fit(); }
        }
    }

    // ---- Single-Slot Prefill (with Exact Prefix Cache + Optional MTP Priming) ----
    PrefillResult prefill_slot(uint32_t slot, const std::vector<int32_t>& prompt_ids,
                               const SampleParams& sp, bool prime_mtp = true,
                               bool use_prefix_cache = true, bool save_prefix_cache = true,
                               bool defer_save = false, uint32_t min_ctx = 0u) {
        wait_pending_dma_cpu();
        const uint32_t req_ctx = (min_ctx > 0u) ? min_ctx : ((uint32_t)prompt_ids.size() + 2048u);
        const uint32_t need_ctx = std::min(max_ctx_, std::max((uint32_t)prompt_ids.size() + 16u, req_ctx));
        ensure_slot_allocated(slot, need_ctx);
        auto& kv = kv_[slot];
        kv.reset();
        kv.state_dirty = true;
        kv.sp = sp;
        kv.rng = XorShift64(sp.seed);
        pend_pld_.valid = false;
        pend_snap_.valid = false;
        pend_exact_.valid = false;

        PrefillResult res{};
        res.prompt_tokens = (uint32_t)prompt_ids.size();
        if (prompt_ids.empty() || !kv.allocated || kv.max_ctx < prompt_ids.size()) return res;

        // Move 37 R10: Zero-Wait Async Exact-Repeat Greedy Hit (< 1 ms TTFT, 100% Bit-Exact!)
        if (use_prefix_cache && sp.temperature <= 1e-6f && prompt_ids.size() >= 32) {
            int32_t ex_toks[4] = {-1, -1, -1, -1};
            uint32_t n_ex = 0u;
            uint64_t dma_tk = 0;
            uint32_t ex = prefix_cache_.restore_exact_greedy_async(prompt_ids, kv, ex_toks, n_ex, dma_tk);
            if (ex == (uint32_t)prompt_ids.size() && n_ex >= 1u) {
                pending_dma_ticket_ = dma_tk;
                res.cached_tokens = ex;
                res.first_token = ex_toks[0];
                res.n_exact_toks = n_ex;
                for (uint32_t i = 0; i < n_ex && i < 4u; ++i) res.exact_toks[i] = ex_toks[i];
                if (defer_save) {
                    pend_pld_.valid = true;
                    pend_pld_.slot = slot;
                    pend_pld_.tokens = prompt_ids;
                    for (uint32_t i = 0; i + 1u < n_ex; ++i) pend_pld_.tokens.push_back(ex_toks[i]);
                } else {
                    kv.pld.ingest(prompt_ids.data(), prompt_ids.size());
                    for (uint32_t i = 0; i + 1u < n_ex; ++i) kv.pld.push(ex_toks[i]);
                }
                return res;
            }
        }

        if (defer_save) {
            pend_pld_.valid = true;
            pend_pld_.slot = slot;
            pend_pld_.tokens = prompt_ids;
        } else {
            kv.pld.ingest(prompt_ids.data(), prompt_ids.size());
        }

        uint32_t cached = 0u;
        if (use_prefix_cache && prompt_ids.size() >= 32) {
            cached = prefix_cache_.restore_longest(prompt_ids, kv, true);
            res.cached_tokens = cached;
        }

        const uint32_t total = (uint32_t)prompt_ids.size();
        uint32_t pos = cached;

        // Near-end 16-aligned checkpoint for 0.3 ms GPU-DMA warm prefix cache (~16-31 suffix tokens -> <35ms warm TTFT!)
        // Only for hot-pool prompts (<=24K) so long prompts (>24K) don't perform duplicate multi-GiB copies!
        uint32_t save_pt = 0u;
        if (save_prefix_cache && total >= 64u && total <= prefix_cache_.hot_pool_ctx() && cached < total) {
            uint32_t cand = (total > 32u) ? ((total - 16u) & ~15u) : 0u;
            if (cand > cached + 16u && cand < total) save_pt = cand;
        }

        const uint32_t pf_topk = (sp.temperature > 1e-6f && sp.top_k >= 1 && sp.top_k <= 64) ? (uint32_t)sp.top_k : 0u;
        const bool pf_extract  = (sp.temperature > 1e-6f && pf_topk == 0u);
        const float pf_margin  = sample_margin(sp);

        // Move 37 R9: Zero-Cost Exact-Repeat Prefix Cache Hit (n == total)!
        // Skips 100% of 40-block trunk -> runs ONLY 1-row lm_head (~1.6 ms) on cached final_h -> 100% bit-exact for ANY T>=0!
        if (cached == total && total > 0u) {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_bf16_linear(kv.mtp_h_save.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                               1u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
            mm_enc_barrier(ctx_);
            if (pf_topk >= 1u && pf_topk <= 64u) encode_topk_dyn(s_logits_.gpu_addr, 1u, pf_topk);
            else if (pf_extract)                 encode_filter_candidates(s_logits_.gpu_addr, 1u, pf_margin);
            else { last_topk_k_ = 0u;            encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, 1u); }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }

        while (pos < total) {
            uint32_t rem = total - pos;
            uint32_t n_chunks = (rem + chunk_cap_ - 1u) / chunk_cap_;
            uint32_t chunk = (rem + n_chunks - 1u) / n_chunks;
            if (n_chunks > 1u) chunk = (chunk + 15u) & ~15u;
            if (chunk > rem) chunk = rem;
            uint32_t snap_rel = 0u;
            if (save_pt > pos && save_pt < pos + chunk) {
                // Zero-Split Single-Pass Snapshot when chunk >= 64 and snap_rel >= 16 (and 16-aligned for WY48!)
                if (chunk >= 64u && (save_pt - pos) >= 16u && ((save_pt - pos) & 15u) == 0u) {
                    snap_rel = save_pt - pos;
                } else {
                    chunk = save_pt - pos;
                }
            }
            bool is_last = (pos + chunk == total);

            bool do_mtp_inline = (prime_mtp && w_.mtp.loaded);
            forward_tokens_slot(slot, prompt_ids.data() + pos, chunk, is_last, false, false, 0u, 0u, 0u, 0u,
                                is_last && pf_extract, pf_margin, snap_rel, do_mtp_inline, is_last ? pf_topk : 0u);
            if (do_mtp_inline) {
                if (pos == 0u && chunk > 1u) kv.mtp_pos = chunk - 1u;
                else if (pos > 0u && kv.mtp_pos == pos - 1u) kv.mtp_pos = pos + chunk - 1u;
                std::memcpy(kv.mtp_h_save.cpu_ptr,
                            (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(chunk - 1u) * NemoChonkConfig::H * 2ull,
                            (size_t)NemoChonkConfig::H * 2ull);
            }
            pos += chunk;

            if (snap_rel > 0u) {
                // Pre-allocated GPU DMA copy from in-pass GDP ring[RING_SLOTS-1] + DSA KV[0..save_pt] + final_h[snap_rel-1]
                size_t h_off = s_final_h_.offset + (size_t)(snap_rel - 1u) * NemoChonkConfig::H * 2ull;
                if (defer_save && is_last) {
                    pend_snap_.valid = true;
                    pend_snap_.slot = slot;
                    pend_snap_.tokens.assign(prompt_ids.begin(), prompt_ids.begin() + save_pt);
                    pend_snap_.save_pt = save_pt;
                    pend_snap_.gdp_snap_slot = kv.gdp[0].ring_slots - 1;
                    pend_snap_.h_off = h_off;
                    std::memcpy(pend_snap_.h_copy,
                                (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(snap_rel - 1u) * NemoChonkConfig::H * 2ull,
                                (size_t)NemoChonkConfig::H * 2ull);
                } else {
                    prefix_cache_.save_from_snap(prompt_ids.data(), save_pt, kv, kv.gdp[0].ring_slots - 1, s_final_h_.buf, h_off);
                }
                save_pt = 0u;
            } else if (save_pt > 0u && pos == save_pt) {
                prefix_cache_.save(prompt_ids.data(), save_pt, kv);
                save_pt = 0u;
            }
        }

        if (sp.temperature <= 1e-6f) {
            res.first_token = ((const int32_t*)s_out_tok_.cpu_ptr)[0];
        } else {
            SparseDist dist;
            build_dist_from_gpu(0u, sp, dist);
            res.first_token = dist.sample(kv.rng);
        }

        if (save_prefix_cache && total >= 64u && cached < total && kv.has_mtp && kv.mtp_pos == total - 1u) {
            if (defer_save) {
                pend_exact_.valid = true;
                pend_exact_.slot = slot;
                pend_exact_.tokens = prompt_ids;
                pend_exact_.is_greedy = (sp.temperature <= 1e-6f);
                pend_exact_.t0_tok = res.first_token;
                pend_exact_.t0_gdp_slot = kv.gdp[0].cur;
                std::memcpy(pend_exact_.t0_h_copy, kv.mtp_h_save.cpu_ptr, (size_t)NemoChonkConfig::H * 2ull);
            } else {
                const int32_t* t0p = (sp.temperature <= 1e-6f) ? &res.first_token : nullptr;
                prefix_cache_.save(prompt_ids.data(), total, kv, t0p, (sp.temperature <= 1e-6f) ? 1u : 0u);
            }
        }
        return res;
    }

    // Simple wrapper for test_main.cpp
    int32_t prefill(const std::vector<int32_t>& prompt_ids, bool prime_mtp = true) {
        SampleParams sp{};
        return prefill_slot(0u, prompt_ids, sp, prime_mtp, false, false).first_token;
    }

    // ---- Move 37 R6 Multi-Slot Batched Cold Prefill (1 GPU pass for c2..c64 simultaneous bursts!) ----
    void prefill_batch_cold(const uint32_t* slots, const std::vector<int32_t>* const* prompts,
                            const SampleParams* sps, uint32_t n_slots, bool prime_mtp, PrefillResult* out_res,
                            const uint32_t* min_ctxs = nullptr) {
        if (n_slots == 0u) return;
        if (!batch_cold_pf_ || n_slots == 1u) {
            for (uint32_t i = 0; i < n_slots; ++i) {
                out_res[i] = prefill_slot(slots[i], *prompts[i], sps[i], prime_mtp, true, true, false,
                                          min_ctxs ? min_ctxs[i] : 0u);
            }
            return;
        }
        wait_pending_dma_cpu();
        uint32_t row_offs[MAX_SLOTS], row_lens[MAX_SLOTS], last_rows[MAX_SLOTS];
        uint32_t B_tot = 0u;
        bool all_greedy = true;
        uint32_t bat_topk = 0u;
        bool all_have_topk = true;
        float max_margin = 0.5f;

        bool any_slot_alloc = false;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            const auto& pids = *prompts[i];
            uint32_t need_c = std::min(max_ctx_, std::max((uint32_t)pids.size() + 16u,
                                                          min_ctxs ? min_ctxs[i] : ((uint32_t)pids.size() + 2048u)));
            if (ensure_slot_allocated(s, need_c, false)) any_slot_alloc = true;
            auto& kv = kv_[s];
            kv.reset();
            kv.state_dirty = true;
            kv.sp = sps[i];
            kv.rng = XorShift64(sps[i].seed ? sps[i].seed : (42ull + (uint64_t)s * 10007ull));
            uint32_t len = (uint32_t)pids.size();
            row_offs[i] = B_tot;
            row_lens[i] = len;
            last_rows[i] = B_tot + len - 1u;
            std::memcpy((int32_t*)s_token_ids_.cpu_ptr + B_tot, pids.data(), (size_t)len * sizeof(int32_t));
            B_tot += len;
            out_res[i].prompt_tokens = len;
            out_res[i].cached_tokens = 0u;
            if (kv.sp.temperature > 1e-6f) {
                all_greedy = false;
                max_margin = std::max(max_margin, sample_margin(kv.sp));
                if (kv.sp.top_k >= 1 && kv.sp.top_k <= 64) bat_topk = std::max(bat_topk, (uint32_t)kv.sp.top_k);
                else all_have_topk = false;
            }
        }
        if (any_slot_alloc) mm_residency_commit(ctx_);
        ((int32_t*)s_token_ids_.cpu_ptr)[B_tot] = 0;
        if (all_greedy || !all_have_topk) bat_topk = 0u;

        std::memcpy(s_mtp_toks_.cpu_ptr, last_rows, (size_t)n_slots * sizeof(uint32_t));
        bf16_r8_active_ = (use_bf16_r8_ && n_slots >= 8u);

        wait_pending_dma_gpu();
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
                encode_gdp_attn_batch_ragged(blk.gdp, blk.spec.gdp_idx, slots, n_slots, row_offs, row_lens, B_tot, false);
            } else {
                encode_dsa_attn_batch_ragged(blk.dsa, blk.spec.dsa_idx, slots, n_slots, row_offs, row_lens, B_tot);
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
                    encode_moe(blk.moe, B_tot, n_slots >= 8u);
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
        // Gather ONLY the n_slots last hidden states -> s_mtp_h_tmp_ [n_slots, H] and run n_slots-row lm_head!
        {
            struct { uint32_t n_slots, H; } gp{n_slots, NemoChonkConfig::H};
            bind_and_dispatch(pso_gather_rows_r6_,
                              {s_final_h_.gpu_addr, s_mtp_toks_.gpu_addr, s_mtp_h_tmp_.gpu_addr},
                              &gp, sizeof(gp), (NemoChonkConfig::H / 4u + 63u) / 64u, n_slots, 1, 64);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_h_tmp_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr,
                           n_slots, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
        mm_enc_barrier(ctx_);
        if (all_greedy) {
            last_topk_k_ = 0u;
            encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, n_slots);
        } else if (bat_topk > 0u) {
            encode_topk_dyn(s_logits_.gpu_addr, n_slots, bat_topk);
        } else {
            encode_filter_candidates(s_logits_.gpu_addr, n_slots, max_margin);
        }
        mm_enc_barrier(ctx_);

        // Inline 100% lossless batched MTP KV-only priming for all n_slots in ONE pass (94x less DRAM, 64x fewer barriers!)
        if (prime_mtp && w_.mtp.loaded) {
            if (use_bat_mtp_ref_ && n_slots >= 2u) {
                encode_mtp_kv_prime_batch_cold(slots, row_offs, row_lens, n_slots, B_tot);
            } else {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    uint32_t len = row_lens[i];
                    if (len > 1u) {
                        encode_mtp_kv_only(slots[i],
                                           s_final_h_.gpu_addr + (uint64_t)row_offs[i] * NemoChonkConfig::H * 2ull,
                                           s_token_ids_.gpu_addr + (uint64_t)(row_offs[i] + 1u) * sizeof(int32_t),
                                           len - 1u, 0u);
                    }
                }
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const size_t H_BYTES = (size_t)NemoChonkConfig::H * 2ull;
        const int32_t* argm = (const int32_t*)s_out_tok_.cpu_ptr;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            uint32_t len = row_lens[i];
            kv.seq_len = len;
            std::memcpy(kv.mtp_h_save.cpu_ptr, (const uint8_t*)s_mtp_h_tmp_.cpu_ptr + (size_t)i * H_BYTES, H_BYTES);
            if (prime_mtp && w_.mtp.loaded) kv.mtp_pos = (len > 1u) ? (len - 1u) : 0u;
            kv.pld.ingest(prompts[i]->data(), len);

            int32_t tok = 0;
            if (all_greedy) {
                tok = argm[i];
            } else if (kv.sp.temperature <= 1e-6f) {
                if (bat_topk > 0u) tok = argm[i];
                else { SparseDist d; build_dist_from_gpu(i, kv.sp, d); tok = d.ids[0]; }
            } else {
                SparseDist d; build_dist_from_gpu(i, kv.sp, d); tok = d.sample(kv.rng);
            }
            out_res[i].first_token = tok;
        }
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

    struct Top2ConfHost { int32_t id1, id2; float p1, p2; };
    struct Top4ConfHost { int32_t id[4]; float p[4]; };

    // Build packed GDP parent & DSA bitmask for ANY tree of n_nodes <= 7 (parent[0]=0, parent[t] in [0..t-1] for t>=1!)
    static void pack_tree_topology(const uint8_t* parent, uint32_t n_nodes,
                                   uint32_t& out_gdp_parent, uint32_t& out_mask_lo, uint32_t& out_mask_hi) {
        bool is_linear = true;
        for (uint32_t t = 1u; t < n_nodes; ++t) if (parent[t] != t - 1u) { is_linear = false; break; }
        if (is_linear || n_nodes <= 1u) { out_gdp_parent = 0u; out_mask_lo = 0u; out_mask_hi = 0u; return; }
        uint32_t gp = 0u;
        uint8_t masks[8] = {0};
        masks[0] = 1u;
        for (uint32_t t = 1u; t < n_nodes; ++t) {
            uint32_t par = parent[t]; // node index in [0..t-1]; its post-state sits at slot offset (par + 1)!
            gp |= ((par + 1u) & 0xFu) << (t * 4u);
            masks[t] = (uint8_t)(masks[par] | (1u << t));
        }
        out_gdp_parent = gp;
        out_mask_lo = (uint32_t)masks[0] | ((uint32_t)masks[1] << 8) | ((uint32_t)masks[2] << 16) | ((uint32_t)masks[3] << 24);
        out_mask_hi = (uint32_t)masks[4] | ((uint32_t)masks[5] << 8) | ((uint32_t)masks[6] << 16) | ((uint32_t)masks[7] << 24);
    }

    // ---- Single-Slot 100% Lossless General 4-Branch Bayes-Optimal Caterpillar MTP Tree + Zero-Cost PLD ----
    int32_t step_c1_spec(uint32_t slot, int32_t anchor, int max_depth, bool use_q4_head,
                         std::vector<int32_t>& emitted_out, bool enable_pld = true) {
        auto& kv = kv_[slot];
        const uint32_t ctx_room = (kv.max_ctx > kv.seq_len) ? (kv.max_ctx - kv.seq_len) : 0u;
        if (ctx_room == 0u) {
            emitted_out.push_back(NemoChonkConfig::EOS_ID);
            return NemoChonkConfig::EOS_ID;
        }
        if (ctx_room < 8u) {
            // Near slot KV capacity: run exact 1-token AR so seq_len / mtp_pos can NEVER write OOB!
            wait_pending_dma_cpu();
            int32_t next_tok = step_ar_slot(slot, anchor);
            emitted_out.push_back(next_tok);
            kv.pld.push(anchor);
            return next_tok;
        }
        bool is_greedy = (kv.sp.temperature <= 1e-6f);
        const size_t H_BYTES = (size_t)NemoChonkConfig::H * 2ull;
        const float cand_margin = sample_margin(kv.sp);

        int32_t verify_ids[128];
        uint8_t parent[128] = {0};
        uint32_t S = 1u;
        verify_ids[0] = anchor;
        int lin_d = 0; // primary branch depth (for EMA/proposed stats)
        bool used_pld = false;

        // Per-node draft distributions (indexed by node_id in [1..S-1]) for lossless T>0!
        SparseDist node_q[16];
        const uint32_t c1_topk = (!is_greedy && kv.sp.top_k >= 1 && kv.sp.top_k <= 64) ? (uint32_t)kv.sp.top_k : 0u;
        if (is_greedy && enable_pld) {
            int pld_ord = 0;
            int max_pld = std::min(127, (int)(ctx_room - 1u));
            int pld_d = kv.pld.try_draft(anchor, max_pld, verify_ids + 1, &pld_ord);
            if ((pld_ord >= 6 && pld_d >= 2) || pld_d >= 3) {
                for (int i = 1; i <= pld_d; ++i) parent[i] = (uint8_t)(i - 1);
                S = (uint32_t)(pld_d + 1);
                lin_d = pld_d;
                used_pld = true;
                mtp_stats_.pld_hits++;
            }
        }
        kv.pld.push(anchor);

        if (!used_pld) {
            wait_pending_dma_gpu();
            double t_d0 = now_s();
            uint32_t mp = kv.mtp_pos;
            if (is_greedy && !c1_adapt_ && !c1_tree_) {
                int depth = std::min(max_depth, 4);
                if (depth >= 3 && kv.accept_ema < 0.30f) depth = 2;
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.mtp_pend_cnt > 0u) { encode_mtp_kv_refresh(slot); kv.mtp_pend_cnt = 0u; }
                for (int k = 0; k < depth; ++k) {
                    uint64_t tok_addr = (k == 0) ? s_mtp_toks_.gpu_addr : (s_mtp_draft_ids_.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t));
                    uint64_t h_in = (k == 0) ? kv.mtp_h_save.gpu_addr : s_mtp_h_out_.gpu_addr;
                    encode_mtp_one_step(slot, h_in, tok_addr, mp + (uint32_t)k, use_q4_head,
                                        s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t), true);
                }
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                std::memcpy(verify_ids + 1, s_mtp_draft_ids_.cpu_ptr, (size_t)depth * sizeof(int32_t));
                for (int i = 1; i <= depth; ++i) parent[i] = (uint8_t)(i - 1);
                S = (uint32_t)(depth + 1);
                lin_d = depth;
            } else if (is_greedy) {
                // Step 0: Exact Top-4 + Softmax (p0..p3) in 0.04 ms!
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                double td_s0 = now_s();
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.mtp_pend_cnt > 0u) { encode_mtp_kv_refresh(slot); kv.mtp_pend_cnt = 0u; }
                encode_mtp_body(slot, kv.mtp_h_save.gpu_addr, s_mtp_toks_.gpu_addr, 1u, mp);
                if (use_q4_head && w_.draft_head_q4.loaded) encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, 1u);
                else encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 1u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                mm_enc_barrier(ctx_);
                encode_top4_conf(s_logits_.gpu_addr, s_top4_out_.gpu_addr, 1u);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                double ms_s0 = (now_s() - td_s0) * 1000.0;
                if (mtp_stats_.cycles >= 2 && ms_s0 > 0.2 && ms_s0 < 3.5) t_d1_ema_ = 0.85 * t_d1_ema_ + 0.15 * ms_s0;

                const Top4ConfHost t0 = ((const Top4ConfHost*)s_top4_out_.cpu_ptr)[0];
                int32_t a1 = t0.id[0], b1 = t0.id[1], c1 = t0.id[2], d1 = t0.id[3];
                float p1 = t0.p[0], p2 = t0.p[1], p3 = t0.p[2], p4 = t0.p[3];

                // Wald's-Identity Calibrated Depth-Decaying Bayes-Optimal Geometry Selector
                static constexpr double DECAY[6] = {1.0, 1.0, 0.96, 0.90, 0.82, 0.72};
                double a_cont = std::clamp((double)kv.accept_ema, 0.28, 0.96);
                auto lin_rate = [&](int d, bool add_b1) -> double {
                    uint32_t s_tot = (uint32_t)(d + 1 + (add_b1 ? 1 : 0));
                    double e = 1.0, chain = (double)p1;
                    for (int k = 0; k < d; ++k) {
                        e += chain;
                        double ak = std::min(0.97, a_cont * DECAY[std::min(k + 1, 5)]);
                        chain *= ak;
                    }
                    if (add_b1) e += (double)p2;
                    double t = t_d1_ema_ * (double)d + t_ver_ema_[std::min(s_tot, 7u)];
                    return e / t;
                };
                int best_lin_d = std::min(max_depth, 3);
                bool best_lin_leaf = false;
                double best_lin_r = -1.0;
                if (wald_tree_ && c1_adapt_) {
                    int max_ld = (max_depth <= 1) ? 1 : std::min(max_depth + 3, 6);
                    int min_ld = (max_depth <= 1) ? 1 : 2;
                    for (int d = min_ld; d <= max_ld; ++d) {
                        double r0 = lin_rate(d, false);
                        if (r0 > best_lin_r) { best_lin_r = r0; best_lin_d = d; best_lin_leaf = false; }
                        if (c1_tree_ && max_depth >= 2 && d <= 4 && b1 != a1 && p2 >= 0.11f) {
                            double r1 = lin_rate(d, true);
                            if (r1 > best_lin_r) { best_lin_r = r1; best_lin_d = d; best_lin_leaf = true; }
                        }
                    }
                }
                double r_fan4 = -1.0, r_cat2 = -1.0;
                if (c1_tree_ && max_depth >= 2 && b1 != a1) {
                    if (c1 != b1 && d1 != c1 && p3 >= 0.07f && p4 >= 0.05f) {
                        double e_fan = 1.0 + (double)p1 * (1.0 + a_cont) + (double)p2 + (double)p3 + (double)p4;
                        r_fan4 = e_fan / (2.0 * t_d1_ema_ + t_ver_ema_[6]);
                    }
                    if (p2 >= 0.11f) {
                        bool has_c1 = (c1 != a1 && c1 != b1 && p3 >= 0.07f);
                        double e_cat = 1.0 + (double)p1 * (1.0 + a_cont) + (double)p2 * (1.0 + a_cont * 0.90) + (has_c1 ? (double)p3 : 0.0);
                        uint32_t s_cat = has_c1 ? 6u : 5u;
                        r_cat2 = e_cat / (t_d1_ema_ + t_d2_ema_ + t_ver_ema_[s_cat]);
                    }
                }
                bool pick_tree = wald_tree_
                    ? (c1_tree_ && max_depth >= 2 && b1 != a1 && std::max(r_fan4, r_cat2) > best_lin_r * 1.015)
                    : (c1_tree_ && max_depth >= 2 && p1 < 0.78f && p2 >= 0.12f && b1 != a1);
                bool pick_fan4 = wald_tree_
                    ? (r_fan4 > r_cat2 && r_fan4 > best_lin_r * 1.015)
                    : (p1 < 0.36f && p3 >= 0.09f && p4 >= 0.07f && c1 != b1 && d1 != c1);

                if (pick_tree) {
                    if (pick_fan4) {
                        // 4-Branch Fan [anchor, a1, a2, b1, c1, d1] (B=6, ONLY 1 tiny B=1 extra draft step!)
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a1;
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, s_mtp_toks_.gpu_addr, mp + 1u, use_q4_head, s_mtp_draft_ids_.gpu_addr, true);
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                        int32_t a2 = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[0];
                        verify_ids[1] = a1; parent[1] = 0;
                        verify_ids[2] = a2; parent[2] = 1;
                        verify_ids[3] = b1; parent[3] = 0;
                        verify_ids[4] = c1; parent[4] = 0;
                        verify_ids[5] = d1; parent[5] = 0;
                        S = 6u; lin_d = 2;
                    } else {
                        // Batched Step 1 on [a1, b1] (B=2, reads Q4 head ONCE for both branches!)
                        std::memcpy(s_mtp_h_tmp_.cpu_ptr, s_mtp_h_out_.cpu_ptr, H_BYTES);
                        std::memcpy((uint8_t*)s_mtp_h_tmp_.cpu_ptr + H_BYTES, s_mtp_h_out_.cpu_ptr, H_BYTES);
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a1;
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[1] = b1;
                        double td_b2 = now_s();
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        encode_mtp_body(slot, s_mtp_h_tmp_.gpu_addr, s_mtp_toks_.gpu_addr, 2u, mp + 1u, 2u, 0x00000201u, 0u);
                        if (use_q4_head && w_.draft_head_q4.loaded) encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, 2u);
                        else encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 2u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                        mm_enc_barrier(ctx_);
                        encode_top2_conf(s_logits_.gpu_addr, s_top2_out_.gpu_addr, 2u);
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                        double ms_b2 = (now_s() - td_b2) * 1000.0;
                        if (mtp_stats_.cycles >= 2 && ms_b2 > 0.2 && ms_b2 < 4.5) t_d2_ema_ = 0.85 * t_d2_ema_ + 0.15 * ms_b2;

                        const Top2ConfHost ta2 = ((const Top2ConfHost*)s_top2_out_.cpu_ptr)[0];
                        const Top2ConfHost tb2 = ((const Top2ConfHost*)s_top2_out_.cpu_ptr)[1];
                        int32_t a2 = ta2.id1, b2 = tb2.id1;
                        bool can_c1 = (c1 != a1 && c1 != b1 && p3 >= 0.07f);
                        bool want_a3 = wald_tree_
                            ? (max_depth >= 3 && (double)p1 * (double)ta2.p1 * a_cont / (t_d1_ema_ + t_ver_ema_[6] - t_ver_ema_[5]) > 0.12)
                            : (ta2.p1 >= 0.72f && max_depth >= 3 && !(p1 < 0.50f && p3 >= 0.08f && c1 != a1 && c1 != b1));

                        if (want_a3) {
                            // Deep 2-Branch Caterpillar [anchor, a1, a2, a3, b1, b2] (+ optional zero-cost c1 leaf -> B=7 Super-Caterpillar!)
                            ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a2;
                            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                            encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, s_mtp_toks_.gpu_addr, mp + 2u, use_q4_head, s_mtp_draft_ids_.gpu_addr, true);
                            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                            int32_t a3 = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[0];
                            verify_ids[1] = a1; parent[1] = 0;
                            verify_ids[2] = a2; parent[2] = 1;
                            verify_ids[3] = a3; parent[3] = 2;
                            verify_ids[4] = b1; parent[4] = 0;
                            verify_ids[5] = b2; parent[5] = 4;
                            S = 6u; lin_d = 3;
                            if (wald_tree_ && can_c1 && p3 >= 0.09f) {
                                // B=7 Super-Caterpillar: ZERO extra draft cost for c1!
                                verify_ids[6] = c1; parent[6] = 0;
                                S = 7u;
                            }
                        } else if (can_c1 && (wald_tree_ || p1 < 0.50f)) {
                            // 3-Branch Star-Caterpillar [anchor, a1, a2, b1, b2, c1] (B=6, ZERO extra draft cost for c1!)
                            verify_ids[1] = a1; parent[1] = 0;
                            verify_ids[2] = a2; parent[2] = 1;
                            verify_ids[3] = b1; parent[3] = 0;
                            verify_ids[4] = b2; parent[4] = 3;
                            verify_ids[5] = c1; parent[5] = 0;
                            S = 6u; lin_d = 2;
                        } else {
                            // Classic 2-Branch [anchor, a1, a2, b1, b2] (B=5)
                            verify_ids[1] = a1; parent[1] = 0;
                            verify_ids[2] = a2; parent[2] = 1;
                            verify_ids[3] = b1; parent[3] = 0;
                            verify_ids[4] = b2; parent[4] = 3;
                            S = 5u; lin_d = 2;
                        }
                    }
                } else {
                    // Adaptive Bayes-optimal linear depth d in {2..6} (+ optional zero-cost alt leaf b1!)
                    int target_d = std::min(max_depth, 3);
                    if (wald_tree_ && c1_adapt_) {
                        target_d = best_lin_d;
                    } else if (c1_adapt_) {
                        if (p1 >= 0.91f && kv.accept_ema >= 0.72f)      target_d = std::min(max_depth + 2, 5);
                        else if (p1 >= 0.80f && kv.accept_ema >= 0.55f) target_d = std::min(max_depth + 1, 4);
                        else if (p1 < 0.45f && kv.accept_ema < 0.35f)   target_d = 2;
                        else                                             target_d = std::min(max_depth, 3);
                    }
                    int n_draft = std::max(1, std::min(target_d, 6));
                    verify_ids[1] = a1; parent[1] = 0;
                    if (n_draft > 1) {
                        ((int32_t*)s_mtp_draft_ids_.cpu_ptr)[0] = a1;
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        for (int k = 1; k < n_draft; ++k) {
                            uint64_t tok_addr = s_mtp_draft_ids_.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t);
                            encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, tok_addr, mp + (uint32_t)k, use_q4_head,
                                                s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t), true);
                        }
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                        std::memcpy(verify_ids + 2, (const int32_t*)s_mtp_draft_ids_.cpu_ptr + 1, (size_t)(n_draft - 1) * sizeof(int32_t));
                        for (int i = 2; i <= n_draft; ++i) parent[i] = (uint8_t)(i - 1);
                    }
                    S = (uint32_t)(n_draft + 1);
                    lin_d = n_draft;
                    // Zero-cost alt leaf b1 when moderately uncertain and room in B<=7!
                    bool add_leaf = wald_tree_
                        ? (best_lin_leaf && S <= 6u && b1 != a1)
                        : (c1_tree_ && S <= 5u && p1 < 0.85f && p2 >= 0.10f && b1 != a1);
                    if (add_leaf) {
                        verify_ids[S] = b1; parent[S] = 0;
                        S++;
                    }
                }
            } else {
                // Stochastic T > 0: Exact Zero-RSS GPU Batched Top-K (oMLX PR #6203) + Single-CB GPU Sampling + Caterpillar Tree!
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                if (kv.mtp_pend_cnt > 0u) { encode_mtp_kv_refresh(slot); kv.mtp_pend_cnt = 0u; }
                encode_mtp_one_step(slot, kv.mtp_h_save.gpu_addr, s_mtp_toks_.gpu_addr, mp, use_q4_head, s_mtp_draft_ids_.gpu_addr, false);
                if (c1_topk > 0u) encode_topk_dyn(s_logits_.gpu_addr, 1u, c1_topk);
                else              encode_filter_candidates(s_logits_.gpu_addr, 1u, cand_margin);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);

                SparseDist q0;
                build_dist_from_gpu(0u, kv.sp, q0);
                int32_t a1 = q0.sample(kv.rng);
                float p_a1 = q0.prob_of(a1);
                int32_t b1 = a1, c1 = a1, d1 = a1;
                float p_b1 = 0.0f, p_c1 = 0.0f, p_d1 = 0.0f;
                for (size_t idx = 0; idx < q0.ids.size(); ++idx) {
                    int32_t tid_c = q0.ids[idx];
                    if (tid_c == a1) continue;
                    if (b1 == a1)      { b1 = tid_c; p_b1 = q0.probs[idx]; }
                    else if (c1 == a1) { c1 = tid_c; p_c1 = q0.probs[idx]; }
                    else if (d1 == a1) { d1 = tid_c; p_d1 = q0.probs[idx]; break; }
                }
                node_q[1] = std::move(q0);

                if (c1_tree_ && p_a1 < 0.78f && p_b1 >= 0.11f && b1 != a1 && max_depth >= 2) {
                    if (p_a1 < 0.36f && p_c1 >= 0.08f && p_d1 >= 0.06f && c1 != b1 && d1 != c1) {
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a1;
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, s_mtp_toks_.gpu_addr, mp + 1u, use_q4_head, s_mtp_draft_ids_.gpu_addr, false);
                        if (c1_topk > 0u) encode_topk_dyn(s_logits_.gpu_addr, 1u, c1_topk);
                        else              encode_filter_candidates(s_logits_.gpu_addr, 1u, cand_margin);
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                        build_dist_from_gpu(0u, kv.sp, node_q[2]);
                        int32_t a2 = node_q[2].sample(kv.rng);
                        verify_ids[1] = a1; parent[1] = 0;
                        verify_ids[2] = a2; parent[2] = 1;
                        verify_ids[3] = b1; parent[3] = 0;
                        verify_ids[4] = c1; parent[4] = 0;
                        verify_ids[5] = d1; parent[5] = 0;
                        S = 6u; lin_d = 2;
                    } else {
                        std::memcpy(s_mtp_h_tmp_.cpu_ptr, s_mtp_h_out_.cpu_ptr, H_BYTES);
                        std::memcpy((uint8_t*)s_mtp_h_tmp_.cpu_ptr + H_BYTES, s_mtp_h_out_.cpu_ptr, H_BYTES);
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a1;
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[1] = b1;
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        encode_mtp_body(slot, s_mtp_h_tmp_.gpu_addr, s_mtp_toks_.gpu_addr, 2u, mp + 1u, 2u, 0x00000201u, 0u);
                        if (use_q4_head && w_.draft_head_q4.loaded) encode_q4_draft_head(s_mtp_h_out_.gpu_addr, s_logits_.gpu_addr, 2u);
                        else encode_bf16_linear(s_mtp_h_out_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, 2u, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                        mm_enc_barrier(ctx_);
                        if (c1_topk > 0u) encode_topk_dyn(s_logits_.gpu_addr, 2u, c1_topk);
                        else              encode_filter_candidates(s_logits_.gpu_addr, 2u, cand_margin);
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);

                        SparseDist qa2, qb2;
                        build_dist_from_gpu(0u, kv.sp, qa2);
                        int32_t a2 = qa2.sample(kv.rng);
                        float p_a2 = qa2.prob_of(a2);
                        build_dist_from_gpu(1u, kv.sp, qb2);
                        int32_t b2 = qb2.sample(kv.rng);

                        if (p_a1 < 0.50f && p_c1 >= 0.08f && c1 != a1 && c1 != b1) {
                            node_q[2] = std::move(qa2);
                            node_q[4] = std::move(qb2);
                            verify_ids[1] = a1; parent[1] = 0;
                            verify_ids[2] = a2; parent[2] = 1;
                            verify_ids[3] = b1; parent[3] = 0;
                            verify_ids[4] = b2; parent[4] = 3;
                            verify_ids[5] = c1; parent[5] = 0;
                            S = 6u; lin_d = 2;
                        } else if (p_a2 >= 0.68f && max_depth >= 3) {
                            ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = a2;
                            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                            encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, s_mtp_toks_.gpu_addr, mp + 2u, use_q4_head, s_mtp_draft_ids_.gpu_addr, false);
                            if (c1_topk > 0u) encode_topk_dyn(s_logits_.gpu_addr, 1u, c1_topk);
                            else              encode_filter_candidates(s_logits_.gpu_addr, 1u, cand_margin);
                            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                            build_dist_from_gpu(0u, kv.sp, node_q[3]);
                            int32_t a3 = node_q[3].sample(kv.rng);
                            node_q[2] = std::move(qa2);
                            node_q[5] = std::move(qb2);
                            verify_ids[1] = a1; parent[1] = 0;
                            verify_ids[2] = a2; parent[2] = 1;
                            verify_ids[3] = a3; parent[3] = 2;
                            verify_ids[4] = b1; parent[4] = 0;
                            verify_ids[5] = b2; parent[5] = 4;
                            S = 6u; lin_d = 3;
                            if (wald_tree_ && p_c1 >= 0.09f && c1 != a1 && c1 != b1) {
                                // B=7 Super-Caterpillar for T>0 (ZERO extra draft cost for c1!)
                                verify_ids[6] = c1; parent[6] = 0;
                                S = 7u;
                            }
                        } else {
                            node_q[2] = std::move(qa2);
                            node_q[4] = std::move(qb2);
                            verify_ids[1] = a1; parent[1] = 0;
                            verify_ids[2] = a2; parent[2] = 1;
                            verify_ids[3] = b1; parent[3] = 0;
                            verify_ids[4] = b2; parent[4] = 3;
                            S = 5u; lin_d = 2;
                        }
                    }
                } else {
                    int target_d = std::min(max_depth, 3);
                    if (wald_tree_ && c1_adapt_ && max_depth >= 2) {
                        static constexpr double DECAY[6] = {1.0, 1.0, 0.96, 0.90, 0.82, 0.72};
                        double a_cont = std::clamp((double)kv.accept_ema, 0.28, 0.96);
                        double best_r = -1.0;
                        int max_ld = std::min(max_depth + 3, 6);
                        for (int d = 2; d <= max_ld; ++d) {
                            double e = 1.0, chain = (double)p_a1;
                            for (int k = 0; k < d; ++k) {
                                e += chain;
                                chain *= std::min(0.97, a_cont * DECAY[std::min(k + 1, 5)]);
                            }
                            double t = (t_d1_ema_ + 0.08) * (double)d + t_ver_ema_[std::min((uint32_t)(d + 1), 7u)];
                            double r = e / t;
                            if (r > best_r) { best_r = r; target_d = d; }
                        }
                    } else if (c1_adapt_) {
                        if (p_a1 >= 0.90f && kv.accept_ema >= 0.68f)      target_d = std::min(max_depth + 2, 5);
                        else if (p_a1 >= 0.78f && kv.accept_ema >= 0.50f) target_d = std::min(max_depth + 1, 4);
                        else if (p_a1 < 0.35f && kv.accept_ema < 0.35f)   target_d = 2;
                        else                                              target_d = std::min(max_depth, 3);
                    }
                    verify_ids[1] = a1; parent[1] = 0;
                    S = 2u; lin_d = 1;
                    if (target_d > 1) {
                        // SINGLE-CB Exact GPU Stochastic Drafting for ALL T>0 (supports top_k, top_p, min_p — ZERO intermediate syncs!)
                        ((int32_t*)s_mtp_draft_ids_.cpu_ptr)[0] = a1;
                        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                        for (int k = 1; k < target_d; ++k) {
                            uint64_t prev_tok_a = s_mtp_draft_ids_.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t);
                            uint64_t cur_tok_a  = s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t);
                            encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, prev_tok_a, mp + (uint32_t)k, use_q4_head, cur_tok_a, false);
                            if (c1_topk > 0u) {
                                encode_topk_dyn_row(s_logits_.gpu_addr, (uint32_t)k, c1_topk);
                                mm_enc_barrier(ctx_);
                                encode_gpu_sample_topk((uint32_t)k, c1_topk, kv.sp.temperature, kv.sp.min_p, kv.sp.top_p, kv.rng.next_f32(), cur_tok_a);
                                mm_enc_barrier(ctx_);
                            } else {
                                encode_filter_candidates_row(s_logits_.gpu_addr, (uint32_t)k, cand_margin);
                                mm_enc_barrier(ctx_);
                                encode_gpu_sample_cand_r5((uint32_t)k, kv.sp.temperature, kv.sp.min_p, kv.sp.top_p, kv.rng.next_f32(), cur_tok_a);
                                mm_enc_barrier(ctx_);
                            }
                        }
                        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                        const int32_t* d_ids = (const int32_t*)s_mtp_draft_ids_.cpu_ptr;
                        const uint32_t* c_cnt = (const uint32_t*)s_cand_cnt_.cpu_ptr;
                        for (int k = 1; k < target_d; ++k) {
                            if (c1_topk == 0u && (c_cnt[k] == 0u || c_cnt[k] > 512u)) break;
                            build_dist_from_gpu((uint32_t)k, kv.sp, node_q[S]);
                            verify_ids[S] = d_ids[k]; parent[S] = (uint8_t)(S - 1u);
                            S++; lin_d++;
                        }
                    }
                    if (c1_tree_ && S <= 6u && p_a1 < 0.85f && p_b1 >= 0.10f && b1 != a1) {
                        verify_ids[S] = b1; parent[S] = 0;
                        S++;
                    }
                }
            }
            mtp_stats_.draft_ms += (now_s() - t_d0) * 1000.0;
        }

        // Pack general tree topology (0 if linear -> zero overhead!)
        uint32_t gdp_par = 0u, mask_lo = 0u, mask_hi = 0u;
        if (S <= 8u) pack_tree_topology(parent, S, gdp_par, mask_lo, mask_hi);
        uint32_t tree_n = (gdp_par != 0u) ? S : 0u;

        // Long Escalating PLD (S >= ring_slots): zero-extra-KV-RAM global GDP backup + in-place fast scan!
        // Full accept -> ZERO replay! Partial reject -> restore backup & replay only keep_m accepted tokens!
        const bool long_pld = (used_pld && S >= (uint32_t)kv.gdp[0].ring_slots);
        if (long_pld || used_pld) wait_pending_dma_cpu();
        if (long_pld) {
            uint8_t* cbak = (uint8_t*)s_gdp_pld_conv_bak_.cpu_ptr;
            uint8_t* sbak = (uint8_t*)s_gdp_pld_st_bak_.cpu_ptr;
            for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
                std::memcpy(cbak + (size_t)i * GdpLayerState::CONV_ONE,  kv.gdp[i].conv_ptr(kv.gdp[i].cur),  GdpLayerState::CONV_ONE);
                std::memcpy(sbak + (size_t)i * GdpLayerState::STATE_ONE, kv.gdp[i].state_ptr(kv.gdp[i].cur), GdpLayerState::STATE_ONE);
            }
        }

        uint32_t old_seq = kv.seq_len;
        double t_v0 = now_s();
        forward_tokens_slot(slot, verify_ids, S, true, true, !long_pld, gdp_par, tree_n, mask_lo, mask_hi,
                            !is_greedy && c1_topk == 0u, cand_margin, 0u, false, c1_topk);
        double ms_v = (now_s() - t_v0) * 1000.0;
        mtp_stats_.verify_ms += ms_v;
        if (S >= 2u && S <= 7u && mtp_stats_.cycles >= 6u && ms_v > 8.0 && ms_v < 30.0) {
            t_ver_ema_[S] = 0.90 * t_ver_ema_[S] + 0.10 * ms_v;
        }

        // Walk general tree from root=0 to extract exact winning path!
        uint32_t win_path[129];
        win_path[0] = 0u;
        int n_acc = 0;
        int32_t bonus = 0;

        if (is_greedy) {
            const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
            uint32_t cur_node = 0u;
            while (true) {
                int32_t pred = tgt[cur_node];
                uint32_t match_child = 0u;
                for (uint32_t c = cur_node + 1u; c < S; ++c) {
                    if (parent[c] == cur_node && verify_ids[c] == pred) { match_child = c; break; }
                }
                if (match_child != 0u) {
                    emitted_out.push_back(pred);
                    kv.pld.push(pred);
                    n_acc++;
                    win_path[n_acc] = match_child;
                    cur_node = match_child;
                } else {
                    bonus = pred;
                    break;
                }
            }
        } else {
            // Exact Multi-Candidate Sequential Leviathan-Chen Tree Verification (100% mathematically lossless!)
            SparseDist p_dist;
            uint32_t cur_node = 0u;
            while (true) {
                // Find primary child of cur_node (the first child in tree order — sampled from node_q[child]!)
                uint32_t prim_child = 0u;
                for (uint32_t c = cur_node + 1u; c < S; ++c) {
                    if (parent[c] == cur_node) { prim_child = c; break; }
                }
                build_dist_from_gpu(cur_node, kv.sp, p_dist);
                if (prim_child == 0u) {
                    bonus = p_dist.sample(kv.rng);
                    break;
                }
                int32_t x = verify_ids[prim_child];
                float px = p_dist.prob_of(x);
                float qx = node_q[prim_child].prob_of(x);
                float alpha = (qx > 0.0f) ? std::min(1.0f, px / qx) : ((px > 0.0f) ? 1.0f : 0.0f);
                if (kv.rng.next_f32() < alpha) {
                    emitted_out.push_back(x);
                    kv.pld.push(x);
                    n_acc++;
                    win_path[n_acc] = prim_child;
                    cur_node = prim_child;
                } else {
                    int32_t res_tok = sample_residual(p_dist, node_q[prim_child], kv.rng);
                    // Check if exact residual sample matches ANY sibling branch of cur_node!
                    uint32_t alt_child = 0u;
                    for (uint32_t c = prim_child + 1u; c < S; ++c) {
                        if (parent[c] == cur_node && verify_ids[c] == res_tok) { alt_child = c; break; }
                    }
                    if (alt_child != 0u) {
                        emitted_out.push_back(res_tok);
                        kv.pld.push(res_tok);
                        n_acc++;
                        win_path[n_acc] = alt_child;
                        cur_node = alt_child;
                        // Continue verifying children of alt_child (exact!)
                    } else {
                        bonus = res_tok;
                        break;
                    }
                }
            }
        }

        emitted_out.push_back(bonus);
        uint32_t keep_m = (uint32_t)(n_acc + 1);
        kv.seq_len = old_seq + keep_m;

        // Compact DSA KV+idx rows along winning tree path whenever win_path[j] != j (< 28 KB!)
        for (int j = 1; j <= n_acc; ++j) {
            uint32_t src_rel = win_path[j];
            if (src_rel != (uint32_t)j) {
                for (uint32_t di = 0; di < NemoChonkConfig::NUM_DSA_LAYERS; ++di) {
                    auto& d = kv.dsa[di];
                    std::memcpy((uint8_t*)d.k_cache.cpu_ptr     + (size_t)(old_seq + (uint32_t)j) * NemoChonkConfig::DSA_HD * 2ull,
                                (uint8_t*)d.k_cache.cpu_ptr     + (size_t)(old_seq + src_rel)     * NemoChonkConfig::DSA_HD * 2ull, NemoChonkConfig::DSA_HD * 2ull);
                    std::memcpy((uint8_t*)d.v_cache.cpu_ptr     + (size_t)(old_seq + (uint32_t)j) * NemoChonkConfig::DSA_HD * 2ull,
                                (uint8_t*)d.v_cache.cpu_ptr     + (size_t)(old_seq + src_rel)     * NemoChonkConfig::DSA_HD * 2ull, NemoChonkConfig::DSA_HD * 2ull);
                    std::memcpy((uint8_t*)d.idx_k_cache.cpu_ptr + (size_t)(old_seq + (uint32_t)j) * NemoChonkConfig::IDX_HD * 2ull,
                                (uint8_t*)d.idx_k_cache.cpu_ptr + (size_t)(old_seq + src_rel)     * NemoChonkConfig::IDX_HD * 2ull, NemoChonkConfig::IDX_HD * 2ull);
                }
            }
        }

        // Queue exact target hidden states along winning path for 0.07 ms MTP DSA KV refresh!
        if (!used_pld) {
            float rate = (float)n_acc / (float)std::max(1, lin_d);
            kv.accept_ema = 0.75f * kv.accept_ema + 0.25f * std::min(1.0f, rate);
            if (n_acc > 0) {
                kv.mtp_pend_start = kv.mtp_pos + 1u;
                kv.mtp_pend_cnt = (uint32_t)n_acc;
                int32_t* pids = (int32_t*)kv.mtp_pend_id.cpu_ptr;
                for (int j = 0; j < n_acc; ++j) {
                    pids[j] = verify_ids[win_path[j + 1]];
                    std::memcpy((uint8_t*)kv.mtp_pend_h.cpu_ptr + (size_t)j * H_BYTES,
                                (const uint8_t*)s_final_h_.cpu_ptr + (size_t)win_path[j] * H_BYTES, H_BYTES);
                }
            } else {
                kv.mtp_pend_cnt = 0u;
            }
            kv.mtp_pos += keep_m;
        } else {
            if (kv.mtp_pend_cnt + keep_m > kv.mtp_pend_cap) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                encode_mtp_kv_refresh(slot);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                kv.mtp_pend_cnt = 0u;
            }
            if (kv.mtp_pend_cnt == 0u) kv.mtp_pend_start = kv.mtp_pos;
            uint32_t off = kv.mtp_pend_cnt;
            int32_t* pids = (int32_t*)kv.mtp_pend_id.cpu_ptr;
            uint8_t* ph   = (uint8_t*)kv.mtp_pend_h.cpu_ptr;
            pids[off] = anchor;
            std::memcpy(ph + (size_t)off * H_BYTES, kv.mtp_h_save.cpu_ptr, H_BYTES);
            for (int j = 0; j < n_acc; ++j) pids[off + 1u + (uint32_t)j] = verify_ids[win_path[j + 1]];
            if (n_acc > 0) {
                std::memcpy(ph + (size_t)(off + 1u) * H_BYTES, s_final_h_.cpu_ptr, (size_t)n_acc * H_BYTES);
            }
            kv.mtp_pend_cnt += keep_m;
            kv.mtp_pos += keep_m;
            kv.pld.note_result(n_acc, lin_d);
        }

        uint32_t last_node = win_path[n_acc];
        std::memcpy(kv.mtp_h_save.cpu_ptr, (const uint8_t*)s_final_h_.cpu_ptr + (size_t)last_node * H_BYTES, H_BYTES);

        if (long_pld) {
            if (n_acc < lin_d) {
                // Partial rejection on long PLD: restore pre-verify GDP state & replay ONLY keep_m accepted tokens!
                const uint8_t* cbak = (const uint8_t*)s_gdp_pld_conv_bak_.cpu_ptr;
                const uint8_t* sbak = (const uint8_t*)s_gdp_pld_st_bak_.cpu_ptr;
                for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
                    std::memcpy(kv.gdp[i].conv_ptr(kv.gdp[i].cur),  cbak + (size_t)i * GdpLayerState::CONV_ONE,  GdpLayerState::CONV_ONE);
                    std::memcpy(kv.gdp[i].state_ptr(kv.gdp[i].cur), sbak + (size_t)i * GdpLayerState::STATE_ONE, GdpLayerState::STATE_ONE);
                }
                kv.seq_len = old_seq;
                forward_tokens_slot(slot, verify_ids, keep_m, false, false, false);
            }
            // If n_acc == lin_d (full accept!), forward_tokens_slot already left GDP cur & kv.seq_len 100% exact -> ZERO replay!
        } else {
            // Zero-Replay O(1) GDP ring pointer commit for ANY winning tree branch!
            int ring_adv = (int)(last_node + 1u);
            for (uint32_t i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
                kv.gdp[i].cur = (kv.gdp[i].cur + ring_adv) % kv.gdp[i].ring_slots;
            }
        }
        kv.pending_gdp_replay = 0u;

        mtp_stats_.cycles++;
        mtp_stats_.proposed += (uint64_t)lin_d;
        mtp_stats_.accepted += (uint64_t)n_acc;
        mtp_stats_.emitted  += keep_m;
        return bonus;
    }

    // ---- Multi-Slot `c2..c8` Pure Batched AR (K=0, B=n_slots) ----
    void step_batch_ar(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                       int32_t* out_tok0, int32_t* out_cnt) {
        if (n_slots == 0u) return;
        wait_pending_dma_gpu();
        bool all_greedy = true;
        uint32_t bat_topk = 0u;
        bool all_have_topk = true;
        float max_margin = 0.5f;
        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& sp = kv_[slots[i]].sp;
            if (sp.temperature > 1e-6f) {
                all_greedy = false;
                max_margin = std::max(max_margin, sample_margin(sp));
                if (sp.top_k >= 1 && sp.top_k <= 64) bat_topk = std::max(bat_topk, (uint32_t)sp.top_k);
                else all_have_topk = false;
            }
        }
        if (all_greedy || !all_have_topk) bat_topk = 0u;
        forward_batch_slots(slots, n_slots, anchors, 1u, false, !all_greedy && bat_topk == 0u, max_margin, bat_topk);
        const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            int32_t tok;
            if (kv.sp.temperature <= 1e-6f) {
                tok = (all_greedy || bat_topk > 0u) ? tgt[i] : 0;
                if (!all_greedy && bat_topk == 0u) {
                    SparseDist p_dist;
                    build_dist_from_gpu(i, kv.sp, p_dist);
                    tok = p_dist.ids[0];
                }
            } else {
                SparseDist p_dist;
                build_dist_from_gpu(i, kv.sp, p_dist);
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

    // ---- Move 37 Multi-Stream Ragged R* c2..c8 MTP (per-slot k_i in {1..3}, bit-exact T=0 & Zero-RSS GPU Top-K T>0!) ----
    void step_batch_mtp_ragged(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                               bool use_q4_head, int32_t* out_toks_flat, int32_t* out_cnt) {
        if (n_slots == 0u) return;
        wait_pending_dma_cpu();
        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& kv = kv_[slots[i]];
            if (kv.seq_len + 2u > kv.max_ctx) {
                int32_t t0[MAX_SLOTS];
                step_batch_ar(slots, anchors, n_slots, t0, out_cnt);
                for (uint32_t j = 0; j < n_slots; ++j) out_toks_flat[j * 8u] = t0[j];
                return;
            }
        }
        const size_t H_BYTES = (size_t)NemoChonkConfig::H * 2ull;
        bool all_greedy = true;
        uint32_t bat_topk = 0u;
        bool all_have_topk = true;
        float max_margin = 0.5f;
        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& kv = kv_[slots[i]];
            if (kv.sp.temperature > 1e-6f) {
                all_greedy = false;
                max_margin = std::max(max_margin, sample_margin(kv.sp));
                if (kv.sp.top_k >= 1 && kv.sp.top_k <= 64) bat_topk = std::max(bat_topk, (uint32_t)kv.sp.top_k);
                else all_have_topk = false;
            }
        }
        if (all_greedy || !all_have_topk) bat_topk = 0u;

        int32_t draft_toks[MAX_SLOTS][4];
        SparseDist q_dists[MAX_SLOTS][4];
        int slot_k[MAX_SLOTS];
        float p1_arr[MAX_SLOTS], p2_arr[MAX_SLOTS];
        for (uint32_t i = 0; i < n_slots; ++i) { slot_k[i] = 1; p1_arr[i] = 0.0f; p2_arr[i] = 0.0f; }

        double t_d0 = now_s();
        // Step 0: Batched MTP draft for ALL active slots + GPU confidence / Top-K / candidate extraction!
        for (uint32_t i = 0; i < n_slots; ++i) {
            ((int32_t*)s_mtp_toks_.cpu_ptr)[i] = anchors[i];
            std::memcpy((uint8_t*)s_final_h_.cpu_ptr + (size_t)i * H_BYTES, kv_[slots[i]].mtp_h_save.cpu_ptr, H_BYTES);
        }
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (use_bat_mtp_ref_ && n_slots >= 2u) {
            encode_mtp_kv_refresh_batch(slots, n_slots);
        } else {
            if (use_bat_mtp_ref_ && n_slots >= 2u) {
                encode_mtp_kv_refresh_batch(slots, n_slots);
            } else {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    if (kv_[slots[i]].mtp_pend_cnt > 0u) {
                        encode_mtp_kv_refresh(slots[i]);
                        kv_[slots[i]].mtp_pend_cnt = 0u;
                    }
                }
            }
        }
        encode_mtp_batch_step(slots, n_slots, s_final_h_.gpu_addr, s_mtp_toks_.gpu_addr, 0u,
                              use_q4_head, s_mtp_draft_ids_.gpu_addr, false);
        if (all_greedy) {
            encode_top2_conf(s_logits_.gpu_addr, s_top2_out_.gpu_addr, n_slots);
        } else if (bat_topk > 0u) {
            encode_topk_dyn(s_logits_.gpu_addr, n_slots, bat_topk);
        } else {
            encode_filter_candidates(s_logits_.gpu_addr, n_slots, max_margin);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        // Save step-0 hidden states per slot in s_mtp_h_tmp_
        std::memcpy(s_mtp_h_tmp_.cpu_ptr, s_mtp_h_out_.cpu_ptr, (size_t)n_slots * H_BYTES);

        uint32_t sub1_idx[MAX_SLOTS], sub1_slots[MAX_SLOTS], n1 = 0u;
        if (!all_greedy && use_par_sample_r10_ && n_slots >= 8u) {
            const uint32_t nw = std::min<uint32_t>(8u, n_slots);
            auto* q_p = &q_dists[0][0];
            auto* d_p = &draft_toks[0][0];
            float* p1_p = p1_arr;
            dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
                std::vector<std::pair<float, int32_t>> lscratch;
                lscratch.reserve(512);
                for (uint32_t i = (uint32_t)wid; i < n_slots; i += nw) {
                    auto& kv = kv_[slots[i]];
                    SparseDist& qd = q_p[i * 4u + 0u];
                    build_dist_from_gpu_ts(i, kv.sp, qd, lscratch);
                    if (kv.sp.temperature <= 1e-6f) {
                        d_p[i * 4u + 0u] = qd.ids[0];
                        p1_p[i] = 0.85f;
                    } else {
                        int32_t dt = qd.sample(kv.rng);
                        d_p[i * 4u + 0u] = dt;
                        p1_p[i] = qd.prob_of(dt);
                    }
                }
            });
        } else {
            for (uint32_t i = 0; i < n_slots; ++i) {
                auto& kv = kv_[slots[i]];
                if (all_greedy) {
                    const Top2ConfHost t = ((const Top2ConfHost*)s_top2_out_.cpu_ptr)[i];
                    draft_toks[i][0] = t.id1;
                    p1_arr[i] = t.p1;
                } else if (kv.sp.temperature <= 1e-6f) {
                    build_dist_from_gpu(i, kv.sp, q_dists[i][0]);
                    draft_toks[i][0] = q_dists[i][0].ids[0];
                    p1_arr[i] = 0.85f;
                } else {
                    build_dist_from_gpu(i, kv.sp, q_dists[i][0]);
                    int32_t dt = q_dists[i][0].sample(kv.rng);
                    draft_toks[i][0] = dt;
                    p1_arr[i] = q_dists[i][0].prob_of(dt);
                }
            }
        }
        // Measure true per-step draft cost on Step 1 (excludes Step 0's one-time mtp_kv_refresh!)
        double t_s1_0 = 0.0;

        // Move 37 R6 Heterogeneous Per-Stream Marginal-Gain Bayes Packing (HETERO_BATCH=1)
        // vs R5 Fixed-Threshold Fallback (HETERO_BATCH=0 for A/B control!)
        auto est_ver_ms = [&](uint32_t b) -> double {
            return t_ver_bt_ema_[std::min(b, MAX_VERIFY_B)];
        };
        auto eff_acc_p = [&](uint32_t oi, float raw_p) -> double {
            const auto& kv = kv_[slots[oi]];
            double cal = std::clamp((double)kv.accept_ema / 0.72, 0.55, 1.15);
            if (kv.sp.temperature <= 1e-6f) {
                return std::clamp((double)raw_p * cal, 0.05, 0.98);
            }
            // Leviathan-Chen E[min(1, p/q)] >> q(x); map sampled prob q(x) -> expected acceptance!
            double lc = 0.42 + 0.56 * (double)raw_p;
            return std::clamp(lc * cal, 0.15, 0.96);
        };

        uint32_t auto_btot = hetero_batch_
            ? ((n_slots <= 4u && all_greedy) ? 12u : std::min(MAX_VERIFY_B, 4u * n_slots))
            : ((n_slots <= 4u) ? 12u : std::min(MAX_VERIFY_B, 3u * n_slots));
        uint32_t max_btot = (batch_budget_ > 0u) ? batch_budget_ : auto_btot;
        uint32_t cur_btot = 2u * n_slots;
        double e_tot_cur = 0.0;
        double g1_arr[MAX_SLOTS];
        for (uint32_t i = 0; i < n_slots; ++i) {
            g1_arr[i] = eff_acc_p(i, p1_arr[i]);
            e_tot_cur += 1.0 + g1_arr[i];
        }
        double t_cur = t_bdraft_ema_ + est_ver_ms(cur_btot);

        if (hetero_batch_) {
            double pred_g2[MAX_SLOTS];
            uint32_t order[MAX_SLOTS];
            for (uint32_t i = 0; i < n_slots; ++i) {
                order[i] = i;
                double cont = std::clamp((double)kv_[slots[i]].accept_ema, 0.30, 0.92);
                pred_g2[i] = g1_arr[i] * cont;
            }
            std::sort(order, order + n_slots, [&](uint32_t a, uint32_t b) { return pred_g2[a] > pred_g2[b]; });
            uint32_t best_n1 = 0u;
            double best_rate = e_tot_cur / t_cur;
            double acc_e = e_tot_cur;
            uint32_t acc_b = cur_btot;
            for (uint32_t k = 0; k < n_slots && acc_b < max_btot; ++k) {
                uint32_t oi = order[k];
                if (pred_g2[oi] < 0.18) break;
                acc_e += pred_g2[oi];
                acc_b += 1u;
                double draft_s1_cost = t_bdraft_ema_ * (0.55 + 0.45 * (double)(k + 1u) / (double)n_slots);
                double cand_t = t_bdraft_ema_ + draft_s1_cost + est_ver_ms(acc_b);
                double cand_rate = acc_e / cand_t;
                if (cand_rate > best_rate) {
                    best_rate = cand_rate;
                    best_n1 = k + 1u;
                }
            }
            for (uint32_t k = 0; k < best_n1; ++k) {
                uint32_t oi = order[k];
                if (kv_[slots[oi]].seq_len + 3u > kv_[slots[oi]].max_ctx) continue;
                sub1_idx[n1] = oi;
                sub1_slots[n1] = slots[oi];
                n1++;
            }
        } else {
            uint32_t rem_budget = (max_btot > 2u * n_slots) ? (max_btot - 2u * n_slots) : 0u;
            uint32_t order[MAX_SLOTS];
            for (uint32_t i = 0; i < n_slots; ++i) order[i] = i;
            std::sort(order, order + n_slots, [&](uint32_t a, uint32_t b) { return p1_arr[a] > p1_arr[b]; });
            float th1 = all_greedy ? 0.60f : 0.28f;
            for (uint32_t idx = 0; idx < n_slots && rem_budget > 0u; ++idx) {
                uint32_t i = order[idx];
                if (kv_[slots[i]].seq_len + 3u > kv_[slots[i]].max_ctx) continue;
                if (p1_arr[i] >= th1 && kv_[slots[i]].accept_ema >= 0.25f) {
                    sub1_idx[n1] = i;
                    sub1_slots[n1] = slots[i];
                    n1++;
                    rem_budget--;
                }
            }
        }

        // Step 1: ONLY confident slots within marginal-gain / budget packing continue to k_i >= 2!
        uint32_t sub2_idx[MAX_SLOTS], sub2_slots[MAX_SLOTS], n2 = 0u;
        if (n1 > 0u) {
            t_s1_0 = now_s();
            for (uint32_t j = 0; j < n1; ++j) {
                uint32_t oi = sub1_idx[j];
                ((int32_t*)s_mtp_toks_.cpu_ptr)[j] = draft_toks[oi][0];
                std::memcpy((uint8_t*)s_final_h_.cpu_ptr + (size_t)j * H_BYTES,
                            (const uint8_t*)s_mtp_h_tmp_.cpu_ptr + (size_t)oi * H_BYTES, H_BYTES);
            }
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_mtp_batch_step(sub1_slots, n1, s_final_h_.gpu_addr, s_mtp_toks_.gpu_addr, 1u,
                                  use_q4_head, s_mtp_draft_ids_.gpu_addr, false);
            if (all_greedy) {
                encode_top2_conf(s_logits_.gpu_addr, s_top2_out_.gpu_addr, n1);
            } else if (bat_topk > 0u) {
                encode_topk_dyn(s_logits_.gpu_addr, n1, bat_topk);
            } else {
                encode_filter_candidates(s_logits_.gpu_addr, n1, max_margin);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            if (!all_greedy && use_par_sample_r10_ && n1 >= 8u) {
                const uint32_t nw = std::min<uint32_t>(8u, n1);
                const uint32_t* s1_p = sub1_idx;
                auto* q_p = &q_dists[0][0];
                auto* d_p = &draft_toks[0][0];
                float* p2_p = p2_arr;
                dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
                    std::vector<std::pair<float, int32_t>> lscratch;
                    lscratch.reserve(512);
                    for (uint32_t j = (uint32_t)wid; j < n1; j += nw) {
                        uint32_t oi = s1_p[j];
                        auto& kv = kv_[slots[oi]];
                        std::memcpy((uint8_t*)s_mtp_h_tmp_.cpu_ptr + (size_t)oi * H_BYTES,
                                    (const uint8_t*)s_mtp_h_out_.cpu_ptr + (size_t)j * H_BYTES, H_BYTES);
                        SparseDist& qd = q_p[oi * 4u + 1u];
                        build_dist_from_gpu_ts(j, kv.sp, qd, lscratch);
                        if (kv.sp.temperature <= 1e-6f) {
                            d_p[oi * 4u + 1u] = qd.ids[0];
                            p2_p[oi] = 0.80f;
                        } else {
                            int32_t dt = qd.sample(kv.rng);
                            d_p[oi * 4u + 1u] = dt;
                            p2_p[oi] = qd.prob_of(dt);
                        }
                    }
                });
                for (uint32_t j = 0; j < n1; ++j) {
                    uint32_t oi = sub1_idx[j];
                    slot_k[oi] = 2;
                    e_tot_cur += g1_arr[oi] * eff_acc_p(oi, p2_arr[oi]);
                    cur_btot += 1u;
                }
            } else {
                for (uint32_t j = 0; j < n1; ++j) {
                    uint32_t oi = sub1_idx[j];
                    auto& kv = kv_[slots[oi]];
                    std::memcpy((uint8_t*)s_mtp_h_tmp_.cpu_ptr + (size_t)oi * H_BYTES,
                                (const uint8_t*)s_mtp_h_out_.cpu_ptr + (size_t)j * H_BYTES, H_BYTES);
                    if (all_greedy) {
                        const Top2ConfHost t = ((const Top2ConfHost*)s_top2_out_.cpu_ptr)[j];
                        draft_toks[oi][1] = t.id1;
                        p2_arr[oi] = t.p1;
                    } else if (kv.sp.temperature <= 1e-6f) {
                        build_dist_from_gpu(j, kv.sp, q_dists[oi][1]);
                        draft_toks[oi][1] = q_dists[oi][1].ids[0];
                        p2_arr[oi] = 0.80f;
                    } else {
                        build_dist_from_gpu(j, kv.sp, q_dists[oi][1]);
                        int32_t dt = q_dists[oi][1].sample(kv.rng);
                        draft_toks[oi][1] = dt;
                        p2_arr[oi] = q_dists[oi][1].prob_of(dt);
                    }
                    slot_k[oi] = 2;
                    e_tot_cur += g1_arr[oi] * eff_acc_p(oi, p2_arr[oi]);
                    cur_btot += 1u;
                }
            }

            if (batch_cycles_ >= 2 && n1 >= 2u) {
                double ms_s1 = (now_s() - t_s1_0) * 1000.0;
                double norm_d = ms_s1 / (0.55 + 0.45 * (double)n1 / (double)n_slots);
                if (norm_d > 0.3 && norm_d < 10.0) {
                    t_bdraft_ema_ = 0.85 * t_bdraft_ema_ + 0.15 * norm_d;
                }
            }
            if (hetero_batch_) {
                double pred_g3[MAX_SLOTS];
                uint32_t order2[MAX_SLOTS];
                for (uint32_t j = 0; j < n1; ++j) {
                    uint32_t oi = sub1_idx[j];
                    order2[j] = oi;
                    double cont = std::clamp((double)kv_[slots[oi]].accept_ema * 0.92, 0.25, 0.90);
                    pred_g3[j] = g1_arr[oi] * eff_acc_p(oi, p2_arr[oi]) * cont;
                }
                uint32_t perm[MAX_SLOTS];
                for (uint32_t j = 0; j < n1; ++j) perm[j] = j;
                std::sort(perm, perm + n1, [&](uint32_t a, uint32_t b) { return pred_g3[a] > pred_g3[b]; });
                double draft_s1_done = t_bdraft_ema_ * (0.55 + 0.45 * (double)n1 / (double)n_slots);
                double base_t = t_bdraft_ema_ + draft_s1_done + est_ver_ms(cur_btot);
                double best_rate = e_tot_cur / base_t;
                uint32_t best_n2 = 0u;
                double acc_e = e_tot_cur;
                uint32_t acc_b = cur_btot;
                for (uint32_t k = 0; k < n1 && acc_b < max_btot; ++k) {
                    uint32_t pj = perm[k];
                    if (pred_g3[pj] < 0.20) break;
                    acc_e += pred_g3[pj];
                    acc_b += 1u;
                    double draft_s2_cost = t_bdraft_ema_ * (0.55 + 0.45 * (double)(k + 1u) / (double)n_slots);
                    double cand_t = t_bdraft_ema_ + draft_s1_done + draft_s2_cost + est_ver_ms(acc_b);
                    double cand_rate = acc_e / cand_t;
                    if (cand_rate > best_rate) {
                        best_rate = cand_rate;
                        best_n2 = k + 1u;
                    }
                }
                for (uint32_t k = 0; k < best_n2; ++k) {
                    uint32_t oi = order2[perm[k]];
                    if (kv_[slots[oi]].seq_len + 4u > kv_[slots[oi]].max_ctx) continue;
                    sub2_idx[n2] = oi;
                    sub2_slots[n2] = slots[oi];
                    n2++;
                }
            } else {
                uint32_t rem_budget = (max_btot > cur_btot) ? (max_btot - cur_btot) : 0u;
                for (uint32_t j = 0; j < n1; ++j) {
                    uint32_t oi = sub1_idx[j];
                    auto& kv = kv_[slots[oi]];
                    if (kv.seq_len + 4u > kv.max_ctx) continue;
                    float th2 = all_greedy ? 0.56f : 0.40f;
                    if (rem_budget > 0u && p1_arr[oi] * p2_arr[oi] >= th2 && kv.accept_ema >= 0.40f) {
                        sub2_idx[n2] = oi;
                        sub2_slots[n2] = slots[oi];
                        n2++;
                        rem_budget--;
                    }
                }
            }
        }

        // Step 2: High-confidence slots continue to k_i == 3!
        if (n2 > 0u) {
            for (uint32_t j = 0; j < n2; ++j) {
                uint32_t oi = sub2_idx[j];
                ((int32_t*)s_mtp_toks_.cpu_ptr)[j] = draft_toks[oi][1];
                std::memcpy((uint8_t*)s_final_h_.cpu_ptr + (size_t)j * H_BYTES,
                            (const uint8_t*)s_mtp_h_tmp_.cpu_ptr + (size_t)oi * H_BYTES, H_BYTES);
            }
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_mtp_batch_step(sub2_slots, n2, s_final_h_.gpu_addr, s_mtp_toks_.gpu_addr, 2u,
                                  use_q4_head, s_mtp_draft_ids_.gpu_addr, all_greedy);
            if (!all_greedy) {
                if (bat_topk > 0u) encode_topk_dyn(s_logits_.gpu_addr, n2, bat_topk);
                else               encode_filter_candidates(s_logits_.gpu_addr, n2, max_margin);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            if (!all_greedy && use_par_sample_r10_ && n2 >= 8u) {
                const uint32_t nw = std::min<uint32_t>(8u, n2);
                const uint32_t* s2_p = sub2_idx;
                auto* q_p = &q_dists[0][0];
                auto* d_p = &draft_toks[0][0];
                int* sk_p = slot_k;
                dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
                    std::vector<std::pair<float, int32_t>> lscratch;
                    lscratch.reserve(512);
                    for (uint32_t j = (uint32_t)wid; j < n2; j += nw) {
                        uint32_t oi = s2_p[j];
                        auto& kv = kv_[slots[oi]];
                        SparseDist& qd = q_p[oi * 4u + 2u];
                        build_dist_from_gpu_ts(j, kv.sp, qd, lscratch);
                        d_p[oi * 4u + 2u] = (kv.sp.temperature <= 1e-6f) ? qd.ids[0] : qd.sample(kv.rng);
                        sk_p[oi] = 3;
                    }
                });
            } else {
                for (uint32_t j = 0; j < n2; ++j) {
                    uint32_t oi = sub2_idx[j];
                    auto& kv = kv_[slots[oi]];
                    if (all_greedy) {
                        draft_toks[oi][2] = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[j];
                    } else if (kv.sp.temperature <= 1e-6f) {
                        build_dist_from_gpu(j, kv.sp, q_dists[oi][2]);
                        draft_toks[oi][2] = q_dists[oi][2].ids[0];
                    } else {
                        build_dist_from_gpu(j, kv.sp, q_dists[oi][2]);
                        draft_toks[oi][2] = q_dists[oi][2].sample(kv.rng);
                    }
                    slot_k[oi] = 3;
                }
            }
        }
        mtp_stats_.draft_ms += (now_s() - t_d0) * 1000.0;

        // Pack ragged verification batch (B_tot = sum(1 + slot_k[i]) <= 32!)
        int32_t verify_ids[MAX_SLOTS * 5u];
        uint32_t row_offs[MAX_SLOTS], row_lens[MAX_SLOTS];
        uint32_t B_tot = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) {
            row_offs[i] = B_tot;
            row_lens[i] = (uint32_t)(1 + slot_k[i]);
            verify_ids[B_tot++] = anchors[i];
            for (int d = 0; d < slot_k[i]; ++d) verify_ids[B_tot++] = draft_toks[i][d];
        }

        double t_v0 = now_s();
        forward_batch_slots_ragged(slots, n_slots, verify_ids, row_offs, row_lens, B_tot, true,
                                   !all_greedy && bat_topk == 0u, max_margin, bat_topk);
        double ver_ms_b = (now_s() - t_v0) * 1000.0;
        mtp_stats_.verify_ms += ver_ms_b;
        batch_cycles_++;
        if (batch_cycles_ >= 2 && B_tot <= MAX_VERIFY_B && ver_ms_b > 5.0 && ver_ms_b < 120.0) {
            t_ver_bt_ema_[B_tot] = 0.85 * t_ver_bt_ema_[B_tot] + 0.15 * ver_ms_b;
        }

        const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
        auto finish_one_slot = [&](uint32_t i, std::vector<std::pair<float, int32_t>>& lscratch, uint32_t& out_acc) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            uint32_t row_base = row_offs[i];
            int K_i = slot_k[i];
            int32_t* dst = out_toks_flat + i * 8u;
            int n_acc = 0;
            int32_t bonus = 0;
            if (kv.sp.temperature <= 1e-6f) {
                for (int d = 0; d < K_i; ++d) {
                    int32_t pred = (all_greedy || bat_topk > 0u) ? tgt[row_base + (uint32_t)d] : 0;
                    if (!all_greedy && bat_topk == 0u) {
                        SparseDist pd; build_dist_from_gpu_ts(row_base + (uint32_t)d, kv.sp, pd, lscratch);
                        pred = pd.ids[0];
                    }
                    if (pred == draft_toks[i][d]) dst[n_acc++] = draft_toks[i][d];
                    else break;
                }
                if (all_greedy || bat_topk > 0u) bonus = tgt[row_base + (uint32_t)n_acc];
                else { SparseDist pd; build_dist_from_gpu_ts(row_base + (uint32_t)n_acc, kv.sp, pd, lscratch); bonus = pd.ids[0]; }
            } else {
                SparseDist p_dist;
                bool rejected = false;
                for (int d = 0; d < K_i; ++d) {
                    build_dist_from_gpu_ts(row_base + (uint32_t)d, kv.sp, p_dist, lscratch);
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
                    build_dist_from_gpu_ts(row_base + (uint32_t)K_i, kv.sp, p_dist, lscratch);
                    bonus = p_dist.sample(kv.rng);
                }
            }
            dst[n_acc] = bonus;
            uint32_t keep_m = (uint32_t)(n_acc + 1);
            out_cnt[i] = (int32_t)keep_m;
            kv.seq_len += keep_m;

            float rate = (float)n_acc / (float)K_i;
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
                kv.gdp[l].cur = (kv.gdp[l].cur + (int)keep_m) % kv.gdp[l].ring_slots;
            }
            kv.pending_gdp_replay = 0u;
            out_acc = (uint32_t)n_acc;
        };
        if (!all_greedy && use_par_sample_r10_ && n_slots >= 8u) {
            uint32_t acc_arr[MAX_SLOTS];
            uint32_t* acc_p = acc_arr;
            auto* fn_p = &finish_one_slot;
            const uint32_t nw = std::min<uint32_t>(8u, n_slots);
            dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
                std::vector<std::pair<float, int32_t>> lscratch;
                lscratch.reserve(512);
                for (uint32_t i = (uint32_t)wid; i < n_slots; i += nw) {
                    (*fn_p)(i, lscratch, acc_p[i]);
                }
            });
            for (uint32_t i = 0; i < n_slots; ++i) {
                mtp_stats_.proposed += (uint64_t)slot_k[i];
                mtp_stats_.accepted += (uint64_t)acc_arr[i];
                mtp_stats_.emitted  += (uint64_t)out_cnt[i];
            }
        } else {
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t na = 0u;
                finish_one_slot(i, sample_scratch_, na);
                mtp_stats_.proposed += (uint64_t)slot_k[i];
                mtp_stats_.accepted += (uint64_t)na;
                mtp_stats_.emitted  += (uint64_t)out_cnt[i];
            }
        }
        mtp_stats_.cycles++;
    }

    void step_batch_mtp_k(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                          int req_k, bool use_q4_head, int32_t* out_toks_flat, int32_t* out_cnt) {
        if (n_slots == 0u) return;
        if (req_k < 0) {
            step_batch_mtp_ragged(slots, anchors, n_slots, use_q4_head, out_toks_flat, out_cnt);
            return;
        }
        bool all_greedy = true;
        float ema_sum = 0.0f;
        uint32_t min_room = UINT32_MAX;
        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& kv = kv_[slots[i]];
            if (kv.sp.temperature > 1e-6f) all_greedy = false;
            ema_sum += kv.accept_ema;
            uint32_t rm = (kv.max_ctx > kv.seq_len) ? (kv.max_ctx - kv.seq_len) : 0u;
            if (rm < min_room) min_room = rm;
        }
        if (min_room < 2u) {
            int32_t t0[MAX_SLOTS];
            step_batch_ar(slots, anchors, n_slots, t0, out_cnt);
            for (uint32_t j = 0; j < n_slots; ++j) out_toks_flat[j * 8u] = t0[j];
            return;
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
        while (K > 1 && (n_slots * (uint32_t)(K + 1) > 20u || (uint32_t)(K + 1) > min_room)) --K;

        // 1. Batched K-step MTP Drafting across all active slots (Single-CB for greedy!)
        int32_t draft_toks[MAX_SLOTS][4];
        SparseDist q_dists[MAX_SLOTS][4];
        wait_pending_dma_cpu();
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
                kv.gdp[l].cur = (kv.gdp[l].cur + (int)keep_m) % kv.gdp[l].ring_slots;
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

        // B=8 / B=12 / B=16 / B=20 / B=24 / B=32 Verify Scaling Breakdown (hot path for c4 & c8 batched MTP!)
        for (uint32_t vb : {8u, 12u, 16u, 20u, 24u, 32u}) {
            double bw  = time_fn([&]() { encode_wide_wr(b_gdp.attn_conn, b_gdp.attn_conn, b_gdp.attn_norm.gpu_addr, vb, true, false, false, 0, 0); });
            double bg  = time_fn([&]() { encode_gdp_attn(b_gdp.gdp, kv_[0].gdp[0], vb, false); });
            double bd  = time_fn([&]() { encode_dsa_attn(b_dsa.dsa, kv_[0].dsa[0], vb, pos); });
            double bf  = time_fn([&]() { encode_dense_ffn(b_gdp.dense, vb); });
            double bm  = time_fn([&]() { encode_moe(b_dsa.moe, vb, vb >= 48u); });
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
        printf("  Estimated Sum  : %6.1f ms -> %.1f tok/s\n", pf_sum, (double)PB * 1000.0 / pf_sum);
        double pf_gdp_gemm = time_fn([&]() {
            encode_bf16_linear(s_norm_attn_.gpu_addr, b_gdp.gdp.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr, PB, NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::H, 0u);
            encode_bf16_linear(s_norm_attn_.gpu_addr, b_gdp.gdp.wdb.gpu_addr, s_gdp_db_.gpu_addr, PB, NemoChonkConfig::GDP_DB_DIM, NemoChonkConfig::H, 0u);
            mm_enc_barrier(ctx_);
            encode_bf16_linear(s_gdp_y_.gpu_addr, b_gdp.gdp.wo.gpu_addr, s_attn_out_.gpu_addr, PB, NemoChonkConfig::H, NemoChonkConfig::GDP_OUT_DIM, 0u);
        }, 3);
        double pf_gdp_delta = time_fn([&]() {
            struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, do_snap; float q_scale; uint32_t tree_br0_len; } dp{
                PB, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_HH, (uint32_t)kv_[0].gdp[0].cur, (uint32_t)GdpLayerState::RING_SLOTS,
                0u, 1.0f / std::sqrt(128.0f), 0u
            };
            bind_and_dispatch(pso_gdp_delta_4dv_,
                              {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, b_gdp.gdp.A_log.gpu_addr, b_gdp.gdp.dt_bias.gpu_addr,
                               kv_[0].gdp[0].state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                              &dp, sizeof(dp), NemoChonkConfig::GDP_HV / 8u, NemoChonkConfig::GDP_HEADS, 1, 64);
        }, 3);
        double pf_gdp_db16 = time_fn([&]() {
            struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, snap_tok; float q_scale; uint32_t snap_slot; } gp{
                PB, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_HH, (uint32_t)kv_[0].gdp[0].cur, (uint32_t)GdpLayerState::RING_SLOTS,
                0u, 1.0f / std::sqrt(128.0f), (uint32_t)(GdpLayerState::RING_SLOTS - 1)
            };
            bind_and_dispatch(pso_gdp_gram_db16_,
                              {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, b_gdp.gdp.A_log.gpu_addr, b_gdp.gdp.dt_bias.gpu_addr,
                               kv_[0].gdp[0].state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                              &gp, sizeof(gp), NemoChonkConfig::GDP_HV / 16u, NemoChonkConfig::GDP_HEADS, 1, 128);
        }, 3);
        // GEMM tile A/B on GDP wqkvg (2048 x 18432 x 3072)
        double g64x64 = time_fn([&]() {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)PB, (int32_t)NemoChonkConfig::GDP_QKVG_DIM, (int32_t)NemoChonkConfig::H, 0u};
            bind_and_dispatch(pso_bf16_nax_, {s_norm_attn_.gpu_addr, b_gdp.gdp.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr}, &np, sizeof(np), (NemoChonkConfig::GDP_QKVG_DIM+63u)>>6, (PB+63u)>>6, 1, 128);
        }, 3);
        double g128x64 = time_fn([&]() {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)PB, (int32_t)NemoChonkConfig::GDP_QKVG_DIM, (int32_t)NemoChonkConfig::H, 0u};
            bind_and_dispatch(pso_bf16_nax_128x64_, {s_norm_attn_.gpu_addr, b_gdp.gdp.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr}, &np, sizeof(np), (NemoChonkConfig::GDP_QKVG_DIM+63u)>>6, (PB+127u)>>7, 1, 256);
        }, 3);
        double g64x128 = time_fn([&]() {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)PB, (int32_t)NemoChonkConfig::GDP_QKVG_DIM, (int32_t)NemoChonkConfig::H, 0u};
            bind_and_dispatch(pso_bf16_nax_64x128_, {s_norm_attn_.gpu_addr, b_gdp.gdp.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr}, &np, sizeof(np), (NemoChonkConfig::GDP_QKVG_DIM+127u)>>7, (PB+63u)>>6, 1, 256);
        }, 3);
        // DSA R3 vs R4 reg A/B at B=2048
        double dsa_r3 = time_fn([&]() {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; } ap{PB, 0u, 0u, NemoChonkConfig::DSA_QKV_DIM, 1.0f/16.0f};
            bind_and_dispatch(pso_dsa_pf_nax_r3_, {s_dsa_qkv_.gpu_addr, kv_[0].dsa[0].k_cache.gpu_addr, kv_[0].dsa[0].v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr}, &ap, sizeof(ap), PB, 1, 1, 128);
        }, 3);
        double dsa_r4 = time_fn([&]() {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; } ap{PB, 0u, 0u, NemoChonkConfig::DSA_QKV_DIM, 1.0f/16.0f};
            bind_and_dispatch(pso_dsa_pf_reg_, {s_dsa_qkv_.gpu_addr, kv_[0].dsa[0].k_cache.gpu_addr, kv_[0].dsa[0].v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr}, &ap, sizeof(ap), PB, 1, 1, 64);
        }, 3);
        double dsa_r5 = time_fn([&]() {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; } ap{PB, 0u, 0u, NemoChonkConfig::DSA_QKV_DIM, 1.0f/16.0f};
            bind_and_dispatch(pso_dsa_pf_sb64_, {s_dsa_qkv_.gpu_addr, kv_[0].dsa[0].k_cache.gpu_addr, kv_[0].dsa[0].v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr}, &ap, sizeof(ap), PB, 1, 1, 64);
        }, 3);
        // MoE W1/W2 R3 vs R4 A/B (using already-built buckets from pf_moe above!)

        double moe_w2_r4 = time_fn([&]() {
            struct { uint32_t top_k, N, K; float clamp_scale; } dp{10u, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, 16.0f};
            bind_and_dispatch_indirect(pso_moe_w2_bk128_, {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr, b_dsa.moe.exp_w2_w.gpu_addr, b_dsa.moe.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr}, &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 128u);
        }, 3);
        double pf_gdp_tb16 = time_fn([&]() {
            struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, snap_tok; float q_scale; uint32_t snap_slot; } gp{
                PB, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_HH, (uint32_t)kv_[0].gdp[0].cur, (uint32_t)GdpLayerState::RING_SLOTS,
                0u, 1.0f / std::sqrt(128.0f), (uint32_t)(GdpLayerState::RING_SLOTS - 1)
            };
            bind_and_dispatch(pso_gdp_gram_tb16_,
                              {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, b_gdp.gdp.A_log.gpu_addr, b_gdp.gdp.dt_bias.gpu_addr,
                               kv_[0].gdp[0].state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                              &gp, sizeof(gp), NemoChonkConfig::GDP_HV / 16u, NemoChonkConfig::GDP_HEADS, 1, 128);
        }, 3);
        double g128x128 = time_fn([&]() {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)PB, (int32_t)NemoChonkConfig::GDP_QKVG_DIM, (int32_t)NemoChonkConfig::H, 0u};
            bind_and_dispatch(pso_bf16_nax_128x128_, {s_norm_attn_.gpu_addr, b_gdp.gdp.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr}, &np, sizeof(np), (NemoChonkConfig::GDP_QKVG_DIM+127u)>>7, (PB+127u)>>7, 1, 256);
        }, 3);
        // Note: moe_w1_bk128 needs ind_w1[0] = 64 (N/64) instead of 32 (N/128), test via direct bucket build!
        double moe_w1_bk128 = time_fn([&]() {
            struct { uint32_t total_slots, num_experts, n_tiles_w1, n_tiles_w2, tile_m; } bp{
                PB * 10u, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::MOE_INTER >> 6, NemoChonkConfig::LATENT_DIM >> 6, 128u
            };
            bind_and_dispatch(pso_moe_bkt_r3_, {s_exp_ids_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr, s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr}, &bp, sizeof(bp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);
            struct { uint32_t top_k, N, K; float clamp_scale; } gp{10u, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, 16.0f};
            bind_and_dispatch_indirect(pso_moe_w1_bk128_, {s_moe_x_sorted_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr, b_dsa.moe.exp_w1_w.gpu_addr, b_dsa.moe.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr}, &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 128u);
        }, 3);
        printf("    [GDP detail/L] gemm=%.2f (x32=%.1f) | 4dv=%.2f (x32=%.1f) | gram_tb8=%.2f | gram_tb16=%.2f (x32=%.1f)\n",
               pf_gdp_gemm, pf_gdp_gemm*32, pf_gdp_delta, pf_gdp_delta*32, pf_gdp_db16, pf_gdp_tb16, pf_gdp_tb16*32);
        printf("    [GEMM wqkvg/L] 64x64=%.2f | 128x64=%.2f | 64x128=%.2f | 128x128=%.2f ms\n", g64x64, g128x64, g64x128, g128x128);
        printf("    [DSA sdpa/L  ] r3_tg=%.2f | r4_reg=%.2f | r5_sb64=%.2f ms (x8: %.1f vs %.1f vs %.1f ms)\n", dsa_r3, dsa_r4, dsa_r5, dsa_r3*8, dsa_r4*8, dsa_r5*8);
        double moe_w1_r6 = time_fn([&]() {
            struct { uint32_t top_k, N, K; float clamp_scale; } gp{10u, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, 16.0f};
            bind_and_dispatch_indirect(pso_moe_w1_r6_, {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr, b_dsa.moe.exp_w1_w.gpu_addr, b_dsa.moe.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr}, &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 256u);
        }, 3);
        double moe_w2_contig_r6 = time_fn([&]() {
            struct { uint32_t top_k, N, K; float clamp_scale; } dp{10u, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, 16.0f};
            bind_and_dispatch_indirect(pso_moe_w2_contig_r6_, {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr, b_dsa.moe.exp_w2_w.gpu_addr, b_dsa.moe.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr}, &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 256u);
        }, 3);
        double moe_w2_bn128_r6 = time_fn([&]() {
            struct { uint32_t total_slots, num_experts, n_tiles_w1, n_tiles_w2, tile_m; } bp{
                PB * 10u, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::MOE_INTER >> 6, NemoChonkConfig::LATENT_DIM >> 7, 128u
            };
            bind_and_dispatch(pso_moe_bkt_r6_, {s_exp_ids_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr, s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr, s_moe_x_sorted_.gpu_addr}, &bp, sizeof(bp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);
            struct { uint32_t top_k, N, K; float clamp_scale; } dp{10u, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, 16.0f};
            bind_and_dispatch_indirect(pso_moe_w2_bn128_r6_, {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr, b_dsa.moe.exp_w2_w.gpu_addr, b_dsa.moe.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr}, &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 256u);
        }, 3);
        printf("    [MoE routed/L] w1: bk128=%.2f -> r6_8sg=%.2f | w2: bk128=%.2f -> r6_64=%.2f -> r6_bn128=%.2f (x28: %.1f -> %.1f ms)\n\n",
               moe_w1_bk128, moe_w1_r6, moe_w2_r4, moe_w2_contig_r6, moe_w2_bn128_r6, (moe_w1_bk128+moe_w2_r4)*28, (moe_w1_r6+moe_w2_bn128_r6)*28);
    }

    // ---- Move 37 R10 Targeted Hotspot Profiler (Prefill 4K, lm_head B=32..256, DSA ragged c64, c64 T=0.0 vs T=0.6) ----
    void profile_r10_hotspots() {
        auto time_fn = [&](auto&& fn, int reps = 3) -> double {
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
        const auto& b_gdp = w_.blocks[0];
        const auto& b_dsa = w_.blocks[3];
        printf("\n=== R10 Hotspot Profile 1: Prefill B=4096 Sub-Kernel Breakdown ===\n");
        const uint32_t PB = 4096u;
        double t_wqkvg = time_fn([&]() { encode_bf16_linear(s_norm_attn_.gpu_addr, b_gdp.gdp.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr, PB, NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::H, 0u); });
        double t_gdp_wo = time_fn([&]() { encode_bf16_linear(s_gdp_y_.gpu_addr, b_gdp.gdp.wo.gpu_addr, s_attn_out_.gpu_addr, PB, NemoChonkConfig::H, NemoChonkConfig::GDP_OUT_DIM, 0u); });
        uint32_t n_ch = (PB + 15u) >> 4;
        struct { uint32_t B, H, DK, DV, cur_slot, ring_slots, snap_tok, snap_slot, n_chunks; float q_scale; } wp{
            PB, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
            0u, (uint32_t)GdpLayerState::RING_SLOTS, 0u, (uint32_t)(GdpLayerState::RING_SLOTS - 1), n_ch, 1.0f / std::sqrt(128.0f)
        };
        double t_wy_prep = time_fn([&]() {
            bind_and_dispatch(pso_gdp_wy48_prep_r7_,
                              {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, b_gdp.gdp.A_log.gpu_addr, b_gdp.gdp.dt_bias.gpu_addr,
                               s_gdp_wy_w_.gpu_addr, s_gdp_wy_u_.gpu_addr, s_gdp_wy_kend_.gpu_addr,
                               s_gdp_wy_qdec_.gpu_addr, s_gdp_wy_mqk_.gpu_addr, s_gdp_wy_gend_.gpu_addr},
                              &wp, sizeof(wp), n_ch, NemoChonkConfig::GDP_HEADS, 1, 128);
        });
        double t_wy_scan = time_fn([&]() {
            bind_and_dispatch(pso_gdp_wy48_scan_r8_dv16_,
                              {s_gdp_wy_w_.gpu_addr, s_gdp_wy_u_.gpu_addr, s_gdp_wy_kend_.gpu_addr,
                               s_gdp_wy_qdec_.gpu_addr, s_gdp_wy_mqk_.gpu_addr, s_gdp_wy_gend_.gpu_addr,
                               kv_[0].gdp[0].state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                              &wp, sizeof(wp), NemoChonkConfig::GDP_HV / 16u, NemoChonkConfig::GDP_HEADS, 1, 128);
        });
        double t_gdp_tot = time_fn([&]() { encode_gdp_attn(b_gdp.gdp, kv_[0].gdp[0], PB, false); });
        double t_dsa_tot = time_fn([&]() { encode_dsa_attn(b_dsa.dsa, kv_[0].dsa[0], PB, 0u); });
        double t_dsa_16k = time_fn([&]() { encode_dsa_attn(b_dsa.dsa, kv_[0].dsa[0], PB, 12288u); });
        double t_dsa_sdpa_0 = time_fn([&]() {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; } ap{PB, 0u, 2048u, NemoChonkConfig::DSA_QKV_DIM, 1.0f / 16.0f};
            bind_and_dispatch(pso_dsa_pf_reg_, {s_dsa_qkv_.gpu_addr, kv_[0].dsa[0].k_cache.gpu_addr, kv_[0].dsa[0].v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr}, &ap, sizeof(ap), PB, 1, 1, 64);
        });
        double t_dsa_sdpa_dense = time_fn([&]() {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; } ap{2048u, 0u, 0u, NemoChonkConfig::DSA_QKV_DIM, 1.0f / 16.0f};
            bind_and_dispatch(pso_dsa_pf_reg_, {s_dsa_qkv_.gpu_addr, kv_[0].dsa[0].k_cache.gpu_addr, kv_[0].dsa[0].v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr}, &ap, sizeof(ap), 2048u, 1, 1, 64);
        });
        double t_idx_sc_16k = time_fn([&]() {
            struct { uint32_t B, start_pos, total_len, _pad; } sp{PB, 12288u, 16384u, 0u};
            bind_and_dispatch(pso_idx_score_nax_, {s_idx_q_.gpu_addr, kv_[0].dsa[0].idx_k_cache.gpu_addr, s_idx_w_.gpu_addr, s_idx_scores_.gpu_addr}, &sp, sizeof(sp), (16384u+63u)>>6, (PB+31u)>>5, 1, 128);
        });
        double t_idx_tk_16k = time_fn([&]() {
            struct { uint32_t B, start_pos, total_len, topk; } tp{PB, 12288u, 16384u, 2048u};
            bind_and_dispatch(pso_idx_topk_, {s_idx_scores_.gpu_addr, s_idx_sel_.gpu_addr}, &tp, sizeof(tp), PB, 1, 1, 256);
        });
        double t_dense = time_fn([&]() { encode_dense_ffn(b_gdp.dense, PB); });
        double t_moe_tot = time_fn([&]() { encode_moe(b_dsa.moe, PB); });
        double t_moe_gemm = time_fn([&]() {
            encode_bf16_linear(s_norm_sc_.gpu_addr, b_dsa.moe.gate_w.gpu_addr, s_router_lg_.gpu_addr, PB, 512u, 3072u, 1u);
            encode_bf16_linear(s_norm_sc_.gpu_addr, b_dsa.moe.down_proj.gpu_addr, s_lat_in_.gpu_addr, PB, 768u, 3072u, 0u);
            encode_bf16_linear(s_norm_ffn_.gpu_addr, b_dsa.moe.sh_w1.gpu_addr, s_sh_h_.gpu_addr, PB, 4096u, 3072u, 2u);
            mm_enc_barrier(ctx_);
            encode_bf16_linear(s_sh_h_.gpu_addr, b_dsa.moe.sh_w2.gpu_addr, s_sh_out_.gpu_addr, PB, 3072u, 4096u, 0u);
            encode_bf16_linear(s_lat_out_.gpu_addr, b_dsa.moe.up_proj.gpu_addr, s_routed_out_.gpu_addr, PB, 3072u, 768u, 0u);
        });
        double t_moe_w1_r9 = time_fn([&]() {
            struct { uint32_t top_k, N, K; float clamp_scale; } gp{10u, 4096u, 768u, 16.0f};
            bind_and_dispatch_indirect(pso_moe_w1_r9_m64_, {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr, b_dsa.moe.exp_w1_w.gpu_addr, b_dsa.moe.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr}, &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 128u);
        });
        double t_moe_w2_r9 = time_fn([&]() {
            struct { uint32_t top_k, N, K; float clamp_scale; } dp{10u, 768u, 4096u, 16.0f};
            bind_and_dispatch_indirect(pso_moe_w2_r9_m64_, {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr, b_dsa.moe.exp_w2_w.gpu_addr, b_dsa.moe.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr}, &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 128u);
        });
        double t_wr = time_fn([&]() { encode_wide_wr(b_gdp.attn_conn, b_gdp.attn_conn, b_gdp.attn_norm.gpu_addr, PB, true, true, true, b_dsa.moe.sc_read_logit.gpu_addr, b_dsa.moe.sc_pre_norm.gpu_addr); });
        printf("  GDP x32  : tot=%.1f ms (%.2f/L) | wqkvg=%.2f wo=%.2f wy_prep=%.2f wy_scan=%.2f\n", t_gdp_tot*32, t_gdp_tot, t_wqkvg, t_gdp_wo, t_wy_prep, t_wy_scan);
        printf("  DSA x8   : tot@4K=%.1f (%.2f/L) tot@16K=%.1f (%.2f/L) | sdpa_sp4K=%.2f sdpa_d2K=%.2f idx_sc16K=%.2f idx_tk16K=%.2f\n",
               t_dsa_tot*8, t_dsa_tot, t_dsa_16k*8, t_dsa_16k, t_dsa_sdpa_0, t_dsa_sdpa_dense, t_idx_sc_16k, t_idx_tk_16k);
        printf("  Dense x4 : tot=%.1f ms (%.2f/L) | WideRes x72: %.1f ms (%.3f/call)\n", t_dense*4, t_dense, t_wr*72, t_wr);
        printf("  MoE x28  : tot=%.1f ms (%.2f/L) | bf16_gemms=%.2f w1_r9=%.2f w2_r9=%.2f\n", t_moe_tot*28, t_moe_tot, t_moe_gemm, t_moe_w1_r9, t_moe_w2_r9);

        printf("\n=== R10 Hotspot Profile 2: Target lm_head & Filter-Cands Scaling (B=32..256) ===\n");
        for (uint32_t bh : {32u, 64u, 96u, 128u, 160u, 192u, 256u}) {
            double t_hd = time_fn([&]() { encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, bh, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u); });
            double t_am = time_fn([&]() { encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, bh); });
            double t_fc = time_fn([&]() { encode_filter_candidates(s_logits_.gpu_addr, bh, 10.85f); });
            double t_tk = time_fn([&]() { encode_topk_dyn(s_logits_.gpu_addr, bh, 64u); });
            printf("  B=%3u: lm_head=%.2f ms | argmax=%.2f ms | filter_cands(10.85)=%.2f ms | topk64=%.2f ms\n", bh, t_hd, t_am, t_fc, t_tk);
        }

        printf("\n=== R10 Hotspot Profile 3: DSA Ragged SDPA at c64 (k=3, seq=512 & seq=2048) ===\n");
        for (uint32_t s = 0; s < 64u; ++s) ensure_slot_allocated(s, 4096u, false);
        mm_residency_commit(ctx_);
        uint32_t slots64[64];
        for (uint32_t s = 0; s < 64u; ++s) slots64[s] = s;
        for (uint32_t slen : {256u, 1024u, 2048u}) {
            for (uint32_t s = 0; s < 64u; ++s) kv_[s].seq_len = slen;
            double t_sdpa = time_fn([&]() {
                uint32_t roffs[64], rlens[64];
                for (uint32_t i = 0; i < 64u; ++i) { roffs[i] = i * 3u; rlens[i] = 3u; }
                encode_dsa_attn_batch_ragged(b_dsa.dsa, 0, slots64, 64u, roffs, rlens, 192u);
            });
            double t_sdpa_only = time_fn([&]() {
                uint64_t desc_a = s_rag_dsa_desc_.gpu_addr;
                struct { uint32_t n_slots, max_row_len, qkv_stride, topk; float eps, w_scale, sdpa_scale; uint32_t pad; } drp{
                    64u, 3u, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::DSA_TOPK,
                    NemoChonkConfig::IDX_NORM_EPS, 1.0f / std::sqrt(512.0f), 1.0f / 16.0f, 0u
                };
                bind_and_dispatch(pso_dsa_sdpa_rag_r8_, {s_dsa_qkv_.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr, desc_a}, &drp, sizeof(drp), 16u, 3u, 64u, 128);
            });
            printf("  c64 k=3 seq=%4u: dsa_layer=%.2f ms (x8=%.1f ms) | sdpa_rag_only=%.2f ms (x8=%.1f ms)\n",
                   slen, t_sdpa, t_sdpa*8, t_sdpa_only, t_sdpa_only*8);
        }
        fflush(stdout);
    }

    void bench_r10_ab_suite(const std::vector<int32_t>& prompt) {
        auto time_fn = [&](auto&& fn, int reps = 3) -> double {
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
        // 1. Target lm_head A/B (R9 vs R10 m128) + exact argmax parity!
        for (uint32_t bh : {64u, 96u, 128u, 160u, 192u, 256u}) {
            use_lmhead_r10_ = false;
            double t0 = time_fn([&]() {
                encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, bh, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                mm_enc_barrier(ctx_);
                encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, bh);
            });
            std::vector<int32_t> ref_am((const int32_t*)s_out_tok_.cpu_ptr, (const int32_t*)s_out_tok_.cpu_ptr + bh);
            std::vector<float> ref_lg(bh * 128u);
            for (uint32_t b = 0; b < bh; ++b) std::memcpy(&ref_lg[b * 128u], last_logits(b), 128u * 4u);

            use_lmhead_r10_ = true;
            double t1 = time_fn([&]() {
                encode_bf16_linear(s_final_h_.gpu_addr, w_.output_weight.gpu_addr, s_logits_.gpu_addr, bh, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u);
                mm_enc_barrier(ctx_);
                encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, bh);
            });
            const int32_t* got_am = (const int32_t*)s_out_tok_.cpu_ptr;
            int eq = 0; float md = 0.0f;
            for (uint32_t b = 0; b < bh; ++b) {
                if (got_am[b] == ref_am[b]) eq++;
                const float* lg = last_logits(b);
                for (uint32_t j = 0; j < 128u; ++j) md = std::max(md, std::fabs(lg[j] - ref_lg[b * 128u + j]));
            }
            printf("  [lm_head B=%3u] R9=%5.2fms -> R10_m128=%5.2fms (%+5.1f%%) | md=%.5f argmax=%d/%u\n",
                   bh, t0, t1, 100.0 * (t1 - t0) / t0, md, eq, bh);
        }
        use_lmhead_r10_ = true;

        // 2. Shared-KV MQA-Grouped Ragged SDPA A/B (R8 vs g4 vs g16) + exact parity!
        printf("\n--- 1b. Shared-KV MQA-Grouped Ragged SDPA A/B (c64 k=3) ---\n");
        for (uint32_t s = 0; s < 64u; ++s) ensure_slot_allocated(s, 4096u, false);
        mm_residency_commit(ctx_);
        const auto& b_dsa = w_.blocks[3];
        uint32_t slots64[64], roffs[64], rlens[64];
        for (uint32_t s = 0; s < 64u; ++s) { slots64[s] = s; roffs[s] = s * 3u; rlens[s] = 3u; }
        for (uint32_t slen : {256u, 1024u, 2048u}) {
            for (uint32_t s = 0; s < 64u; ++s) kv_[s].seq_len = slen;
            uint64_t desc_a = s_rag_dsa_desc_.gpu_addr;
            struct { uint32_t n_slots, max_row_len, qkv_stride, topk; float eps, w_scale, sdpa_scale; uint32_t pad; } drp{
                64u, 3u, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::DSA_TOPK,
                NemoChonkConfig::IDX_NORM_EPS, 1.0f / std::sqrt(512.0f), 1.0f / 16.0f, 0u
            };
            // Populate descs once
            dsa_sdpa_r10_mode_ = 0;
            time_fn([&]() { encode_dsa_attn_batch_ragged(b_dsa.dsa, 0, slots64, 64u, roffs, rlens, 192u); }, 1);
            double t_r8 = time_fn([&]() {
                bind_and_dispatch(pso_dsa_sdpa_rag_r8_, {s_dsa_qkv_.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr, desc_a}, &drp, sizeof(drp), 16u, 3u, 64u, 128);
            });
            std::vector<uint16_t> ref_o((const uint16_t*)s_dsa_o_.cpu_ptr, (const uint16_t*)s_dsa_o_.cpu_ptr + 16u * 4096u);
            double t_g4 = time_fn([&]() {
                bind_and_dispatch(pso_dsa_sdpa_g4_r10_, {s_dsa_qkv_.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr, desc_a}, &drp, sizeof(drp), 4u, 3u, 64u, 128);
            });
            int diff_g4 = 0;
            const uint16_t* o4 = (const uint16_t*)s_dsa_o_.cpu_ptr;
            for (size_t i = 0; i < ref_o.size(); ++i) if (o4[i] != ref_o[i]) diff_g4++;
            printf("  [DSA rag seq=%4u] R8=%5.2fms -> g4=%5.2fms (%+5.1f%%, d=%d) [x8: %.1f -> %.1f ms]\n",
                   slen, t_r8, t_g4, 100.0*(t_g4-t_r8)/t_r8, diff_g4, t_r8*8, t_g4*8);
        }

        // 3. Prefill Kernels Controlled A/B (4K, 8K & 16K: wy_prep_r10 + bf16_nlt1024 + idx_topk_r10!)
        printf("\n--- 1c. Prefill Kernels Controlled A/B (4K, 8K & 16K) ---\n");
        std::vector<int32_t> p4k(4096), p8k(8192), p16k(16384);
        for (uint32_t i = 0; i < 4096u; ++i) p4k[i] = prompt[i % prompt.size()];
        for (uint32_t i = 0; i < 8192u; ++i) p8k[i] = prompt[i % prompt.size()];
        for (uint32_t i = 0; i < 16384u; ++i) p16k[i] = prompt[i % prompt.size()];
        auto run_pf = [&](const std::vector<int32_t>& p, int32_t& tok_out) -> double {
            prefill(p, true); // warm
            double best = 1e9;
            for (int r = 0; r < 2; ++r) {
                double t0 = now_s();
                tok_out = prefill(p, true);
                double dt = now_s() - t0;
                if (dt < best) best = dt;
            }
            return best;
        };
        auto reset_pf_flags = [&]() { bf16_pf_r10_mode_ = 0; use_wy_prep_r10_ = false; use_idx_topk_r10_ = false; };
        reset_pf_flags();
        int32_t ref_t4 = 0, ref_t8 = 0, ref_t16 = 0;
        double base_4k = run_pf(p4k, ref_t4);
        double base_8k = run_pf(p8k, ref_t8);
        double base_16k = run_pf(p16k, ref_t16);
        printf("  [PF BASE R9      ] 4K=%7.1f (%.3fs) | 8K=%7.1f (%.3fs) | 16K=%7.1f (%.3fs)\n",
               4096.0/base_4k, base_4k, 8192.0/base_8k, base_8k, 16384.0/base_16k, base_16k);
        fflush(stdout);

        struct PfTest { const char* name; int bf16; bool wy; bool topk; };
        PfTest tests[] = {
            {"+idx_topk_r10   ", 0, false, true },
            {"+wy+bf16_nlt1k  ", 1, true,  false},
            {"+ALL_R10_PF     ", 1, true,  true },
        };
        for (const auto& tc : tests) {
            bf16_pf_r10_mode_ = tc.bf16;
            use_wy_prep_r10_  = tc.wy;
            use_idx_topk_r10_ = tc.topk;
            int32_t t4 = 0, t8 = 0, t16 = 0;
            double d4 = run_pf(p4k, t4);
            double d8 = run_pf(p8k, t8);
            double d16 = run_pf(p16k, t16);
            printf("  [%s] 4K=%7.1f (%+5.2f%%,%s) | 8K=%7.1f (%+5.2f%%,%s) | 16K=%7.1f (%+5.2f%%,%s)\n",
                   tc.name,
                   4096.0/d4,  100.0*(base_4k  - d4 )/base_4k,  (t4  == ref_t4)  ? "OK" : "DIFF!",
                   8192.0/d8,  100.0*(base_8k  - d8 )/base_8k,  (t8  == ref_t8)  ? "OK" : "DIFF!",
                   16384.0/d16,100.0*(base_16k - d16)/base_16k, (t16 == ref_t16) ? "OK" : "DIFF!");
            fflush(stdout);
        }
        bf16_pf_r10_mode_ = 1; use_wy_prep_r10_ = true; use_idx_topk_r10_ = true;
    }

    uint64_t prof_cand_calls() const { return prof_cand_calls_.load(); }
    uint64_t prof_cand_overflows() const { return prof_cand_overflows_.load(); }
    void reset_cand_prof() { prof_cand_calls_.store(0); prof_cand_overflows_.store(0); }
    void reset_batch_ema() {
        batch_cycles_ = 0;
        t_bdraft_ema_ = 1.05;
        static constexpr double kInit[257] = {
            12.5,12.8,13.1,13.4,13.8,14.9,16.1,17.4,18.7,19.4,20.0,20.7,21.4,22.5,23.6,24.7,
            25.8,26.4,27.1,27.7,28.3,28.7,29.1,29.5,29.9,30.2,30.5,30.8,31.1,31.4,31.7,32.0,
            32.3,32.7,33.1,33.5,33.9,34.3,34.7,35.1,35.5,35.8,36.1,36.5,36.8,37.1,37.4,37.7,
            38.0,38.1,38.2,38.3,38.4,38.5,38.6,38.7,38.8,38.9,39.0,39.1,39.2,39.3,39.4,39.5,
            39.6,39.8,40.0,40.2,40.4,40.6,40.8,41.0,41.2,41.4,41.6,41.7,41.9,42.1,42.3,42.5,
            42.7,42.9,43.1,43.3,43.5,43.7,43.9,44.0,44.2,44.4,44.6,44.8,45.0,45.2,45.4,45.6,
            45.8,45.9,46.1,46.2,46.4,46.5,46.6,46.8,46.9,47.1,47.2,47.3,47.5,47.6,47.8,47.9,
            48.1,48.2,48.3,48.5,48.6,48.8,48.9,49.1,49.2,49.3,49.5,49.6,49.8,49.9,50.1,50.2,50.3,
            50.5,50.7,50.9,51.1,51.3,51.5,51.7,51.9,52.1,52.3,52.5,52.7,52.9,53.1,53.3,53.5,
            53.7,53.9,54.1,54.3,54.5,54.7,54.9,55.1,55.3,55.5,55.7,55.9,56.1,56.3,56.5,56.7,
            56.9,57.1,57.3,57.5,57.7,57.9,58.1,58.3,58.5,58.7,58.9,59.1,59.3,59.5,59.7,59.9,
            60.1,60.3,60.5,60.7,60.9,61.1,61.3,61.5,61.7,61.9,62.1,62.3,62.5,62.7,62.9,63.1,
            63.3,63.5,63.7,63.9,64.1,64.3,64.5,64.7,64.9,65.1,65.3,65.5,65.7,65.9,66.1,66.3,
            66.5,66.7,66.9,67.1,67.3,67.5,67.7,67.9,68.1,68.3,68.5,68.7,68.9,69.1,69.3,69.5,
            69.7,69.9,70.1,70.3,70.5,70.7,70.9,71.1,71.3,71.5,71.7,71.9,72.1,72.3,72.5,72.7,
            72.9,73.1,73.3,73.5,73.7,73.9,74.1,74.3,74.5,74.7,74.9,75.1,75.3,75.5,75.7,75.9
        };
        std::memcpy(t_ver_bt_ema_, kInit, sizeof(kInit));
    }

private:
    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    MetalArena* weight_arena_ = nullptr;
    MetalArena* scratch_arena_ = nullptr;
    MetalArena* kv_arena_ = nullptr;
    uint32_t max_ctx_ = 1048576u;
    uint32_t num_slots_ = MAX_SLOTS;
    size_t kv_budget_bytes_ = 64ull << 30;
    size_t prefix_dyn_bytes_ = 12ull << 30;
    NemoChonkWeights w_;
    KVCacheSlot kv_[MAX_SLOTS];
    PrefixCache prefix_cache_;
    MtpStats mtp_stats_;
    std::vector<std::pair<float, int32_t>> sample_scratch_;
    bool c1_adapt_     = true;
    bool c1_tree_      = true;
    bool c1_leaf_      = false;
    bool wald_tree_    = true;
    bool use_dsa_sb64_ = false;
    bool use_moe_r6_        = true;
    bool use_moe_w2_contig_ = true;
    bool use_moe_w2_bn128_  = true;
    bool hetero_batch_      = true;
    bool batch_cold_pf_     = true;
    bool use_gdp_wy48_      = true;
    int  moe_split_thresh_  = 2;
    uint32_t moe_split_min_b_ = 48u;
    int  moe_r8_mode_       = 5;     // Move 37 R9: 5=8.5KiB 3-TG/core 4-SG BM64 BN64 BK64 (+0.46-0.68% 4K/8K/16K, 6/6 EXACT!)
    bool use_bf16_r8_       = true;  // 8.0 KiB In-TG Split-K 4-SG BN=32 BF16 NAX for B=13..32 (-10.5% @ B=16!)
    bool bf16_r8_active_    = true;  // Active on c8..c64 & warm cache suffix (preserves 6/6 c1 & 4/4 c4 exact K-order!)
    bool use_3bkt_r8_       = true;  // 3-Bucket Concurrent Wave MXFP4 MoE (B=48..191: GEMV + NAX16-DB + NAX64-4SG!)
    bool use_rag3d_r8_      = true;  // Zero-Blit 3D Ragged Batching (grid.z = n_slots!)
    bool use_wy48_dv16_     = true;  // 96-TG Full-80-Core Saturation WY48 GDP Scan (DV/16 = 4 x 24 heads!)
    bool use_mtp_kv_slice_  = true;  // Move 37 R9: Zero-Copy 512-dim KV-only wqkv slice in MTP (9.0x fewer FLOPs!)
    bool use_bat_mtp_ref_   = true;  // Move 37 R9: Batched Ragged MTP KV Refresh & Cold Prime (94x less DRAM, 64x fewer barriers!)
    bool use_q4_nax_r9_     = true;  // Move 37 R9: 4-SG BM=64 BN=32 BK=64 NAX Q4 Draft Head (reads 402MB ONCE for B<=64!)
    uint32_t moe_3bkt_max_b_= 191u;  // Proven optimal: 3-Bucket <=191, R6 NAX >=192 (56.6ms@192 vs 102.8ms!)
    bool use_bf16_m64_r9_   = false; // A/B candidate: 4-SG BM=64 BN=32 BF16 NAX for B=33..64
    bool use_c1_pld_3bkt_   = false; // A/B candidate: 3-Bucket MoE for c1 long PLD verify (B>=48)
    bool use_lmhead_r10_    = true;  // Move 37 R10: 8.5KiB 3-TG 4-SG BM=128 BN=32 BK=128 BF16 Target lm_head (B=33..256!)
    bool use_filter_r10_    = true;  // Move 37 R10: Zero-contention TG-compacted filter_cand_extract_r10 (max_cand=8192, 0 MB RSS!)
    bool use_par_sample_r10_= true;  // Move 37 R10: 8-thread parallel T>0 Leviathan-Chen sampling & verify on P-cores!
    int  dsa_sdpa_r10_mode_ = 1;     // Move 37 R10: 0=r8 1-head/TG, 1=g4 (4Q/TG 4x KV reuse, -55..-73%, bit-exact d=0!)
    int  bf16_pf_r10_mode_  = 1;     // Move 37 R10: 0=R9, 1=4SG 128x64 for N<1024 (+0.23..0.40%, EXACT!)
    bool use_wy_prep_r10_   = true;  // Move 37 R10: Block-16x16 parallel WY-48 prep + K=32 NAX (+3.80% @ 4K & 16K, EXACT!)
    bool use_idx_topk_r10_  = true;  // Move 37 R10: 3-pass 11-bit exact radix DSA indexer top-2048 (3x less DRAM @ 8K/16K!)
    uint64_t pending_dma_ticket_ = 0;

    void wait_pending_dma_gpu() {
        if (pending_dma_ticket_) {
            mm_cmd_queue_wait_event(ctx_, pending_dma_ticket_);
            pending_dma_ticket_ = 0;
        }
    }
    void wait_pending_dma_cpu() {
        if (pending_dma_ticket_) {
            mm_cmd_wait_event(ctx_, pending_dma_ticket_);
            pending_dma_ticket_ = 0;
        }
    }

    struct PendingSnap {
        bool valid = false;
        uint32_t slot = 0;
        std::vector<int32_t> tokens;
        uint32_t save_pt = 0;
        int gdp_snap_slot = -1;
        size_t h_off = 0;
        uint16_t h_copy[NemoChonkConfig::H]{};
    } pend_snap_;
    struct PendingPld {
        bool valid = false;
        uint32_t slot = 0;
        std::vector<int32_t> tokens;
    } pend_pld_;
    struct PendingExact {
        bool valid = false;
        uint32_t slot = 0;
        std::vector<int32_t> tokens;
        bool is_greedy = false;
        int t0_gdp_slot = 0;
        int32_t t0_tok = -1;
        uint16_t t0_h_copy[NemoChonkConfig::H]{};
    } pend_exact_;
    uint64_t batch_cycles_  = 0;
    double t_bdraft_ema_    = 1.05;
    double t_ver_bt_ema_[257] = {
        12.5,12.8,13.1,13.4,13.8,14.9,16.1,17.4,18.7,19.4,20.0,20.7,21.4,22.5,23.6,24.7,
        25.8,26.4,27.1,27.7,28.3,28.7,29.1,29.5,29.9,30.2,30.5,30.8,31.1,31.4,31.7,32.0,
        32.3,32.7,33.1,33.5,33.9,34.3,34.7,35.1,35.5,35.8,36.1,36.5,36.8,37.1,37.4,37.7,
        38.0,38.1,38.2,38.3,38.4,38.5,38.6,38.7,38.8,38.9,39.0,39.1,39.2,39.3,39.4,39.5,
        39.6,39.8,40.0,40.2,40.4,40.6,40.8,41.0,41.2,41.4,41.6,41.7,41.9,42.1,42.3,42.5,
        42.7,42.9,43.1,43.3,43.5,43.7,43.9,44.0,44.2,44.4,44.6,44.8,45.0,45.2,45.4,45.6,
        45.8,45.9,46.1,46.2,46.4,46.5,46.6,46.8,46.9,47.1,47.2,47.3,47.5,47.6,47.8,47.9,
        48.1,48.2,48.3,48.5,48.6,48.8,48.9,49.1,49.2,49.3,49.5,49.6,49.8,49.9,50.1,50.2,50.3,
        50.5,50.7,50.9,51.1,51.3,51.5,51.7,51.9,52.1,52.3,52.5,52.7,52.9,53.1,53.3,53.5,
        53.7,53.9,54.1,54.3,54.5,54.7,54.9,55.1,55.3,55.5,55.7,55.9,56.1,56.3,56.5,56.7,
        56.9,57.1,57.3,57.5,57.7,57.9,58.1,58.3,58.5,58.7,58.9,59.1,59.3,59.5,59.7,59.9,
        60.1,60.3,60.5,60.7,60.9,61.1,61.3,61.5,61.7,61.9,62.1,62.3,62.5,62.7,62.9,63.1,
        63.3,63.5,63.7,63.9,64.1,64.3,64.5,64.7,64.9,65.1,65.3,65.5,65.7,65.9,66.1,66.3,
        66.5,66.7,66.9,67.1,67.3,67.5,67.7,67.9,68.1,68.3,68.5,68.7,68.9,69.1,69.3,69.5,
        69.7,69.9,70.1,70.3,70.5,70.7,70.9,71.1,71.3,71.5,71.7,71.9,72.1,72.3,72.5,72.7,
        72.9,73.1,73.3,73.5,73.7,73.9,74.1,74.3,74.5,74.7,74.9,75.1,75.3,75.5,75.7,75.9
    };
    bool use_nax_m16_  = true;
    uint32_t splitk_m32_   = 0u;
    uint32_t batch_budget_ = 0u;
    uint32_t chunk_cap_    = 4704u; // Balanced 1-chunk 4K / 2-chunk 8K / 4-chunk 16K inside M5 Ultra SLC!
    double t_d1_ema_ = 0.85;
    double t_d2_ema_ = 1.08;
    double t_ver_ema_[8] = {12.5, 12.8, 13.5, 14.1, 14.7, 15.5, 16.4, 17.3};
    uint32_t last_topk_k_ = 0u;
    uint32_t last_topk_stride_ = 0u;
    uint32_t last_cand_cap_ = 512u;
    std::atomic<uint64_t> prof_cand_calls_{0u};
    std::atomic<uint64_t> prof_cand_overflows_{0u};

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
               *pso_moe_nax_w1_=nullptr, *pso_moe_nax_w2_=nullptr, *pso_dsa_pf_nax_=nullptr,
               *pso_bf16_m2_=nullptr, *pso_bf16_m3_=nullptr, *pso_bf16_m4_=nullptr,
               *pso_bf16_m5_=nullptr, *pso_bf16_m6_=nullptr, *pso_bf16_m7_=nullptr, *pso_bf16_m8_=nullptr,
               *pso_bf16_nax_m16_bn64_=nullptr, *pso_bf16_splitk_m16_=nullptr, *pso_bf16_splitk_m32_=nullptr,
               *pso_splitk_reduce_=nullptr, *pso_q4_head_r3_=nullptr, *pso_router_bkt_r3_=nullptr,
               *pso_moe_bkt_r3_=nullptr, *pso_moe_ver_w1_r3_=nullptr, *pso_moe_ver_w2_r3_=nullptr,
               *pso_moe_gather_=nullptr, *pso_moe_nax_w1_sorted_=nullptr, *pso_moe_nax_w2_sorted_=nullptr,
               *pso_dsa_pf_nax_r3_=nullptr, *pso_idx_score_nax_=nullptr, *pso_filter_max_=nullptr, *pso_filter_ext_=nullptr,
               *pso_top4_1_=nullptr, *pso_top4_2_=nullptr,
               *pso_bf16_m9_=nullptr, *pso_bf16_m10_=nullptr, *pso_bf16_m11_=nullptr, *pso_bf16_m12_=nullptr,
               *pso_bf16_m13_=nullptr, *pso_bf16_m14_=nullptr, *pso_bf16_m15_=nullptr, *pso_bf16_m16_=nullptr, *pso_dsa_splitkv_=nullptr, *pso_dsa_splitkv_merge_=nullptr,
               *pso_wide_wr_1p_=nullptr, *pso_gdp_gram_db16_=nullptr, *pso_gdp_gram_db8_=nullptr, *pso_gdp_tail_snap_=nullptr,
               *pso_dsa_pf_reg_=nullptr, *pso_bf16_nax_128x64_=nullptr, *pso_bf16_nax_64x128_=nullptr,
               *pso_moe_w1_r4_=nullptr, *pso_moe_w2_bk128_=nullptr,
               *pso_gdp_gram_tb16_=nullptr, *pso_gdp_4dv_snap_=nullptr, *pso_bf16_nax_128x128_=nullptr, *pso_moe_w1_bk128_=nullptr,
               *pso_mtp_emb_cat_=nullptr, *pso_rms2_=nullptr, *pso_moe_w2_b1_r4_=nullptr, *pso_gpu_samp_cand_=nullptr,
               *pso_topk_s1_=nullptr, *pso_topk_s2_=nullptr, *pso_gpu_samp_topk_=nullptr,
               *pso_gpu_samp_cand_r5_=nullptr, *pso_dsa_pf_sb64_=nullptr,
               *pso_moe_w1_r6_=nullptr, *pso_moe_w2_r6_=nullptr, *pso_q4_head_r6_mb8_=nullptr,
               *pso_moe_bkt_r6_=nullptr, *pso_moe_w2_contig_r6_=nullptr, *pso_moe_comb_inv_r6_=nullptr, *pso_gather_rows_r6_=nullptr, *pso_moe_w2_bn128_r6_=nullptr,
               *pso_gdp_wy48_prep_r7_=nullptr, *pso_gdp_wy48_scan_r7_=nullptr,
               *pso_rtr_bkt_split_r7_=nullptr, *pso_moe_nax16_db_w1_=nullptr, *pso_moe_nax16_db_w2_=nullptr,
               *pso_moe_w1_r8_4sg_=nullptr, *pso_moe_w2_contig_r8_4sg_=nullptr,
               *pso_moe_w1_r8_4sg_m128_=nullptr, *pso_moe_w2_contig_r8_4sg_m128_=nullptr,
               *pso_moe_w1_r8_db64_=nullptr, *pso_moe_w2_contig_r8_db64_=nullptr,
               *pso_rtr_bkt_3bkt_r8_=nullptr, *pso_moe_nax64_r8_w1_=nullptr, *pso_moe_nax64_r8_w2_=nullptr,
               *pso_bf16_m16_bn32_r8_=nullptr, *pso_bf16_m32_bn32_r8_=nullptr, *pso_bf16_m64_bn32_r8_=nullptr,
               *pso_gdp_conv_rag_r8_=nullptr, *pso_gdp_delta_rag_r8_=nullptr,
               *pso_dsa_kvw_rag_r8_=nullptr, *pso_dsa_sdpa_rag_r8_=nullptr,
               *pso_gdp_wy48_scan_r8_dv16_=nullptr, *pso_q4_head_nax_r9_=nullptr, *pso_moe_w1_r9_m64_=nullptr, *pso_moe_w2_r9_m64_=nullptr,
               *pso_bf16_lmhead_m128_r10_=nullptr, *pso_filter_ext_r10_=nullptr,
               *pso_dsa_sdpa_g4_r10_=nullptr, *pso_bf16_nax_r10_m128_n64_=nullptr,
               *pso_gdp_wy48_prep_r10_=nullptr, *pso_idx_topk_r10_=nullptr;

    // Scratchpad slices (sized for MAX_CHUNK = 8192!)
    GpuSlice s_token_ids_, s_streams_, s_norm_attn_, s_norm_sc_, s_norm_ffn_;
    GpuSlice s_attn_out_, s_sh_h_, s_sh_out_, s_dense_h_, s_routed_out_, s_final_h_;
    GpuSlice s_gdp_qkvg_, s_gdp_qkv_c_, s_gdp_db_, s_gdp_y_;
    GpuSlice s_gdp_wy_w_, s_gdp_wy_u_, s_gdp_wy_kend_, s_gdp_wy_qdec_, s_gdp_wy_mqk_, s_gdp_wy_gend_;
    GpuSlice s_dsa_qkv_, s_dsa_o_, s_idx_qin_, s_idx_q_, s_idx_kw_, s_idx_w_, s_idx_scores_, s_idx_sel_;
    GpuSlice s_router_lg_, s_exp_ids_, s_exp_w_, s_lat_in_, s_moe_mid_, s_moe_out_, s_lat_out_;
    GpuSlice s_moe_offs_, s_moe_sorted_, s_moe_tiles_, s_moe_ind_w1_, s_moe_ind_w2_, s_moe_ind_hi_w1_, s_moe_ind_hi_w2_;
    GpuSlice s_mtp_toks_, s_mtp_emb_, s_mtp_cat_, s_mtp_res_, s_mtp_h_out_, s_mtp_h_tmp_, s_mtp_draft_ids_, s_mtp_bat_id_;
    GpuSlice s_logits_, s_am_val_, s_am_idx_, s_out_tok_, s_top2_blk_, s_top2_out_;
    GpuSlice s_splitk_[2], s_moe_x_sorted_;
    GpuSlice s_cand_rmax_, s_cand_cnt_, s_cand_val_, s_cand_idx_, s_top4_blk_, s_top4_out_;
    GpuSlice s_dsa_po_, s_dsa_pm_, s_dsa_pl_;
    GpuSlice s_moe_ind_all_, s_gdp_pld_conv_bak_, s_gdp_pld_st_bak_;
    GpuSlice s_rag_gdp_desc_, s_rag_dsa_desc_;

    struct GdpRaggedDescHost {
        uint64_t conv_ring;
        uint64_t state_ring;
        uint32_t row_off;
        uint32_t row_len;
        uint32_t cur_slot;
        uint32_t ring_slots;
    };
    struct DsaRaggedDescHost {
        uint64_t k_cache;
        uint64_t v_cache;
        uint64_t idx_k_cache;
        uint32_t row_off;
        uint32_t row_len;
        uint32_t start_pos;
        uint32_t sparse_len;
    };

    void alloc_scratch(MetalArena& a) {
        const size_t B = MAX_CHUNK;
        const size_t H = NemoChonkConfig::H;
        s_token_ids_  = a.alloc((B + 4ull) * sizeof(int32_t));
        s_streams_    = a.alloc(B * NemoChonkConfig::WIDE_H * 2ull);
        s_norm_attn_  = a.alloc(B * H * 2ull);
        s_norm_sc_    = a.alloc(B * H * 2ull);
        s_norm_ffn_   = a.alloc(B * H * 2ull);
        s_attn_out_   = a.alloc(B * H * 2ull);
        s_sh_out_     = a.alloc(B * H * 2ull);
        s_routed_out_ = a.alloc(B * H * 2ull);
        s_final_h_    = a.alloc(B * H * 2ull);

        auto al256 = [](size_t v) { return (v + 255ull) & ~255ull; };
        const size_t WY_C = (MAX_WY_B + 15u) / 16u;
        const size_t WY_CH = WY_C * NemoChonkConfig::GDP_HEADS;
        size_t sz_gdp = al256(B * NemoChonkConfig::GDP_QKVG_DIM * 2ull) + al256(B * NemoChonkConfig::GDP_QKV_DIM * 2ull)
                      + al256(B * NemoChonkConfig::GDP_DB_DIM * 2ull)   + al256(B * NemoChonkConfig::GDP_OUT_DIM * 2ull)
                      + al256(WY_CH * 48ull * 128ull * 2ull) + al256(WY_CH * 48ull * 64ull * 2ull)
                      + al256(WY_CH * 48ull * 128ull * 2ull) + al256(WY_CH * 16ull * 128ull * 2ull)
                      + al256(WY_CH * 16ull * 48ull * 2ull)  + al256(WY_CH * sizeof(float));
        size_t sz_dsa = al256(B * NemoChonkConfig::DSA_QKV_DIM * 2ull)  + al256(B * NemoChonkConfig::DSA_Q_DIM * 2ull)
                      + al256(B * H * 2ull) + al256(B * NemoChonkConfig::IDX_Q_DIM * 2ull)
                      + al256(B * NemoChonkConfig::IDX_KW_DIM * 2ull)   + al256(B * NemoChonkConfig::IDX_HEADS * 4ull)
                      + al256(IDX_SCORE_CAP_ELEMS * 4ull)               + al256(B * NemoChonkConfig::DSA_TOPK * sizeof(int32_t));
        size_t sz_moe = al256(B * NemoChonkConfig::SH_INTER * 2ull)     + al256(B * NemoChonkConfig::DENSE_INTER * 2ull)
                      + al256(B * NemoChonkConfig::NUM_EXPERTS * 4ull)  + al256(B * NemoChonkConfig::TOP_K * sizeof(uint32_t))
                      + al256(B * NemoChonkConfig::TOP_K * 4ull)        + al256(B * NemoChonkConfig::LATENT_DIM * 2ull)
                      + al256(B * NemoChonkConfig::TOP_K * NemoChonkConfig::MOE_INTER * 2ull)
                      + al256(B * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM * 2ull)
                      + al256(B * NemoChonkConfig::LATENT_DIM * 2ull)   + al256((NemoChonkConfig::NUM_EXPERTS + 1u) * sizeof(uint32_t))
                      + al256(B * NemoChonkConfig::TOP_K * sizeof(uint32_t))
                      + al256((B * NemoChonkConfig::TOP_K + NemoChonkConfig::NUM_EXPERTS) * 8ull)
                      + al256(16) + al256(16) + al256(16) + al256(16) + al256(B * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM * 2ull);
        GpuSlice u_pool = a.alloc(std::max({sz_gdp, sz_dsa, sz_moe}));
        auto sub = [&](size_t& off, size_t bytes) -> GpuSlice {
            GpuSlice s{};
            s.buf      = u_pool.buf;
            s.offset   = u_pool.offset + off;
            s.size     = bytes;
            s.gpu_addr = u_pool.gpu_addr + off;
            s.cpu_ptr  = (uint8_t*)u_pool.cpu_ptr + off;
            off += al256(bytes);
            return s;
        };
        {
            size_t o = 0;
            s_gdp_qkvg_    = sub(o, B * NemoChonkConfig::GDP_QKVG_DIM * 2ull);
            s_gdp_qkv_c_   = sub(o, B * NemoChonkConfig::GDP_QKV_DIM  * 2ull);
            s_gdp_db_      = sub(o, B * NemoChonkConfig::GDP_DB_DIM   * 2ull);
            s_gdp_y_       = sub(o, B * NemoChonkConfig::GDP_OUT_DIM  * 2ull);
            s_gdp_wy_w_    = sub(o, WY_CH * 48ull * 128ull * 2ull);
            s_gdp_wy_u_    = sub(o, WY_CH * 48ull * 64ull  * 2ull);
            s_gdp_wy_kend_ = sub(o, WY_CH * 48ull * 128ull * 2ull);
            s_gdp_wy_qdec_ = sub(o, WY_CH * 16ull * 128ull * 2ull);
            s_gdp_wy_mqk_  = sub(o, WY_CH * 16ull * 48ull  * 2ull);
            s_gdp_wy_gend_ = sub(o, WY_CH * sizeof(float));
        }
        {
            size_t o = 0;
            s_dsa_qkv_    = sub(o, B * NemoChonkConfig::DSA_QKV_DIM  * 2ull);
            s_dsa_o_      = sub(o, B * NemoChonkConfig::DSA_Q_DIM    * 2ull);
            s_idx_qin_    = sub(o, B * H * 2ull);
            s_idx_q_      = sub(o, B * NemoChonkConfig::IDX_Q_DIM * 2ull);
            s_idx_kw_     = sub(o, B * NemoChonkConfig::IDX_KW_DIM * 2ull);
            s_idx_w_      = sub(o, B * NemoChonkConfig::IDX_HEADS * 4ull);
            s_idx_scores_ = sub(o, IDX_SCORE_CAP_ELEMS * 4ull);
            s_idx_sel_    = sub(o, B * NemoChonkConfig::DSA_TOPK * sizeof(int32_t));
        }
        {
            size_t o = 0;
            s_sh_h_         = sub(o, B * NemoChonkConfig::SH_INTER * 2ull);
            s_dense_h_      = sub(o, B * NemoChonkConfig::DENSE_INTER * 2ull);
            s_router_lg_    = sub(o, B * NemoChonkConfig::NUM_EXPERTS * 4ull);
            s_exp_ids_      = sub(o, B * NemoChonkConfig::TOP_K * sizeof(uint32_t));
            s_exp_w_        = sub(o, B * NemoChonkConfig::TOP_K * 4ull);
            s_lat_in_       = sub(o, B * NemoChonkConfig::LATENT_DIM * 2ull);
            s_moe_mid_      = sub(o, B * NemoChonkConfig::TOP_K * NemoChonkConfig::MOE_INTER * 2ull);
            s_moe_out_      = sub(o, B * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM * 2ull);
            s_lat_out_      = sub(o, B * NemoChonkConfig::LATENT_DIM * 2ull);
            s_moe_offs_     = sub(o, (NemoChonkConfig::NUM_EXPERTS + 1u) * sizeof(uint32_t));
            s_moe_sorted_   = sub(o, B * NemoChonkConfig::TOP_K * sizeof(uint32_t));
            s_moe_tiles_    = sub(o, (B * NemoChonkConfig::TOP_K + NemoChonkConfig::NUM_EXPERTS) * 8ull);
            s_moe_ind_w1_   = sub(o, 16);
            s_moe_ind_w2_   = sub(o, 16);
            s_moe_ind_hi_w1_= sub(o, 16);
            s_moe_ind_hi_w2_= sub(o, 16);
            s_moe_x_sorted_ = sub(o, B * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM * 2ull);
        }

        s_mtp_toks_      = a.alloc((size_t)MAX_VERIFY_B * sizeof(int32_t));
        s_mtp_emb_       = a.alloc(B * H * 2ull);
        s_mtp_cat_       = a.alloc(B * 2ull * H * 2ull);
        s_mtp_res_       = a.alloc(B * H * 2ull);
        s_mtp_h_out_     = a.alloc(B * H * 2ull);
        s_mtp_h_tmp_     = a.alloc((size_t)MAX_SLOTS * H * 2ull);
        s_mtp_draft_ids_ = a.alloc((size_t)MAX_VERIFY_B * sizeof(int32_t));

        s_logits_   = a.alloc((size_t)MAX_VERIFY_B * NemoChonkConfig::VOCAB_SIZE * 4ull);
        s_am_val_   = a.alloc((size_t)MAX_VERIFY_B * 256ull * 4ull);
        s_am_idx_   = a.alloc((size_t)MAX_VERIFY_B * 256ull * sizeof(int32_t));
        s_out_tok_  = a.alloc((size_t)MAX_VERIFY_B * sizeof(int32_t));
        s_top2_blk_ = a.alloc((size_t)MAX_SLOTS * 256ull * 24ull);
        s_top2_out_ = a.alloc((size_t)MAX_SLOTS * 16ull);
        s_splitk_[0] = a.alloc(8ull * 32ull * 18432ull * 4ull);
        s_splitk_[1] = a.alloc(8ull * 32ull * 18432ull * 4ull);
        s_cand_rmax_ = a.alloc((size_t)MAX_VERIFY_B * 4ull);
        s_cand_cnt_  = a.alloc((size_t)MAX_VERIFY_B * 4ull);
        s_cand_val_  = a.alloc((size_t)MAX_VERIFY_B * 512ull * 4ull);
        s_cand_idx_  = a.alloc((size_t)MAX_VERIFY_B * 512ull * sizeof(int32_t));
        s_top4_blk_  = a.alloc((size_t)MAX_SLOTS * 256ull * 40ull);
        s_top4_out_  = a.alloc((size_t)MAX_SLOTS * 32ull);
        s_dsa_po_    = a.alloc(64ull * 4ull * 16ull * 256ull * 4ull);
        s_dsa_pm_    = a.alloc(64ull * 4ull * 16ull * 4ull);
        s_dsa_pl_    = a.alloc(64ull * 4ull * 16ull * 4ull);
        s_moe_ind_all_      = a.alloc(256ull);
        s_gdp_pld_conv_bak_ = a.alloc((size_t)NemoChonkConfig::NUM_GDP_LAYERS * GdpLayerState::CONV_ONE);
        s_gdp_pld_st_bak_   = a.alloc((size_t)NemoChonkConfig::NUM_GDP_LAYERS * GdpLayerState::STATE_ONE);
        s_rag_gdp_desc_     = a.alloc((size_t)NemoChonkConfig::NUM_GDP_LAYERS * MAX_SLOTS * sizeof(GdpRaggedDescHost));
        s_rag_dsa_desc_     = a.alloc((size_t)(NemoChonkConfig::NUM_DSA_LAYERS + 2u) * MAX_SLOTS * sizeof(DsaRaggedDescHost));
        s_mtp_bat_id_       = a.alloc((size_t)MAX_VERIFY_B * sizeof(int32_t));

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
        if (use_lmhead_r10_ && out_f32 == 1u && N >= 32768u && B >= 33u && B <= 256u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            bind_and_dispatch(pso_bf16_lmhead_m128_r10_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 31u) >> 5, (B + 127u) >> 7, 1, 128);
            return;
        }
        if (B >= 256u && N >= 1024u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            bind_and_dispatch(pso_bf16_nax_128x128_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 127u) >> 7, (B + 127u) >> 7, 1, 256);
            return;
        }
        if (B >= 2048u && bf16_pf_r10_mode_ >= 1 && N >= 64u && N < 1024u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            bind_and_dispatch(pso_bf16_nax_r10_m128_n64_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 63u) >> 6, (B + 127u) >> 7, 1, 128);
            return;
        }
        if (B >= 33u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            if (use_bf16_m64_r9_ && bf16_r8_active_ && B <= 64u && N >= 128u) {
                bind_and_dispatch(pso_bf16_m64_bn32_r8_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                                  (N + 31u) >> 5, (B + 63u) >> 6, 1, 128);
                return;
            }
            bind_and_dispatch(pso_bf16_nax_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 63u) >> 6, (B + 63u) >> 6, 1, 128);
            return;
        }
        if (B >= 17u) {
            if (bf16_r8_active_ && N >= 128u) {
                struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
                bind_and_dispatch(pso_bf16_m32_bn32_r8_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                                  (N + 31u) >> 5, (B + 31u) >> 5, 1, 128);
                return;
            }
            if (splitk_m32_ >= 2u && N <= 18432u && K >= 1024u) {
                uint32_t sk = splitk_m32_;
                struct { int32_t M, N, K; uint32_t flags, split_k; } skp{(int32_t)B, (int32_t)N, (int32_t)K, out_f32, sk};
                bind_and_dispatch(pso_bf16_splitk_m32_, {x_addr, w_addr, s_splitk_[0].gpu_addr}, &skp, sizeof(skp),
                                  (N + 63u) >> 6, (B + 31u) >> 5, sk, 128);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(pso_splitk_reduce_, {s_splitk_[0].gpu_addr, y_addr}, &skp, sizeof(skp),
                                  (B * N + 1023u) >> 10, 1, 1, 256);
                return;
            }
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            bind_and_dispatch(pso_bf16_nax_m32_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                              (N + 63u) >> 6, (B + 31u) >> 5, 1, 128);
            return;
        }
        if (B >= 13u && use_nax_m16_ && N >= 512u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_f32};
            if (bf16_r8_active_) {
                bind_and_dispatch(pso_bf16_m16_bn32_r8_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                                  (N + 31u) >> 5, 1, 1, 128);
                return;
            }
            if (N >= 1024u) {
                bind_and_dispatch(pso_bf16_nax_m16_bn64_, {x_addr, w_addr, y_addr}, &np, sizeof(np),
                                  (N + 63u) >> 6, 1, 1, 128);
                return;
            }
        }
        struct { uint32_t B, N, K, flags; } p{B, N, K, out_f32};
        if (B >= 9u) {
            static MMPipeline* dummy = nullptr; (void)dummy;
            MMPipeline* tbl[8] = {
                pso_bf16_m9_, pso_bf16_m10_, pso_bf16_m11_, pso_bf16_m12_,
                pso_bf16_m13_, pso_bf16_m14_, pso_bf16_m15_, pso_bf16_m16_
            };
            bind_and_dispatch(tbl[B - 9u], {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 3u) >> 2, 1, 1, 128);
            return;
        }
        switch (B) {
            case 1u: bind_and_dispatch(pso_bf16_b1_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 128); break;
            case 2u: bind_and_dispatch(pso_bf16_m2_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 128); break;
            case 3u: bind_and_dispatch(pso_bf16_m3_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 128); break;
            case 4u: bind_and_dispatch(pso_bf16_m4_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 128); break;
            case 5u: bind_and_dispatch(pso_bf16_m5_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 256); break;
            case 6u: bind_and_dispatch(pso_bf16_m6_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 256); break;
            case 7u: bind_and_dispatch(pso_bf16_m7_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 256); break;
            default: bind_and_dispatch(pso_bf16_m8_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 256); break;
        }
    }

    void encode_q4_draft_head(uint64_t x_addr, uint64_t y_addr, uint32_t B) {
        struct { uint32_t B, N, K, flags; } p{B, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::H, 1u};
        if (B <= 4u) {
            bind_and_dispatch(pso_q4_head_r3_,
                              {x_addr, w_.draft_head_q4.w.gpu_addr, w_.draft_head_q4.s.gpu_addr, w_.draft_head_q4.b.gpu_addr, y_addr},
                              &p, sizeof(p), (NemoChonkConfig::VOCAB_SIZE + 7u) >> 3, 1, 1, 128);
        } else if (use_q4_nax_r9_ && B >= 5u) {
            bind_and_dispatch(pso_q4_head_nax_r9_,
                              {x_addr, w_.draft_head_q4.w.gpu_addr, w_.draft_head_q4.s.gpu_addr, w_.draft_head_q4.b.gpu_addr, y_addr},
                              &p, sizeof(p), (NemoChonkConfig::VOCAB_SIZE + 31u) >> 5, (B + 63u) >> 6, 1, 128);
        } else {
            bind_and_dispatch(pso_q4_head_r6_mb8_,
                              {x_addr, w_.draft_head_q4.w.gpu_addr, w_.draft_head_q4.s.gpu_addr, w_.draft_head_q4.b.gpu_addr, y_addr},
                              &p, sizeof(p), (NemoChonkConfig::VOCAB_SIZE + 7u) >> 3, (B + 7u) >> 3, 1, 256);
        }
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

    void encode_gdp_attn(const GdpWeights& g, const GdpLayerState& c, uint32_t B, bool capture_verify, uint32_t tree_parent_packed = 0u, uint32_t snap_tok = 0u) {
        // 1. Fused wqkvg (18432x3072) + wdb (96x3072) in parallel!
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr,
                           B, NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wdb.gpu_addr, s_gdp_db_.gpu_addr,
                           B, NemoChonkConfig::GDP_DB_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);

        // 2. Depthwise Conv1d(k=4) + SiLU (parallel-in-L for prefill B>=32, Zero-Replay Ring Snapshots for decode/verify!)
        {
            const uint32_t rs = (uint32_t)c.ring_slots;
            struct { uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap, tree_br0_len; } cp{
                B, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM,
                (uint32_t)c.cur, rs, capture_verify ? 1u : 0u, tree_parent_packed
            };
            if (!capture_verify && B >= 32u) {
                bind_and_dispatch(pso_gdp_conv_pf_,
                                  {s_gdp_qkvg_.gpu_addr, s_gdp_qkv_c_.gpu_addr, g.conv1d.gpu_addr, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, (B + 15u) / 16u, 1, 64);
                mm_enc_barrier(ctx_);
                if (snap_tok >= 3u) {
                    struct { uint32_t B, D, in_stride, cur_slot, ring_slots, snap_tok, snap_slot; } sp{
                        B, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM,
                        (uint32_t)c.cur, rs, snap_tok, rs - 1u
                    };
                    bind_and_dispatch(pso_gdp_tail_snap_,
                                      {s_gdp_qkvg_.gpu_addr, c.conv_ring.gpu_addr},
                                      &sp, sizeof(sp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, 1, 64);
                } else {
                    bind_and_dispatch(pso_gdp_conv_tail_,
                                      {s_gdp_qkvg_.gpu_addr, c.conv_ring.gpu_addr},
                                      &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, 1, 64);
                }
            } else {
                bind_and_dispatch(pso_gdp_conv_,
                                  {s_gdp_qkvg_.gpu_addr, s_gdp_qkv_c_.gpu_addr, g.conv1d.gpu_addr, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, 1, 64);
            }
            mm_enc_barrier(ctx_);
        }

        // 3. Register-resident Householder-3 GDP (8dv for prefill B>=16, Ring Snapshots for decode/verify!)
        {
            const uint32_t rs = (uint32_t)c.ring_slots;
            struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, do_snap; float q_scale; uint32_t tree_br0_len; } dp{
                B, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                NemoChonkConfig::GDP_HH, (uint32_t)c.cur, rs,
                capture_verify ? 1u : 0u, 1.0f / std::sqrt(128.0f), tree_parent_packed
            };
            if (!capture_verify && use_gdp_wy48_ && B >= 128u && B <= MAX_WY_B && (snap_tok == 0u || (snap_tok & 15u) == 0u)) {
                uint32_t n_chunks = (B + 15u) >> 4;
                struct { uint32_t B, H, DK, DV, cur_slot, ring_slots, snap_tok, snap_slot, n_chunks; float q_scale; } wp{
                    B, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                    (uint32_t)c.cur, rs,
                    snap_tok, rs - 1u, n_chunks, 1.0f / std::sqrt(128.0f)
                };
                bind_and_dispatch(use_wy_prep_r10_ ? pso_gdp_wy48_prep_r10_ : pso_gdp_wy48_prep_r7_,
                                  {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, g.A_log.gpu_addr, g.dt_bias.gpu_addr,
                                   s_gdp_wy_w_.gpu_addr, s_gdp_wy_u_.gpu_addr, s_gdp_wy_kend_.gpu_addr,
                                   s_gdp_wy_qdec_.gpu_addr, s_gdp_wy_mqk_.gpu_addr, s_gdp_wy_gend_.gpu_addr},
                                  &wp, sizeof(wp), n_chunks, NemoChonkConfig::GDP_HEADS, 1, 128);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(use_wy48_dv16_ ? pso_gdp_wy48_scan_r8_dv16_ : pso_gdp_wy48_scan_r7_,
                                  {s_gdp_wy_w_.gpu_addr, s_gdp_wy_u_.gpu_addr, s_gdp_wy_kend_.gpu_addr,
                                   s_gdp_wy_qdec_.gpu_addr, s_gdp_wy_mqk_.gpu_addr, s_gdp_wy_gend_.gpu_addr,
                                   c.state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                                  &wp, sizeof(wp),
                                  use_wy48_dv16_ ? (NemoChonkConfig::GDP_HV / 16u) : (NemoChonkConfig::GDP_HV / 32u),
                                  NemoChonkConfig::GDP_HEADS, 1, 128);
            } else if (!capture_verify && B >= 64u) {
                struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, snap_tok; float q_scale; uint32_t snap_slot; } gp{
                    B, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                    NemoChonkConfig::GDP_HH, (uint32_t)c.cur, rs,
                    snap_tok, 1.0f / std::sqrt(128.0f), rs - 1u
                };
                bind_and_dispatch(pso_gdp_gram_tb16_,
                                  {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, g.A_log.gpu_addr, g.dt_bias.gpu_addr,
                                   c.state_ring.gpu_addr, s_gdp_y_.gpu_addr},
                                  &gp, sizeof(gp), NemoChonkConfig::GDP_HV / 16u, NemoChonkConfig::GDP_HEADS, 1, 128);
            } else if (!capture_verify && B >= 16u) {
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

        if (use_rag3d_r8_ && n_slots >= 8u) {
            GdpRaggedDescHost* gd = (GdpRaggedDescHost*)s_rag_gdp_desc_.cpu_ptr + (size_t)gi * MAX_SLOTS;
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& c = kv_[slots[i]].gdp[gi];
                gd[i] = { c.conv_ring.gpu_addr, c.state_ring.gpu_addr, i * k_per_slot, k_per_slot, (uint32_t)c.cur, (uint32_t)c.ring_slots };
            }
            uint64_t desc_a = s_rag_gdp_desc_.gpu_addr + (uint64_t)gi * MAX_SLOTS * sizeof(GdpRaggedDescHost);
            struct { uint32_t n_slots, D, in_stride, do_snap, H, DK, DV; float q_scale; } rp{
                n_slots, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM, capture_verify ? 1u : 0u,
                NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV, 1.0f / std::sqrt(128.0f)
            };
            bind_and_dispatch(pso_gdp_conv_rag_r8_,
                              {s_gdp_qkvg_.gpu_addr, s_gdp_qkv_c_.gpu_addr, g.conv1d.gpu_addr, desc_a},
                              &rp, sizeof(rp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, n_slots, 64);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_gdp_delta_rag_r8_,
                              {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, g.A_log.gpu_addr, g.dt_bias.gpu_addr,
                               s_gdp_y_.gpu_addr, desc_a},
                              &rp, sizeof(rp), NemoChonkConfig::GDP_HV / 4u, NemoChonkConfig::GDP_HEADS, n_slots, 128);
            mm_enc_barrier(ctx_);
        } else {
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& c = kv_[slots[i]].gdp[gi];
                uint64_t qkvg_off = (uint64_t)i * k_per_slot * NemoChonkConfig::GDP_QKVG_DIM * 2ull;
                uint64_t qkvc_off = (uint64_t)i * k_per_slot * NemoChonkConfig::GDP_QKV_DIM  * 2ull;
                struct { uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap, tree_br0_len; } cp{
                    k_per_slot, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM,
                    (uint32_t)c.cur, (uint32_t)c.ring_slots, capture_verify ? 1u : 0u, 0u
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
                    NemoChonkConfig::GDP_HH, (uint32_t)c.cur, (uint32_t)c.ring_slots,
                    capture_verify ? 1u : 0u, 1.0f / std::sqrt(128.0f), 0u
                };
                bind_and_dispatch(pso_gdp_delta_,
                                  {s_gdp_qkv_c_.gpu_addr + qkvc_off, s_gdp_db_.gpu_addr + db_off,
                                   g.A_log.gpu_addr, g.dt_bias.gpu_addr, c.state_ring.gpu_addr,
                                   s_gdp_y_.gpu_addr + y_off},
                                  &dp, sizeof(dp), NemoChonkConfig::GDP_HV / 4u, NemoChonkConfig::GDP_HEADS, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }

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
                         uint32_t tree_n_nodes = 0u, uint32_t tree_mask_lo = 0u, uint32_t tree_mask_hi = 0u) {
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
        // Sub-batched over IDX_SCORE_CAP_ELEMS (768 MiB) so scratch stays O(1) up to 1,048,576+ ctx!
        uint32_t total_len = start_pos + B;
        if (need_sparse) {
            uint32_t max_sub = (uint32_t)std::max<size_t>(1ull, IDX_SCORE_CAP_ELEMS / (size_t)total_len);
            if (max_sub < B && max_sub >= 32u) max_sub &= ~31u;
            for (uint32_t b0 = 0u; b0 < B; b0 += max_sub) {
                uint32_t sb     = std::min(max_sub, B - b0);
                uint32_t sp_cur = start_pos + b0;
                uint32_t sub_tl = sp_cur + sb;
                uint64_t q_a    = s_idx_q_.gpu_addr   + (uint64_t)b0 * NemoChonkConfig::IDX_Q_DIM * 2ull;
                uint64_t w_a    = s_idx_w_.gpu_addr   + (uint64_t)b0 * NemoChonkConfig::IDX_HEADS * 4ull;
                uint64_t sel_a  = s_idx_sel_.gpu_addr + (uint64_t)b0 * NemoChonkConfig::DSA_TOPK * sizeof(int32_t);
                if (sb >= 16u && tree_n_nodes == 0u) {
                    struct { uint32_t B, start_pos, total_len, _pad; } sp{sb, sp_cur, sub_tl, 0u};
                    bind_and_dispatch(pso_idx_score_nax_,
                                      {q_a, c.idx_k_cache.gpu_addr, w_a, s_idx_scores_.gpu_addr},
                                      &sp, sizeof(sp), (sub_tl + 63u) >> 6, (sb + 31u) >> 5, 1, 128);
                } else {
                    struct { uint32_t B, start_pos, total_len, tree_n_nodes, tree_mask_lo, tree_mask_hi; } sp{
                        sb, sp_cur, sub_tl, tree_n_nodes, tree_mask_lo, tree_mask_hi
                    };
                    bind_and_dispatch(pso_idx_score_,
                                      {q_a, c.idx_k_cache.gpu_addr, w_a, s_idx_scores_.gpu_addr},
                                      &sp, sizeof(sp), (sub_tl + 63u) >> 6, sb, 1, 128);
                }
                mm_enc_barrier(ctx_);

                struct { uint32_t B, start_pos, total_len, topk; } tp{sb, sp_cur, sub_tl, NemoChonkConfig::DSA_TOPK};
                bind_and_dispatch(use_idx_topk_r10_ ? pso_idx_topk_r10_ : pso_idx_topk_,
                                  {s_idx_scores_.gpu_addr, sel_a},
                                  &tp, sizeof(tp), sb, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
        }

        // 4. MQA SDPA (Split-KV NAX for B=16..63 warm cache -> 4x TGs on 80 cores; Full-NAX for B>=64; exact MQA for B<16!)
        if (B >= 16u && B < 64u && total_len >= 512u && tree_n_nodes == 0u) {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; uint32_t num_splits; } ap{
                B, start_pos, need_sparse ? NemoChonkConfig::DSA_TOPK : 0u,
                NemoChonkConfig::DSA_QKV_DIM, 1.0f / std::sqrt(256.0f), 4u
            };
            bind_and_dispatch(pso_dsa_splitkv_,
                              {s_dsa_qkv_.gpu_addr, c.k_cache.gpu_addr, c.v_cache.gpu_addr, s_idx_sel_.gpu_addr,
                               s_dsa_po_.gpu_addr, s_dsa_pm_.gpu_addr, s_dsa_pl_.gpu_addr},
                              &ap, sizeof(ap), B, 4u, 1, 128);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_dsa_splitkv_merge_,
                              {s_dsa_po_.gpu_addr, s_dsa_pm_.gpu_addr, s_dsa_pl_.gpu_addr, s_dsa_o_.gpu_addr},
                              &ap, sizeof(ap), 16u, B, 1, 256);
        } else if (B >= 64u && tree_n_nodes == 0u) {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; } ap{
                B, start_pos, need_sparse ? NemoChonkConfig::DSA_TOPK : 0u,
                NemoChonkConfig::DSA_QKV_DIM, 1.0f / std::sqrt(256.0f)
            };
            bind_and_dispatch(use_dsa_sb64_ ? pso_dsa_pf_sb64_ : pso_dsa_pf_reg_,
                              {s_dsa_qkv_.gpu_addr, c.k_cache.gpu_addr, c.v_cache.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr},
                              &ap, sizeof(ap), B, 1, 1, 64);
        } else {
            struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; uint32_t tree_n_nodes, tree_mask_lo, tree_mask_hi; } ap{
                B, start_pos, need_sparse ? NemoChonkConfig::DSA_TOPK : 0u,
                NemoChonkConfig::DSA_QKV_DIM, 1.0f / std::sqrt(256.0f),
                tree_n_nodes, tree_mask_lo, tree_mask_hi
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

    // Tightly packed wave-batched DSA Lightning Indexer for multi-slot uniform/ragged batches.
    // Packs each sparse slot using its exact `r_tl` (NOT max_ctx_!) into fixed 768 MiB s_idx_scores_,
    // flushing a wave only if total elements exceed IDX_SCORE_CAP_ELEMS (single wave for c64 up to 512K!).
    void encode_dsa_indexer_batch_waves(int di, const uint32_t* slots, uint32_t n_slots,
                                        const uint32_t* row_offs, const uint32_t* row_lens,
                                        uint32_t uniform_k, bool is_mtp, uint32_t mtp_pos_off) {
        struct WaveItem {
            uint32_t row_off;
            uint32_t row_len;
            uint32_t start_pos;
            uint32_t total_len;
            uint64_t sc_byte_off;
        };
        WaveItem wave[MAX_SLOTS * 2u];
        uint32_t n_wave = 0u;
        size_t used_elems = 0ull;

        auto flush_wave = [&]() {
            if (n_wave == 0u) return;
            mm_enc_barrier(ctx_);
            for (uint32_t w = 0u; w < n_wave; ++w) {
                const auto& it = wave[w];
                uint64_t sel_off = (uint64_t)it.row_off * NemoChonkConfig::DSA_TOPK * sizeof(int32_t);
                struct { uint32_t B, start_pos, total_len, topk; } tp{
                    it.row_len, it.start_pos, it.total_len, NemoChonkConfig::DSA_TOPK
                };
                bind_and_dispatch(use_idx_topk_r10_ ? pso_idx_topk_r10_ : pso_idx_topk_,
                                  {s_idx_scores_.gpu_addr + it.sc_byte_off, s_idx_sel_.gpu_addr + sel_off},
                                  &tp, sizeof(tp), it.row_len, 1, 1, 256);
            }
            mm_enc_barrier(ctx_);
            n_wave = 0u;
            used_elems = 0ull;
        };

        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& kv = kv_[slots[i]];
            const auto& c  = is_mtp ? kv.mtp_dsa : kv.dsa[di];
            uint32_t off   = row_offs ? row_offs[i] : (i * uniform_k);
            uint32_t len   = row_lens ? row_lens[i] : uniform_k;
            uint32_t sp    = is_mtp ? (kv.mtp_pos + mtp_pos_off) : kv.seq_len;
            uint32_t tl    = sp + len;
            if (tl <= NemoChonkConfig::DSA_TOPK) continue;

            uint32_t max_sub = (uint32_t)std::max<size_t>(1ull, IDX_SCORE_CAP_ELEMS / (size_t)tl);
            for (uint32_t r0 = 0u; r0 < len; r0 += max_sub) {
                uint32_t rlen = std::min(max_sub, len - r0);
                uint32_t r_sp = sp + r0;
                uint32_t r_tl = r_sp + rlen;
                size_t need_elems  = (size_t)rlen * (size_t)r_tl;
                size_t aligned_off = (used_elems + 63ull) & ~63ull;
                if (n_wave > 0u && (aligned_off + need_elems > IDX_SCORE_CAP_ELEMS || n_wave >= MAX_SLOTS * 2u)) {
                    flush_wave();
                    aligned_off = 0ull;
                }
                uint64_t q_off   = (uint64_t)(off + r0) * NemoChonkConfig::IDX_Q_DIM * 2ull;
                uint64_t w_off   = (uint64_t)(off + r0) * NemoChonkConfig::IDX_HEADS * 4ull;
                uint64_t sc_off  = (uint64_t)aligned_off * 4ull;
                if (rlen >= 16u) {
                    struct { uint32_t B, start_pos, total_len, _pad; } scp{rlen, r_sp, r_tl, 0u};
                    bind_and_dispatch(pso_idx_score_nax_,
                                      {s_idx_q_.gpu_addr + q_off, c.idx_k_cache.gpu_addr,
                                       s_idx_w_.gpu_addr + w_off, s_idx_scores_.gpu_addr + sc_off},
                                      &scp, sizeof(scp), (r_tl + 63u) >> 6, (rlen + 31u) >> 5, 1, 128);
                } else {
                    struct { uint32_t B, start_pos, total_len, tree_br0_len, tree_skip_lo, tree_skip_hi; } scp{
                        rlen, r_sp, r_tl, 0u, 0u, 0u
                    };
                    bind_and_dispatch(pso_idx_score_,
                                      {s_idx_q_.gpu_addr + q_off, c.idx_k_cache.gpu_addr,
                                       s_idx_w_.gpu_addr + w_off, s_idx_scores_.gpu_addr + sc_off},
                                      &scp, sizeof(scp), (r_tl + 63u) >> 6, rlen, 1, 128);
                }
                wave[n_wave++] = {off + r0, rlen, r_sp, r_tl, sc_off};
                used_elems = aligned_off + need_elems;
            }
        }
        flush_wave();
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

        const bool do_rag3d = (use_rag3d_r8_ && n_slots >= 8u);
        uint32_t dsa_layer_idx = is_mtp ? NemoChonkConfig::NUM_DSA_LAYERS : (uint32_t)di;
        uint64_t dsa_desc_a = s_rag_dsa_desc_.gpu_addr + (uint64_t)dsa_layer_idx * MAX_SLOTS * sizeof(DsaRaggedDescHost);
        struct { uint32_t n_slots, max_row_len, qkv_stride, topk; float eps, w_scale, sdpa_scale; uint32_t pad; } drp{
            n_slots, k_per_slot, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::DSA_TOPK,
            NemoChonkConfig::IDX_NORM_EPS, 1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS),
            1.0f / std::sqrt(256.0f), 0u
        };
        if (do_rag3d) {
            DsaRaggedDescHost* dd = (DsaRaggedDescHost*)s_rag_dsa_desc_.cpu_ptr + (size_t)dsa_layer_idx * MAX_SLOTS;
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& kv = kv_[slots[i]];
                const auto& c = is_mtp ? kv.mtp_dsa : kv.dsa[di];
                uint32_t sp = is_mtp ? (kv.mtp_pos + mtp_pos_off) : kv.seq_len;
                dd[i] = { c.k_cache.gpu_addr, c.v_cache.gpu_addr, c.idx_k_cache.gpu_addr,
                          i * k_per_slot, k_per_slot, sp, (sp + k_per_slot > NemoChonkConfig::DSA_TOPK) ? NemoChonkConfig::DSA_TOPK : 0u };
            }
            bind_and_dispatch(pso_dsa_kvw_rag_r8_,
                              {s_dsa_qkv_.gpu_addr, s_idx_kw_.gpu_addr, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                               s_idx_w_.gpu_addr, dsa_desc_a},
                              &drp, sizeof(drp), k_per_slot, 1, n_slots, 256);
        } else {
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
        }
        if (any_sparse) {
            encode_bf16_linear(s_idx_qin_.gpu_addr, d.idx_wq_b.gpu_addr, s_idx_q_.gpu_addr,
                               B_tot, NemoChonkConfig::IDX_Q_DIM, NemoChonkConfig::H, 0u);
        }
        mm_enc_barrier(ctx_);

        if (any_sparse) {
            encode_dsa_indexer_batch_waves(di, slots, n_slots, nullptr, nullptr, k_per_slot, is_mtp, mtp_pos_off);
        }

        if (do_rag3d) {
            if (dsa_sdpa_r10_mode_ >= 1) {
                bind_and_dispatch(pso_dsa_sdpa_g4_r10_,
                                  {s_dsa_qkv_.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr, dsa_desc_a},
                                  &drp, sizeof(drp), 4u, k_per_slot, n_slots, 128);
            } else {
                bind_and_dispatch(pso_dsa_sdpa_rag_r8_,
                                  {s_dsa_qkv_.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr, dsa_desc_a},
                                  &drp, sizeof(drp), NemoChonkConfig::DSA_Q_HEADS, k_per_slot, n_slots, 128);
            }
        } else {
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
    void encode_moe(const MoeWeights& m, uint32_t B, bool allow_split_r7 = false) {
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
            bind_and_dispatch(pso_moe_w2_b1_r4_,
                              {s_moe_mid_.gpu_addr, s_exp_ids_.gpu_addr, m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                              &dp, sizeof(dp), (NemoChonkConfig::LATENT_DIM + 7u) >> 3, NemoChonkConfig::TOP_K, 1, 128);
            mm_enc_barrier(ctx_);
        } else {
            // Overlap sh_w2 (25 MB) with router_topk_and_bucket_512 (1 TG) -> ZERO DRAM contention with MXFP4 routed experts!
            encode_bf16_linear(s_sh_h_.gpu_addr, m.sh_w2.gpu_addr, s_sh_out_.gpu_addr,
                               B, NemoChonkConfig::H, NemoChonkConfig::SH_INTER, 0u);
            bool use_3bkt = (use_3bkt_r8_ && allow_split_r7 && B >= moe_split_min_b_ && B <= moe_3bkt_max_b_ && moe_split_thresh_ < 999);
            bool use_nax  = (B > moe_3bkt_max_b_);
            bool use_split_r7 = (!use_3bkt && allow_split_r7 && !use_nax && B >= moe_split_min_b_ && B <= 128u && moe_split_thresh_ < 999);

            // R8 Prefill mode selection for B >= 192
            int eff_r8_m = (use_nax && use_moe_r6_ && use_moe_w2_contig_) ? moe_r8_mode_ : 0;
            bool r8_use_m64  = (eff_r8_m == 1) || (eff_r8_m == 3 && B < 3072u);
            bool r8_use_m128 = (eff_r8_m == 2) || (eff_r8_m == 3 && B >= 3072u);
            bool r8_use_db64 = (eff_r8_m == 4);
            bool r9_use_m64  = (eff_r8_m == 5);

            if (use_3bkt) {
                // Move 37 R8: 1-TG Fused Router + 3-Bucket Concurrent Wave (c<=th0 GEMV + th0<c<=16 NAX16-DB + c>16 NAX64-4SG!)
                struct { uint32_t B, E, top_k, split_thresh, mid_tile_off, hi_tile_off; float scale; } b3p{
                    B, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::TOP_K,
                    (uint32_t)std::max(0, moe_split_thresh_), 2048u, 4096u, NemoChonkConfig::ROUTED_SCALE
                };
                bind_and_dispatch(pso_rtr_bkt_3bkt_r8_,
                                  {s_router_lg_.gpu_addr, m.router_biases.gpu_addr,
                                   s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                   s_moe_ind_all_.gpu_addr},
                                  &b3p, sizeof(b3p), 1, 1, 1, 256);
                mm_enc_barrier(ctx_);
            } else if (!use_nax && B <= 128u) {
                if (use_split_r7) {
                    // Move 37 R7: Fused 1-TG Router Top-10 + Count-Split 512E Bucket Builder (B<=128)!
                    struct { uint32_t B, E, top_k, split_thresh, hi_tile_off; float scale; } sbp{
                        B, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::TOP_K,
                        (uint32_t)std::max(0, moe_split_thresh_), 2048u, NemoChonkConfig::ROUTED_SCALE
                    };
                    bind_and_dispatch(pso_rtr_bkt_split_r7_,
                                      {s_router_lg_.gpu_addr, m.router_biases.gpu_addr,
                                       s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                       s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                       s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr,
                                       s_moe_ind_hi_w1_.gpu_addr, s_moe_ind_hi_w2_.gpu_addr},
                                      &sbp, sizeof(sbp), 1, 1, 1, 256);
                } else {
                    // FUSED router top-10 + 512-expert bucket sort in ONE dispatch (ZERO barrier between router & bucket!)
                    struct { uint32_t B, E, top_k, n_tiles_w1, n_tiles_w2, tile_m; float scale; } frp{
                        B, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::TOP_K,
                        NemoChonkConfig::MOE_INTER >> 3, NemoChonkConfig::LATENT_DIM >> 3, 16u,
                        NemoChonkConfig::ROUTED_SCALE
                    };
                    bind_and_dispatch(pso_router_bkt_r3_,
                                      {s_router_lg_.gpu_addr, m.router_biases.gpu_addr,
                                       s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                       s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                       s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr},
                                      &frp, sizeof(frp), 1, 1, 1, 256);
                }
                mm_enc_barrier(ctx_);
            } else {
                struct { uint32_t B, E, top_k; float scale; } rp{
                    B, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::TOP_K, NemoChonkConfig::ROUTED_SCALE
                };
                bind_and_dispatch(pso_router_,
                                  {s_router_lg_.gpu_addr, m.router_biases.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr},
                                  &rp, sizeof(rp), B, 1, 1, 32);
                mm_enc_barrier(ctx_);

                bool w2_bn128 = (use_nax && use_moe_r6_ && use_moe_w2_contig_ && use_moe_w2_bn128_ && B >= 3072u && !r8_use_m64 && !r8_use_m128 && !r8_use_db64 && !r9_use_m64);
                uint32_t nt_w1 = (r8_use_m64 || r8_use_m128) ? (NemoChonkConfig::MOE_INTER >> 5)
                               : (use_nax ? (NemoChonkConfig::MOE_INTER >> 6) : (NemoChonkConfig::MOE_INTER >> 3));
                uint32_t nt_w2 = (r8_use_m64 || r8_use_m128) ? (NemoChonkConfig::LATENT_DIM >> 5)
                               : (w2_bn128 ? (NemoChonkConfig::LATENT_DIM >> 7) : (use_nax ? (NemoChonkConfig::LATENT_DIM >> 6) : (NemoChonkConfig::LATENT_DIM >> 3)));
                uint32_t tm_bkt = (r8_use_m64 || r9_use_m64) ? 64u : (use_nax ? 128u : 16u);
                struct { uint32_t total_slots, num_experts, n_tiles_w1, n_tiles_w2, tile_m; } bp{
                    B * NemoChonkConfig::TOP_K, NemoChonkConfig::NUM_EXPERTS, nt_w1, nt_w2, tm_bkt
                };
                if (use_nax && use_moe_r6_ && use_moe_w2_contig_) {
                    // Alias inv_sorted [B*10 u32] into unused s_moe_x_sorted_ (zero extra RAM!)
                    bind_and_dispatch(pso_moe_bkt_r6_,
                                      {s_exp_ids_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr,
                                       s_moe_tiles_.gpu_addr, s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr, s_moe_x_sorted_.gpu_addr},
                                      &bp, sizeof(bp), 1, 1, 1, 256);
                } else {
                    bind_and_dispatch(pso_moe_bkt_r3_,
                                      {s_exp_ids_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr,
                                       s_moe_tiles_.gpu_addr, s_moe_ind_w1_.gpu_addr, s_moe_ind_w2_.gpu_addr},
                                      &bp, sizeof(bp), 1, 1, 1, 256);
                }
                mm_enc_barrier(ctx_);
            }

            if (use_3bkt) {
                struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
                };
                struct { uint32_t top_k, N, K, hi_tile_off; float clamp_scale; } gmp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, 2048u, NemoChonkConfig::RELU2_CLAMP
                };
                struct { uint32_t top_k, N, K, hi_tile_off; float clamp_scale; } ghp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, 4096u, NemoChonkConfig::RELU2_CLAMP
                };
                uint64_t ia = s_moe_ind_all_.gpu_addr;
                if (moe_split_thresh_ > 0) {
                    bind_and_dispatch_indirect(pso_moe_ver_w1_r3_,
                                               {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                               &gp, sizeof(gp), ia + 0ull, 128u);
                }
                bind_and_dispatch_indirect(pso_moe_nax16_db_w1_,
                                           {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                           &gmp, sizeof(gmp), ia + 32ull, 64u);
                bind_and_dispatch_indirect(pso_moe_nax64_r8_w1_,
                                           {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                           &ghp, sizeof(ghp), ia + 64ull, 128u);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
                };
                struct { uint32_t top_k, N, K, hi_tile_off; float clamp_scale; } dmp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, 2048u, NemoChonkConfig::RELU2_CLAMP
                };
                struct { uint32_t top_k, N, K, hi_tile_off; float clamp_scale; } dhp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, 4096u, NemoChonkConfig::RELU2_CLAMP
                };
                if (moe_split_thresh_ > 0) {
                    bind_and_dispatch_indirect(pso_moe_ver_w2_r3_,
                                               {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                               &dp, sizeof(dp), ia + 16ull, 128u);
                }
                bind_and_dispatch_indirect(pso_moe_nax16_db_w2_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                           &dmp, sizeof(dmp), ia + 48ull, 64u);
                bind_and_dispatch_indirect(pso_moe_nax64_r8_w2_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                           &dhp, sizeof(dhp), ia + 80ull, 128u);
                mm_enc_barrier(ctx_);
            } else if (use_nax && r9_use_m64) {
                // Move 37 R9: 8.5 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64 MXFP4 NAX!
                struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(pso_moe_w1_r9_m64_,
                                           {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);
                struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(pso_moe_w2_r9_m64_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);
            } else if (use_nax && r8_use_db64) {
                // Move 37 R8: 8-SG Double-Buffered BM=128 BN=64 BK=64 MXFP4 NAX (17 KiB, 1 barrier/K64!)
                struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(pso_moe_w1_r8_db64_,
                                           {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 256u);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(pso_moe_w2_contig_r8_db64_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 256u);
                mm_enc_barrier(ctx_);
            } else if (use_nax && (r8_use_m64 || r8_use_m128)) {
                // Move 37 R8: 8.5 KiB 3-TG/Core 4-SG BM=64/128 BN=32 BK=128 MXFP4 NAX!
                struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(r8_use_m64 ? pso_moe_w1_r8_4sg_ : pso_moe_w1_r8_4sg_m128_,
                                           {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(r8_use_m64 ? pso_moe_w2_contig_r8_4sg_ : pso_moe_w2_contig_r8_4sg_m128_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);
            } else if (use_nax && use_moe_r6_) {
                // Move 37 R6: Direct-Gather BM=128 BN=64 BK=128 8-SG Padded Ws[64*136] MXFP4 NAX (ZERO moe_gather_x!)
                struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(pso_moe_w1_r6_,
                                           {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 256u);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
                };
                if (use_moe_w2_contig_) {
                    // ZERO-SCATTER contiguous W2 write (BN=128 halves mid_sorted DRAM reads: 12x -> 6x!)
                    bind_and_dispatch_indirect((use_moe_w2_bn128_ && B >= 3072u) ? pso_moe_w2_bn128_r6_ : pso_moe_w2_contig_r6_,
                                               {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                               &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 256u);
                } else {
                    bind_and_dispatch_indirect(pso_moe_w2_r6_,
                                               {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                               &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 256u);
                }
                mm_enc_barrier(ctx_);
            } else if (use_nax) {
                // Zero-smA Sorted-Contiguous BM=128 MXFP4 NAX Prefill!
                struct { uint32_t total_slots, top_k, K; } gath{
                    B * NemoChonkConfig::TOP_K, NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM
                };
                bind_and_dispatch(pso_moe_gather_,
                                  {s_lat_in_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_x_sorted_.gpu_addr},
                                  &gath, sizeof(gath), B * NemoChonkConfig::TOP_K, 1, 1, 128);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(pso_moe_w1_bk128_,
                                           {s_moe_x_sorted_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
                };
                bind_and_dispatch_indirect(pso_moe_w2_bk128_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);
            } else {
                struct { uint32_t top_k, N, K; float clamp_scale; } gp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RELU2_CLAMP
                };
                struct { uint32_t top_k, N, K, hi_tile_off; float clamp_scale; } gnp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM, 2048u, NemoChonkConfig::RELU2_CLAMP
                };
                if (!use_split_r7 || moe_split_thresh_ > 0) {
                    bind_and_dispatch_indirect(pso_moe_ver_w1_r3_,
                                               {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                               &gp, sizeof(gp), s_moe_ind_w1_.gpu_addr, 128u);
                }
                if (use_split_r7) {
                    bind_and_dispatch_indirect(pso_moe_nax16_db_w1_,
                                               {s_lat_in_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w1_w.gpu_addr, m.exp_w1_s.gpu_addr, s_moe_mid_.gpu_addr},
                                               &gnp, sizeof(gnp), s_moe_ind_hi_w1_.gpu_addr, 64u);
                }
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; float clamp_scale; } dp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, NemoChonkConfig::RELU2_CLAMP
                };
                struct { uint32_t top_k, N, K, hi_tile_off; float clamp_scale; } dnp{
                    NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER, 2048u, NemoChonkConfig::RELU2_CLAMP
                };
                if (!use_split_r7 || moe_split_thresh_ > 0) {
                    bind_and_dispatch_indirect(pso_moe_ver_w2_r3_,
                                               {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                               &dp, sizeof(dp), s_moe_ind_w2_.gpu_addr, 128u);
                }
                if (use_split_r7) {
                    bind_and_dispatch_indirect(pso_moe_nax16_db_w2_,
                                               {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                                m.exp_w2_w.gpu_addr, m.exp_w2_s.gpu_addr, s_moe_out_.gpu_addr},
                                               &dnp, sizeof(dnp), s_moe_ind_hi_w2_.gpu_addr, 64u);
                }
                mm_enc_barrier(ctx_);
            }
        }

        // Combine 10 routed experts in latent space + routed_expert_norm(768)
        {
            struct { uint32_t B, top_k, N, K; float clamp_scale; } cp{
                B, NemoChonkConfig::TOP_K, NemoChonkConfig::LATENT_DIM, 0u, 0.0f
            };
            bool used_3bkt_now = (B > 1u && use_3bkt_r8_ && allow_split_r7 && B >= moe_split_min_b_ && B <= moe_3bkt_max_b_ && moe_split_thresh_ < 999);
            if (!used_3bkt_now && B > moe_3bkt_max_b_ && use_moe_r6_ && use_moe_w2_contig_) {
                bind_and_dispatch(pso_moe_comb_inv_r6_,
                                  {s_moe_out_.gpu_addr, s_moe_x_sorted_.gpu_addr, s_exp_w_.gpu_addr, m.latent_norm.gpu_addr, s_lat_out_.gpu_addr},
                                  &cp, sizeof(cp), B, 1, 1, 256);
            } else {
                bind_and_dispatch(pso_moe_comb_,
                                  {s_moe_out_.gpu_addr, s_exp_w_.gpu_addr, m.latent_norm.gpu_addr, s_lat_out_.gpu_addr},
                                  &cp, sizeof(cp), B, 1, 1, 256);
            }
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

    void encode_top4_conf(uint64_t logits_addr, uint64_t out_conf_addr, uint32_t B) {
        struct { uint32_t B, V, n_blocks; } ap{B, NemoChonkConfig::VOCAB_SIZE, 256u};
        bind_and_dispatch(pso_top4_1_, {logits_addr, s_top4_blk_.gpu_addr},
                          &ap, sizeof(ap), 256, B, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_top4_2_, {s_top4_blk_.gpu_addr, out_conf_addr},
                          &ap, sizeof(ap), B, 1, 1, 256);
    }

    void encode_filter_candidates(uint64_t logits_addr, uint32_t B, float max_margin) {
        last_topk_k_ = 0u;
        last_topk_stride_ = 0u;
        struct { uint32_t B, V, n_blocks; } ap{B, NemoChonkConfig::VOCAB_SIZE, 256u};
        bind_and_dispatch(pso_argmax1_, {logits_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                          &ap, sizeof(ap), 256, B, 1, 256);
        mm_enc_barrier(ctx_);
        if (use_filter_r10_) {
            last_cand_cap_ = 16384u;
            struct { uint32_t B, V, n_blocks, max_cand; float margin; } fp{
                B, NemoChonkConfig::VOCAB_SIZE, 256u, 16384u, max_margin
            };
            bind_and_dispatch(pso_filter_max_, {s_am_val_.gpu_addr, s_cand_rmax_.gpu_addr, s_cand_cnt_.gpu_addr},
                              &fp, sizeof(fp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_filter_ext_r10_,
                              {logits_addr, s_cand_rmax_.gpu_addr, s_cand_cnt_.gpu_addr, s_splitk_[0].gpu_addr, s_splitk_[1].gpu_addr},
                              &fp, sizeof(fp), 128, B, 1, 256);
        } else {
            last_cand_cap_ = 512u;
            struct { uint32_t B, V, n_blocks, max_cand; float margin; } fp{
                B, NemoChonkConfig::VOCAB_SIZE, 256u, 512u, max_margin
            };
            bind_and_dispatch(pso_filter_max_, {s_am_val_.gpu_addr, s_cand_rmax_.gpu_addr, s_cand_cnt_.gpu_addr},
                              &fp, sizeof(fp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_filter_ext_,
                              {logits_addr, s_cand_rmax_.gpu_addr, s_cand_cnt_.gpu_addr, s_cand_val_.gpu_addr, s_cand_idx_.gpu_addr},
                              &fp, sizeof(fp), 128, B, 1, 256);
        }
    }

    void encode_filter_candidates_row(uint64_t logits_addr, uint32_t dst_row, float max_margin) {
        last_topk_k_ = 0u;
        last_topk_stride_ = 0u;
        last_cand_cap_ = 512u;
        struct { uint32_t B, V, n_blocks; } ap{1u, NemoChonkConfig::VOCAB_SIZE, 256u};
        bind_and_dispatch(pso_argmax1_, {logits_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                          &ap, sizeof(ap), 256, 1, 1, 256);
        mm_enc_barrier(ctx_);
        struct { uint32_t B, V, n_blocks, max_cand; float margin; } fp{
            1u, NemoChonkConfig::VOCAB_SIZE, 256u, 512u, max_margin
        };
        uint64_t rmax_a = s_cand_rmax_.gpu_addr + (uint64_t)dst_row * 4ull;
        uint64_t cnt_a  = s_cand_cnt_.gpu_addr  + (uint64_t)dst_row * 4ull;
        uint64_t val_a  = s_cand_val_.gpu_addr  + (uint64_t)dst_row * 512ull * 4ull;
        uint64_t idx_a  = s_cand_idx_.gpu_addr  + (uint64_t)dst_row * 512ull * sizeof(int32_t);
        bind_and_dispatch(pso_filter_max_, {s_am_val_.gpu_addr, rmax_a, cnt_a},
                          &fp, sizeof(fp), 1, 1, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_filter_ext_, {logits_addr, rmax_a, cnt_a, val_a, idx_a},
                          &fp, sizeof(fp), 128, 1, 1, 256);
    }

    // Exact Zero-RSS GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203 inspired — aliases s_splitk_ buffers!)
    void encode_topk_dyn(uint64_t logits_addr, uint32_t B, uint32_t K) {
        uint32_t chunks = (NemoChonkConfig::VOCAB_SIZE + 1023u) >> 10; // 256
        struct { uint32_t B, V, K, chunks; } tp{B, NemoChonkConfig::VOCAB_SIZE, K, chunks};
        bind_and_dispatch(pso_topk_s1_, {logits_addr, s_splitk_[0].gpu_addr, s_splitk_[1].gpu_addr},
                          &tp, sizeof(tp), chunks, B, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_topk_s2_,
                          {s_splitk_[0].gpu_addr, s_splitk_[1].gpu_addr,
                           s_cand_val_.gpu_addr, s_cand_idx_.gpu_addr, s_out_tok_.gpu_addr},
                          &tp, sizeof(tp), B, 1, 1, 256);
        last_topk_k_ = K;
        last_topk_stride_ = K;
    }

    // Single-row Top-K into fixed 64-stride slot `dst_row` inside s_cand_val_/s_cand_idx_ (for Single-CB multi-step drafting!)
    void encode_topk_dyn_row(uint64_t logits_addr, uint32_t dst_row, uint32_t K) {
        uint32_t chunks = (NemoChonkConfig::VOCAB_SIZE + 1023u) >> 10; // 256
        struct { uint32_t B, V, K, chunks; } tp{1u, NemoChonkConfig::VOCAB_SIZE, K, chunks};
        uint64_t val_a = s_cand_val_.gpu_addr + (uint64_t)dst_row * 64ull * 4ull;
        uint64_t idx_a = s_cand_idx_.gpu_addr + (uint64_t)dst_row * 64ull * sizeof(int32_t);
        bind_and_dispatch(pso_topk_s1_, {logits_addr, s_splitk_[0].gpu_addr, s_splitk_[1].gpu_addr},
                          &tp, sizeof(tp), chunks, 1, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_topk_s2_,
                          {s_splitk_[0].gpu_addr, s_splitk_[1].gpu_addr, val_a, idx_a, s_out_tok_.gpu_addr},
                          &tp, sizeof(tp), 1, 1, 1, 256);
        last_topk_k_ = K;
        last_topk_stride_ = 64u;
    }

    void encode_gpu_sample_topk(uint32_t row, uint32_t K, float temp, float min_p, float top_p, float u_rand, uint64_t out_tok_addr) {
        struct { uint32_t K; float inv_t, min_p, top_p, u_rand; } sp{
            K, 1.0f / temp, (min_p > 0.0f) ? min_p : 0.0f, top_p, u_rand
        };
        uint64_t val_a = s_cand_val_.gpu_addr + (uint64_t)row * 64ull * 4ull;
        uint64_t idx_a = s_cand_idx_.gpu_addr + (uint64_t)row * 64ull * sizeof(int32_t);
        bind_and_dispatch(pso_gpu_samp_topk_, {val_a, idx_a, out_tok_addr}, &sp, sizeof(sp), 1, 1, 1, 64);
    }

    void encode_gpu_sample_cand_r5(uint32_t row, float temp, float min_p, float top_p, float u_rand, uint64_t out_tok_addr) {
        struct { uint32_t max_cand; float inv_t, min_p, top_p, u_rand; } sp{
            512u, 1.0f / temp, (min_p > 0.0f) ? min_p : 0.0f, top_p, u_rand
        };
        uint64_t rmax_a = s_cand_rmax_.gpu_addr + (uint64_t)row * 4ull;
        uint64_t cnt_a  = s_cand_cnt_.gpu_addr  + (uint64_t)row * 4ull;
        uint64_t val_a  = s_cand_val_.gpu_addr  + (uint64_t)row * 512ull * 4ull;
        uint64_t idx_a  = s_cand_idx_.gpu_addr  + (uint64_t)row * 512ull * sizeof(int32_t);
        bind_and_dispatch(pso_gpu_samp_cand_r5_, {rmax_a, cnt_a, val_a, idx_a, out_tok_addr},
                          &sp, sizeof(sp), 1, 1, 1, 256);
    }

    void build_dist_from_gpu_ts(uint32_t row, const SampleParams& sp, SparseDist& out,
                                std::vector<std::pair<float, int32_t>>& scratch) {
        prof_cand_calls_.fetch_add(1u, std::memory_order_relaxed);
        if (last_topk_k_ > 0u && sp.top_k >= 1 && (uint32_t)sp.top_k <= last_topk_k_) {
            const float* vals   = (const float*)s_cand_val_.cpu_ptr   + (size_t)row * last_topk_stride_;
            const int32_t* idxs = (const int32_t*)s_cand_idx_.cpu_ptr + (size_t)row * last_topk_stride_;
            build_filtered_dist_from_topk(vals, idxs, last_topk_k_, sp, out);
            return;
        }
        uint32_t cnt = ((const uint32_t*)s_cand_cnt_.cpu_ptr)[row];
        if (cnt > 0u && cnt <= last_cand_cap_) {
            float rmax = ((const float*)s_cand_rmax_.cpu_ptr)[row];
            const float* vals   = (last_cand_cap_ > 512u)
                ? ((const float*)s_splitk_[0].cpu_ptr   + (size_t)row * last_cand_cap_)
                : ((const float*)s_cand_val_.cpu_ptr    + (size_t)row * 512ull);
            const int32_t* idxs = (last_cand_cap_ > 512u)
                ? ((const int32_t*)s_splitk_[1].cpu_ptr + (size_t)row * last_cand_cap_)
                : ((const int32_t*)s_cand_idx_.cpu_ptr  + (size_t)row * 512ull);
            build_filtered_dist_from_cands(vals, idxs, cnt, rmax, sp, out, scratch);
        } else {
            prof_cand_overflows_.fetch_add(1u, std::memory_order_relaxed);
            build_filtered_dist(last_logits(row), NemoChonkConfig::VOCAB_SIZE, sp, out, scratch);
        }
    }

    void build_dist_from_gpu(uint32_t row, const SampleParams& sp, SparseDist& out) {
        build_dist_from_gpu_ts(row, sp, out, sample_scratch_);
    }

    static float sample_margin(const SampleParams& sp) {
        if (sp.temperature <= 1e-6f) return 0.5f;
        float log_mp = (sp.min_p > 0.0f) ? -std::log(sp.min_p) : 15.5f;
        return std::min(15.5f, log_mp) * sp.temperature + 0.05f;
    }

    // ---- Single-Slot Forward Pass (Prefill / AR / Verify / 2-Branch Tree Verify) ----
    void forward_tokens_slot(uint32_t slot, const int32_t* ids, uint32_t B,
                             bool compute_logits, bool all_logits, bool capture_verify,
                             uint32_t tree_parent_packed = 0u, uint32_t tree_n_nodes = 0u,
                             uint32_t tree_mask_lo = 0u, uint32_t tree_mask_hi = 0u,
                             bool extract_cands = false, float cand_margin = 12.0f,
                             uint32_t snap_tok = 0u, bool prime_mtp_inline = false,
                             uint32_t topk_req = 0u) {
        auto& kv = kv_[slot];
        std::memcpy(s_token_ids_.cpu_ptr, ids, B * sizeof(int32_t));
        uint32_t start_pos = kv.seq_len;
        bf16_r8_active_ = (use_bf16_r8_ && B >= 13u && B <= 32u && (start_pos >= 64u || kv.pld.prompt_len() >= 128u));

        wait_pending_dma_gpu();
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
                encode_gdp_attn(blk.gdp, kv.gdp[blk.spec.gdp_idx], B, capture_verify, tree_parent_packed, snap_tok);
            } else {
                encode_dsa_attn(blk.dsa, kv.dsa[blk.spec.dsa_idx], B, start_pos, tree_n_nodes, tree_mask_lo, tree_mask_hi);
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
                    encode_moe(blk.moe, B, use_c1_pld_3bkt_ && B >= moe_split_min_b_ && B <= moe_3bkt_max_b_ && start_pos > 0u);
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
            if (topk_req >= 1u && topk_req <= 64u) encode_topk_dyn(s_logits_.gpu_addr, lb, topk_req);
            else if (extract_cands)                encode_filter_candidates(s_logits_.gpu_addr, lb, cand_margin);
            else { last_topk_k_ = 0u;              encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, lb); }
        }

        if (prime_mtp_inline && w_.mtp.loaded) {
            if (start_pos == 0u && B > 1u) {
                encode_mtp_kv_only(slot, s_final_h_.gpu_addr, s_token_ids_.gpu_addr + sizeof(int32_t), B - 1u, 0u);
            } else if (start_pos > 0u && kv.mtp_pos == start_pos - 1u) {
                encode_mtp_kv_only(slot, kv.mtp_h_save.gpu_addr, s_token_ids_.gpu_addr, 1u, start_pos - 1u);
                if (B > 1u) {
                    encode_mtp_kv_only(slot, s_final_h_.gpu_addr, s_token_ids_.gpu_addr + sizeof(int32_t), B - 1u, start_pos);
                }
            }
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (!capture_verify) kv.seq_len += B;
    }

    void encode_gdp_attn_batch_ragged(const GdpWeights& g, int gi, const uint32_t* slots,
                                      uint32_t n_slots, const uint32_t* row_offs, const uint32_t* row_lens,
                                      uint32_t B_tot, bool capture_verify) {
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wqkvg.gpu_addr, s_gdp_qkvg_.gpu_addr,
                           B_tot, NemoChonkConfig::GDP_QKVG_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, g.wdb.gpu_addr, s_gdp_db_.gpu_addr,
                           B_tot, NemoChonkConfig::GDP_DB_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);

        uint32_t max_len = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) if (row_lens[i] > max_len) max_len = row_lens[i];
        if (use_rag3d_r8_ && n_slots >= 8u && (capture_verify || max_len < 16u)) {
            GdpRaggedDescHost* gd = (GdpRaggedDescHost*)s_rag_gdp_desc_.cpu_ptr + (size_t)gi * MAX_SLOTS;
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& c = kv_[slots[i]].gdp[gi];
                gd[i] = { c.conv_ring.gpu_addr, c.state_ring.gpu_addr, row_offs[i], row_lens[i], (uint32_t)c.cur, (uint32_t)c.ring_slots };
            }
            uint64_t desc_a = s_rag_gdp_desc_.gpu_addr + (uint64_t)gi * MAX_SLOTS * sizeof(GdpRaggedDescHost);
            struct { uint32_t n_slots, D, in_stride, do_snap, H, DK, DV; float q_scale; } rp{
                n_slots, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM, capture_verify ? 1u : 0u,
                NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV, 1.0f / std::sqrt(128.0f)
            };
            bind_and_dispatch(pso_gdp_conv_rag_r8_,
                              {s_gdp_qkvg_.gpu_addr, s_gdp_qkv_c_.gpu_addr, g.conv1d.gpu_addr, desc_a},
                              &rp, sizeof(rp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, n_slots, 64);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_gdp_delta_rag_r8_,
                              {s_gdp_qkv_c_.gpu_addr, s_gdp_db_.gpu_addr, g.A_log.gpu_addr, g.dt_bias.gpu_addr,
                               s_gdp_y_.gpu_addr, desc_a},
                              &rp, sizeof(rp), NemoChonkConfig::GDP_HV / 4u, NemoChonkConfig::GDP_HEADS, n_slots, 128);
            mm_enc_barrier(ctx_);
        } else {
        bool any_conv_tail = false;
        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& c = kv_[slots[i]].gdp[gi];
            uint32_t off = row_offs[i], len = row_lens[i];
            uint64_t qkvg_off = (uint64_t)off * NemoChonkConfig::GDP_QKVG_DIM * 2ull;
            uint64_t qkvc_off = (uint64_t)off * NemoChonkConfig::GDP_QKV_DIM  * 2ull;
            struct { uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap, tree_br0_len; } cp{
                len, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM,
                (uint32_t)c.cur, (uint32_t)c.ring_slots, capture_verify ? 1u : 0u, 0u
            };
            if (!capture_verify && len >= 32u) {
                bind_and_dispatch(pso_gdp_conv_pf_,
                                  {s_gdp_qkvg_.gpu_addr + qkvg_off, s_gdp_qkv_c_.gpu_addr + qkvc_off,
                                   g.conv1d.gpu_addr, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 255u) / 256u, len, 1, 256);
                any_conv_tail = true;
            } else {
                bind_and_dispatch(pso_gdp_conv_,
                                  {s_gdp_qkvg_.gpu_addr + qkvg_off, s_gdp_qkv_c_.gpu_addr + qkvc_off,
                                   g.conv1d.gpu_addr, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 63u) / 64u, 1, 1, 64);
            }
        }
        mm_enc_barrier(ctx_);
        if (any_conv_tail) {
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& c = kv_[slots[i]].gdp[gi];
                uint32_t off = row_offs[i], len = row_lens[i];
                if (len < 32u) continue;
                uint64_t qkvg_off = (uint64_t)off * NemoChonkConfig::GDP_QKVG_DIM * 2ull;
                struct { uint32_t B, D, in_stride, cur_slot, ring_slots, do_snap, tree_br0_len; } cp{
                    len, NemoChonkConfig::GDP_QKV_DIM, NemoChonkConfig::GDP_QKVG_DIM,
                    (uint32_t)c.cur, (uint32_t)c.ring_slots, 0u, 0u
                };
                bind_and_dispatch(pso_gdp_conv_tail_,
                                  {s_gdp_qkvg_.gpu_addr + qkvg_off, c.conv_ring.gpu_addr},
                                  &cp, sizeof(cp), (NemoChonkConfig::GDP_QKV_DIM + 255u) / 256u, 1, 1, 256);
            }
            mm_enc_barrier(ctx_);
        }

        for (uint32_t i = 0; i < n_slots; ++i) {
            const auto& c = kv_[slots[i]].gdp[gi];
            uint32_t off = row_offs[i], len = row_lens[i];
            uint64_t qkvc_off = (uint64_t)off * NemoChonkConfig::GDP_QKV_DIM * 2ull;
            uint64_t db_off   = (uint64_t)off * NemoChonkConfig::GDP_DB_DIM  * 2ull;
            uint64_t y_off    = (uint64_t)off * NemoChonkConfig::GDP_OUT_DIM * 2ull;
            if (!capture_verify && len >= 64u) {
                struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, snap_tok; float q_scale; uint32_t snap_slot; } gp{
                    len, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                    NemoChonkConfig::GDP_HH, (uint32_t)c.cur, (uint32_t)c.ring_slots,
                    0u, 1.0f / std::sqrt(128.0f), (uint32_t)(c.ring_slots - 1)
                };
                bind_and_dispatch(pso_gdp_gram_tb16_,
                                  {s_gdp_qkv_c_.gpu_addr + qkvc_off, s_gdp_db_.gpu_addr + db_off,
                                   g.A_log.gpu_addr, g.dt_bias.gpu_addr, c.state_ring.gpu_addr,
                                   s_gdp_y_.gpu_addr + y_off},
                                  &gp, sizeof(gp), NemoChonkConfig::GDP_HV / 16u, NemoChonkConfig::GDP_HEADS, 1, 128);
            } else if (!capture_verify && len >= 16u) {
                struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, do_snap; float q_scale; uint32_t tree_br0_len; } dp{
                    len, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                    NemoChonkConfig::GDP_HH, (uint32_t)c.cur, (uint32_t)c.ring_slots,
                    0u, 1.0f / std::sqrt(128.0f), 0u
                };
                bind_and_dispatch(pso_gdp_delta_4dv_,
                                  {s_gdp_qkv_c_.gpu_addr + qkvc_off, s_gdp_db_.gpu_addr + db_off,
                                   g.A_log.gpu_addr, g.dt_bias.gpu_addr, c.state_ring.gpu_addr,
                                   s_gdp_y_.gpu_addr + y_off},
                                  &dp, sizeof(dp), NemoChonkConfig::GDP_HV / 8u, NemoChonkConfig::GDP_HEADS, 1, 64);
            } else {
                struct { uint32_t B, H, DK, DV, HH, cur_slot, ring_slots, do_snap; float q_scale; uint32_t tree_br0_len; } dp{
                    len, NemoChonkConfig::GDP_HEADS, NemoChonkConfig::GDP_HK, NemoChonkConfig::GDP_HV,
                    NemoChonkConfig::GDP_HH, (uint32_t)c.cur, (uint32_t)c.ring_slots,
                    capture_verify ? 1u : 0u, 1.0f / std::sqrt(128.0f), 0u
                };
                bind_and_dispatch(pso_gdp_delta_,
                                  {s_gdp_qkv_c_.gpu_addr + qkvc_off, s_gdp_db_.gpu_addr + db_off,
                                   g.A_log.gpu_addr, g.dt_bias.gpu_addr, c.state_ring.gpu_addr,
                                   s_gdp_y_.gpu_addr + y_off},
                                  &dp, sizeof(dp), NemoChonkConfig::GDP_HV / 4u, NemoChonkConfig::GDP_HEADS, 1, 128);
            }
        }
        mm_enc_barrier(ctx_);
        }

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

    void encode_dsa_attn_batch_ragged(const DsaWeights& d, int di, const uint32_t* slots,
                                      uint32_t n_slots, const uint32_t* row_offs, const uint32_t* row_lens,
                                      uint32_t B_tot) {
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.wqkv.gpu_addr, s_dsa_qkv_.gpu_addr,
                           B_tot, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.idx_wkw.gpu_addr, s_idx_kw_.gpu_addr,
                           B_tot, NemoChonkConfig::IDX_KW_DIM, NemoChonkConfig::H, 0u);
        bool any_sparse = false;
        for (uint32_t i = 0; i < n_slots; ++i) {
            if (kv_[slots[i]].seq_len + row_lens[i] > NemoChonkConfig::DSA_TOPK) any_sparse = true;
        }
        if (any_sparse) {
            struct { uint32_t B, D; float eps; } lp{B_tot, NemoChonkConfig::H, NemoChonkConfig::IDX_NORM_EPS};
            bind_and_dispatch(pso_ln_,
                              {s_norm_attn_.gpu_addr, d.idx_q_norm_w.gpu_addr, d.idx_q_norm_b.gpu_addr, s_idx_qin_.gpu_addr},
                              &lp, sizeof(lp), B_tot, 1, 1, 256);
        }
        mm_enc_barrier(ctx_);

        uint32_t max_len = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) if (row_lens[i] > max_len) max_len = row_lens[i];
        const bool do_rag3d = (use_rag3d_r8_ && n_slots >= 8u);
        uint64_t dsa_desc_a = s_rag_dsa_desc_.gpu_addr + (uint64_t)di * MAX_SLOTS * sizeof(DsaRaggedDescHost);
        struct { uint32_t n_slots, max_row_len, qkv_stride, topk; float eps, w_scale, sdpa_scale; uint32_t pad; } drp{
            n_slots, max_len, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::DSA_TOPK,
            NemoChonkConfig::IDX_NORM_EPS, 1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS),
            1.0f / std::sqrt(256.0f), 0u
        };
        if (do_rag3d) {
            DsaRaggedDescHost* dd = (DsaRaggedDescHost*)s_rag_dsa_desc_.cpu_ptr + (size_t)di * MAX_SLOTS;
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& kv = kv_[slots[i]];
                const auto& c = kv.dsa[di];
                uint32_t len = row_lens[i], sp = kv.seq_len;
                dd[i] = { c.k_cache.gpu_addr, c.v_cache.gpu_addr, c.idx_k_cache.gpu_addr,
                          row_offs[i], len, sp, (sp + len > NemoChonkConfig::DSA_TOPK) ? NemoChonkConfig::DSA_TOPK : 0u };
            }
            bind_and_dispatch(pso_dsa_kvw_rag_r8_,
                              {s_dsa_qkv_.gpu_addr, s_idx_kw_.gpu_addr, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                               s_idx_w_.gpu_addr, dsa_desc_a},
                              &drp, sizeof(drp), max_len, 1, n_slots, 256);
        } else {
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& kv = kv_[slots[i]];
                const auto& c = kv.dsa[di];
                uint32_t off = row_offs[i], len = row_lens[i], sp = kv.seq_len;
                uint64_t qkv_off = (uint64_t)off * NemoChonkConfig::DSA_QKV_DIM * 2ull;
                uint64_t kw_off  = (uint64_t)off * NemoChonkConfig::IDX_KW_DIM  * 2ull;
                uint64_t w_off   = (uint64_t)off * NemoChonkConfig::IDX_HEADS   * 4ull;
                struct { uint32_t B, start_pos, qkv_stride; } kp{len, sp, NemoChonkConfig::DSA_QKV_DIM};
                bind_and_dispatch(pso_dsa_kvw_, {s_dsa_qkv_.gpu_addr + qkv_off, c.k_cache.gpu_addr, c.v_cache.gpu_addr},
                                  &kp, sizeof(kp), len, 1, 1, 256);
                struct { uint32_t B, start_pos; float eps, w_scale; } ikp{
                    len, sp, NemoChonkConfig::IDX_NORM_EPS,
                    1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS)
                };
                bind_and_dispatch(pso_idx_kw_,
                                  {s_idx_kw_.gpu_addr + kw_off, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                                   c.idx_k_cache.gpu_addr, s_idx_w_.gpu_addr + w_off},
                                  &ikp, sizeof(ikp), len, 1, 1, 128);
            }
        }
        if (any_sparse) {
            encode_bf16_linear(s_idx_qin_.gpu_addr, d.idx_wq_b.gpu_addr, s_idx_q_.gpu_addr,
                               B_tot, NemoChonkConfig::IDX_Q_DIM, NemoChonkConfig::H, 0u);
        }
        mm_enc_barrier(ctx_);

        if (any_sparse) {
            encode_dsa_indexer_batch_waves(di, slots, n_slots, row_offs, row_lens, 0u, false, 0u);
        }

        if (do_rag3d) {
            if (dsa_sdpa_r10_mode_ >= 1) {
                bind_and_dispatch(pso_dsa_sdpa_g4_r10_,
                                  {s_dsa_qkv_.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr, dsa_desc_a},
                                  &drp, sizeof(drp), 4u, max_len, n_slots, 128);
            } else {
                bind_and_dispatch(pso_dsa_sdpa_rag_r8_,
                                  {s_dsa_qkv_.gpu_addr, s_idx_sel_.gpu_addr, s_dsa_o_.gpu_addr, dsa_desc_a},
                                  &drp, sizeof(drp), NemoChonkConfig::DSA_Q_HEADS, max_len, n_slots, 128);
            }
        } else {
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& kv = kv_[slots[i]];
                const auto& c = kv.dsa[di];
                uint32_t off = row_offs[i], len = row_lens[i], sp = kv.seq_len;
                bool need_sp = (sp + len > NemoChonkConfig::DSA_TOPK);
                uint64_t qkv_off = (uint64_t)off * NemoChonkConfig::DSA_QKV_DIM * 2ull;
                uint64_t o_off   = (uint64_t)off * NemoChonkConfig::DSA_Q_DIM   * 2ull;
                uint64_t sel_off = (uint64_t)off * NemoChonkConfig::DSA_TOPK * sizeof(int32_t);
                struct { uint32_t B, start_pos, sparse_len, qkv_stride; float scale; uint32_t tree_br0_len, tree_skip_lo, tree_skip_hi; } ap{
                    len, sp, need_sp ? NemoChonkConfig::DSA_TOPK : 0u,
                    NemoChonkConfig::DSA_QKV_DIM, 1.0f / std::sqrt(256.0f), 0u, 0u, 0u
                };
                bind_and_dispatch(pso_dsa_sdpa_,
                                  {s_dsa_qkv_.gpu_addr + qkv_off, c.k_cache.gpu_addr, c.v_cache.gpu_addr,
                                   s_idx_sel_.gpu_addr + sel_off, s_dsa_o_.gpu_addr + o_off},
                                  &ap, sizeof(ap), NemoChonkConfig::DSA_Q_HEADS, len, 1, 128);
            }
        }
        mm_enc_barrier(ctx_);

        encode_bf16_linear(s_dsa_o_.gpu_addr, d.wo.gpu_addr, s_attn_out_.gpu_addr,
                           B_tot, NemoChonkConfig::H, NemoChonkConfig::DSA_Q_DIM, 0u);
        mm_enc_barrier(ctx_);
    }

    // ---- Move 37 Multi-Stream Ragged Target Verify (k_i in {1..3}, B_tot <= 16!) ----
    void forward_batch_slots_ragged(const uint32_t* slots, uint32_t n_slots,
                                    const int32_t* ids, const uint32_t* row_offs, const uint32_t* row_lens,
                                    uint32_t B_tot, bool capture_verify, bool extract_cands, float cand_margin,
                                    uint32_t topk_req = 0u) {
        std::memcpy(s_token_ids_.cpu_ptr, ids, B_tot * sizeof(int32_t));
        bf16_r8_active_ = (use_bf16_r8_ && n_slots >= 8u);
        wait_pending_dma_gpu();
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
                encode_gdp_attn_batch_ragged(blk.gdp, blk.spec.gdp_idx, slots, n_slots, row_offs, row_lens, B_tot, capture_verify);
            } else {
                encode_dsa_attn_batch_ragged(blk.dsa, blk.spec.dsa_idx, slots, n_slots, row_offs, row_lens, B_tot);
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
                    encode_moe(blk.moe, B_tot, n_slots >= 8u);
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
        if (topk_req >= 1u && topk_req <= 64u) {
            encode_topk_dyn(s_logits_.gpu_addr, B_tot, topk_req);
        } else if (extract_cands) {
            encode_filter_candidates(s_logits_.gpu_addr, B_tot, cand_margin);
        } else {
            last_topk_k_ = 0u;
            encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, B_tot);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // ---- Multi-Slot Batched Forward Pass (c2..c4 AR or K=1 MTP Verify!) ----
    void forward_batch_slots(const uint32_t* slots, uint32_t n_slots,
                             const int32_t* ids, uint32_t k_per_slot, bool capture_verify,
                             bool extract_cands = false, float cand_margin = 12.0f, uint32_t topk_req = 0u) {
        uint32_t B_tot = n_slots * k_per_slot;
        std::memcpy(s_token_ids_.cpu_ptr, ids, B_tot * sizeof(int32_t));
        bf16_r8_active_ = (use_bf16_r8_ && n_slots >= 8u);

        wait_pending_dma_gpu();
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
                    encode_moe(blk.moe, B_tot, n_slots >= 8u);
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
        if (topk_req >= 1u && topk_req <= 64u) encode_topk_dyn(s_logits_.gpu_addr, B_tot, topk_req);
        else if (extract_cands)                encode_filter_candidates(s_logits_.gpu_addr, B_tot, cand_margin);
        else { last_topk_k_ = 0u;              encode_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, B_tot); }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // ---- Exact Megatron 1-Layer MTP (DSA + Shortcut Latent MoE, optional 2-branch tree mask!) ----
    void encode_mtp_body(uint32_t slot, uint64_t h_in_addr, uint64_t tok_ids_addr, uint32_t B, uint32_t start_pos,
                         uint32_t tree_n_nodes = 0u, uint32_t tree_mask_lo = 0u, uint32_t tree_mask_hi = 0u) {
        const auto& m = w_.mtp;
        // 1+2. FUSED Embed + [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> s_mtp_cat_ [B, 6144] (1 dispatch, 1 barrier!)
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_emb_cat_,
                              {tok_ids_addr, w_.tok_embeddings.gpu_addr, h_in_addr, m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        // 3. mtp_linear (3072 x 6144) -> s_mtp_res_
        encode_bf16_linear(s_mtp_cat_.gpu_addr, m.mtp_linear.gpu_addr, s_mtp_res_.gpu_addr,
                           B, NemoChonkConfig::H, 2u * NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);

        // 4. FUSED Dual RMSNorm (input_layernorm + shortcut_moe_pre_norm in 1 pass!)
        {
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms2_,
                              {s_mtp_res_.gpu_addr, m.attn_norm.gpu_addr, m.moe.sc_pre_norm.gpu_addr, s_norm_attn_.gpu_addr, s_norm_sc_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        // 5. MTP DSA Sparse MQA
        encode_dsa_attn(m.dsa, kv_[slot].mtp_dsa, B, start_pos, tree_n_nodes, tree_mask_lo, tree_mask_hi);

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
            struct { uint32_t B, D; float eps; } rp{B, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_emb_cat_,
                              {tok_ids_addr, w_.tok_embeddings.gpu_addr, h_in_addr, m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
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
        const uint64_t wkv_addr = use_mtp_kv_slice_
            ? (d.wqkv.gpu_addr + (uint64_t)NemoChonkConfig::DSA_Q_DIM * NemoChonkConfig::H * 2ull)
            : d.wqkv.gpu_addr;
        const uint32_t qkv_dim = use_mtp_kv_slice_
            ? (2u * NemoChonkConfig::DSA_HD)
            : NemoChonkConfig::DSA_QKV_DIM;
        encode_bf16_linear(s_norm_attn_.gpu_addr, wkv_addr, s_dsa_qkv_.gpu_addr,
                           B, qkv_dim, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.idx_wkw.gpu_addr, s_idx_kw_.gpu_addr,
                           B, NemoChonkConfig::IDX_KW_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, start_pos, qkv_stride; } kp{B, start_pos, qkv_dim};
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

    // Move 37 R9: Batched Ragged MTP KV Refresh across ALL active slots (94x less DRAM, 64x fewer barriers!)
    void encode_mtp_kv_refresh_batch(const uint32_t* slots, uint32_t n_slots) {
        if (!w_.mtp.loaded || n_slots == 0u) return;
        const size_t H_BYTES = (size_t)NemoChonkConfig::H * 2ull;
        const uint32_t desc_layer = NemoChonkConfig::NUM_DSA_LAYERS + 1u;
        DsaRaggedDescHost* dd = (DsaRaggedDescHost*)s_rag_dsa_desc_.cpu_ptr + (size_t)desc_layer * MAX_SLOTS;
        uint32_t n_pend = 0u, B_pend = 0u, max_len = 0u, sole_slot = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            uint32_t cnt = kv.mtp_pend_cnt;
            if (cnt == 0u) continue;
            if (B_pend + cnt > MAX_VERIFY_B) {
                encode_mtp_kv_refresh(s);
                kv.mtp_pend_cnt = 0u;
                continue;
            }
            sole_slot = s;
            std::memcpy((uint8_t*)s_mtp_emb_.cpu_ptr + (size_t)B_pend * H_BYTES, kv.mtp_pend_h.cpu_ptr, (size_t)cnt * H_BYTES);
            std::memcpy((int32_t*)s_mtp_bat_id_.cpu_ptr + B_pend, kv.mtp_pend_id.cpu_ptr, (size_t)cnt * sizeof(int32_t));
            dd[n_pend++] = { kv.mtp_dsa.k_cache.gpu_addr, kv.mtp_dsa.v_cache.gpu_addr, kv.mtp_dsa.idx_k_cache.gpu_addr,
                             B_pend, cnt, kv.mtp_pend_start, 0u };
            if (cnt > max_len) max_len = cnt;
            B_pend += cnt;
            kv.mtp_pend_cnt = 0u;
        }
        if (n_pend == 0u) return;
        if (n_pend == 1u) {
            encode_mtp_kv_only(sole_slot, s_mtp_emb_.gpu_addr, s_mtp_bat_id_.gpu_addr, B_pend, dd[0].start_pos);
            return;
        }
        const auto& m = w_.mtp;
        const auto& d = m.dsa;
        {
            struct { uint32_t B, D; float eps; } rp{B_pend, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_emb_cat_,
                              {s_mtp_bat_id_.gpu_addr, w_.tok_embeddings.gpu_addr, s_mtp_emb_.gpu_addr,
                               m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
                              &rp, sizeof(rp), B_pend, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_cat_.gpu_addr, m.mtp_linear.gpu_addr, s_mtp_res_.gpu_addr,
                           B_pend, NemoChonkConfig::H, 2u * NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{B_pend, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_res_.gpu_addr, m.attn_norm.gpu_addr, s_norm_attn_.gpu_addr},
                              &rp, sizeof(rp), B_pend, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        const uint64_t wkv_addr = use_mtp_kv_slice_
            ? (d.wqkv.gpu_addr + (uint64_t)NemoChonkConfig::DSA_Q_DIM * NemoChonkConfig::H * 2ull)
            : d.wqkv.gpu_addr;
        const uint32_t qkv_dim = use_mtp_kv_slice_
            ? (2u * NemoChonkConfig::DSA_HD)
            : NemoChonkConfig::DSA_QKV_DIM;
        encode_bf16_linear(s_norm_attn_.gpu_addr, wkv_addr, s_dsa_qkv_.gpu_addr,
                           B_pend, qkv_dim, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.idx_wkw.gpu_addr, s_idx_kw_.gpu_addr,
                           B_pend, NemoChonkConfig::IDX_KW_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            uint64_t desc_a = s_rag_dsa_desc_.gpu_addr + (uint64_t)desc_layer * MAX_SLOTS * sizeof(DsaRaggedDescHost);
            struct { uint32_t n_slots, max_row_len, qkv_stride, topk; float eps, w_scale, sdpa_scale; uint32_t pad; } drp{
                n_pend, max_len, qkv_dim, NemoChonkConfig::DSA_TOPK,
                NemoChonkConfig::IDX_NORM_EPS, 1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS),
                1.0f / std::sqrt(256.0f), 0u
            };
            bind_and_dispatch(pso_dsa_kvw_rag_r8_,
                              {s_dsa_qkv_.gpu_addr, s_idx_kw_.gpu_addr, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                               s_idx_w_.gpu_addr, desc_a},
                              &drp, sizeof(drp), max_len, 1, n_pend, 256);
            mm_enc_barrier(ctx_);
        }
    }

    // Move 37 R9: Zero-Copy Batched Ragged MTP Cold Prime inside prefill_batch_cold!
    void encode_mtp_kv_prime_batch_cold(const uint32_t* slots, const uint32_t* row_offs, const uint32_t* row_lens,
                                        uint32_t n_slots, uint32_t B_tot) {
        if (!w_.mtp.loaded || n_slots == 0u || B_tot <= 1u) return;
        const uint32_t desc_layer = NemoChonkConfig::NUM_DSA_LAYERS + 1u;
        DsaRaggedDescHost* dd = (DsaRaggedDescHost*)s_rag_dsa_desc_.cpu_ptr + (size_t)desc_layer * MAX_SLOTS;
        uint32_t n_prim = 0u, max_len = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) {
            if (row_lens[i] <= 1u) continue;
            const auto& kv = kv_[slots[i]];
            uint32_t plen = row_lens[i] - 1u;
            dd[n_prim++] = { kv.mtp_dsa.k_cache.gpu_addr, kv.mtp_dsa.v_cache.gpu_addr, kv.mtp_dsa.idx_k_cache.gpu_addr,
                             row_offs[i], plen, 0u, 0u };
            if (plen > max_len) max_len = plen;
        }
        if (n_prim == 0u) return;
        const auto& m = w_.mtp;
        const auto& d = m.dsa;
        {
            struct { uint32_t B, D; float eps; } rp{B_tot, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_emb_cat_,
                              {s_token_ids_.gpu_addr + sizeof(int32_t), w_.tok_embeddings.gpu_addr, s_final_h_.gpu_addr,
                               m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_cat_.gpu_addr, m.mtp_linear.gpu_addr, s_mtp_res_.gpu_addr,
                           B_tot, NemoChonkConfig::H, 2u * NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{B_tot, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_res_.gpu_addr, m.attn_norm.gpu_addr, s_norm_attn_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        const uint64_t wkv_addr = use_mtp_kv_slice_
            ? (d.wqkv.gpu_addr + (uint64_t)NemoChonkConfig::DSA_Q_DIM * NemoChonkConfig::H * 2ull)
            : d.wqkv.gpu_addr;
        const uint32_t qkv_dim = use_mtp_kv_slice_
            ? (2u * NemoChonkConfig::DSA_HD)
            : NemoChonkConfig::DSA_QKV_DIM;
        encode_bf16_linear(s_norm_attn_.gpu_addr, wkv_addr, s_dsa_qkv_.gpu_addr,
                           B_tot, qkv_dim, NemoChonkConfig::H, 0u);
        encode_bf16_linear(s_norm_attn_.gpu_addr, d.idx_wkw.gpu_addr, s_idx_kw_.gpu_addr,
                           B_tot, NemoChonkConfig::IDX_KW_DIM, NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            uint64_t desc_a = s_rag_dsa_desc_.gpu_addr + (uint64_t)desc_layer * MAX_SLOTS * sizeof(DsaRaggedDescHost);
            struct { uint32_t n_slots, max_row_len, qkv_stride, topk; float eps, w_scale, sdpa_scale; uint32_t pad; } drp{
                n_prim, max_len, qkv_dim, NemoChonkConfig::DSA_TOPK,
                NemoChonkConfig::IDX_NORM_EPS, 1.0f / std::sqrt((float)NemoChonkConfig::IDX_HD * (float)NemoChonkConfig::IDX_HEADS),
                1.0f / std::sqrt(256.0f), 0u
            };
            bind_and_dispatch(pso_dsa_kvw_rag_r8_,
                              {s_dsa_qkv_.gpu_addr, s_idx_kw_.gpu_addr, d.idx_k_norm_w.gpu_addr, d.idx_k_norm_b.gpu_addr,
                               s_idx_w_.gpu_addr, desc_a},
                              &drp, sizeof(drp), max_len, 1, n_prim, 256);
            mm_enc_barrier(ctx_);
        }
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
            struct { uint32_t B, D; float eps; } rp{n_slots, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_mtp_emb_cat_,
                              {tok_ids_addr, w_.tok_embeddings.gpu_addr, h_in_addr, m.norm_e.gpu_addr, m.norm_h.gpu_addr, s_mtp_cat_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_cat_.gpu_addr, m.mtp_linear.gpu_addr, s_mtp_res_.gpu_addr,
                           n_slots, NemoChonkConfig::H, 2u * NemoChonkConfig::H, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, NemoChonkConfig::H, NemoChonkConfig::RMS_EPS};
            bind_and_dispatch(pso_rms2_,
                              {s_mtp_res_.gpu_addr, m.attn_norm.gpu_addr, m.moe.sc_pre_norm.gpu_addr, s_norm_attn_.gpu_addr, s_norm_sc_.gpu_addr},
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
        encode_moe(m.moe, n_slots, n_slots >= moe_split_min_b_);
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
