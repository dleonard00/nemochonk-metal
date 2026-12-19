#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <algorithm>
#include "engine.hpp"

// Golden 16 greedy tokens from exact PyTorch Control 0 on /tmp/nemochonk_prompt_ids.bin
static const int32_t CTRL0_REF[16] = {
    34, 1073, 2731, 14852, 1376, 3236, 9031, 27970,
    1032, 2098, 1042, 2362, 1354, 1032, 32536, 1046
};

static std::vector<int32_t> load_ids(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open prompt ids: %s\n", path); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<int32_t> ids(sz / sizeof(int32_t));
    f.read((char*)ids.data(), sz);
    return ids;
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("NEMOCHONK_MODEL_DIR");
    if (!env_model || !*env_model) env_model = std::getenv("MODEL_DIR");
    std::string default_model = (env_model && *env_model)
        ? std::string(env_model)
        : (std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/models/mistralai/NemoChonk-Nano-95B-A7B-Preview");
    const char* model_dir = (argc > 1) ? argv[1] : default_model.c_str();
    const char* metallib  = (argc > 2) ? argv[2] : "build/nemochonk.metallib";
    const char* ids_path  = (argc > 3) ? argv[3] : "/tmp/nemochonk_prompt_ids.bin";
    int n_gen             = (argc > 4) ? std::atoi(argv[4]) : 128;

    auto prompt = load_ids(ids_path);
    printf("Loaded prompt: %zu tokens (first=%d, last=%d)\n", prompt.size(), prompt.front(), prompt.back());

    nemochonk::NemoChonkEngine eng;
    uint32_t init_slots = (argc > 5 && std::strcmp(argv[5], "--ab-r7") == 0) ? 32u : 1u;
    if (!eng.init(model_dir, metallib, 24576u, true, init_slots)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    // Warm up M5 Ultra GPU P-state with 1 short prefill + 2 AR steps before timing!
    {
        std::vector<int32_t> wp(512);
        for (size_t i = 0; i < wp.size(); ++i) wp[i] = prompt[i % prompt.size()];
        (void)eng.prefill(wp, false);
    }

    // 1. Pure AR Prefill + Top-5 + Greedy Decode
    double t0 = nemochonk::now_s();
    int32_t first_tok = eng.prefill(prompt, false);
    double t_pf = nemochonk::now_s() - t0;

    // Print top-5 logits
    const float* lg = eng.last_logits(0);
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(nemochonk::NemoChonkConfig::VOCAB_SIZE);
    for (uint32_t i = 0; i < nemochonk::NemoChonkConfig::VOCAB_SIZE; ++i) top.emplace_back(lg[i], (int32_t)i);
    std::partial_sort(top.begin(), top.begin() + 5, top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
    printf("\n[AR] Prefill (%zu tok): %.2f ms (%.1f tok/s), top5=[(%d,%.3f),(%d,%.3f),(%d,%.3f),(%d,%.3f),(%d,%.3f)]\n",
           prompt.size(), t_pf * 1000.0, (double)prompt.size() / t_pf,
           top[0].second, top[0].first, top[1].second, top[1].first, top[2].second, top[2].first,
           top[3].second, top[3].first, top[4].second, top[4].first);

    std::vector<int32_t> ar_out;
    ar_out.push_back(first_tok);
    int32_t cur = first_tok;
    double t_dec0 = nemochonk::now_s();
    for (int i = 1; i < n_gen; ++i) {
        double ts = nemochonk::now_s();
        cur = eng.step_ar_slot(0u, cur);
        double dt = (nemochonk::now_s() - ts) * 1000.0;
        if (i <= 5 || i == 20 || i == 50 || i == 100 || i == n_gen - 1)
            printf("  [AR step %3d] %.2f ms\n", i, dt);
        ar_out.push_back(cur);
    }
    double t_dec = nemochonk::now_s() - t_dec0;
    printf("[AR] %d decode tok in %.2f ms -> %.2f tok/s (%.2f ms/tok)\n",
           n_gen - 1, t_dec * 1000.0, (double)(n_gen - 1) / t_dec, t_dec * 1000.0 / (n_gen - 1));

    int match_ctrl0 = 0, first_diff_ctrl0 = -1;
    for (int i = 0; i < 16 && i < (int)ar_out.size(); ++i) {
        if (ar_out[i] == CTRL0_REF[i]) match_ctrl0++;
        else if (first_diff_ctrl0 < 0) first_diff_ctrl0 = i;
    }
    printf("  vs Control 0 Ref : %d/16 match (first_diff=%d)\n", match_ctrl0, first_diff_ctrl0);
    if (first_diff_ctrl0 >= 0) {
        printf("  Got: "); for (int i = 0; i < 16; ++i) printf("%d ", ar_out[i]); printf("\n");
        printf("  Ref: "); for (int i = 0; i < 16; ++i) printf("%d ", CTRL0_REF[i]); printf("\n");
    }

    if (argc > 5 && std::strcmp(argv[5], "--ab-r7") == 0) {
        printf("\n=== R7 Wave 1A: Move 37 Chunkwise WY-Parallel NAX GDP (C=16, M=48) A/B ===\n");
        for (uint32_t plen : {256u, 4096u, 8192u, 16384u}) {
            std::vector<int32_t> p(plen);
            for (uint32_t i = 0; i < plen; ++i) p[i] = prompt[i % prompt.size()];
            eng.set_gdp_wy48(false);
            double t_r6_0 = nemochonk::now_s();
            int32_t ref_tok = eng.prefill(p, true);
            double t_r6 = nemochonk::now_s() - t_r6_0;
            std::vector<float> ref_lg(eng.last_logits(0), eng.last_logits(0) + 1024);

            eng.set_gdp_wy48(true);
            double t_r7_0 = nemochonk::now_s();
            int32_t wy_tok = eng.prefill(p, true);
            double t_r7 = nemochonk::now_s() - t_r7_0;
            const float* wy_lg = eng.last_logits(0);
            float max_diff = 0.0f;
            for (size_t i = 0; i < ref_lg.size(); ++i) max_diff = std::max(max_diff, std::fabs(ref_lg[i] - wy_lg[i]));
            printf("  [PF %5u] R6_gram: %7.1f tok/s (%.3fs, tok=%6d) | R7_wy48: %7.1f tok/s (%.3fs, tok=%6d) | %+.1f%% | max_diff=%.4f %s\n",
                   plen, (double)plen / t_r6, t_r6, ref_tok,
                   (double)plen / t_r7, t_r7, wy_tok,
                   100.0 * (t_r6 - t_r7) / t_r6, max_diff, (wy_tok == ref_tok ? "PASS" : "DIFF"));
        }

        printf("\n=== R7 Wave 1B: Count-Split Double-Buffered BM=16 MXFP4 NAX MoE A/B ===\n");
        eng.set_gdp_wy48(false); // isolate MoE verify cleanly!
        eng.set_moe_split_min_b(2u);
        {
            for (uint32_t plen : {33u, 64u, 128u}) {
                std::vector<int32_t> p(plen);
                for (uint32_t i = 0; i < plen; ++i) p[i] = prompt[(i * 5u) % prompt.size()];
                eng.set_moe_split_thresh(999);
                int32_t ref_t = eng.prefill(p, false);
                printf("  [Parity pf%3u] ref=%6d", plen, ref_t);
                for (int th : {2, 1, 0}) {
                    eng.set_moe_split_thresh(th);
                    int32_t t = eng.prefill(p, false);
                    printf(" | th=%d:%6d(%s)", th, t, (t == ref_t ? "PASS" : "DIFF"));
                }
                printf("\n");
            }
        }
        printf("\n--- T_verify(B) Diverse Sweep (ms/forward, median of 5 runs) ---\n");
        printf("  %4s | %9s | %9s | %9s | %9s\n", "B", "th=999", "th=2", "th=1", "th=0");
        for (uint32_t Bv : {12u, 16u, 20u, 24u, 32u, 48u, 64u, 96u, 128u}) {
            std::vector<int32_t> pv(Bv);
            for (uint32_t i = 0; i < Bv; ++i) pv[i] = prompt[(i * 7u) % prompt.size()];
            double med[4]{};
            int ths[4] = {999, 2, 1, 0};
            for (int ti = 0; ti < 4; ++ti) {
                eng.set_moe_split_thresh(ths[ti]);
                eng.prefill(pv, false);
                std::vector<double> ts;
                for (int r = 0; r < 5; ++r) {
                    double ts0 = nemochonk::now_s();
                    eng.prefill(pv, false);
                    ts.push_back((nemochonk::now_s() - ts0) * 1000.0);
                }
                std::sort(ts.begin(), ts.end());
                med[ti] = ts[2];
            }
            printf("  %4u | %7.2fms | %7.2fms | %7.2fms | %7.2fms  (best vs R6: %+.1f%%)\n",
                   Bv, med[0], med[1], med[2], med[3],
                   100.0 * (std::min({med[1], med[2], med[3]}) - med[0]) / med[0]);
        }

        printf("\n--- c8 / c16 / c32 Batched MTP A/B (64 tok/slot, th=999 vs th=2) ---\n");
        eng.set_moe_split_min_b(24u);
        for (uint32_t ns : {8u, 16u, 32u}) {
            for (int th : {999, 2}) {
                eng.set_moe_split_thresh(th);
                eng.mtp_stats().reset();
                uint32_t slots[32];
                const std::vector<int32_t>* ptrs[32];
                nemochonk::SampleParams sps[32];
                nemochonk::PrefillResult pres[32];
                for (uint32_t i = 0; i < ns; ++i) {
                    slots[i] = i;
                    ptrs[i] = &prompt;
                    sps[i].temperature = 0.0f;
                    sps[i].seed = 42ull + i;
                }
                double tpf0 = nemochonk::now_s();
                eng.prefill_batch_cold(slots, ptrs, sps, ns, true, pres);
                double pf_ms = (nemochonk::now_s() - tpf0) * 1000.0;
                std::vector<int32_t> outs[32];
                int32_t anc[32];
                for (uint32_t i = 0; i < ns; ++i) {
                    anc[i] = pres[i].first_token;
                    outs[i].push_back(anc[i]);
                }
                int32_t tflat[32 * 8], cnts[32];
                double t0 = nemochonk::now_s();
                while (true) {
                    uint32_t act_s[32], imap[32], n_act = 0;
                    int32_t act_a[32];
                    for (uint32_t i = 0; i < ns; ++i) {
                        if ((int)outs[i].size() < 64) {
                            act_s[n_act] = slots[i];
                            act_a[n_act] = anc[i];
                            imap[n_act] = i;
                            n_act++;
                        }
                    }
                    if (n_act == 0) break;
                    eng.step_batch_mtp_k(act_s, act_a, n_act, -1, true, tflat, cnts);
                    for (uint32_t j = 0; j < n_act; ++j) {
                        uint32_t i = imap[j];
                        int c = cnts[j];
                        for (int k = 0; k < c; ++k) outs[i].push_back(tflat[8u * j + (uint32_t)k]);
                        anc[i] = tflat[8u * j + (uint32_t)(c - 1)];
                    }
                }
                double dt = nemochonk::now_s() - t0;
                int tot_tok = 0, exact_s = 0;
                for (uint32_t i = 0; i < ns; ++i) {
                    tot_tok += (int)outs[i].size() - 1;
                    bool ok = true;
                    size_t cmp = std::min(outs[i].size(), ar_out.size());
                    for (size_t k = 0; k < cmp; ++k) if (outs[i][k] != ar_out[k]) { ok = false; break; }
                    if (ok) exact_s++;
                }
                const auto& st = eng.mtp_stats();
                printf("  [c%-2u th=%-3d T=0.0] %7.2f tok/s | pf=%5.1fms | acc=%5.1f%% | emit=%5.2f/cyc | d=%4.2fms v=%5.2fms | par=%d/%u\n",
                       ns, th, (double)tot_tok / dt, pf_ms, st.accept_pct(), st.mean_emit(),
                       st.cycles ? st.draft_ms / st.cycles : 0.0,
                       st.cycles ? st.verify_ms / st.cycles : 0.0,
                       exact_s, ns);
            }
        }
        return 0;
    }

    // 2. Stage-by-Stage Profiler
    eng.profile_breakdown();

    // 3. Built-in 3-Token MTP A/B (Q4 draft head vs BF16 draft head, d=1,2,3,4; stops at EOS=2!)
    if (eng.has_mtp()) {
        int eos_pos = n_gen;
        for (int i = 0; i < (int)ar_out.size(); ++i) if (ar_out[i] == 2) { eos_pos = i + 1; break; }
        printf("=== Built-in MTP Greedy A/B (%d tokens until EOS, vs exact AR) ===\n", eos_pos);
        for (bool use_q4 : {true, false}) {
            for (int depth : {1, 2, 3, 4}) {
                eng.mtp_stats().reset();
                int32_t tok = eng.prefill(prompt, true);
                std::vector<int32_t> mtp_out;
                mtp_out.push_back(tok);
                double tm0 = nemochonk::now_s();
                while ((int)mtp_out.size() < eos_pos) {
                    tok = eng.step_c1_spec(0u, tok, depth, use_q4, mtp_out, false);
                }
                double tm = nemochonk::now_s() - tm0;
                int gen = (int)mtp_out.size() - 1;
                int first_diff = -1;
                for (int i = 0; i < std::min(eos_pos, (int)mtp_out.size()); ++i) {
                    if (ar_out[i] != mtp_out[i]) { first_diff = i; break; }
                }
                const auto& st = eng.mtp_stats();
                printf("  [%s] d=%d : %6.2f tok/s | acc=%5.1f%% | emit=%.2f | d=%.2fms v=%.2fms | %s(%d)\n",
                       use_q4 ? "Q4_head  " : "BF16_head", depth, (double)gen / tm,
                       st.accept_pct(), st.mean_emit(),
                       st.draft_ms / std::max<uint64_t>(1, st.cycles),
                       st.verify_ms / std::max<uint64_t>(1, st.cycles),
                       (first_diff < 0) ? "PASS" : "DIFF", first_diff);
            }
        }
    }

    // 3b. 256-Token Adaptive 4-Branch Caterpillar Tree Parity vs Pure AR!
    if (eng.has_mtp()) {
        const int N_PAR = 256;
        std::vector<int32_t> ar256;
        ar256.reserve(N_PAR);
        int32_t cur_t = eng.prefill(prompt, false);
        ar256.push_back(cur_t);
        for (int i = 1; i < N_PAR; ++i) {
            cur_t = eng.step_ar_slot(0u, cur_t);
            ar256.push_back(cur_t);
        }
        eng.mtp_stats().reset();
        int32_t mt = eng.prefill(prompt, true);
        std::vector<int32_t> tree256;
        tree256.reserve(N_PAR + 8);
        tree256.push_back(mt);
        double tt0 = nemochonk::now_s();
        while ((int)tree256.size() < N_PAR) {
            mt = eng.step_c1_spec(0u, mt, 3, true, tree256, true);
        }
        double tt = nemochonk::now_s() - tt0;
        int match = 0, fdiff = -1;
        for (int i = 0; i < N_PAR; ++i) {
            if (ar256[i] == tree256[i]) match++;
            else if (fdiff < 0) fdiff = i;
        }
        printf("\n=== 256/256 Tree Parity vs Pure AR ===\n");
        printf("  Tree+PLD (256 tok): %d/256 exact (first_diff=%d) | %.2f tok/s | emit=%.2f | pld_hits=%llu\n",
               match, fdiff, (double)(tree256.size() - 1) / tt, eng.mtp_stats().mean_emit(),
               (unsigned long long)eng.mtp_stats().pld_hits);
    }

    // 4. 4K & 16K Cold Prefill Benchmark
    printf("\n=== NAX Cold Prefill Benchmark ===\n");
    for (uint32_t plen : {4096u, 8192u, 16384u}) {
        std::vector<int32_t> p(plen);
        for (uint32_t i = 0; i < plen; ++i) p[i] = prompt[i % prompt.size()];
        double tp0 = nemochonk::now_s();
        int32_t tok = eng.prefill(p, true);
        double tp = nemochonk::now_s() - tp0;
        printf("  Prefill %5u tok (incl MTP prime): %.3fs -> %7.1f tok/s (first_tok=%d)\n",
               plen, tp, (double)plen / tp, tok);
    }
    return 0;
}
