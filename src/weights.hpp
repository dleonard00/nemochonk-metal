#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include "config.hpp"
#include "kv_cache.hpp"

namespace nemochonk {

struct TensorInfo {
    std::string file;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t offset = 0; // byte offset from start of file
    uint64_t nbytes = 0;
};

// Minimal zero-dependency safetensors header parser
class SafetensorsIndex {
public:
    bool scan_dir(const std::string& dir) {
        DIR* dp = opendir(dir.c_str());
        if (!dp) return false;
        std::vector<std::string> files;
        while (auto* ent = readdir(dp)) {
            std::string name(ent->d_name);
            if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                files.push_back(dir + "/" + name);
            }
        }
        closedir(dp);
        std::sort(files.begin(), files.end());
        if (files.size() <= 1u) {
            for (const auto& path : files) {
                if (!parse_file(path, tensors_)) return false;
            }
            return !tensors_.empty();
        }
        // Parallel Safetensors header parsing across shards (cuts cold start header indexing ~8x!)
        const size_t nf = files.size();
        const size_t nt = std::min<size_t>(nf, 16u);
        std::vector<std::unordered_map<std::string, TensorInfo>> local_maps(nt);
        std::atomic<size_t> next_f{0};
        std::atomic<bool> ok{true};
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            ths.emplace_back([&, t]() {
                while (ok.load(std::memory_order_relaxed)) {
                    size_t i = next_f.fetch_add(1, std::memory_order_relaxed);
                    if (i >= nf) break;
                    if (!parse_file(files[i], local_maps[t])) { ok.store(false); return; }
                }
            });
        }
        for (auto& th : ths) th.join();
        if (!ok.load()) return false;
        size_t tot = 0;
        for (const auto& m : local_maps) tot += m.size();
        tensors_.reserve(tot);
        for (auto& m : local_maps) {
            for (auto& kv : m) tensors_.emplace(std::move(kv.first), std::move(kv.second));
        }
        return !tensors_.empty();
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    size_t count() const { return tensors_.size(); }

private:
    std::unordered_map<std::string, TensorInfo> tensors_;

    static void skip_ws(const char*& p, const char* e) {
        while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    static std::string parse_str(const char*& p, const char* e) {
        skip_ws(p, e);
        if (p >= e || *p != '"') return {};
        ++p;
        std::string s;
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) { ++p; s.push_back(*p++); }
            else s.push_back(*p++);
        }
        if (p < e && *p == '"') ++p;
        return s;
    }
    static uint64_t parse_u64(const char*& p, const char* e) {
        skip_ws(p, e);
        uint64_t v = 0;
        while (p < e && *p >= '0' && *p <= '9') { v = v * 10 + (uint64_t)(*p - '0'); ++p; }
        return v;
    }
    static void skip_val(const char*& p, const char* e) {
        skip_ws(p, e);
        if (p >= e) return;
        if (*p == '"') { parse_str(p, e); return; }
        if (*p == '{') {
            int d = 0;
            while (p < e) {
                if (*p == '"') parse_str(p, e);
                else if (*p == '{') { ++d; ++p; }
                else if (*p == '}') { ++p; if (--d == 0) break; }
                else ++p;
            }
            return;
        }
        if (*p == '[') {
            int d = 0;
            while (p < e) {
                if (*p == '"') parse_str(p, e);
                else if (*p == '[') { ++d; ++p; }
                else if (*p == ']') { ++p; if (--d == 0) break; }
                else ++p;
            }
            return;
        }
        while (p < e && *p != ',' && *p != '}' && *p != ']') ++p;
    }

    bool parse_file(const std::string& path, std::unordered_map<std::string, TensorInfo>& dst_map) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hlen = 0;
        if (pread(fd, &hlen, 8, 0) != 8) { close(fd); return false; }
        std::string hdr(hlen, '\0');
        if (pread(fd, hdr.data(), hlen, 8) != (ssize_t)hlen) { close(fd); return false; }
        close(fd);

        uint64_t base = 8ull + hlen;
        const char* p = hdr.data();
        const char* e = p + hdr.size();
        skip_ws(p, e);
        if (p >= e || *p != '{') return false;
        ++p;
        while (p < e) {
            skip_ws(p, e);
            if (p >= e || *p == '}') break;
            std::string key = parse_str(p, e);
            skip_ws(p, e);
            if (p < e && *p == ':') ++p;
            if (key == "__metadata__") {
                skip_val(p, e);
            } else {
                skip_ws(p, e);
                if (p >= e || *p != '{') return false;
                ++p;
                TensorInfo ti;
                ti.file = path;
                uint64_t o0 = 0, o1 = 0;
                while (p < e) {
                    skip_ws(p, e);
                    if (p >= e || *p == '}') { ++p; break; }
                    std::string f = parse_str(p, e);
                    skip_ws(p, e);
                    if (p < e && *p == ':') ++p;
                    if (f == "dtype") {
                        ti.dtype = parse_str(p, e);
                    } else if (f == "shape") {
                        skip_ws(p, e);
                        if (p < e && *p == '[') ++p;
                        while (p < e) {
                            skip_ws(p, e);
                            if (*p == ']') { ++p; break; }
                            ti.shape.push_back(parse_u64(p, e));
                            skip_ws(p, e);
                            if (p < e && *p == ',') ++p;
                        }
                    } else if (f == "data_offsets") {
                        skip_ws(p, e);
                        if (p < e && *p == '[') ++p;
                        o0 = parse_u64(p, e);
                        skip_ws(p, e);
                        if (p < e && *p == ',') ++p;
                        o1 = parse_u64(p, e);
                        skip_ws(p, e);
                        if (p < e && *p == ']') ++p;
                    } else {
                        skip_val(p, e);
                    }
                    skip_ws(p, e);
                    if (p < e && *p == ',') ++p;
                }
                ti.offset = base + o0;
                ti.nbytes = o1 - o0;
                dst_map.emplace(std::move(key), std::move(ti));
            }
            skip_ws(p, e);
            if (p < e && *p == ',') ++p;
        }
        return true;
    }
};

struct WideConnWeights {
    GpuSlice read_logit;      // [3] BF16
    GpuSlice write_logit;     // [3] BF16
    GpuSlice retention_logit; // [3] BF16
};

struct GdpWeights {
    GpuSlice wqkvg;    // fused [18432, 3072] BF16 (q=3072, k=9216, v=4608, gate=1536)
    GpuSlice wdb;      // fused [96, 3072] BF16 (decay=24, beta=72)
    GpuSlice conv1d;   // fused [16896, 4] BF16 (q/k/v)
    GpuSlice A_log;    // [24] BF16
    GpuSlice dt_bias;  // [24] BF16
    GpuSlice o_norm;   // [1536] BF16
    GpuSlice wo;       // [3072, 1536] BF16
};

struct DsaWeights {
    GpuSlice wqkv;          // fused [4608, 3072] BF16 (q=4096, k=256, v=256)
    GpuSlice wo;            // [3072, 4096] BF16
    GpuSlice idx_q_norm_w;  // [3072] BF16
    GpuSlice idx_q_norm_b;  // [3072] BF16
    GpuSlice idx_wq_b;      // [512, 3072] BF16
    GpuSlice idx_wkw;       // fused [132, 3072] BF16 (wk=128, weights_proj=4)
    GpuSlice idx_k_norm_w;  // [128] BF16
    GpuSlice idx_k_norm_b;  // [128] BF16
};

struct DenseFfnWeights {
    GpuSlice w1; // [12288, 3072] BF16
    GpuSlice w2; // [3072, 12288] BF16
};

struct MoeWeights {
    GpuSlice sc_read_logit;   // [3] BF16 (backbone only)
    GpuSlice sc_pre_norm;     // [3072] BF16
    GpuSlice gate_w;          // [512, 3072] BF16
    GpuSlice router_biases;   // [512] F32
    GpuSlice down_proj;       // [768, 3072] BF16
    GpuSlice latent_norm;     // [768] BF16
    GpuSlice up_proj;         // [3072, 768] BF16
    // Contiguous stacked 512 MXFP4 routed experts!
    GpuSlice exp_w1_w;        // [512, 4096, 384] U8
    GpuSlice exp_w1_s;        // [512, 4096, 24]  U8 E8M0
    GpuSlice exp_w2_w;        // [512, 768, 2048] U8
    GpuSlice exp_w2_s;        // [512, 768, 128]  U8 E8M0
    // Shared expert
    GpuSlice sh_w1;           // [4096, 3072] BF16
    GpuSlice sh_w2;           // [3072, 4096] BF16
};

struct BlockWeights {
    BlockSpec       spec;
    GpuSlice        attn_norm;
    WideConnWeights attn_conn;
    GdpWeights      gdp;
    DsaWeights      dsa;
    GpuSlice        ffn_norm;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeWeights      moe;
};

struct MtpWeights {
    bool       loaded = false;
    GpuSlice   norm_e;       // [3072] BF16
    GpuSlice   norm_h;       // [3072] BF16
    GpuSlice   mtp_linear;   // [3072, 6144] BF16
    GpuSlice   attn_norm;    // [3072] BF16
    DsaWeights dsa;
    GpuSlice   ffn_norm;     // [3072] BF16
    MoeWeights moe;
    GpuSlice   final_norm;   // [3072] BF16
};

struct Q4DraftHead {
    bool     loaded = false;
    GpuSlice w; // [262144, 1536] U8
    GpuSlice s; // [262144, 48] BF16
    GpuSlice b; // [262144, 48] BF16
};

class NemoChonkWeights {
public:
    GpuSlice     tok_embeddings;     // [262144, 3072] BF16
    GpuSlice     wide_readout_logit; // [3] BF16
    GpuSlice     final_norm;         // [3072] BF16
    GpuSlice     output_weight;      // [262144, 3072] BF16 (exact target!)
    Q4DraftHead  draft_head_q4;      // SLC-resident Q4 draft head for MTP ONLY!
    BlockWeights blocks[NemoChonkConfig::NUM_BLOCKS];
    MtpWeights   mtp;

    bool load(const std::string& model_dir, MetalArena& arena, MMContext* ctx,
              MMPipeline* pso_first_touch, bool load_mtp = true) {
        SafetensorsIndex idx;
        if (!idx.scan_dir(model_dir)) {
            fprintf(stderr, "[weights] Failed to scan safetensors in %s\n", model_dir.c_str());
            return false;
        }
        fprintf(stderr, "[weights] Indexed %zu tensors in %s\n", idx.count(), model_dir.c_str());

        struct LoadJob {
            std::string file;
            uint64_t    file_off;
            uint64_t    nbytes;
            void*       dst;
        };
        std::vector<LoadJob> jobs;
        jobs.reserve(65000);

        auto req = [&](const std::string& name, GpuSlice& dst_slice, size_t dst_off = 0) -> bool {
            const TensorInfo* ti = idx.find(name);
            if (!ti) {
                fprintf(stderr, "[weights] Missing required tensor: %s\n", name.c_str());
                return false;
            }
            if (dst_slice.buf == nullptr) {
                dst_slice = arena.alloc(ti->nbytes);
            }
            jobs.push_back({ti->file, ti->offset, ti->nbytes, (uint8_t*)dst_slice.cpu_ptr + dst_off});
            return true;
        };

        auto req_fused = [&](const std::vector<std::string>& names, GpuSlice& dst_slice) -> bool {
            size_t total = 0;
            std::vector<const TensorInfo*> tis;
            for (const auto& n : names) {
                const TensorInfo* ti = idx.find(n);
                if (!ti) { fprintf(stderr, "[weights] Missing tensor: %s\n", n.c_str()); return false; }
                tis.push_back(ti);
                total += ti->nbytes;
            }
            dst_slice = arena.alloc(total);
            size_t off = 0;
            for (const auto* ti : tis) {
                jobs.push_back({ti->file, ti->offset, ti->nbytes, (uint8_t*)dst_slice.cpu_ptr + off});
                off += ti->nbytes;
            }
            return true;
        };

        auto load_dsa = [&](const std::string& p, DsaWeights& d) -> bool {
            if (!req_fused({p + ".attention.wq.weight", p + ".attention.wk.weight", p + ".attention.wv.weight"}, d.wqkv)) return false;
            if (!req(p + ".attention.wo.weight", d.wo)) return false;
            if (!req(p + ".attention.indexer.q_input_norm.weight", d.idx_q_norm_w)) return false;
            if (!req(p + ".attention.indexer.q_input_norm.bias",   d.idx_q_norm_b)) return false;
            if (!req(p + ".attention.indexer.wq_b.weight",         d.idx_wq_b)) return false;
            if (!req_fused({p + ".attention.indexer.wk.weight", p + ".attention.indexer.weights_proj.weight"}, d.idx_wkw)) return false;
            if (!req(p + ".attention.indexer.k_norm.weight", d.idx_k_norm_w)) return false;
            if (!req(p + ".attention.indexer.k_norm.bias",   d.idx_k_norm_b)) return false;
            return true;
        };

        auto load_moe = [&](const std::string& p, MoeWeights& m, bool has_wide_sc) -> bool {
            if (has_wide_sc && !req(p + ".shortcut_moe_reader.read_logit", m.sc_read_logit)) return false;
            if (!req(p + ".shortcut_moe_pre_norm.weight",   m.sc_pre_norm)) return false;
            if (!req(p + ".gate.weight",                    m.gate_w)) return false;
            if (!req(p + ".router_biases",                  m.router_biases)) return false;
            if (!req(p + ".routed_expert_down_proj.weight", m.down_proj)) return false;
            if (!req(p + ".routed_expert_norm.weight",      m.latent_norm)) return false;
            if (!req(p + ".routed_expert_up_proj.weight",   m.up_proj)) return false;
            if (!req(p + ".shared_experts.w1.weight",       m.sh_w1)) return false;
            if (!req(p + ".shared_experts.w2.weight",       m.sh_w2)) return false;

            const size_t w1_w_one = (size_t)NemoChonkConfig::MOE_INTER * (NemoChonkConfig::LATENT_DIM / 2u);
            const size_t w1_s_one = (size_t)NemoChonkConfig::MOE_INTER * (NemoChonkConfig::LATENT_DIM / 32u);
            const size_t w2_w_one = (size_t)NemoChonkConfig::LATENT_DIM * (NemoChonkConfig::MOE_INTER / 2u);
            const size_t w2_s_one = (size_t)NemoChonkConfig::LATENT_DIM * (NemoChonkConfig::MOE_INTER / 32u);
            m.exp_w1_w = arena.alloc(NemoChonkConfig::NUM_EXPERTS * w1_w_one);
            m.exp_w1_s = arena.alloc(NemoChonkConfig::NUM_EXPERTS * w1_s_one);
            m.exp_w2_w = arena.alloc(NemoChonkConfig::NUM_EXPERTS * w2_w_one);
            m.exp_w2_s = arena.alloc(NemoChonkConfig::NUM_EXPERTS * w2_s_one);
            for (uint32_t e = 0; e < NemoChonkConfig::NUM_EXPERTS; ++e) {
                std::string ep = p + ".experts." + std::to_string(e);
                if (!req(ep + ".w1.weight",       m.exp_w1_w, e * w1_w_one)) return false;
                if (!req(ep + ".w1.weight_scale", m.exp_w1_s, e * w1_s_one)) return false;
                if (!req(ep + ".w2.weight",       m.exp_w2_w, e * w2_w_one)) return false;
                if (!req(ep + ".w2.weight_scale", m.exp_w2_s, e * w2_s_one)) return false;
            }
            return true;
        };

        // Top-level
        if (!req("tok_embeddings.weight",            tok_embeddings)) return false;
        if (!req("wide_residual_readout.read_logit", wide_readout_logit)) return false;
        if (!req("norm.weight",                      final_norm)) return false;
        if (!req("output.weight",                    output_weight)) return false;

        // 40 Hybrid Blocks
        auto specs = NemoChonkConfig::make_blocks();
        for (uint32_t bi = 0; bi < NemoChonkConfig::NUM_BLOCKS; ++bi) {
            auto& blk = blocks[bi];
            blk.spec = specs[bi];
            std::string pm = "layers." + std::to_string(blk.spec.mixer_sl);
            if (!req(pm + ".attention_norm.weight", blk.attn_norm)) return false;
            if (!req(pm + ".attention_connection.reader.read_logit", blk.attn_conn.read_logit)) return false;
            if (!req(pm + ".attention_connection.writer.write_logit", blk.attn_conn.write_logit)) return false;
            if (!req(pm + ".attention_connection.writer.discount.retention_logit", blk.attn_conn.retention_logit)) return false;

            if (blk.spec.mixer == MIXER_GDP) {
                if (!req_fused({pm + ".attention.wq.weight", pm + ".attention.wk.weight",
                                pm + ".attention.wv.weight", pm + ".attention.wo_gate.weight"}, blk.gdp.wqkvg)) return false;
                if (!req_fused({pm + ".attention.w_decay.weight", pm + ".attention.w_beta.weight"}, blk.gdp.wdb)) return false;
                if (!req_fused({pm + ".attention.q_conv1d.weight", pm + ".attention.k_conv1d.weight",
                                pm + ".attention.v_conv1d.weight"}, blk.gdp.conv1d)) return false;
                if (!req(pm + ".attention.decay.A_log",   blk.gdp.A_log)) return false;
                if (!req(pm + ".attention.decay.dt_bias", blk.gdp.dt_bias)) return false;
                if (!req(pm + ".attention.o_norm.weight", blk.gdp.o_norm)) return false;
                if (!req(pm + ".attention.wo.weight",     blk.gdp.wo)) return false;
            } else {
                if (!load_dsa(pm, blk.dsa)) return false;
            }

            if (blk.spec.ffn == FFN_DENSE) {
                std::string pf = "layers." + std::to_string(blk.spec.ffn_sl);
                if (!req(pf + ".ffn_norm.weight", blk.ffn_norm)) return false;
                if (!req(pf + ".ffn_connection.reader.read_logit", blk.ffn_conn.read_logit)) return false;
                if (!req(pf + ".ffn_connection.writer.write_logit", blk.ffn_conn.write_logit)) return false;
                if (!req(pf + ".ffn_connection.writer.discount.retention_logit", blk.ffn_conn.retention_logit)) return false;
                if (!req(pf + ".ffn.ffn.w1.weight", blk.dense.w1)) return false;
                if (!req(pf + ".ffn.ffn.w2.weight", blk.dense.w2)) return false;
            } else if (blk.spec.ffn == FFN_MOE) {
                if (!req(pm + ".ffn_norm.weight", blk.ffn_norm)) return false;
                if (!req(pm + ".ffn_connection.reader.read_logit", blk.ffn_conn.read_logit)) return false;
                if (!req(pm + ".ffn_connection.writer.write_logit", blk.ffn_conn.write_logit)) return false;
                if (!req(pm + ".ffn_connection.writer.discount.retention_logit", blk.ffn_conn.retention_logit)) return false;
                if (!load_moe(pm, blk.moe, true)) return false;
            }
        }

        // Built-in 1-layer MTP (depth=3, DSA + Shortcut Latent MoE)
        if (load_mtp && idx.find("mtp_linear.weight")) {
            mtp.loaded = true;
            if (!req("mtp_norm_e.weight", mtp.norm_e)) return false;
            if (!req("mtp_norm_h.weight", mtp.norm_h)) return false;
            if (!req("mtp_linear.weight", mtp.mtp_linear)) return false;
            if (!req("mtp_norm.weight",   mtp.final_norm)) return false;
            std::string mp = "mtp_layers.0";
            if (!req(mp + ".attention_norm.weight", mtp.attn_norm)) return false;
            if (!load_dsa(mp, mtp.dsa)) return false;
            if (!req(mp + ".ffn_norm.weight", mtp.ffn_norm)) return false;
            if (!load_moe(mp, mtp.moe, false)) return false;
        }

        // Pre-allocate SLC-resident Q4 draft head for MTP ONLY
        if (mtp.loaded) {
            draft_head_q4.loaded = true;
            draft_head_q4.w = arena.alloc((size_t)NemoChonkConfig::VOCAB_SIZE * (NemoChonkConfig::H / 2u));
            draft_head_q4.s = arena.alloc((size_t)NemoChonkConfig::VOCAB_SIZE * (NemoChonkConfig::H / 64u) * 2ull);
            draft_head_q4.b = arena.alloc((size_t)NemoChonkConfig::VOCAB_SIZE * (NemoChonkConfig::H / 64u) * 2ull);
        }

        fprintf(stderr, "[weights] Allocated %.2f GiB across %zu slabs (mtp=%d); parallel pread (%zu jobs)...\n",
                (double)arena.total_bytes() / (1024.0 * 1024.0 * 1024.0), arena.slabs().size(),
                mtp.loaded ? 1 : 0, jobs.size());

        // Sort jobs by (file, file_off) for sequential disk/page-cache reads!
        std::sort(jobs.begin(), jobs.end(), [](const LoadJob& a, const LoadJob& b) {
            return (a.file != b.file) ? (a.file < b.file) : (a.file_off < b.file_off);
        });

        // Open unique fds once
        std::unordered_map<std::string, int> fds;
        for (const auto& j : jobs) {
            if (!fds.count(j.file)) {
                int fd = open(j.file.c_str(), O_RDONLY);
                if (fd < 0) return false;
                fds[j.file] = fd;
            }
        }

        constexpr int NT = 16;
        std::atomic<size_t> next_job{0};
        std::atomic<bool> ok{true};
        std::vector<std::thread> threads;
        threads.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            threads.emplace_back([&]() {
                while (true) {
                    size_t i = next_job.fetch_add(64, std::memory_order_relaxed);
                    if (i >= jobs.size()) break;
                    size_t end = std::min(i + 64, jobs.size());
                    for (size_t k = i; k < end; ++k) {
                        const auto& j = jobs[k];
                        int fd = fds.at(j.file);
                        size_t done = 0;
                        while (done < j.nbytes) {
                            ssize_t r = pread(fd, (uint8_t*)j.dst + done, j.nbytes - done, (off_t)(j.file_off + done));
                            if (r <= 0) { ok.store(false); return; }
                            done += (size_t)r;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (auto& kv : fds) close(kv.second);
        if (!ok.load()) return false;

        // Build SLC-resident Q4 draft head from output.weight in parallel (16 threads, ~0.25s!)
        if (draft_head_q4.loaded) {
            build_draft_head_q4();
        }

        // GPU first-touch all slabs to fault page tables into M5 Ultra GPU MMU!
        if (ctx && pso_first_touch) {
            mm_residency_commit(ctx);
            MMBuffer* sink = mm_buf_alloc(ctx, 256);
            mm_residency_commit(ctx);
            MMArgTable* at = mm_argtable_create(ctx, 4);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            mm_enc_set_pipeline(ctx, pso_first_touch);
            for (MMBuffer* slab : arena.slabs()) {
                uint64_t n_pages = mm_buf_size(slab) / 16384ull;
                mm_argtable_set_addr(at, 0, mm_buf_gpu_addr(slab));
                mm_argtable_set_addr(at, 1, mm_buf_gpu_addr(sink));
                mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &n_pages, sizeof(n_pages)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 256, 1, 1, 256, 1, 1);
            }
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
            mm_argtable_destroy(at);
            mm_buf_free(ctx, sink);
        }
        return true;
    }

private:
    static inline float bf16_to_f32(uint16_t u) {
        uint32_t bits = (uint32_t)u << 16;
        float f; std::memcpy(&f, &bits, 4); return f;
    }
    static inline uint16_t f32_to_bf16(float f) {
        uint32_t bits; std::memcpy(&bits, &f, 4);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return (uint16_t)(bits >> 16);
    }

    void build_draft_head_q4() {
        const uint32_t V = NemoChonkConfig::VOCAB_SIZE;
        const uint32_t K = NemoChonkConfig::H;
        const uint32_t G = K / 64u;
        const uint16_t* src = (const uint16_t*)output_weight.cpu_ptr;
        uint8_t* dst_w = (uint8_t*)draft_head_q4.w.cpu_ptr;
        uint16_t* dst_s = (uint16_t*)draft_head_q4.s.cpu_ptr;
        uint16_t* dst_b = (uint16_t*)draft_head_q4.b.cpu_ptr;

        constexpr int NT = 16;
        std::vector<std::thread> th;
        th.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            uint32_t r0 = (uint32_t)t * V / NT;
            uint32_t r1 = (uint32_t)(t + 1) * V / NT;
            th.emplace_back([=]() {
                float vals[64];
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint16_t* row = src + (uint64_t)r * K;
                    uint8_t* ow = dst_w + (uint64_t)r * (K / 2u);
                    uint16_t* os = dst_s + (uint64_t)r * G;
                    uint16_t* ob = dst_b + (uint64_t)r * G;
                    for (uint32_t g = 0; g < G; ++g) {
                        float mn = 1e30f, mx = -1e30f;
                        for (uint32_t i = 0; i < 64u; ++i) {
                            float v = bf16_to_f32(row[g * 64u + i]);
                            vals[i] = v;
                            if (v < mn) mn = v;
                            if (v > mx) mx = v;
                        }
                        float sc = (mx - mn) / 15.0f;
                        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                        os[g] = f32_to_bf16(sc);
                        ob[g] = f32_to_bf16(mn);
                        for (uint32_t i = 0; i < 64u; i += 2u) {
                            uint8_t q0 = (uint8_t)std::clamp((int)std::lround((vals[i]     - mn) * inv), 0, 15);
                            uint8_t q1 = (uint8_t)std::clamp((int)std::lround((vals[i + 1] - mn) * inv), 0, 15);
                            ow[g * 32u + (i >> 1)] = (uint8_t)(q0 | (q1 << 4));
                        }
                    }
                }
            });
        }
        for (auto& x : th) x.join();
    }
};

} // namespace nemochonk
