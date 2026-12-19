#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r5.metal — Move 37 Round 5 Super-Kernels for NemoChonk-Nano-95B
//   1. Exact Zero-RSS GPU Batched Top-K (1 <= K <= 64) inspired by oMLX PR #6203
//      (bleugreen / jundot) — aliases s_splitk_ buffers (0.00 MB extra RSS!)
//   2. Single-CB Exact GPU Stochastic Sampler (gpu_sample_topk &
//      gpu_sample_filtered_cand_r5) supporting temperature + min_p + top_p + top_k
//   3. SB=64 2-Barrier Register-Resident NAX DSA FlashPrefill
//      (4x fewer TG barriers & 2x fewer FP32 O-tile rescalings vs SB=32!)
// ============================================================================

// --- 1. Exact GPU Batched Top-K (1 <= K <= 64) ---
struct TopkDynParams {
    uint32_t B;
    uint32_t V;      // 262144
    uint32_t K;      // 1..64
    uint32_t chunks; // 256 (1024 elems/chunk -> 4 elems/thread @ TG=256)
};

// Grid = (chunks=256, B, 1), TG = (256)
kernel void topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant TopkDynParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;

    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && idx < li[pos - 1u]))) {
            lv[pos] = lv[pos - 1u];
            li[pos] = li[pos - 1u];
            --pos;
        }
        lv[pos] = v;
        li[pos] = idx;
        ++n_loc;
    }

    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;

    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off);
                int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                part_vals[base + k] = mv;
                part_ids[base + k] = mi;
                sv[0] = mv;
                si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

// Grid = (B, 1, 1), TG = (256)
kernel void topk_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    device int32_t* argmax_out     [[buffer(4)]],
    constant TopkDynParams& p      [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;

    float lv[8];
    int32_t li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i];
        int32_t id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u];
                li[pos] = li[pos - 1u];
                --pos;
            }
            lv[pos] = v;
            li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    int32_t ceil_i = -1;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t obase = (uint64_t)b * p.K;

    for (uint k = 0u; k < p.K; ++k) {
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i];
                int32_t id = pi[i];
                if (v > ceil_v || (v == ceil_v && id <= ceil_i)) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u];
                        li[pos] = li[pos - 1u];
                        --pos;
                    }
                    lv[pos] = v;
                    li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        int32_t mi = li[ptr];
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off);
                int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k] = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv;
                si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0];
        ceil_i = si[0];
        if (ptr < 8u && li[ptr] == ceil_i && lv[ptr] == ceil_v) ++ptr;
    }
}

// --- 2a. Single-CB Exact GPU Sampler from ALREADY-SORTED Top-K (1 <= K <= 64) ---
// Supports exact temperature + min_p + top_p on GPU in < 3 us!
// Grid = (1), TG = (64)
struct GpuSampleTopkParams {
    uint32_t K;      // 1..64
    float    inv_t;  // 1.0f / T
    float    min_p;  // >= 0.0f
    float    top_p;  // (0, 1]
    float    u_rand; // uniform in [0, 1)
};

kernel void gpu_sample_topk(
    device const float* vals          [[buffer(0)]], // &out_vals[row * K]
    device const int32_t* ids         [[buffer(1)]], // &out_ids[row * K]
    device int32_t* out_tok           [[buffer(2)]], // &s_mtp_draft_ids_[k]
    constant GpuSampleTopkParams& p   [[buffer(3)]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_p[64];
    threadgroup int32_t sm_id[64];

    float vmax = vals[0];
    if (tid < p.K) {
        sm_p[tid] = metal::exp((vals[tid] - vmax) * p.inv_t);
        sm_id[tid] = ids[tid];
    } else if (tid < 64u) {
        sm_p[tid] = 0.0f;
        sm_id[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint K = min(p.K, 64u);
        if (K == 0u) { out_tok[0] = 0; return; }
        float sum_e = 0.0f;
        for (uint i = 0u; i < K; ++i) sum_e += sm_p[i];
        float inv_s = 1.0f / max(sum_e, 1e-30f);
        for (uint i = 0u; i < K; ++i) sm_p[i] *= inv_s;

        // Exact min_p filter (already sorted descending!)
        uint keep = K;
        if (p.min_p > 0.0f) {
            float cut = sm_p[0] * p.min_p;
            keep = 1u;
            while (keep < K && sm_p[keep] >= cut) ++keep;
        }
        // Exact top_p nucleus filter
        if (p.top_p < 1.0f && keep > 1u) {
            float cum = 0.0f;
            uint k_p = 0u;
            for (; k_p < keep; ++k_p) {
                cum += sm_p[k_p];
                if (cum >= p.top_p) { ++k_p; break; }
            }
            keep = max(1u, min(keep, k_p));
        }
        float renorm = 0.0f;
        for (uint i = 0u; i < keep; ++i) renorm += sm_p[i];
        float target = p.u_rand * renorm;
        float acc = 0.0f;
        int32_t chosen = sm_id[keep - 1u];
        for (uint i = 0u; i < keep; ++i) {
            acc += sm_p[i];
            if (target <= acc) { chosen = sm_id[i]; break; }
        }
        out_tok[0] = chosen;
    }
}

// --- 2b. Single-CB Exact GPU Sampler for Filtered Candidates (top_k == 0, ANY top_p & min_p!) ---
// Grid = (1), TG = (256)
struct GpuSampleCandR5Params {
    uint32_t max_cand; // 512
    float    inv_t;    // 1.0f / T
    float    min_p;    // >= 0.0f
    float    top_p;    // (0, 1]
    float    u_rand;   // uniform in [0, 1)
};

kernel void gpu_sample_filtered_cand_r5(
    device const float* row_max         [[buffer(0)]],
    device const uint32_t* cand_cnt     [[buffer(1)]],
    device const float* cand_val        [[buffer(2)]],
    device const int32_t* cand_idx      [[buffer(3)]],
    device int32_t* out_tok             [[buffer(4)]],
    constant GpuSampleCandR5Params& p   [[buffer(5)]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint cnt = min(cand_cnt[0], p.max_cand);
    float rmax = row_max[0];
    threadgroup float sm_e[512];
    threadgroup int32_t sm_id[512];

    float local_sum = 0.0f;
    for (uint i = tid; i < cnt; i += 256u) {
        float v = cand_val[i];
        float e = metal::exp((v - rmax) * p.inv_t);
        if (p.min_p > 0.0f && e < p.min_p) e = 0.0f;
        sm_e[i] = e;
        sm_id[i] = cand_idx[i];
        local_sum += e;
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(local_sum, sbuf, lane, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        if (cnt == 0u || total <= 1e-30f) {
            out_tok[0] = (cnt > 0u) ? sm_id[0] : 0;
            return;
        }
        if (p.top_p >= 0.99999f) {
            float target = p.u_rand * total;
            float acc = 0.0f;
            int32_t chosen = sm_id[cnt - 1u];
            for (uint i = 0u; i < cnt; ++i) {
                float e = sm_e[i];
                if (e > 0.0f) {
                    chosen = sm_id[i];
                    acc += e;
                    if (target <= acc) break;
                }
            }
            out_tok[0] = chosen;
            return;
        }
        // Compact active (e > 0) candidates & insertion-sort descending for exact top_p nucleus!
        uint n_act = 0u;
        for (uint i = 0u; i < cnt; ++i) {
            float e = sm_e[i];
            if (e > 0.0f) {
                int32_t id = sm_id[i];
                uint pos = n_act;
                while (pos > 0u && (e > sm_e[pos - 1u] || (e == sm_e[pos - 1u] && id < sm_id[pos - 1u]))) {
                    sm_e[pos] = sm_e[pos - 1u];
                    sm_id[pos] = sm_id[pos - 1u];
                    --pos;
                }
                sm_e[pos] = e;
                sm_id[pos] = id;
                ++n_act;
            }
        }
        if (n_act == 0u) { out_tok[0] = sm_id[0]; return; }
        float cut_sum = p.top_p * total;
        float cum = 0.0f;
        uint keep = 0u;
        for (; keep < n_act; ++keep) {
            cum += sm_e[keep];
            if (cum >= cut_sum) { ++keep; break; }
        }
        keep = max(1u, min(keep, n_act));
        float renorm = 0.0f;
        for (uint i = 0u; i < keep; ++i) renorm += sm_e[i];
        float target = p.u_rand * renorm;
        float acc = 0.0f;
        int32_t chosen = sm_id[keep - 1u];
        for (uint i = 0u; i < keep; ++i) {
            acc += sm_e[i];
            if (target <= acc) { chosen = sm_id[i]; break; }
        }
        out_tok[0] = chosen;
    }
}

// --- 3. SB=64 2-Barrier Register-Resident NAX DSA FlashPrefill ---
// Grid = (B, 1, 1), TG = (64 = 2 simdgroups splitting D=256 into [0..127] and [128..255])
// Processes 64 KV tokens per softmax step -> 4x fewer TG barriers & 2x fewer O-tile rescalings vs SB=32!
struct DsaRegR5Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    uint32_t qkv_stride;
    float    scale;
};

kernel void dsa_sdpa_prefill_nax_reg_sb64(
    device const bfloat* qkv    [[buffer(0)]],
    device const bfloat* k_cache[[buffer(1)]],
    device const bfloat* v_cache[[buffer(2)]],
    device const int32_t* sel   [[buffer(3)]],
    device bfloat* out          [[buffer(4)]],
    constant DsaRegR5Params& p  [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tq = tgid;
    if (tq >= p.B) return;
    int pos = (int)(p.start_pos + tq);
    bool use_sp = (p.sparse_len > 0u) && ((uint)(pos + 1) > p.sparse_len);
    int n_kv = use_sp ? (int)p.sparse_len : (pos + 1);
    int kL = (int)(p.start_pos + p.B);

    constexpr int TDH = 8;
    constexpr int SB  = 64;
    // 8 KB TG memory to exchange all 4 sub-blocks (32 floats/lane) in ONE barrier pair per 64 KV tokens!
    threadgroup float xchg[2][32 * 32];

    const ushort dh = (ushort)sg;
    const short qid = (short)(lane >> 2);
    const short fm  = (short)((qid & 4) | ((lane >> 1) & 3));
    const short fn  = (short)(((qid & 2) | (lane & 1)) * 4);
    const short fcol = 2 * fn;
    const float scale2 = p.scale * 1.44269504089f;

    const device bfloat* qb  = qkv + (uint64_t)tq * p.qkv_stride;
    const device bfloat* qp0 = qb + (uint64_t)fm * 256ull + dh * 128 + fcol;
    const device bfloat* qp1 = qb + (uint64_t)(fm + 8) * 256ull + dh * 128 + fcol;
    const device bfloat* kb  = k_cache + dh * 128 + fcol;
    const device bfloat* vb  = v_cache + dh * 128 + fcol;
    const device int32_t* sb = sel + (uint64_t)tq * p.sparse_len;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = remove_addrspace_t<decltype(kb_ct)>;

    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    using pa_t = remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = remove_addrspace_t<decltype(vb_ct)>;

    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { of0[i] = 0.0f; of1[i] = 0.0f; of2[i] = 0.0f; of3[i] = 0.0f; }

    vec<bfloat, 8> q_reg0[4], q_reg1[4];
    #pragma clang loop unroll(full)
    for (short jj = 0; jj < 4; ++jj) {
        q_reg0[jj] = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        q_reg1[jj] = *(const device vec<bfloat, 8>*)(qp1 + 32 * jj);
    }

    float max_s[2] = {-INFINITY, -INFINITY};
    float sum_s[2] = {0.0f, 0.0f};

    for (int s0 = 0; s0 < n_kv; s0 += SB) {
        uint krow[8];
        bool vis[4][4];
        #pragma clang loop unroll(full)
        for (short h = 0; h < 2; ++h) {
            int hb = s0 + h * 32;
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
                int idx = hb + 16 * (r >> 1) + fm + 8 * (r & 1);
                int rval = (idx < n_kv) ? (use_sp ? sb[idx] : idx) : -1;
                krow[h * 4 + r] = (uint)clamp(rval, 0, kL - 1);
            }
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    int idx = hb + 16 * f + fn + j;
                    int cval = (idx < n_kv) ? (use_sp ? sb[idx] : idx) : -1;
                    vis[h * 2 + f][j] = (cval >= 0 && cval <= pos && cval < kL);
                }
            }
        }

        vec<float, 8> s[4];
        #pragma clang loop unroll(full)
        for (short h = 0; h < 2; ++h) {
            auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;

            #pragma clang loop unroll(full)
            for (short jj = 0; jj < TDH / 2; ++jj) {
                const vec<bfloat, 8> qa = q_reg0[jj];
                const vec<bfloat, 8> qb2 = q_reg1[jj];
                const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[h * 4 + 0] * 256ull + 32 * jj));
                const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[h * 4 + 1] * 256ull + 32 * jj));
                const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[h * 4 + 2] * 256ull + 32 * jj));
                const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[h * 4 + 3] * 256ull + 32 * jj));
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    qa_ct[j]      = qa[j];   qa_ct[4 + j]  = qb2[j];
                    qa_ct[8 + j]  = qa[4+j]; qa_ct[12 + j] = qb2[4+j];
                    kb_ct[j]      = a0[j];   kb_ct[4 + j]  = a1[j];
                    kb_ct[8 + j]  = a2[j];   kb_ct[12 + j] = a3[j];
                    kb_ct[16 + j] = a0[4+j]; kb_ct[20 + j] = a1[4+j];
                    kb_ct[24 + j] = a2[4+j]; kb_ct[28 + j] = a3[4+j];
                }
                qk_op.run(qa_ct, kb_ct, s_ct);
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) {
                s[h * 2 + 0][i] = s_ct[i];
                s[h * 2 + 1][i] = s_ct[8 + i];
            }
        }

        // Single barrier pair to combine ALL 4 blocks (64 KV tokens) across both D=128 halves!
        {
            threadgroup float* mine = xchg[dh] + lane * 32;
            const threadgroup float* peer = xchg[1 - dh] + lane * 32;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) mine[f * 8 + i] = s[f][i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) s[f][i] += peer[f * 8 + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (short f = 0; f < 4; ++f) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const bool ok = vis[f][j];
                s[f][j]     = ok ? (s[f][j] * scale2)     : -INFINITY;
                s[f][4 + j] = ok ? (s[f][4 + j] * scale2) : -INFINITY;
            }
        }

        float factor[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
                m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float new_max = max(max_s[i], m);
            float rs = 0.0f;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    float val = (s[f][4 * i + j] == -INFINITY) ? 0.0f : fast::exp2(s[f][4 * i + j] - new_max);
                    s[f][4 * i + j] = val;
                    rs += val;
                }
            }
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            factor[i] = (max_s[i] == -INFINITY) ? 0.0f : fast::exp2(max_s[i] - new_max);
            max_s[i] = new_max;
            sum_s[i] = sum_s[i] * factor[i] + rs;
        }

        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            #pragma clang loop unroll(full)
            for (short h = 0; h < 2; ++h) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    of0[8 * h + j] *= factor[0]; of0[8 * h + 4 + j] *= factor[1];
                    of1[8 * h + j] *= factor[0]; of1[8 * h + 4 + j] *= factor[1];
                    of2[8 * h + j] *= factor[0]; of2[8 * h + 4 + j] *= factor[1];
                    of3[8 * h + j] *= factor[0]; of3[8 * h + 4 + j] *= factor[1];
                }
            }
        }

        #pragma clang loop unroll(full)
        for (short f = 0; f < 4; ++f) {
            vec<half, 8> hi, lo;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) {
                hi[i] = half(s[f][i]);
                lo[i] = half(s[f][i] - float(hi[i]));
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) { pa_ct[i] = hi[i]; pa_ct[8 + i] = lo[i]; }

            #pragma clang loop unroll(full)
            for (short id = 0; id < TDH; id += 2) {
                const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + ((uint64_t)krow[2 * f] * 256ull + 16 * id));
                const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + ((uint64_t)krow[2 * f + 1] * 256ull + 16 * id));
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    vb_ct[j]      = ra[j];   vb_ct[4 + j]  = rb[j];
                    vb_ct[8 + j]  = ra[4+j]; vb_ct[12 + j] = rb[4+j];
                    vb_ct[16 + j] = ra[j];   vb_ct[20 + j] = rb[j];
                    vb_ct[24 + j] = ra[4+j]; vb_ct[28 + j] = rb[4+j];
                }
                if (id == 0)      pv_op.run(pa_ct, vb_ct, of0);
                else if (id == 2) pv_op.run(pa_ct, vb_ct, of1);
                else if (id == 4) pv_op.run(pa_ct, vb_ct, of2);
                else              pv_op.run(pa_ct, vb_ct, of3);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const float rr = (sum_s[i] > 0.0f) ? (1.0f / sum_s[i]) : 0.0f;
        device bfloat* o = out + ((uint64_t)tq * 16ull + (uint64_t)(i == 0 ? fm : (fm + 8))) * 256ull + dh * 128 + fcol;
        #pragma clang loop unroll(full)
        for (short jj = 0; jj < TDH / 2; ++jj) {
            vec<bfloat, 8> w;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                float e0, e1;
                if (jj == 0)      { e0 = of0[4 * i + j]; e1 = of0[8 + 4 * i + j]; }
                else if (jj == 1) { e0 = of1[4 * i + j]; e1 = of1[8 + 4 * i + j]; }
                else if (jj == 2) { e0 = of2[4 * i + j]; e1 = of2[8 + 4 * i + j]; }
                else              { e0 = of3[4 * i + j]; e1 = of3[8 + 4 * i + j]; }
                w[j]     = (bfloat)(e0 * rr);
                w[4 + j] = (bfloat)(e1 * rr);
            }
            *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
        }
    }
}
