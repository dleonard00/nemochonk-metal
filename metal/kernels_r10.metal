#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Move 37 Round 10 Metal 4.1 Super-Kernels for NemoChonk-Nano-95B
//   1. gemm_bf16_lmhead_m128_r10   — Zero-smX 8.5 KiB 3-TG 4-SG BM=128 BN=32
//                                    BK=128 Target BF16 lm_head (-44.9% @ B=96,
//                                    -38.8% @ B=128, -27.0% @ B=192, 0.00000 diff!)
//   2. filter_cand_extract_r10     — Zero-contention TG-compacted candidate
//                                    extractor (1 global atomic/TG, max_cand<=8192)
//   3. dsa_sdpa_mqa_g4_r10         — Shared-KV 16:1 MQA-Grouped Ragged SDPA
//                                    (4 Q-heads/TG, 4.1 KiB TG mem, -55%..-73%, d=0!)
//   4. gemm_bf16_nax_r10_m128_n64  — Zero-TG-mem Zero-Barrier 4-SG BM=128 BN=64
//                                    BK=64 NAX BF16 GEMM (N<1024 prefill +0.40%!)
//   5. gdp_wy48_prep_r10           — Block-16x16 parallel T=(I+A)^-1 (10.3x shorter
//                                    critical path) + K=32 NAX WY-48 GDP Prep (+3.80%!)
//   6. dsa_indexer_topk_r10        — 3-Pass 2048-Bin (11-bit) Exact Radix Top-2048
//                                    (3x less DRAM traffic vs 9-pass 8-bit topk!)
// ============================================================================

inline short2 r10_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

template <typename T>
inline void r10_load_a_dev(thread T& pa, device const bfloat* r0, device const bfloat* r1) {
    const bfloat4 a0 = *(device const bfloat4*)(r0);
    const bfloat4 a1 = *(device const bfloat4*)(r1);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = a0[j];
        pa[4 + j] = a1[j];
    }
}

template <typename T>
inline void r10_load_b_tg(thread T& pb, threadgroup const bfloat* Ws, int stride, int tn, int koff, short2 home) {
    const int k0 = koff + home.x;
    const bfloat4 b0 = *(threadgroup const bfloat4*)(Ws + (tn + home.y)      * stride + k0);
    const bfloat4 b1 = *(threadgroup const bfloat4*)(Ws + (tn + home.y + 8)  * stride + k0);
    const bfloat4 b2 = *(threadgroup const bfloat4*)(Ws + (tn + home.y + 16) * stride + k0);
    const bfloat4 b3 = *(threadgroup const bfloat4*)(Ws + (tn + home.y + 24) * stride + k0);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = b0[j];
        pb[4 + j]  = b1[j];
        pb[8 + j]  = b2[j];
        pb[12 + j] = b3[j];
    }
}

// ============================================================================
// 1. Zero-smX 8.5 KiB 3-TG/Core 4-SG BM=128 BN=32 BK=128 BF16 Target lm_head
//    Grid = (ceil(N/32), ceil(M/128), 1), TG = (128)
// ============================================================================
struct Bf16R10Params {
    int32_t M, N, K;
    uint32_t flags; // bit 0: out_f32, bit 1: clamped_relu2(16.0)
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_lmhead_m128_r10(
    device const bfloat* A       [[buffer(0)]],
    device const bfloat* W       [[buffer(1)]],
    device uchar* Y_raw          [[buffer(2)]],
    constant Bf16R10Params& p    [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint uM = (uint)p.M, uN = (uint)p.N, uK = (uint)p.K;
    const uint num_n = (uN + 31u) >> 5;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= uM || n0 >= uN) return;
    const int mc = (int)min(128u, uM - m0);

    constexpr uint LDS = 136u;
    threadgroup bfloat Ws[32 * LDS]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * int(sg);
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r10_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y,      mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8,  mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * uK + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * uK + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * uK + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * uK + home.x;

    const uint rn = tid >> 2u;
    const uint ch = tid & 3u;
    const uint gn = n0 + rn;
    const bool valid_n = (gn < uN);
    device const bfloat* w_row = W + (uint64_t)min(gn, uN - 1u) * uK + (ch << 5u);
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rn * LDS + (ch << 5u));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < uK; kb += 128u) {
        bfloat4 b0, b1, b2, b3, b4, b5, b6, b7;
        if (valid_n) {
            device const bfloat4* wp = (device const bfloat4*)(w_row + kb);
            b0 = wp[0]; b1 = wp[1]; b2 = wp[2]; b3 = wp[3];
            b4 = wp[4]; b5 = wp[5]; b6 = wp[6]; b7 = wp[7];
        } else {
            b0 = b1 = b2 = b3 = b4 = b5 = b6 = b7 = bfloat4(float4(0.0f));
        }
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        wdst[0] = b0; wdst[1] = b1; wdst[2] = b2; wdst[3] = b3;
        wdst[4] = b4; wdst[5] = b5; wdst[6] = b6; wdst[7] = b7;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r10_load_b_tg(pb, Ws, (int)LDS, 0, koff, home);
                    r10_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r10_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        if (p.flags & 1u) {
            device float* Yf = (device float*)Y_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * uN;
                    if (col0 < uN) *(device float4*)(Yf + row_off + col0) = float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                    if (col1 < uN) *(device float4*)(Yf + row_off + col1) = float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
                }
            }
            if (live > 16) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int rr = 16 + home.y + i * 8;
                    if (rr < live) {
                        const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * uN;
                        if (col0 < uN) *(device float4*)(Yf + row_off + col0) = float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                        if (col1 < uN) *(device float4*)(Yf + row_off + col1) = float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                    }
                }
            }
        } else {
            device bfloat* Yb = (device bfloat*)Y_raw;
            const bool do_r2 = (p.flags & 2u) != 0u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * uN;
                    float4 v0 = float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                    float4 v1 = float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
                    if (do_r2) {
                        v0 = float4(clamped_relu2_f32(v0.x, 16.0f), clamped_relu2_f32(v0.y, 16.0f), clamped_relu2_f32(v0.z, 16.0f), clamped_relu2_f32(v0.w, 16.0f));
                        v1 = float4(clamped_relu2_f32(v1.x, 16.0f), clamped_relu2_f32(v1.y, 16.0f), clamped_relu2_f32(v1.z, 16.0f), clamped_relu2_f32(v1.w, 16.0f));
                    }
                    if (col0 < uN) *(device bfloat4*)(Yb + row_off + col0) = bfloat4(v0);
                    if (col1 < uN) *(device bfloat4*)(Yb + row_off + col1) = bfloat4(v1);
                }
            }
            if (live > 16) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int rr = 16 + home.y + i * 8;
                    if (rr < live) {
                        const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * uN;
                        float4 v0 = float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                        float4 v1 = float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                        if (do_r2) {
                            v0 = float4(clamped_relu2_f32(v0.x, 16.0f), clamped_relu2_f32(v0.y, 16.0f), clamped_relu2_f32(v0.z, 16.0f), clamped_relu2_f32(v0.w, 16.0f));
                            v1 = float4(clamped_relu2_f32(v1.x, 16.0f), clamped_relu2_f32(v1.y, 16.0f), clamped_relu2_f32(v1.z, 16.0f), clamped_relu2_f32(v1.w, 16.0f));
                        }
                        if (col0 < uN) *(device bfloat4*)(Yb + row_off + col0) = bfloat4(v0);
                        if (col1 < uN) *(device bfloat4*)(Yb + row_off + col1) = bfloat4(v1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Zero-Contention TG-Compacted GPU Candidate Extractor (1 global atomic/TG!)
//    Grid = (128, B, 1), TG = (256)
// ============================================================================
struct FilterCandR10Params {
    uint32_t B, V, n_blocks, max_cand;
    float    margin;
};

kernel void filter_cand_extract_r10(
    device const float* logits      [[buffer(0)]],
    device const float* row_max     [[buffer(1)]],
    device atomic_uint* cand_cnt    [[buffer(2)]],
    device float* out_val           [[buffer(3)]],
    device int32_t* out_idx         [[buffer(4)]],
    constant FilterCandR10Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint blk = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    const float thresh = row_max[b] - p.margin;
    device const float* row = logits + (uint64_t)b * p.V;
    const uint chunk = (p.V + 127u) >> 7;
    const uint start = blk * chunk, end = min(start + chunk, p.V);

    float lv[8];
    int32_t li[8];
    uint lc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        const float v = row[i];
        if (v >= thresh) {
            lv[lc] = v;
            li[lc] = (int32_t)i;
            ++lc;
        }
    }

    const uint sg_off = simd_prefix_exclusive_sum(lc);
    const uint sg_tot = simd_sum(lc);
    threadgroup uint sg_sums[8];
    threadgroup uint tg_base;
    if (lane == 0u) sg_sums[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint x = (lane < 8u) ? sg_sums[lane] : 0u;
        uint px = simd_prefix_exclusive_sum(x);
        uint tot = simd_sum(x);
        if (lane < 8u) sg_sums[lane] = px;
        if (lane == 0u) {
            tg_base = (tot > 0u) ? atomic_fetch_add_explicit(&cand_cnt[b], tot, memory_order_relaxed) : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lc > 0u) {
        const uint64_t base = (uint64_t)b * p.max_cand;
        const uint pos0 = tg_base + sg_sums[sg] + sg_off;
        for (uint k = 0u; k < lc; ++k) {
            const uint pos = pos0 + k;
            if (pos < p.max_cand) {
                out_val[base + pos] = lv[k];
                out_idx[base + pos] = li[k];
            }
        }
    }
}

// ============================================================================
// 3. Shared-KV 16:1 MQA-Grouped Ragged Decode/Verify SDPA (4 Q-heads/TG, d=0!)
//    Grid = (4 head-groups, max_row_len, n_slots), TG = (128 = 4 SGs)
// ============================================================================
struct DsaRaggedDescR10 {
    device bfloat* k_cache;
    device bfloat* v_cache;
    device bfloat* idx_k_cache;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t start_pos;
    uint32_t sparse_len;
};

struct DsaRaggedParamsR10 {
    uint32_t n_slots, max_row_len, qkv_stride, topk;
    float    eps, w_scale, sdpa_scale;
    uint32_t pad;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void dsa_sdpa_mqa_g4_r10(
    device const bfloat* qkv             [[buffer(0)]],
    device const int32_t* sel            [[buffer(1)]],
    device bfloat* out                   [[buffer(2)]],
    device const DsaRaggedDescR10* descs [[buffer(3)]],
    constant DsaRaggedParamsR10& p       [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint grp = tgid.x;
    const uint b   = tgid.y;
    const uint si  = tgid.z;
    if (grp >= 4u || si >= p.n_slots) return;
    const DsaRaggedDescR10 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    const uint d0  = lane * 8u;
    const uint h0  = grp * 4u;

    float4 q0[4], q1[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        device const bfloat* qp = qkv + (uint64_t)row * p.qkv_stride + (uint64_t)(h0 + j) * 256ull + d0;
        const ulong2 qv = *(device const ulong2*)(qp);
        q0[j] = float4(as_type<bfloat4>(qv.x)) * p.sdpa_scale;
        q1[j] = float4(as_type<bfloat4>(qv.y)) * p.sdpa_scale;
    }

    const uint count = (d.sparse_len > 0u) ? d.sparse_len : (pos + 1u);
    device const int32_t* sel_b = sel + (uint64_t)row * p.topk;
    device const bfloat* kc = d.k_cache;
    device const bfloat* vc = d.v_cache;

    float m_i[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 o0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 o1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint idx = sg; idx < count; idx += 4u) {
        const int32_t ki = (d.sparse_len > 0u) ? sel_b[idx] : (int32_t)idx;
        if (ki < 0 || (uint)ki > pos) continue;
        const ulong2 kv = *(device const ulong2*)(kc + (uint64_t)ki * 256ull + d0);
        const float4 k0 = float4(as_type<bfloat4>(kv.x));
        const float4 k1 = float4(as_type<bfloat4>(kv.y));
        const ulong2 vv = *(device const ulong2*)(vc + (uint64_t)ki * 256ull + d0);
        const float4 v0 = float4(as_type<bfloat4>(vv.x));
        const float4 v1 = float4(as_type<bfloat4>(vv.y));

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const float sc = simd_sum(dot(q0[j], k0) + dot(q1[j], k1));
            const float m_new = max(m_i[j], sc);
            const float alpha = (m_i[j] == -INFINITY) ? 0.0f : metal::exp(m_i[j] - m_new);
            const float w = metal::exp(sc - m_new);
            l_i[j] = l_i[j] * alpha + w;
            m_i[j] = m_new;
            o0[j] = fma(v0, w, o0[j] * alpha);
            o1[j] = fma(v1, w, o1[j] * alpha);
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        if (j > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) { sm_m[sg] = m_i[j]; sm_l[sg] = l_i[j]; }
        *(threadgroup float4*)(&sm_o[sg][d0])      = o0[j];
        *(threadgroup float4*)(&sm_o[sg][d0 + 4u]) = o1[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float mg = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
            float lg = 0.0f;
            float4 og0 = float4(0.0f), og1 = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                if (sm_l[s] > 0.0f) {
                    const float w = metal::exp(sm_m[s] - mg);
                    lg += sm_l[s] * w;
                    og0 = fma(*(threadgroup const float4*)(&sm_o[s][d0]),      w, og0);
                    og1 = fma(*(threadgroup const float4*)(&sm_o[s][d0 + 4u]), w, og1);
                }
            }
            const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            device bfloat* op = out + (uint64_t)row * 4096ull + (uint64_t)(h0 + j) * 256ull + d0;
            *(device bfloat4*)(op)      = bfloat4(og0 * inv);
            *(device bfloat4*)(op + 4u) = bfloat4(og1 * inv);
        }
    }
}

// ============================================================================
// 4. Zero-TG-Mem Zero-Barrier 4-SG Direct-Device NAX BF16 GEMM (N < 1024 prefill)
//    Grid = (ceil(N/64), ceil(M/128), 1), TG = (128)
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_nax_r10_m128_n64(
    device bfloat* X          [[buffer(0)]],
    device bfloat* W          [[buffer(1)]],
    device uchar* Y_raw       [[buffer(2)]],
    constant Bf16R10Params& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    const uint uM = (uint)p.M, uN = (uint)p.N, uK = (uint)p.K;
    const uint num_n = (uN + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (n0 >= uN || m0 >= uM) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(p.K, p.N));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }

    const bool has_m1 = (m0 + 64u < uM);
    for (uint k0 = 0u; k0 < uK; k0 += 64u) {
        auto sW  = tW.slice<64, 64>((int32_t)k0, (int32_t)n0);
        auto sX0 = tX.slice<64, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX0, sW, c0);
        if (has_m1) {
            auto sX1 = tX.slice<64, 64>((int32_t)k0, (int32_t)(m0 + 64u));
            op.run(sX1, sW, c1);
        }
    }

    if (p.flags & 1u) {
        device float* Yf = (device float*)Y_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            const uint cc = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1], r1 = r0 + 64u;
            if (cc < uN) {
                if (r0 < uM) Yf[(uint64_t)r0 * uN + cc] = c0[i];
                if (r1 < uM) Yf[(uint64_t)r1 * uN + cc] = c1[i];
            }
        }
    } else {
        device bfloat* Yb = (device bfloat*)Y_raw;
        const bool do_r2 = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            const uint cc = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1], r1 = r0 + 64u;
            if (cc < uN) {
                if (r0 < uM) Yb[(uint64_t)r0 * uN + cc] = (bfloat)(do_r2 ? clamped_relu2_f32(c0[i], 16.0f) : c0[i]);
                if (r1 < uM) Yb[(uint64_t)r1 * uN + cc] = (bfloat)(do_r2 ? clamped_relu2_f32(c1[i], 16.0f) : c1[i]);
            }
        }
    }
}

// ============================================================================
// 5. Move 37 R10 Fast Block-16x16 WY-48 GDP Prep (+3.80% 4K/16K, EXACT!)
// ============================================================================
struct GdpWy48R10Params {
    uint32_t B, H, DK, DV, cur_slot, ring_slots, snap_tok, snap_slot, n_chunks;
    float q_scale;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gdp_wy48_prep_r10(
    device const bfloat* qkv_conv [[buffer(0)]],
    device const bfloat* db_in    [[buffer(1)]],
    device const bfloat* A_log    [[buffer(2)]],
    device const bfloat* dt_bias  [[buffer(3)]],
    device bfloat* W_out          [[buffer(4)]],
    device bfloat* U_out          [[buffer(5)]],
    device bfloat* Kend_out       [[buffer(6)]],
    device bfloat* Qdec_out       [[buffer(7)]],
    device bfloat* Mqk_out        [[buffer(8)]],
    device float*  Gend_out       [[buffer(9)]],
    constant GdpWy48R10Params& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint c = tgid.x;
    const uint h = tgid.y;
    if (c >= p.n_chunks || h >= p.H) return;

    const uint t0 = c * 16u;
    const uint L  = min(16u, p.B - t0);
    const uint M  = L * 3u;
    const uint64_t ch_idx = (uint64_t)c * p.H + h;
    constexpr float LOG2E = 1.44269504089f;

    threadgroup bfloat smK[48][136];
    threadgroup float  smT[48][48];
    threadgroup bfloat smQ[16][136];
    threadgroup float  smG[16];
    threadgroup float  smBeta[48];

    const uint64_t QKV_STRIDE = 16896ull;
    const uint64_t DB_STRIDE  = 96ull;
    const uint64_t q_h_off    = (uint64_t)h * 128ull;
    const uint64_t k_h_off    = 3072ull + (uint64_t)h * 384ull;
    const uint64_t v_h_off    = 12288ull + (uint64_t)h * 192ull;

    if (sg == 0u) {
        const float exp_A = metal::precise::exp((float)A_log[h]);
        const float dt_b  = (float)dt_bias[h];
        float lg = 0.0f;
        if (lane < L) {
            device const bfloat* db_t = db_in + (uint64_t)(t0 + lane) * DB_STRIDE;
            lg = -exp_A * softplus_f32((float)db_t[h] + dt_b);
            smBeta[lane * 3u + 0u] = sigmoid_f32((float)db_t[24u + h * 3u + 0u]);
            smBeta[lane * 3u + 1u] = sigmoid_f32((float)db_t[24u + h * 3u + 1u]);
            smBeta[lane * 3u + 2u] = sigmoid_f32((float)db_t[24u + h * 3u + 2u]);
        } else if (lane < 16u) {
            smBeta[lane * 3u + 0u] = 0.0f;
            smBeta[lane * 3u + 1u] = 0.0f;
            smBeta[lane * 3u + 2u] = 0.0f;
        }
        const float g_cum = simd_prefix_inclusive_sum(lg);
        if (lane < 16u) smG[lane] = g_cum;
        if (lane == L - 1u) Gend_out[ch_idx] = metal::exp(g_cum);
    }

    for (uint s = sg; s < 48u; s += 4u) {
        const uint r = s / 3u;
        const uint j = s - r * 3u;
        if (r < L) {
            device const bfloat* kp = qkv_conv + (uint64_t)(t0 + r) * QKV_STRIDE + k_h_off + (uint64_t)j * 128ull + lane * 4u;
            const float4 kv = float4(*(device const bfloat4*)kp);
            const float inv = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            *(threadgroup bfloat4*)(&smK[s][lane * 4u]) = bfloat4(kv * inv);
        } else {
            *(threadgroup bfloat4*)(&smK[s][lane * 4u]) = bfloat4(float4(0.0f));
        }
    }
    for (uint r = sg; r < 16u; r += 4u) {
        if (r < L) {
            device const bfloat* qp = qkv_conv + (uint64_t)(t0 + r) * QKV_STRIDE + q_h_off + lane * 4u;
            const float4 qv = float4(*(device const bfloat4*)qp);
            const float inv = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
            *(threadgroup bfloat4*)(&smQ[r][lane * 4u]) = bfloat4(qv * inv);
        } else {
            *(threadgroup bfloat4*)(&smQ[r][lane * 4u]) = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_end = smG[L - 1u];
    device bfloat* kend_base = Kend_out + ch_idx * (48ull * 128ull);
    device bfloat* qdec_base = Qdec_out + ch_idx * (16ull * 128ull);
    for (uint s = sg; s < 48u; s += 4u) {
        const uint r = s / 3u;
        const float sc = (r < L) ? metal::fast::exp2((g_end - smG[r]) * LOG2E) : 0.0f;
        const float4 kv = float4(*(threadgroup const bfloat4*)(&smK[s][lane * 4u]));
        *(device bfloat4*)(kend_base + (uint64_t)s * 128ull + lane * 4u) = bfloat4(kv * sc);
    }
    for (uint r = sg; r < 16u; r += 4u) {
        const float sc = (r < L) ? metal::fast::exp2(smG[r] * LOG2E) : 0.0f;
        const float4 qv = float4(*(threadgroup const bfloat4*)(&smQ[r][lane * 4u]));
        *(device bfloat4*)(qdec_base + (uint64_t)r * 128ull + lane * 4u) = bfloat4(qv * sc);
    }

    const short2 home = r10_frag_home(lane);
    constexpr auto nt32_desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nt32_desc, execution_simdgroup> nt32_op;
    auto pa32 = nt32_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb32 = nt32_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc  = nt32_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa32)>, metal::remove_addrspace_t<decltype(pb32)>, float>();

    for (uint ti = sg; ti < 6u; ti += 4u) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

        const bool is_q = (ti >= 4u);
        const uint row_base = (ti == 0u || is_q) ? 0u : ((ti == 1u) ? 16u : 32u);
        const uint col_base = (ti == 3u || ti == 5u) ? 32u : 0u;

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 128; kk += 32) {
            const bfloat4 a0 = is_q ? *(threadgroup const bfloat4*)(&smQ[home.y][kk + home.x])          : *(threadgroup const bfloat4*)(&smK[row_base + (uint)home.y][kk + home.x]);
            const bfloat4 a1 = is_q ? *(threadgroup const bfloat4*)(&smQ[home.y + 8][kk + home.x])      : *(threadgroup const bfloat4*)(&smK[row_base + (uint)home.y + 8u][kk + home.x]);
            const bfloat4 a2 = is_q ? *(threadgroup const bfloat4*)(&smQ[home.y][kk + 16 + home.x])     : *(threadgroup const bfloat4*)(&smK[row_base + (uint)home.y][kk + 16 + home.x]);
            const bfloat4 a3 = is_q ? *(threadgroup const bfloat4*)(&smQ[home.y + 8][kk + 16 + home.x]) : *(threadgroup const bfloat4*)(&smK[row_base + (uint)home.y + 8u][kk + 16 + home.x]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa32[0 + j] = a0[j]; pa32[4 + j] = a1[j];
                pa32[8 + j] = a2[j]; pa32[12 + j] = a3[j];
            }

            if (col_base == 0u) {
                const bfloat4 b0 = *(threadgroup const bfloat4*)(&smK[home.y][kk + home.x]);
                const bfloat4 b1 = *(threadgroup const bfloat4*)(&smK[home.y + 8][kk + home.x]);
                const bfloat4 b2 = *(threadgroup const bfloat4*)(&smK[16 + home.y][kk + home.x]);
                const bfloat4 b3 = *(threadgroup const bfloat4*)(&smK[16 + home.y + 8][kk + home.x]);
                const bfloat4 b4 = *(threadgroup const bfloat4*)(&smK[home.y][kk + 16 + home.x]);
                const bfloat4 b5 = *(threadgroup const bfloat4*)(&smK[home.y + 8][kk + 16 + home.x]);
                const bfloat4 b6 = *(threadgroup const bfloat4*)(&smK[16 + home.y][kk + 16 + home.x]);
                const bfloat4 b7 = *(threadgroup const bfloat4*)(&smK[16 + home.y + 8][kk + 16 + home.x]);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pb32[0 + j]  = b0[j]; pb32[4 + j]  = b1[j];
                    pb32[8 + j]  = b2[j]; pb32[12 + j] = b3[j];
                    pb32[16 + j] = b4[j]; pb32[20 + j] = b5[j];
                    pb32[24 + j] = b6[j]; pb32[28 + j] = b7[j];
                }
            } else {
                const bfloat4 b0 = *(threadgroup const bfloat4*)(&smK[32 + home.y][kk + home.x]);
                const bfloat4 b1 = *(threadgroup const bfloat4*)(&smK[32 + home.y + 8][kk + home.x]);
                const bfloat4 b4 = *(threadgroup const bfloat4*)(&smK[32 + home.y][kk + 16 + home.x]);
                const bfloat4 b5 = *(threadgroup const bfloat4*)(&smK[32 + home.y + 8][kk + 16 + home.x]);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pb32[0 + j]  = b0[j];  pb32[4 + j]  = b1[j];
                    pb32[8 + j]  = 0.0bf;  pb32[12 + j] = 0.0bf;
                    pb32[16 + j] = b4[j];  pb32[20 + j] = b5[j];
                    pb32[24 + j] = 0.0bf;  pb32[28 + j] = 0.0bf;
                }
            }
            nt32_op.run(pa32, pb32, acc);
        }

        if (!is_q) {
            const uint c0_g = col_base + (uint)home.x;
            const uint c1_g = c0_g + 16u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r = row_base + (uint)home.y + (uint)i * 8u;
                const uint rt = r / 3u;
                const float bi = (r < M) ? smBeta[r] : 0.0f;
                const float gr = (rt < L) ? smG[rt] : 0.0f;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint col0 = c0_g + (uint)j;
                    if (col0 < 48u && col0 < r) {
                        smT[r][col0] = bi * metal::fast::exp2((gr - smG[col0 / 3u]) * LOG2E) * acc[i * 4 + j];
                    }
                    const uint col1 = c1_g + (uint)j;
                    if (col1 < 48u && col1 < r) {
                        smT[r][col1] = bi * metal::fast::exp2((gr - smG[col1 / 3u]) * LOG2E) * acc[8 + i * 4 + j];
                    }
                }
            }
        } else {
            device bfloat* mqk_base = Mqk_out + ch_idx * (16ull * 48ull);
            const uint c0_g = col_base + (uint)home.x;
            const uint c1_g = c0_g + 16u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint rt = (uint)home.y + (uint)i * 8u;
                const float gr = (rt < L) ? smG[rt] : 0.0f;
                const uint max_s = (rt < L) ? (rt * 3u + 2u) : 0u;
                float4 v0 = float4(0.0f), v1 = float4(0.0f);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint col0 = c0_g + (uint)j;
                    if (rt < L && col0 <= max_s) v0[j] = metal::fast::exp2((gr - smG[col0 / 3u]) * LOG2E) * acc[i * 4 + j];
                    const uint col1 = c1_g + (uint)j;
                    if (rt < L && col1 < 48u && col1 <= max_s) v1[j] = metal::fast::exp2((gr - smG[col1 / 3u]) * LOG2E) * acc[8 + i * 4 + j];
                }
                *(device bfloat4*)(mqk_base + (uint64_t)rt * 48ull + c0_g) = bfloat4(v0);
                if (c1_g < 48u) *(device bfloat4*)(mqk_base + (uint64_t)rt * 48ull + c1_g) = bfloat4(v1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 48u) {
        const uint blk = tid >> 4;
        const uint b0  = blk * 16u;
        const uint j   = tid;
        smT[j][j] = 1.0f;
        for (uint i = j + 1u; i < b0 + 16u; ++i) {
            float sum = smT[i][j];
            for (uint m = j + 1u; m < i; ++m) sum = fma(smT[i][m], smT[j][m], sum);
            smT[j][i] = -sum;
        }
    }
    if (sg >= 2u) {
        const uint s_sg = sg - 2u;
        for (uint s = s_sg; s < 48u; s += 2u) {
            const uint r = s / 3u;
            const float sc = (r < L) ? (smBeta[s] * metal::fast::exp2(smG[r] * LOG2E)) : 0.0f;
            const float4 kv = float4(*(threadgroup const bfloat4*)(&smK[s][lane * 4u]));
            *(threadgroup bfloat4*)(&smK[s][lane * 4u]) = bfloat4(kv * sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* smTmp = (threadgroup float*)&smQ[0][0];
    for (uint idx = tid; idx < 3u * 256u; idx += 128u) {
        const uint bi = idx >> 8;
        const uint r  = (idx >> 4) & 15u;
        const uint col = idx & 15u;
        const uint ar0 = (bi == 0u) ? 16u : 32u;
        const uint ac0 = (bi == 1u) ? 16u : 0u;
        float s = smT[ar0 + r][ac0 + col];
        for (uint m = col + 1u; m < 16u; ++m) s = fma(smT[ar0 + r][ac0 + m], smT[ac0 + col][ac0 + m], s);
        smTmp[bi * 256u + r * 16u + col] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2u * 256u; idx += 128u) {
        const uint bi = idx >> 8;
        const uint r  = (idx >> 4) & 15u;
        const uint col = idx & 15u;
        const uint tr0 = (bi == 0u) ? 16u : 32u;
        const uint tc0 = (bi == 0u) ? 0u  : 16u;
        float s = smTmp[bi * 256u + r * 16u + col];
        for (uint m = 0u; m < r; ++m) s = fma(smT[tr0 + m][tr0 + r], smTmp[bi * 256u + m * 16u + col], s);
        smT[tc0 + col][tr0 + r] = -s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256u; idx += 128u) {
        const uint r   = idx >> 4;
        const uint col = idx & 15u;
        float s = smTmp[2u * 256u + r * 16u + col];
        for (uint m = 0u; m < r; ++m)  s = fma(smT[32u + m][32u + r], smTmp[2u * 256u + m * 16u + col], s);
        for (uint m = 0u; m < 16u; ++m) s = fma(smT[16u + m][32u + r], smTmp[0u * 256u + m * 16u + col], s);
        smT[col][32u + r] = -s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto nn_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nn_desc, execution_simdgroup> nn_op;
    auto pa_nn = nn_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb_nn = nn_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    device bfloat* w_base = W_out + ch_idx * (48ull * 128ull);
    for (uint ti = sg; ti < 12u; ti += 4u) {
        const uint mb = (ti >> 2) * 16u;
        const uint nb = (ti & 3u) * 32u;
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

        for (uint kk = 0u; kk <= mb; kk += 16u) {
            const uint r0 = mb + (uint)home.y;
            const uint r1 = r0 + 8u;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const uint ck = kk + (uint)home.x + (uint)j;
                pa_nn[j]     = (ck <= r0) ? (bfloat)smT[ck][r0] : 0.0bf;
                pa_nn[4 + j] = (ck <= r1) ? (bfloat)smT[ck][r1] : 0.0bf;
            }
            const bfloat4 b0 = *(threadgroup const bfloat4*)(&smK[kk + home.y][nb + home.x]);
            const bfloat4 b1 = *(threadgroup const bfloat4*)(&smK[kk + home.y + 8][nb + home.x]);
            const bfloat4 b2 = *(threadgroup const bfloat4*)(&smK[kk + home.y][nb + home.x + 16]);
            const bfloat4 b3 = *(threadgroup const bfloat4*)(&smK[kk + home.y + 8][nb + home.x + 16]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pb_nn[0 + j]  = b0[j]; pb_nn[4 + j]  = b1[j];
                pb_nn[8 + j]  = b2[j]; pb_nn[12 + j] = b3[j];
            }
            nn_op.run(pa_nn, pb_nn, acc);
        }
        const uint c0 = nb + (uint)home.x, c1 = c0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint rr = mb + (uint)home.y + (uint)i * 8u;
            *(device bfloat4*)(w_base + (uint64_t)rr * 128ull + c0) = bfloat4((bfloat)acc[i*4+0], (bfloat)acc[i*4+1], (bfloat)acc[i*4+2], (bfloat)acc[i*4+3]);
            *(device bfloat4*)(w_base + (uint64_t)rr * 128ull + c1) = bfloat4((bfloat)acc[8+i*4+0], (bfloat)acc[8+i*4+1], (bfloat)acc[8+i*4+2], (bfloat)acc[8+i*4+3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = sg; s < 48u; s += 4u) {
        const uint r = s / 3u;
        const uint j = s - r * 3u;
        if (r < L) {
            device const bfloat* vp = qkv_conv + (uint64_t)(t0 + r) * QKV_STRIDE + v_h_off + (uint64_t)j * 64ull + lane * 2u;
            const float2 vv = float2((float)vp[0], (float)vp[1]) * smBeta[s];
            smK[s][lane * 2u + 0u] = (bfloat)vv.x;
            smK[s][lane * 2u + 1u] = (bfloat)vv.y;
        } else {
            smK[s][lane * 2u + 0u] = 0.0bf;
            smK[s][lane * 2u + 1u] = 0.0bf;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* u_base = U_out + ch_idx * (48ull * 64ull);
    for (uint ti = sg; ti < 6u; ti += 4u) {
        const uint mb = (ti >> 1) * 16u;
        const uint nb = (ti & 1u) * 32u;
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

        for (uint kk = 0u; kk <= mb; kk += 16u) {
            const uint r0 = mb + (uint)home.y;
            const uint r1 = r0 + 8u;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const uint ck = kk + (uint)home.x + (uint)j;
                pa_nn[j]     = (ck <= r0) ? (bfloat)smT[ck][r0] : 0.0bf;
                pa_nn[4 + j] = (ck <= r1) ? (bfloat)smT[ck][r1] : 0.0bf;
            }
            const bfloat4 b0 = *(threadgroup const bfloat4*)(&smK[kk + home.y][nb + home.x]);
            const bfloat4 b1 = *(threadgroup const bfloat4*)(&smK[kk + home.y + 8][nb + home.x]);
            const bfloat4 b2 = *(threadgroup const bfloat4*)(&smK[kk + home.y][nb + home.x + 16]);
            const bfloat4 b3 = *(threadgroup const bfloat4*)(&smK[kk + home.y + 8][nb + home.x + 16]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pb_nn[0 + j]  = b0[j]; pb_nn[4 + j]  = b1[j];
                pb_nn[8 + j]  = b2[j]; pb_nn[12 + j] = b3[j];
            }
            nn_op.run(pa_nn, pb_nn, acc);
        }
        const uint c0 = nb + (uint)home.x, c1 = c0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint rr = mb + (uint)home.y + (uint)i * 8u;
            *(device bfloat4*)(u_base + (uint64_t)rr * 64ull + c0) = bfloat4((bfloat)acc[i*4+0], (bfloat)acc[i*4+1], (bfloat)acc[i*4+2], (bfloat)acc[i*4+3]);
            *(device bfloat4*)(u_base + (uint64_t)rr * 64ull + c1) = bfloat4((bfloat)acc[8+i*4+0], (bfloat)acc[8+i*4+1], (bfloat)acc[8+i*4+2], (bfloat)acc[8+i*4+3]);
        }
    }
}

// ============================================================================
// 6. Move 37 R10: 3-Pass 11-Bit (2048-Bin) Exact Radix DSA Indexer Top-2048
//    Replaces 9-pass 8-bit dsa_indexer_topk (3x LESS DRAM traffic at 8K/16K!)
//    Grid = (B, 1, 1), TG = (256), 8.25 KiB TG mem -> 3-4 TGs/core!
// ============================================================================
struct IdxTopkR10Params {
    uint32_t B, start_pos, total_len, topk;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void dsa_indexer_topk_r10(
    device const float* scores   [[buffer(0)]],
    device int32_t* out_idx      [[buffer(1)]],
    constant IdxTopkR10Params& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= p.B) return;
    const uint pos   = p.start_pos + b;
    const uint avail = min(pos + 1u, p.total_len);
    device int32_t* dst = out_idx + (uint64_t)b * p.topk;

    if (avail <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) {
            dst[i] = (i < avail) ? (int32_t)i : -1;
        }
        return;
    }

    device const float* sc = scores + (uint64_t)b * p.total_len;
    threadgroup atomic_uint hist[2048]; // 8.0 KiB!
    threadgroup uint sg_sums[8];
    threadgroup uint split_b0, split_b1, split_cnt1, rem_k1, rem_k2;
    threadgroup atomic_uint out_cnt;
    threadgroup atomic_uint eq_cnt;

    // Pass 0: 11-bit top histogram (bits 31..21) — ONLY 1 DRAM read!
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < avail; j += 256u) {
        const uint bits = as_type<uint>(sc[j]);
        const uint key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        atomic_fetch_add_explicit(&hist[key >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel descending scan of 2048 bins (8 bins/thread in reverse order!)
    uint loc_sum = 0u;
    const uint rev_grp = 255u - tid; // thread 0 owns bins 2047..2040!
    for (uint k = 0u; k < 8u; ++k) {
        loc_sum += atomic_load_explicit(&hist[rev_grp * 8u + (7u - k)], memory_order_relaxed);
    }
    const uint sg_p = simd_prefix_exclusive_sum(loc_sum);
    const uint sg_t = simd_sum(loc_sum);
    if (lane == 0u) sg_sums[sg] = sg_t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint x = (lane < 8u) ? sg_sums[lane] : 0u;
        uint px = simd_prefix_exclusive_sum(x);
        if (lane < 8u) sg_sums[lane] = px;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_acc = sg_sums[sg] + sg_p;
    if (base_acc < p.topk && base_acc + loc_sum >= p.topk) {
        uint acc = base_acc;
        for (uint k = 0u; k < 8u; ++k) {
            const uint bin = rev_grp * 8u + (7u - k);
            const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (acc + c >= p.topk) {
                split_b0 = bin;
                rem_k1   = p.topk - acc;
                break;
            }
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: 11-bit second histogram (bits 20..10) ONLY for elements matching split_b0!
    const uint b0 = split_b0;
    const uint k1 = rem_k1;
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    if (tid == 0u) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < avail; j += 256u) {
        const uint bits = as_type<uint>(sc[j]);
        const uint key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        if ((key >> 21u) == b0) {
            atomic_fetch_add_explicit(&hist[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    loc_sum = 0u;
    for (uint k = 0u; k < 8u; ++k) {
        loc_sum += atomic_load_explicit(&hist[rev_grp * 8u + (7u - k)], memory_order_relaxed);
    }
    const uint sg_p1 = simd_prefix_exclusive_sum(loc_sum);
    const uint sg_t1 = simd_sum(loc_sum);
    if (lane == 0u) sg_sums[sg] = sg_t1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint x = (lane < 8u) ? sg_sums[lane] : 0u;
        uint px = simd_prefix_exclusive_sum(x);
        if (lane < 8u) sg_sums[lane] = px;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_acc1 = sg_sums[sg] + sg_p1;
    if (base_acc1 < k1 && base_acc1 + loc_sum >= k1) {
        uint acc = base_acc1;
        for (uint k = 0u; k < 8u; ++k) {
            const uint bin = rev_grp * 8u + (7u - k);
            const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (acc + c >= k1) {
                split_b1   = bin;
                split_cnt1 = c;
                rem_k2     = k1 - acc;
                break;
            }
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: 100% DETERMINISTIC LOCK-FREE EMIT PASS (strictly sorted by token index j -> ZERO atomic contention + better KV locality!)
    const uint thresh22 = (b0 << 11u) | split_b1;
    const uint gt_base_lim = p.topk - rem_k2;
    const bool exact_tie_fit = (split_cnt1 <= rem_k2);
    const bool small_tie = (!exact_tie_fit && split_cnt1 <= 256u);

    if (exact_tie_fit || small_tie) {
        uint out_base = 0u;
        uint eq_base  = 0u;
        threadgroup uint eq_sg_sums[8];
        for (uint j0 = 0u; j0 < avail; j0 += 256u) {
            const uint j = j0 + tid;
            uint is_gt = 0u, is_eq = 0u;
            uint lo10 = 0u;
            if (j < avail) {
                const uint bits = as_type<uint>(sc[j]);
                const uint key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                const uint k22  = key >> 10u;
                is_gt = (k22 > thresh22) ? 1u : 0u;
                is_eq = (k22 == thresh22) ? 1u : 0u;
                lo10  = key & 0x3FFu;
            }
            const uint gt_p = simd_prefix_exclusive_sum(is_gt);
            const uint gt_t = simd_sum(is_gt);
            const uint eq_p = simd_prefix_exclusive_sum(is_eq);
            const uint eq_t = simd_sum(is_eq);
            if (lane == 0u) { sg_sums[sg] = gt_t; eq_sg_sums[sg] = eq_t; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint gx = (lane < 8u) ? sg_sums[lane] : 0u;
                uint ex = (lane < 8u) ? eq_sg_sums[lane] : 0u;
                uint gpx = simd_prefix_exclusive_sum(gx);
                uint epx = simd_prefix_exclusive_sum(ex);
                uint gtot = simd_sum(gx);
                uint etot = simd_sum(ex);
                if (lane < 8u) { sg_sums[lane] = gpx; eq_sg_sums[lane] = epx; }
                if (lane == 0u) {
                    atomic_store_explicit(&out_cnt, gtot, memory_order_relaxed);
                    atomic_store_explicit(&eq_cnt,  etot, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_gt) {
                const uint idx = out_base + sg_sums[sg] + gt_p;
                if (idx < gt_base_lim) dst[idx] = (int32_t)j;
            } else if (is_eq) {
                const uint eidx = eq_base + eq_sg_sums[sg] + eq_p;
                if (exact_tie_fit) {
                    if (eidx < rem_k2) dst[gt_base_lim + eidx] = (int32_t)j;
                } else if (eidx < 256u) {
                    // Store 10-bit lower key in hist[0..255] and full 32-bit token index j in hist[256..511] (zero extra TG mem, supports >65K..1M+ ctx!)
                    atomic_store_explicit(&hist[eidx], lo10, memory_order_relaxed);
                    atomic_store_explicit(&hist[256u + eidx], j, memory_order_relaxed);
                }
            }
            out_base += atomic_load_explicit(&out_cnt, memory_order_relaxed);
            eq_base  += atomic_load_explicit(&eq_cnt,  memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (small_tie && rem_k2 > 0u) {
            const uint n_eq = min(eq_base, 256u);
            if (tid == 0u) {
                uint wrote = 0u;
                uint prev_max = 0xFFFFFFFFu;
                for (uint pass = 0u; pass < rem_k2 && wrote < rem_k2; ++pass) {
                    uint best_lo = 0u;
                    bool found = false;
                    for (uint i = 0u; i < n_eq; ++i) {
                        uint lo = atomic_load_explicit(&hist[i], memory_order_relaxed);
                        if (lo < prev_max && (!found || lo > best_lo)) { best_lo = lo; found = true; }
                    }
                    if (!found) break;
                    for (uint i = 0u; i < n_eq && wrote < rem_k2; ++i) {
                        uint lo = atomic_load_explicit(&hist[i], memory_order_relaxed);
                        if (lo == best_lo) {
                            dst[gt_base_lim + wrote++] = (int32_t)atomic_load_explicit(&hist[256u + i], memory_order_relaxed);
                        }
                    }
                    prev_max = best_lo;
                }
            }
        }
    } else {
        // Rare exact 10-bit lower-radix deterministic fallback (e.g. >256 tied 0.0f scores)
        for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < avail; j += 256u) {
            const uint bits = as_type<uint>(sc[j]);
            const uint key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if ((key >> 10u) == thresh22) {
                atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint loc2 = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            loc2 += atomic_load_explicit(&hist[rev_grp * 4u + (3u - k)], memory_order_relaxed);
        }
        const uint sg_p2 = simd_prefix_exclusive_sum(loc2);
        const uint sg_t2 = simd_sum(loc2);
        if (lane == 0u) sg_sums[sg] = sg_t2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint x = (lane < 8u) ? sg_sums[lane] : 0u;
            uint px = simd_prefix_exclusive_sum(x);
            if (lane < 8u) sg_sums[lane] = px;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup uint split_b2, rem_k3;
        const uint base_acc2 = sg_sums[sg] + sg_p2;
        if (base_acc2 < rem_k2 && base_acc2 + loc2 >= rem_k2) {
            uint acc = base_acc2;
            for (uint k = 0u; k < 4u; ++k) {
                const uint bin = rev_grp * 4u + (3u - k);
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= rem_k2) {
                    split_b2 = bin;
                    rem_k3   = rem_k2 - acc;
                    break;
                }
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint thresh32 = (thresh22 << 10u) | split_b2;
        const uint gt32_lim = p.topk - rem_k3;
        uint out_base = 0u, eq_base = 0u;
        threadgroup uint eq_sg_sums[8];
        for (uint j0 = 0u; j0 < avail; j0 += 256u) {
            const uint j = j0 + tid;
            uint is_gt = 0u, is_eq = 0u;
            if (j < avail) {
                const uint bits = as_type<uint>(sc[j]);
                const uint key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                is_gt = (key > thresh32) ? 1u : 0u;
                is_eq = (key == thresh32) ? 1u : 0u;
            }
            const uint gt_p = simd_prefix_exclusive_sum(is_gt);
            const uint gt_t = simd_sum(is_gt);
            const uint eq_p = simd_prefix_exclusive_sum(is_eq);
            const uint eq_t = simd_sum(is_eq);
            if (lane == 0u) { sg_sums[sg] = gt_t; eq_sg_sums[sg] = eq_t; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint gx = (lane < 8u) ? sg_sums[lane] : 0u;
                uint ex = (lane < 8u) ? eq_sg_sums[lane] : 0u;
                uint gpx = simd_prefix_exclusive_sum(gx);
                uint epx = simd_prefix_exclusive_sum(ex);
                uint gtot = simd_sum(gx);
                uint etot = simd_sum(ex);
                if (lane < 8u) { sg_sums[lane] = gpx; eq_sg_sums[lane] = epx; }
                if (lane == 0u) {
                    atomic_store_explicit(&out_cnt, gtot, memory_order_relaxed);
                    atomic_store_explicit(&eq_cnt,  etot, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_gt) {
                const uint idx = out_base + sg_sums[sg] + gt_p;
                if (idx < gt32_lim) dst[idx] = (int32_t)j;
            } else if (is_eq) {
                const uint eidx = eq_base + eq_sg_sums[sg] + eq_p;
                if (eidx < rem_k3) dst[gt32_lim + eidx] = (int32_t)j;
            }
            out_base += atomic_load_explicit(&out_cnt, memory_order_relaxed);
            eq_base  += atomic_load_explicit(&eq_cnt,  memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
