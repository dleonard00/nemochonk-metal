#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Move 37 R9: Zero-smX 4-SG BM=64 BN=32 BK=64 NAX Q4 Draft Head (4.35 KiB LDS)
// Reads the 402 MB Q4 draft head ONCE for ALL B <= 64 (vs 8x reads in mb8!)
// ============================================================================
struct Q4HeadNaxR9Params {
    uint32_t M, N, K, flags;
};

inline short2 r9_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

inline half4 r9_unpack_q4_lo4(uint w) {
    ushort4 u = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}
inline half4 r9_unpack_q4_hi4(uint w) {
    ushort4 u = ushort4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}

template <typename T>
inline void r9_load_a_dev(thread T& pa, device const bfloat* r0, device const bfloat* r1) {
    const bfloat4 a0 = *(device const bfloat4*)(r0);
    const bfloat4 a1 = *(device const bfloat4*)(r1);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = a0[j];
        pa[4 + j] = a1[j];
    }
}

template <typename T>
inline void r9_load_b_tg(thread T& pb, threadgroup const bfloat* Ws, int stride, int koff, short2 home) {
    const int k0 = koff + home.x;
    const bfloat4 b0 = *(threadgroup const bfloat4*)(Ws + (home.y)      * stride + k0);
    const bfloat4 b1 = *(threadgroup const bfloat4*)(Ws + (home.y + 8)  * stride + k0);
    const bfloat4 b2 = *(threadgroup const bfloat4*)(Ws + (home.y + 16) * stride + k0);
    const bfloat4 b3 = *(threadgroup const bfloat4*)(Ws + (home.y + 24) * stride + k0);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = b0[j];
        pb[4 + j]  = b1[j];
        pb[8 + j]  = b2[j];
        pb[12 + j] = b3[j];
    }
}

kernel void gemm_q4_draft_head_nax_r9(
    device const bfloat* A  [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device float* Y         [[buffer(4)]],
    constant Q4HeadNaxR9Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint tm = sg * 16u;
    const int live = clamp(int(p.M) - int(m0 + tm), 0, 16);
    const short2 home = r9_frag_home(lane);

    const uint r0 = m0 + tm + uint(min((int)home.y, max(live - 1, 0)));
    const uint r1 = m0 + tm + uint(min((int)home.y + 8, max(live - 1, 0)));
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint)home.x;

    // 32 rows x 68 padded bfloats = 4,352 B -> 4-TG/core occupancy!
    threadgroup bfloat Ws[32 * 68];

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const uint n_grp = p.K >> 6;
    const uint row_b = p.K >> 1;
    const uint rl  = tid >> 2;  // 0..31
    const uint chk = tid & 3u;  // 0..3 -> 16 cols each
    const uint gr  = min(n0 + rl, p.N - 1u);
    device const uchar*  w_row = W  + (uint64_t)gr * row_b + chk * 8u;
    device const bfloat* s_row = S  + (uint64_t)gr * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)gr * n_grp;
    threadgroup bfloat* ws_dst = Ws + rl * 68u + chk * 16u;

    for (uint g = 0u; g < n_grp; ++g) {
        const uint2 raw = *(device const uint2*)(w_row + (uint64_t)g * 32ull);
        const float sc = (float)s_row[g];
        const float bi = (float)b_row[g];
        *(threadgroup bfloat4*)(ws_dst + 0u)  = bfloat4(float4(r9_unpack_q4_lo4(raw.x)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 4u)  = bfloat4(float4(r9_unpack_q4_hi4(raw.x)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 8u)  = bfloat4(float4(r9_unpack_q4_lo4(raw.y)) * sc + bi);
        *(threadgroup bfloat4*)(ws_dst + 12u) = bfloat4(float4(r9_unpack_q4_hi4(raw.y)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            const uint kb = g << 6;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r9_load_a_dev(pa, ar0 + kb + (uint)kk, ar1 + kb + (uint)kk);
                r9_load_b_tg(pb, Ws, 68, kk, home);
                mma_op.run(pa, pb, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live) {
                const uint64_t row_off = (uint64_t)(m0 + tm + (uint)rr) * p.N;
                const float4 v0 = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
                const float4 v1 = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
                if (col0 < p.N) *(device float4*)(Y + row_off + col0) = v0;
                if (col1 < p.N) *(device float4*)(Y + row_off + col1) = v1;
            }
        }
    }
}

// ============================================================================
// Move 37 R9: 8.5 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64 MXFP4 MoE (W1 + W2 Contig)
// Preserves BN=64 activation reuse (ZERO extra X reads!) while unlocking 3-TG/core
// occupancy and eliminating idle SGs on real-text 4K/8K/16K (79-91 tok/expert)!
// ============================================================================
struct MoeR9Params {
    uint32_t top_k, N, K;
    float clamp_scale;
};

inline void r9_dequant_mxfp4_32_bf4(uint4 v, uchar sc_u8, threadgroup bfloat4* dst) {
    const float sc = e8m0_to_f32(sc_u8);
    dst[0] = bfloat4(unpack_fp4_lo4(v.x) * sc);
    dst[1] = bfloat4(unpack_fp4_hi4(v.x) * sc);
    dst[2] = bfloat4(unpack_fp4_lo4(v.y) * sc);
    dst[3] = bfloat4(unpack_fp4_hi4(v.y) * sc);
    dst[4] = bfloat4(unpack_fp4_lo4(v.z) * sc);
    dst[5] = bfloat4(unpack_fp4_hi4(v.z) * sc);
    dst[6] = bfloat4(unpack_fp4_lo4(v.w) * sc);
    dst[7] = bfloat4(unpack_fp4_hi4(v.w) * sc);
}

template <typename T>
inline void r9_load_b_tg_tn(thread T& pb, threadgroup const bfloat* Ws, int stride, int tn, int koff, short2 home) {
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

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_w1_r9_m64_bk64(
    device const bfloat* lat_in     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid_sorted       [[buffer(6)]],
    constant MoeR9Params& p         [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint wy = stripe_tile_id(tgid.y, ng.y);
    const uint2 tile = work_tiles[wy];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const int mc = (int)min(64u, end - base);
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    if (mc <= 4) {
        const uint row_start = n0 + sg * 16u;
        const uint row_end = min(row_start + 16u, p.N);
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
        uint tok_ids[4];
        for (int i = 0; i < mc; ++i) tok_ids[i] = sorted_s[base + (uint)i] / p.top_k;
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w1_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s1_all + es_base + (uint64_t)r * kg;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
                uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
                uint vw = *(device const uint*)(wr + (col >> 1));
                float sc = e8m0_to_f32(sr[g]);
                float4 q0 = unpack_fp4_lo4(vw), q1 = unpack_fp4_hi4(vw);
                for (int i = 0; i < mc; ++i) {
                    ulong2 xv = *(device const ulong2*)(lat_in + (uint64_t)tok_ids[i] * p.K + col);
                    acc[i] = fma(dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y))), sc, acc[i]);
                }
            }
            for (int i = 0; i < mc; ++i) {
                float o = simd_sum(acc[i]);
                if (lane == 0u) mid_sorted[(uint64_t)(base + (uint)i) * p.N + r] = (bfloat)clamped_relu2_f32(o, p.clamp_scale);
            }
        }
        return;
    }

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3-TG/core occupancy!

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r9_frag_home(lane);

    const uint t0 = sorted_s[base + (uint)min(tm + home.y,           mc - 1)] / p.top_k;
    const uint t1 = sorted_s[base + (uint)min(tm + home.y + 8,       mc - 1)] / p.top_k;
    const uint t2 = sorted_s[base + (uint)min(tm + 16 + home.y,      mc - 1)] / p.top_k;
    const uint t3 = sorted_s[base + (uint)min(tm + 16 + home.y + 8,  mc - 1)] / p.top_k;
    device const bfloat* xr0 = lat_in + (uint64_t)t0 * p.K + (uint)home.x;
    device const bfloat* xr1 = lat_in + (uint64_t)t1 * p.K + (uint)home.x;
    device const bfloat* xr2 = lat_in + (uint64_t)t2 * p.K + (uint)home.x;
    device const bfloat* xr3 = lat_in + (uint64_t)t3 * p.K + (uint)home.x;

    const uint rw = tid >> 1;   // 0..63
    const uint ch = tid & 1u;   // 0..1 -> 32 cols each
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w1_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s1_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 68u + (ch << 5));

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

    for (uint k = 0u; k < p.K; k += 64u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r9_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r9_load_b_tg_tn(pb, Ws, 68, tn, kk, home);
                r9_load_a_dev(pa, xr0 + k + kk, xr1 + k + kk);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r9_load_a_dev(pa, xr2 + k + kk, xr3 + k + kk);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = mid_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4(
                    (bfloat)clamped_relu2_f32(c0_acc[i*4+0], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0_acc[i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0_acc[i*4+2], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0_acc[i*4+3], p.clamp_scale));
                *(device bfloat4*)(yrow + col1) = bfloat4(
                    (bfloat)clamped_relu2_f32(c0_acc[8+i*4+0], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0_acc[8+i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0_acc[8+i*4+2], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0_acc[8+i*4+3], p.clamp_scale));
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = mid_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4(
                        (bfloat)clamped_relu2_f32(c1_acc[i*4+0], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1_acc[i*4+1], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1_acc[i*4+2], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1_acc[i*4+3], p.clamp_scale));
                    *(device bfloat4*)(yrow + col1) = bfloat4(
                        (bfloat)clamped_relu2_f32(c1_acc[8+i*4+0], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1_acc[8+i*4+1], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1_acc[8+i*4+2], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1_acc[8+i*4+3], p.clamp_scale));
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_w2_contig_r9_m64_bk64(
    device const bfloat* mid_sorted [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w2_all      [[buffer(3)]],
    device const uchar* s2_all      [[buffer(4)]],
    device bfloat* out_sorted       [[buffer(5)]],
    constant MoeR9Params& p         [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint wy = stripe_tile_id(tgid.y, ng.y);
    const uint2 tile = work_tiles[wy];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const int mc = (int)min(64u, end - base);
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    if (mc <= 4) {
        const uint row_start = n0 + sg * 16u;
        const uint row_end = min(row_start + 16u, p.N);
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w2_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s2_all + es_base + (uint64_t)r * kg;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
                uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
                uint vw = *(device const uint*)(wr + (col >> 1));
                float sc = e8m0_to_f32(sr[g]);
                float4 q0 = unpack_fp4_lo4(vw), q1 = unpack_fp4_hi4(vw);
                for (int i = 0; i < mc; ++i) {
                    ulong2 xv = *(device const ulong2*)(mid_sorted + (uint64_t)(base + (uint)i) * p.K + col);
                    acc[i] = fma(dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y))), sc, acc[i]);
                }
            }
            for (int i = 0; i < mc; ++i) {
                float o = simd_sum(acc[i]);
                if (lane == 0u) out_sorted[(uint64_t)(base + (uint)i) * p.N + r] = (bfloat)o;
            }
        }
        return;
    }

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3-TG/core occupancy!

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r9_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(base + (uint)r0) * p.K + (uint)home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(base + (uint)r1) * p.K + (uint)home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(base + (uint)r2) * p.K + (uint)home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(base + (uint)r3) * p.K + (uint)home.x;

    const uint rw = tid >> 1;
    const uint ch = tid & 1u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w2_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s2_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 68u + (ch << 5));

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

    for (uint k = 0u; k < p.K; k += 64u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r9_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                r9_load_b_tg_tn(pb, Ws, 68, tn, kk, home);
                r9_load_a_dev(pa, xr0 + k + kk, xr1 + k + kk);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r9_load_a_dev(pa, xr2 + k + kk, xr3 + k + kk);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}
