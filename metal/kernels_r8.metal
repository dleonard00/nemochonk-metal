#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// NemoChonk-Nano-95B Move 37 Round 8 Metal 4.1 Kernels:
//   1. 8.5 KiB 3-TG/Core 4-SG BM=64/128 BN=32 BK=128 MXFP4 MoE Prefill (W1 & W2)
//   2. 3-Bucket Concurrent Wave MXFP4 MoE (B=2..256: GEMV + NAX16-DB + NAX64-4SG)
//   3. 8.0 KiB In-TG Split-K 4-SG BN=32 BF16 Dense NAX (B=13..64, 0 global SK!)
//   4. Zero-Blit 3D Ragged Batching (GDP Conv/Delta & DSA KV/Idx/SDPA, grid.z=n_slots!)
// ============================================================================

inline short2 r8_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

template <typename T>
inline void r8_load_a_dev(
    thread T& pa,
    device const bfloat* r0,
    device const bfloat* r1
) {
    const bfloat4 a0 = *(device const bfloat4*)(r0);
    const bfloat4 a1 = *(device const bfloat4*)(r1);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = a0[j];
        pa[4 + j] = a1[j];
    }
}

template <typename T>
inline void r8_load_b_tg(
    thread T& pb,
    threadgroup const bfloat* Ws,
    int stride,
    int tn,
    int koff,
    short2 home
) {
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

inline void r8_dequant_mxfp4_32_bf4(uint4 w4, uchar sc_u8, threadgroup bfloat4* dst) {
    const float sc = e8m0_to_f32(sc_u8);
    dst[0] = bfloat4(unpack_fp4_lo4(w4.x) * sc);
    dst[1] = bfloat4(unpack_fp4_hi4(w4.x) * sc);
    dst[2] = bfloat4(unpack_fp4_lo4(w4.y) * sc);
    dst[3] = bfloat4(unpack_fp4_hi4(w4.y) * sc);
    dst[4] = bfloat4(unpack_fp4_lo4(w4.z) * sc);
    dst[5] = bfloat4(unpack_fp4_hi4(w4.z) * sc);
    dst[6] = bfloat4(unpack_fp4_lo4(w4.w) * sc);
    dst[7] = bfloat4(unpack_fp4_hi4(w4.w) * sc);
}

// ============================================================================
// 1. 8.5 KiB 3-TG/Core 4-SG BM=64 BN=32 BK=128 MXFP4 MoE Prefill (W1 & W2)
//    - TG = 128 (4 SGs x 16 rows = BM=64, BN=32 -> 1 accumulator per SG, 0 spill!)
//    - Ws[32 * 136] = 8.50 KiB TG mem -> 3 TG/core occupancy on M5 Ultra!
//    - 128 threads = 32 N-rows x 4 groups of 32 -> EXACTLY 1 uint4 + 1 uchar/thread!
//    - Doubles N-parallelism on W2 (N=768 -> 24 tiles vs 12) + 0 idle SGs at cnt~40!
// ============================================================================
struct MoeR8Params {
    uint32_t top_k;       // 10
    uint32_t N;           // 4096 (W1) or 768 (W2)
    uint32_t K;           // 768 (W1) or 4096 (W2)
    float    clamp_scale; // 16.0f
};

// Indirect Grid = (N/32 = 128, n_work, 1), TG = (128)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_w1_r8_4sg(
    device const bfloat* lat_in     [[buffer(0)]], // [B, K=768]
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]], // tile_m = 64
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid_sorted       [[buffer(6)]], // [B*top_k, N=4096]
    constant MoeR8Params& p         [[buffer(7)]],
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
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    if (mc <= 3) {
        const uint row_start = n0 + sg * 8u;
        const uint row_end = min(row_start + 8u, p.N);
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
        uint tok_ids[3];
        for (int i = 0; i < mc; ++i) tok_ids[i] = sorted_s[base + (uint)i] / p.top_k;
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w1_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s1_all + es_base + (uint64_t)r * kg;
            float acc[3] = {0.0f, 0.0f, 0.0f};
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

    threadgroup bfloat Ws[32 * 136]; // 8.50 KiB -> 3 TG/core!

    const int tm = int(sg) * 16;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    device const bfloat* xr0 = lat_in + (uint64_t)(sorted_s[base + (uint)r0] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr1 = lat_in + (uint64_t)(sorted_s[base + (uint)r1] / p.top_k) * p.K + (uint)home.x;

    // 128 threads = 32 N-rows x 4 groups of 32 elems!
    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w1_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s1_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r8_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 128; koff += 16) {
                r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                mma_op.run(pa, pb, acc);
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = mid_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4(
                    (bfloat)clamped_relu2_f32(acc[i*4+0], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(acc[i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(acc[i*4+2], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(acc[i*4+3], p.clamp_scale));
                *(device bfloat4*)(yrow + col1) = bfloat4(
                    (bfloat)clamped_relu2_f32(acc[8+i*4+0], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(acc[8+i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(acc[8+i*4+2], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(acc[8+i*4+3], p.clamp_scale));
            }
        }
    }
}

// Contiguous-Read Contiguous-Write 8.5 KiB 4-SG BM=64 BN=32 BK=128 MXFP4 MoE W2!
// Indirect Grid = (N/32 = 24, n_work, 1), TG = (128)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_w2_contig_r8_4sg(
    device const bfloat* mid_sorted [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w2_all      [[buffer(3)]],
    device const uchar* s2_all      [[buffer(4)]],
    device bfloat* out_sorted       [[buffer(5)]],
    constant MoeR8Params& p         [[buffer(6)]],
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
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    if (mc <= 3) {
        const uint row_start = n0 + sg * 8u;
        const uint row_end = min(row_start + 8u, p.N);
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w2_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s2_all + es_base + (uint64_t)r * kg;
            float acc[3] = {0.0f, 0.0f, 0.0f};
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

    threadgroup bfloat Ws[32 * 136]; // 8.50 KiB -> 3 TG/core!

    const int tm = int(sg) * 16;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(base + (uint)r0) * p.K + (uint)home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(base + (uint)r1) * p.K + (uint)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w2_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s2_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r8_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                    mma_op.run(pa, pb, acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)acc[i*4+0], (bfloat)acc[i*4+1], (bfloat)acc[i*4+2], (bfloat)acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)acc[8+i*4+0], (bfloat)acc[8+i*4+1], (bfloat)acc[8+i*4+2], (bfloat)acc[8+i*4+3]);
            }
        }
    }
}

// ============================================================================
// 1b. 8.5 KiB 3-TG/Core 4-SG BM=128 BN=32 BK=128 MXFP4 MoE Prefill (for B >= 3072!)
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_w1_r8_4sg_m128(
    device const bfloat* lat_in     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]], // tile_m = 128
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid_sorted       [[buffer(6)]],
    constant MoeR8Params& p         [[buffer(7)]],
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
    const int mc = (int)min(128u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    threadgroup bfloat Ws[32 * 136]; // 8.50 KiB -> 3 TG/core!

    const int tm = int(sg) * 32;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = lat_in + (uint64_t)(sorted_s[base + (uint)r0] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr1 = lat_in + (uint64_t)(sorted_s[base + (uint)r1] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr2 = lat_in + (uint64_t)(sorted_s[base + (uint)r2] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr3 = lat_in + (uint64_t)(sorted_s[base + (uint)r3] / p.top_k) * p.K + (uint)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w1_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s1_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r8_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                    mma_op.run(pa, pb, c0);
                    if (live > 16) {
                        r8_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                        mma_op.run(pa, pb, c1);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = mid_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4(
                    (bfloat)clamped_relu2_f32(c0[i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0[i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[i*4+3], p.clamp_scale));
                *(device bfloat4*)(yrow + col1) = bfloat4(
                    (bfloat)clamped_relu2_f32(c0[8+i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[8+i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0[8+i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[8+i*4+3], p.clamp_scale));
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = mid_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4(
                        (bfloat)clamped_relu2_f32(c1[i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[i*4+1], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1[i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[i*4+3], p.clamp_scale));
                    *(device bfloat4*)(yrow + col1) = bfloat4(
                        (bfloat)clamped_relu2_f32(c1[8+i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[8+i*4+1], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1[8+i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[8+i*4+3], p.clamp_scale));
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_w2_contig_r8_4sg_m128(
    device const bfloat* mid_sorted [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w2_all      [[buffer(3)]],
    device const uchar* s2_all      [[buffer(4)]],
    device bfloat* out_sorted       [[buffer(5)]],
    constant MoeR8Params& p         [[buffer(6)]],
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
    const int mc = (int)min(128u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    threadgroup bfloat Ws[32 * 136];

    const int tm = int(sg) * 32;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(base + (uint)r0) * p.K + (uint)home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(base + (uint)r1) * p.K + (uint)home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(base + (uint)r2) * p.K + (uint)home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(base + (uint)r3) * p.K + (uint)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w2_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s2_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r8_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                    mma_op.run(pa, pb, c0);
                    if (live > 16) {
                        r8_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                        mma_op.run(pa, pb, c1);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0[i*4+0], (bfloat)c0[i*4+1], (bfloat)c0[i*4+2], (bfloat)c0[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0[8+i*4+0], (bfloat)c0[8+i*4+1], (bfloat)c0[8+i*4+2], (bfloat)c0[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1[i*4+0], (bfloat)c1[i*4+1], (bfloat)c1[i*4+2], (bfloat)c1[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1[8+i*4+0], (bfloat)c1[8+i*4+1], (bfloat)c1[8+i*4+2], (bfloat)c1[8+i*4+3]);
                }
            }
        }
    }
}

inline void r8_dequant_mxfp4_16_bf4(uint2 w2, uchar sc_u8, threadgroup bfloat4* dst) {
    const float sc = e8m0_to_f32(sc_u8);
    dst[0] = bfloat4(unpack_fp4_lo4(w2.x) * sc);
    dst[1] = bfloat4(unpack_fp4_hi4(w2.x) * sc);
    dst[2] = bfloat4(unpack_fp4_lo4(w2.y) * sc);
    dst[3] = bfloat4(unpack_fp4_hi4(w2.y) * sc);
}

// ============================================================================
// 1c. 8-SG Double-Buffered BM=128 BN=64 BK=64 MXFP4 MoE Prefill (W1 & W2)
//     - Ws[2][64 * 68] = 17.0 KiB (same as R6!) -> ONLY 1 barrier / K64!
//     - 256 threads = 64 N-rows x 4 threads/row -> 1 uint2 (16 elems) / thread!
//     - Prefetches next K64 into registers BEFORE NAX MMA -> hides DRAM latency!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_w1_r8_db64(
    device const bfloat* lat_in     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]], // tile_m = 128
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid_sorted       [[buffer(6)]],
    constant MoeR8Params& p         [[buffer(7)]],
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
    const int mc = (int)min(128u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    threadgroup bfloat Ws[2][64 * 68]; // 17.0 KiB double-buffered!

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = lat_in + (uint64_t)(sorted_s[base + (uint)r0] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr1 = lat_in + (uint64_t)(sorted_s[base + (uint)r1] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr2 = lat_in + (uint64_t)(sorted_s[base + (uint)r2] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr3 = lat_in + (uint64_t)(sorted_s[base + (uint)r3] / p.top_k) * p.K + (uint)home.x;

    // 256 threads = 64 rows x 4 quarters of 16 elems (64 elems/row)
    const uint rw = tid >> 2;
    const uint q  = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w1_all + ew_base + (uint64_t)row_g * kb + (q << 3);
    device const uchar* srow = s1_all + es_base + (uint64_t)row_g * kg + (q >> 1);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    // Prologue: load K=0..63 into Ws[0]
    {
        threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[0][rw * 68u + (q << 4)]);
        if (valid_w) {
            r8_dequant_mxfp4_16_bf4(*(device const uint2*)(wrow), srow[0], wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 4; ++u) wdst[u] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        const uint k_next = k + 64u;
        const uint nxt = buf ^ 1u;
        uint2 w2 = uint2(0u);
        uchar sc = 0u;
        if (k_next < p.K && valid_w) {
            w2 = *(device const uint2*)(wrow + (k_next >> 1));
            sc = srow[k_next >> 5];
        }
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r8_load_b_tg(pb, &Ws[buf][0], 68, tn, koff, home);
                r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                mma_op.run(pa, pb, c0);
                if (live > 16) {
                    r8_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                    mma_op.run(pa, pb, c1);
                }
            }
        }
        if (k_next < p.K) {
            threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[nxt][rw * 68u + (q << 4)]);
            if (valid_w) {
                r8_dequant_mxfp4_16_bf4(w2, sc, wdst);
            } else {
                #pragma clang loop unroll(full)
                for (short u = 0; u < 4; ++u) wdst[u] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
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
                    (bfloat)clamped_relu2_f32(c0[i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0[i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[i*4+3], p.clamp_scale));
                *(device bfloat4*)(yrow + col1) = bfloat4(
                    (bfloat)clamped_relu2_f32(c0[8+i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[8+i*4+1], p.clamp_scale),
                    (bfloat)clamped_relu2_f32(c0[8+i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c0[8+i*4+3], p.clamp_scale));
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = mid_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4(
                        (bfloat)clamped_relu2_f32(c1[i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[i*4+1], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1[i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[i*4+3], p.clamp_scale));
                    *(device bfloat4*)(yrow + col1) = bfloat4(
                        (bfloat)clamped_relu2_f32(c1[8+i*4+0], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[8+i*4+1], p.clamp_scale),
                        (bfloat)clamped_relu2_f32(c1[8+i*4+2], p.clamp_scale), (bfloat)clamped_relu2_f32(c1[8+i*4+3], p.clamp_scale));
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_w2_contig_r8_db64(
    device const bfloat* mid_sorted [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w2_all      [[buffer(3)]],
    device const uchar* s2_all      [[buffer(4)]],
    device bfloat* out_sorted       [[buffer(5)]],
    constant MoeR8Params& p         [[buffer(6)]],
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
    const int mc = (int)min(128u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    threadgroup bfloat Ws[2][64 * 68];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(base + (uint)r0) * p.K + (uint)home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(base + (uint)r1) * p.K + (uint)home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(base + (uint)r2) * p.K + (uint)home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(base + (uint)r3) * p.K + (uint)home.x;

    const uint rw = tid >> 2;
    const uint q  = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w2_all + ew_base + (uint64_t)row_g * kb + (q << 3);
    device const uchar* srow = s2_all + es_base + (uint64_t)row_g * kg + (q >> 1);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    {
        threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[0][rw * 68u + (q << 4)]);
        if (valid_w) {
            r8_dequant_mxfp4_16_bf4(*(device const uint2*)(wrow), srow[0], wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 4; ++u) wdst[u] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        const uint k_next = k + 64u;
        const uint nxt = buf ^ 1u;
        uint2 w2 = uint2(0u);
        uchar sc = 0u;
        if (k_next < p.K && valid_w) {
            w2 = *(device const uint2*)(wrow + (k_next >> 1));
            sc = srow[k_next >> 5];
        }
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r8_load_b_tg(pb, &Ws[buf][0], 68, tn, koff, home);
                r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                mma_op.run(pa, pb, c0);
                if (live > 16) {
                    r8_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                    mma_op.run(pa, pb, c1);
                }
            }
        }
        if (k_next < p.K) {
            threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[nxt][rw * 68u + (q << 4)]);
            if (valid_w) {
                r8_dequant_mxfp4_16_bf4(w2, sc, wdst);
            } else {
                #pragma clang loop unroll(full)
                for (short u = 0; u < 4; ++u) wdst[u] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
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
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0[i*4+0], (bfloat)c0[i*4+1], (bfloat)c0[i*4+2], (bfloat)c0[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0[8+i*4+0], (bfloat)c0[8+i*4+1], (bfloat)c0[8+i*4+2], (bfloat)c0[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1[i*4+0], (bfloat)c1[i*4+1], (bfloat)c1[i*4+2], (bfloat)c1[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1[8+i*4+0], (bfloat)c1[8+i*4+1], (bfloat)c1[8+i*4+2], (bfloat)c1[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 2. 3-Bucket Concurrent Wave MXFP4 MoE (B = 2..256: c4..c64 & prefill_batch_cold!)
//    Bucket 0 (1 <= c <= th0):   moe_mxfp4_verify_w1/w2_r3    (zero-barrier GEMV)
//    Bucket 1 (th0 < c <= 16):   moe_mxfp4_nax16_db_w1/w2     (2-SG BM=16 DB NAX)
//    Bucket 2 (c > 16):          moe_mxfp4_nax64_r8_w1/w2     (8.5 KB 4-SG BM=64 BN=32 BK=128!)
//    All 3 buckets write UNSORTED mid[slot*N] / out[slot*N] -> 100% CONCURRENT wave!
// ============================================================================
struct RouterBkt3R8Params {
    uint32_t B;
    uint32_t E;             // 512
    uint32_t top_k;         // 10
    uint32_t split_thresh;  // e.g. 2
    uint32_t mid_tile_off;  // 2048
    uint32_t hi_tile_off;   // 4096
    float    routed_scale;  // 3.16f
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_rtr_bkt_3bkt_r8(
    device const float* logits    [[buffer(0)]],
    device const float* bias      [[buffer(1)]],
    device uint32_t* out_ids      [[buffer(2)]],
    device float* out_w           [[buffer(3)]],
    device uint32_t* offsets      [[buffer(4)]],
    device uint32_t* sorted_s     [[buffer(5)]],
    device uint2* work_tiles      [[buffer(6)]],
    device uint32_t* ind_all      [[buffer(7)]], // 6 x uint3 (24 uints = 96B): lo_w1, lo_w2, mid_w1, mid_w2, hi_w1, hi_w2
    constant RouterBkt3R8Params& p [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint sg_tot_c[8],  sg_base_c[8];
    threadgroup uint sg_tot_lo[8], sg_base_lo[8];
    threadgroup uint sg_tot_md[8], sg_base_md[8];
    threadgroup uint sg_tot_hi[8], sg_base_hi[8];

    atomic_store_explicit(&counts[2u * tid],      0u, memory_order_relaxed);
    atomic_store_explicit(&counts[2u * tid + 1u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = sg; b < p.B; b += 8u) {
        device const float* lg = logits + (uint64_t)b * p.E;
        float sc[16], ky[16];
        for (uint i = 0u; i < 16u; ++i) {
            uint e = lane + i * 32u;
            float s = sigmoid_f32(lg[e]);
            sc[i] = s;
            ky[i] = s + bias[e];
        }
        uint chosen_ids[10];
        float chosen_w[10];
        float sum_w = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_k = -1e30f;
            uint best_e = 512u;
            float best_s = 0.0f;
            for (uint i = 0u; i < 16u; ++i) {
                uint e = lane + i * 32u;
                if (ky[i] > best_k || (ky[i] == best_k && e < best_e)) {
                    best_k = ky[i]; best_e = e; best_s = sc[i];
                }
            }
            float gmax = simd_max(best_k);
            uint cand_e = (best_k == gmax) ? best_e : 512u;
            uint win_e = simd_min(cand_e);
            float win_s = simd_max((best_e == win_e) ? best_s : -1e30f);
            chosen_ids[k] = win_e;
            chosen_w[k] = win_s;
            sum_w += win_s;
            for (uint i = 0u; i < 16u; ++i) {
                if (lane + i * 32u == win_e) ky[i] = -1e30f;
            }
        }
        if (lane == 0u) {
            float inv = p.routed_scale / sum_w;
            device uint32_t* oids = out_ids + (uint64_t)b * p.top_k;
            device float* ow = out_w + (uint64_t)b * p.top_k;
            for (uint k = 0u; k < p.top_k; ++k) {
                oids[k] = chosen_ids[k];
                ow[k] = chosen_w[k] * inv;
                atomic_fetch_add_explicit(&counts[chosen_ids[k]], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = 2u * tid, e1 = e0 + 1u;
    uint c0 = atomic_load_explicit(&counts[e0], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&counts[e1], memory_order_relaxed);

    uint lo0 = (c0 > 0u && c0 <= p.split_thresh) ? ((c0 + 15u) >> 4) : 0u;
    uint lo1 = (c1 > 0u && c1 <= p.split_thresh) ? ((c1 + 15u) >> 4) : 0u;
    uint md0 = (c0 > p.split_thresh && c0 <= 16u) ? 1u : 0u;
    uint md1 = (c1 > p.split_thresh && c1 <= 16u) ? 1u : 0u;
    uint hi0 = (c0 > 16u) ? ((c0 + 63u) >> 6) : 0u;
    uint hi1 = (c1 > 16u) ? ((c1 + 63u) >> 6) : 0u;

    uint off_c_sg  = simd_prefix_exclusive_sum(c0 + c1);
    uint off_lo_sg = simd_prefix_exclusive_sum(lo0 + lo1);
    uint off_md_sg = simd_prefix_exclusive_sum(md0 + md1);
    uint off_hi_sg = simd_prefix_exclusive_sum(hi0 + hi1);
    if (lane == 31u) {
        sg_tot_c[sg]  = off_c_sg  + c0 + c1;
        sg_tot_lo[sg] = off_lo_sg + lo0 + lo1;
        sg_tot_md[sg] = off_md_sg + md0 + md1;
        sg_tot_hi[sg] = off_hi_sg + hi0 + hi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 8u) {
        uint vc = sg_tot_c[lane], vlo = sg_tot_lo[lane], vmd = sg_tot_md[lane], vhi = sg_tot_hi[lane];
        uint bc = simd_prefix_exclusive_sum(vc);
        uint blo = simd_prefix_exclusive_sum(vlo);
        uint bmd = simd_prefix_exclusive_sum(vmd);
        uint bhi = simd_prefix_exclusive_sum(vhi);
        sg_base_c[lane] = bc; sg_base_lo[lane] = blo; sg_base_md[lane] = bmd; sg_base_hi[lane] = bhi;
        if (lane == 7u) {
            uint tot_lo = blo + vlo;
            uint tot_md = bmd + vmd;
            uint tot_hi = bhi + vhi;
            offsets[512u] = bc + vc;
            // Stride 4 uints (16B aligned) per indirect args tuple!
            ind_all[0]  = 4096u >> 3; ind_all[1]  = tot_lo; ind_all[2]  = 1u; ind_all[3]  = 0u; // lo_w1
            ind_all[4]  = 768u  >> 3; ind_all[5]  = tot_lo; ind_all[6]  = 1u; ind_all[7]  = 0u; // lo_w2
            ind_all[8]  = 4096u >> 6; ind_all[9]  = tot_md; ind_all[10] = 1u; ind_all[11] = 0u; // mid_w1 (nax16_db BN=64)
            ind_all[12] = 768u  >> 6; ind_all[13] = tot_md; ind_all[14] = 1u; ind_all[15] = 0u; // mid_w2 (nax16_db BN=64)
            ind_all[16] = 4096u >> 5; ind_all[17] = tot_hi; ind_all[18] = 1u; ind_all[19] = 0u; // hi_w1 (nax64_4sg BN=32)
            ind_all[20] = 768u  >> 5; ind_all[21] = tot_hi; ind_all[22] = 1u; ind_all[23] = 0u; // hi_w2 (nax64_4sg BN=32)
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_c0  = sg_base_c[sg]  + off_c_sg;
    uint base_c1  = base_c0 + c0;
    uint base_lo0 = sg_base_lo[sg] + off_lo_sg;
    uint base_lo1 = base_lo0 + lo0;
    uint base_md0 = sg_base_md[sg] + off_md_sg;
    uint base_md1 = base_md0 + md0;
    uint base_hi0 = sg_base_hi[sg] + off_hi_sg;
    uint base_hi1 = base_hi0 + hi0;

    offsets[e0] = base_c0;
    offsets[e1] = base_c1;
    atomic_store_explicit(&cursors[e0], base_c0, memory_order_relaxed);
    atomic_store_explicit(&cursors[e1], base_c1, memory_order_relaxed);

    for (uint t = 0u; t < lo0; ++t) work_tiles[base_lo0 + t] = uint2(e0, base_c0 + t * 16u);
    for (uint t = 0u; t < lo1; ++t) work_tiles[base_lo1 + t] = uint2(e1, base_c1 + t * 16u);
    if (md0) work_tiles[p.mid_tile_off + base_md0] = uint2(e0, base_c0);
    if (md1) work_tiles[p.mid_tile_off + base_md1] = uint2(e1, base_c1);
    for (uint t = 0u; t < hi0; ++t) work_tiles[p.hi_tile_off + base_hi0 + t] = uint2(e0, base_c0 + t * 64u);
    for (uint t = 0u; t < hi1; ++t) work_tiles[p.hi_tile_off + base_hi1 + t] = uint2(e1, base_c1 + t * 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = out_ids[s];
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_s[dst] = s;
    }
}

struct MoeNax64R8Params {
    uint32_t top_k;       // 10
    uint32_t N;           // 4096 (W1) or 768 (W2)
    uint32_t K;           // 768 (W1) or 4096 (W2)
    uint32_t hi_tile_off; // 4096
    float    clamp_scale; // 16.0f
};

// Bucket 2 (c > 16): 8.5 KiB 4-SG BM=64 BN=32 BK=128 MXFP4 NAX W1 (unsorted mid[slot*N]!)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_nax64_r8_w1(
    device const bfloat* lat_in     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid              [[buffer(6)]],
    constant MoeNax64R8Params& p    [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint wy = stripe_tile_id(tgid.y, ng.y);
    const uint2 tile = work_tiles[p.hi_tile_off + wy];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const int mc = (int)min(64u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    threadgroup bfloat Ws[32 * 136];

    const int tm = int(sg) * 16;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint s0 = sorted_s[base + (uint)r0];
    const uint s1 = sorted_s[base + (uint)r1];
    device const bfloat* xr0 = lat_in + (uint64_t)(s0 / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr1 = lat_in + (uint64_t)(s1 / p.top_k) * p.K + (uint)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w1_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s1_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r8_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 128; koff += 16) {
                r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                mma_op.run(pa, pb, acc);
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        if (home.y < live) {
            device bfloat* yrow = mid + (uint64_t)s0 * p.N;
            *(device bfloat4*)(yrow + col0) = bfloat4(
                (bfloat)clamped_relu2_f32(acc[0], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[1], p.clamp_scale),
                (bfloat)clamped_relu2_f32(acc[2], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[3], p.clamp_scale));
            *(device bfloat4*)(yrow + col1) = bfloat4(
                (bfloat)clamped_relu2_f32(acc[8], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[9], p.clamp_scale),
                (bfloat)clamped_relu2_f32(acc[10], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[11], p.clamp_scale));
        }
        if (home.y + 8 < live) {
            device bfloat* yrow = mid + (uint64_t)s1 * p.N;
            *(device bfloat4*)(yrow + col0) = bfloat4(
                (bfloat)clamped_relu2_f32(acc[4], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[5], p.clamp_scale),
                (bfloat)clamped_relu2_f32(acc[6], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[7], p.clamp_scale));
            *(device bfloat4*)(yrow + col1) = bfloat4(
                (bfloat)clamped_relu2_f32(acc[12], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[13], p.clamp_scale),
                (bfloat)clamped_relu2_f32(acc[14], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[15], p.clamp_scale));
        }
    }
}

// Bucket 2 (c > 16): 8.5 KiB 4-SG BM=64 BN=32 BK=128 MXFP4 NAX W2 (unsorted mid & out!)
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_mxfp4_nax64_r8_w2(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]],
    device const uchar* s2_all      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeNax64R8Params& p    [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint wy = stripe_tile_id(tgid.y, ng.y);
    const uint2 tile = work_tiles[p.hi_tile_off + wy];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const int mc = (int)min(64u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 32u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    threadgroup bfloat Ws[32 * 136];

    const int tm = int(sg) * 16;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r8_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint s0 = sorted_s[base + (uint)r0];
    const uint s1 = sorted_s[base + (uint)r1];
    device const bfloat* xr0 = mid + (uint64_t)s0 * p.K + (uint)home.x;
    device const bfloat* xr1 = mid + (uint64_t)s1 * p.K + (uint)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w2_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s2_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r8_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r8_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r8_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                    mma_op.run(pa, pb, acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        if (home.y < live) {
            device bfloat* yrow = out + (uint64_t)s0 * p.N;
            *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)acc[0], (bfloat)acc[1], (bfloat)acc[2], (bfloat)acc[3]);
            *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)acc[8], (bfloat)acc[9], (bfloat)acc[10], (bfloat)acc[11]);
        }
        if (home.y + 8 < live) {
            device bfloat* yrow = out + (uint64_t)s1 * p.N;
            *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)acc[4], (bfloat)acc[5], (bfloat)acc[6], (bfloat)acc[7]);
            *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)acc[12], (bfloat)acc[13], (bfloat)acc[14], (bfloat)acc[15]);
        }
    }
}

// ============================================================================
// 3. 8.0 KiB 3-TG/Core In-TG Split-K 4-SG BN=32 BF16 Dense NAX (B = 13..64!)
//    - ZERO global Split-K buffer, ZERO 2nd reduce kernel, ZERO extra barrier!
//    - Direct-device cooperative loads + 1 in-TG reduce barrier -> 3 TG/core!
// ============================================================================
struct Bf16NaxR8Params { int32_t M, N, K; uint32_t flags; };

// B <= 16: 4-SG In-TG Split-K=4, BM=16 BN=32 -> 8.0 KiB TG mem, 1 dispatch!
// Grid = (ceil(N/32), 1, 1), TG = (128)
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_nax_m16_bn32_r8(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device uchar* C_raw    [[buffer(2)]],
    constant Bf16NaxR8Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const int n0 = int(stripe_tile_id(tgid.x, ng.x) * 32u);
    if (n0 >= p.N) return;
    const short2 home = r8_frag_home(lane);
    const int mc = min(16, p.M);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint)home.x;

    const int nb0 = min(n0 + (int)home.y,      p.N - 1);
    const int nb1 = min(n0 + (int)home.y + 8,  p.N - 1);
    const int nb2 = min(n0 + (int)home.y + 16, p.N - 1);
    const int nb3 = min(n0 + (int)home.y + 24, p.N - 1);
    device const bfloat* br0 = B + (uint64_t)nb0 * p.K + (uint)home.x;
    device const bfloat* br1 = B + (uint64_t)nb1 * p.K + (uint)home.x;
    device const bfloat* br2 = B + (uint64_t)nb2 * p.K + (uint)home.x;
    device const bfloat* br3 = B + (uint64_t)nb3 * p.K + (uint)home.x;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int k = int(sg) * 16; k < p.K; k += 64) {
        r8_load_a_dev(pa, ar0 + k, ar1 + k);
        const bfloat4 b0 = *(device const bfloat4*)(br0 + k);
        const bfloat4 b1 = *(device const bfloat4*)(br1 + k);
        const bfloat4 b2 = *(device const bfloat4*)(br2 + k);
        const bfloat4 b3 = *(device const bfloat4*)(br3 + k);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            pb[0 + j]  = b0[j]; pb[4 + j]  = b1[j];
            pb[8 + j]  = b2[j]; pb[12 + j] = b3[j];
        }
        mma_op.run(pa, pb, acc);
    }

    threadgroup float sm[4][16 * 32]; // 8.0 KiB!
    const int c0 = (int)home.x;
    const int c1 = c0 + 16;
    *(threadgroup float4*)(&sm[sg][(int)home.y * 32 + c0])       = float4(acc[0], acc[1], acc[2], acc[3]);
    *(threadgroup float4*)(&sm[sg][(int)home.y * 32 + c1])       = float4(acc[8], acc[9], acc[10], acc[11]);
    *(threadgroup float4*)(&sm[sg][((int)home.y + 8) * 32 + c0]) = float4(acc[4], acc[5], acc[6], acc[7]);
    *(threadgroup float4*)(&sm[sg][((int)home.y + 8) * 32 + c1]) = float4(acc[12], acc[13], acc[14], acc[15]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads = 16 rows x 8 float4s -> EXACTLY 1 float4 per thread!
    const int r = int(tid >> 3);
    const int col = int((tid & 7u) * 4u);
    if (r < mc && n0 + col < p.N) {
        float4 v = *(threadgroup const float4*)(&sm[0][r * 32 + col])
                 + *(threadgroup const float4*)(&sm[1][r * 32 + col])
                 + *(threadgroup const float4*)(&sm[2][r * 32 + col])
                 + *(threadgroup const float4*)(&sm[3][r * 32 + col]);
        if (p.flags & 1u) {
            *(device float4*)((device float*)C_raw + (uint64_t)r * p.N + (uint)(n0 + col)) = v;
        } else {
            if (p.flags & 2u) {
                v = float4(clamped_relu2_f32(v.x, 16.0f), clamped_relu2_f32(v.y, 16.0f),
                           clamped_relu2_f32(v.z, 16.0f), clamped_relu2_f32(v.w, 16.0f));
            }
            *(device bfloat4*)((device bfloat*)C_raw + (uint64_t)r * p.N + (uint)(n0 + col)) = bfloat4(v);
        }
    }
}

// B = 17..32: 4-SG In-TG Split-K=2, BM=32 BN=32 -> 8.0 KiB TG mem, 1 dispatch!
// Grid = (ceil(N/32), ceil(M/32), 1), TG = (128)
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_nax_m32_bn32_r8(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device uchar* C_raw    [[buffer(2)]],
    constant Bf16NaxR8Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const int n0 = int(stripe_tile_id(tgid.x, ng.x) * 32u);
    const int m0 = int(tgid.y * 32u);
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = min(32, p.M - m0);
    const short2 home = r8_frag_home(lane);

    const int sg_m = int(sg >> 1); // 0 or 1 (rows 0..15 or 16..31)
    const int sg_k = int(sg & 1u); // 0 or 1 (split K by 2!)
    const int tm = sg_m * 16;

    const int r0 = m0 + min(tm + (int)home.y, mc - 1);
    const int r1 = m0 + min(tm + (int)home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint)home.x;

    const int nb0 = min(n0 + (int)home.y,      p.N - 1);
    const int nb1 = min(n0 + (int)home.y + 8,  p.N - 1);
    const int nb2 = min(n0 + (int)home.y + 16, p.N - 1);
    const int nb3 = min(n0 + (int)home.y + 24, p.N - 1);
    device const bfloat* br0 = B + (uint64_t)nb0 * p.K + (uint)home.x;
    device const bfloat* br1 = B + (uint64_t)nb1 * p.K + (uint)home.x;
    device const bfloat* br2 = B + (uint64_t)nb2 * p.K + (uint)home.x;
    device const bfloat* br3 = B + (uint64_t)nb3 * p.K + (uint)home.x;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int k = sg_k * 16; k < p.K; k += 32) {
        r8_load_a_dev(pa, ar0 + k, ar1 + k);
        const bfloat4 b0 = *(device const bfloat4*)(br0 + k);
        const bfloat4 b1 = *(device const bfloat4*)(br1 + k);
        const bfloat4 b2 = *(device const bfloat4*)(br2 + k);
        const bfloat4 b3 = *(device const bfloat4*)(br3 + k);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            pb[0 + j]  = b0[j]; pb[4 + j]  = b1[j];
            pb[8 + j]  = b2[j]; pb[12 + j] = b3[j];
        }
        mma_op.run(pa, pb, acc);
    }

    threadgroup float sm[2][32 * 32]; // 8.0 KiB!
    const int c0 = (int)home.x;
    const int c1 = c0 + 16;
    *(threadgroup float4*)(&sm[sg_k][(tm + (int)home.y) * 32 + c0])     = float4(acc[0], acc[1], acc[2], acc[3]);
    *(threadgroup float4*)(&sm[sg_k][(tm + (int)home.y) * 32 + c1])     = float4(acc[8], acc[9], acc[10], acc[11]);
    *(threadgroup float4*)(&sm[sg_k][(tm + (int)home.y + 8) * 32 + c0]) = float4(acc[4], acc[5], acc[6], acc[7]);
    *(threadgroup float4*)(&sm[sg_k][(tm + (int)home.y + 8) * 32 + c1]) = float4(acc[12], acc[13], acc[14], acc[15]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads -> 2 float4s per thread (32 rows x 8 float4s = 256 float4s)!
    const int col = int((tid & 7u) * 4u);
    const int r_base = int(tid >> 3); // 0..15
    #pragma clang loop unroll(full)
    for (int p2 = 0; p2 < 2; ++p2) {
        const int r = r_base + p2 * 16;
        if (r < mc && n0 + col < p.N) {
            float4 v = *(threadgroup const float4*)(&sm[0][r * 32 + col])
                     + *(threadgroup const float4*)(&sm[1][r * 32 + col]);
            if (p.flags & 1u) {
                *(device float4*)((device float*)C_raw + (uint64_t)(m0 + r) * p.N + (uint)(n0 + col)) = v;
            } else {
                if (p.flags & 2u) {
                    v = float4(clamped_relu2_f32(v.x, 16.0f), clamped_relu2_f32(v.y, 16.0f),
                               clamped_relu2_f32(v.z, 16.0f), clamped_relu2_f32(v.w, 16.0f));
                }
                *(device bfloat4*)((device bfloat*)C_raw + (uint64_t)(m0 + r) * p.N + (uint)(n0 + col)) = bfloat4(v);
            }
        }
    }
}

// B = 33..256: 0-KB 4-SG BM=64 BN=32 BF16 Dense NAX (0 barriers, 3-4 TG/core!)
// Grid = (ceil(N/32), ceil(M/64), 1), TG = (128)
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_nax_m64_bn32_r8(
    device const bfloat* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device uchar* C_raw    [[buffer(2)]],
    constant Bf16NaxR8Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const int n0 = int(stripe_tile_id(tgid.x, ng.x) * 32u);
    const int m0 = int(tgid.y * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    const int tm = int(sg) * 16;
    const int live = clamp(p.M - (m0 + tm), 0, 16);
    if (live <= 0) return;
    const short2 home = r8_frag_home(lane);

    const int r0 = m0 + tm + min((int)home.y, live - 1);
    const int r1 = m0 + tm + min((int)home.y + 8, live - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint)home.x;

    const int nb0 = min(n0 + (int)home.y,      p.N - 1);
    const int nb1 = min(n0 + (int)home.y + 8,  p.N - 1);
    const int nb2 = min(n0 + (int)home.y + 16, p.N - 1);
    const int nb3 = min(n0 + (int)home.y + 24, p.N - 1);
    device const bfloat* br0 = B + (uint64_t)nb0 * p.K + (uint)home.x;
    device const bfloat* br1 = B + (uint64_t)nb1 * p.K + (uint)home.x;
    device const bfloat* br2 = B + (uint64_t)nb2 * p.K + (uint)home.x;
    device const bfloat* br3 = B + (uint64_t)nb3 * p.K + (uint)home.x;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int k = 0; k < p.K; k += 16) {
        r8_load_a_dev(pa, ar0 + k, ar1 + k);
        const bfloat4 b0 = *(device const bfloat4*)(br0 + k);
        const bfloat4 b1 = *(device const bfloat4*)(br1 + k);
        const bfloat4 b2 = *(device const bfloat4*)(br2 + k);
        const bfloat4 b3 = *(device const bfloat4*)(br3 + k);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            pb[0 + j]  = b0[j]; pb[4 + j]  = b1[j];
            pb[8 + j]  = b2[j]; pb[12 + j] = b3[j];
        }
        mma_op.run(pa, pb, acc);
    }

    const int col0 = n0 + (int)home.x;
    const int col1 = col0 + 16;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < live) {
            const uint64_t row_off = (uint64_t)(m0 + tm + rr) * p.N;
            float4 v0 = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
            float4 v1 = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
            if (p.flags & 1u) {
                if (col0 < p.N) *(device float4*)((device float*)C_raw + row_off + col0) = v0;
                if (col1 < p.N) *(device float4*)((device float*)C_raw + row_off + col1) = v1;
            } else {
                if (p.flags & 2u) {
                    v0 = float4(clamped_relu2_f32(v0.x, 16.0f), clamped_relu2_f32(v0.y, 16.0f),
                                clamped_relu2_f32(v0.z, 16.0f), clamped_relu2_f32(v0.w, 16.0f));
                    v1 = float4(clamped_relu2_f32(v1.x, 16.0f), clamped_relu2_f32(v1.y, 16.0f),
                                clamped_relu2_f32(v1.z, 16.0f), clamped_relu2_f32(v1.w, 16.0f));
                }
                if (col0 < p.N) *(device bfloat4*)((device bfloat*)C_raw + row_off + col0) = bfloat4(v0);
                if (col1 < p.N) *(device bfloat4*)((device bfloat*)C_raw + row_off + col1) = bfloat4(v1);
            }
        }
    }
}

// ============================================================================
// 4. Zero-Blit 3D Ragged Batching (Single Dispatch across ALL n_slots <= 64!)
//    Eliminates 2,816 (c32) -> 5,632 (c64) serial per-slot dispatches per step!
// ============================================================================
struct GdpRaggedDescR8 {
    device bfloat* conv_ring;
    device float*  state_ring;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t cur_slot;
    uint32_t ring_slots;
};

struct GdpRaggedParamsR8 {
    uint32_t n_slots;
    uint32_t D;          // 16896
    uint32_t in_stride;  // 18432
    uint32_t do_snap;
    uint32_t H;          // 24
    uint32_t DK;         // 128
    uint32_t DV;         // 64
    float    q_scale;    // 1 / sqrt(128)
};

// Grid = (ceil(16896/64) = 264, 1, n_slots), TG = (64)
kernel void gdp_conv1d_silu_ragged_r8(
    device const bfloat* qkv_in          [[buffer(0)]],
    device bfloat* qkv_out               [[buffer(1)]],
    device const bfloat* cw              [[buffer(2)]],
    device const GdpRaggedDescR8* descs  [[buffer(3)]],
    constant GdpRaggedParamsR8& p        [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint ch = gid.x;
    const uint si = gid.z;
    if (ch >= p.D || si >= p.n_slots) return;
    const GdpRaggedDescR8 d = descs[si];

    device const bfloat* cwp = cw + (uint64_t)ch * 4u;
    const float w0 = (float)cwp[0], w1 = (float)cwp[1], w2 = (float)cwp[2], w3 = (float)cwp[3];
    const uint64_t slot_elems = 3ull * p.D;
    device bfloat* st_ring = d.conv_ring;
    device bfloat* st_cur = st_ring + (uint64_t)d.cur_slot * slot_elems;
    float s0 = (float)st_cur[0u * p.D + ch];
    float s1 = (float)st_cur[1u * p.D + ch];
    float s2 = (float)st_cur[2u * p.D + ch];

    device const bfloat* xin = qkv_in  + (uint64_t)d.row_off * p.in_stride + ch;
    device bfloat* xout      = qkv_out + (uint64_t)d.row_off * p.D + ch;

    for (uint t = 0u; t < d.row_len; ++t) {
        const float x = (float)xin[(uint64_t)t * p.in_stride];
        const float c = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        xout[(uint64_t)t * p.D] = (bfloat)silu_f32(c);
        s0 = s1; s1 = s2; s2 = x;
        if (p.do_snap != 0u) {
            const uint dst_slot = (d.cur_slot + 1u + t) % d.ring_slots;
            device bfloat* st_dst = st_ring + (uint64_t)dst_slot * slot_elems;
            st_dst[0u * p.D + ch] = (bfloat)s0;
            st_dst[1u * p.D + ch] = (bfloat)s1;
            st_dst[2u * p.D + ch] = (bfloat)s2;
        }
    }
    if (p.do_snap == 0u) {
        st_cur[0u * p.D + ch] = (bfloat)s0;
        st_cur[1u * p.D + ch] = (bfloat)s1;
        st_cur[2u * p.D + ch] = (bfloat)s2;
    }
}

// Grid = (DV/4 = 16, H = 24, n_slots), TG = (128 = 4 SGs)
kernel void gdp_delta_h3_ragged_r8(
    device const bfloat* qkv_conv        [[buffer(0)]],
    device const bfloat* db_in           [[buffer(1)]],
    device const bfloat* A_log           [[buffer(2)]],
    device const bfloat* dt_bias         [[buffer(3)]],
    device bfloat* Y_out                 [[buffer(4)]],
    device const GdpRaggedDescR8* descs  [[buffer(5)]],
    constant GdpRaggedParamsR8& p        [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint dv = tgid.x * 4u + sg;
    const uint h  = tgid.y;
    const uint si = tgid.z;
    if (dv >= p.DV || h >= p.H || si >= p.n_slots) return;
    const GdpRaggedDescR8 d = descs[si];

    const uint dk0 = lane * 4u;
    const uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK;
    const uint64_t st_off = ((uint64_t)h * p.DV + dv) * p.DK + dk0;
    device float* st_ring = d.state_ring;
    float4 st = *(device const float4*)(st_ring + (uint64_t)d.cur_slot * slot_elems + st_off);

    const float exp_A = metal::precise::exp((float)A_log[h]);
    const float dt_b  = (float)dt_bias[h];

    const uint64_t QKV_STRIDE = 16896ull;
    const uint64_t DB_STRIDE  = 96ull;

    for (uint t = 0u; t < d.row_len; ++t) {
        const uint64_t row = (uint64_t)(d.row_off + t);
        device const bfloat* qkv_t = qkv_conv + row * QKV_STRIDE;
        device const bfloat* db_t  = db_in    + row * DB_STRIDE;

        const float g = -exp_A * softplus_f32((float)db_t[h] + dt_b);
        st *= metal::exp(g);

        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 3u; ++hi) {
            const uint64_t k_off = 3072ull + ((uint64_t)h * 3u + hi) * 128ull + dk0;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + k_off));
            const float k_inv = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            kv *= k_inv;

            const uint64_t v_off = 12288ull + ((uint64_t)h * 3u + hi) * 64ull + dv;
            const float v_dv = (float)qkv_t[v_off];
            const float beta = sigmoid_f32((float)db_t[24u + h * 3u + hi]);

            const float kv_mem = simd_sum(dot(st, kv));
            const float delta = (v_dv - kv_mem) * beta;
            st = fma(kv, delta, st);
        }

        float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)h * 128ull + dk0));
        const float q_inv = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
        qv *= q_inv;
        const float out = simd_sum(dot(st, qv));
        if (lane == 0u) Y_out[row * 1536ull + h * 64u + dv] = (bfloat)out;

        if (p.do_snap != 0u) {
            const uint dst_slot = (d.cur_slot + 1u + t) % d.ring_slots;
            *(device float4*)(st_ring + (uint64_t)dst_slot * slot_elems + st_off) = st;
        }
    }
    if (p.do_snap == 0u) {
        *(device float4*)(st_ring + (uint64_t)d.cur_slot * slot_elems + st_off) = st;
    }
}

struct DsaRaggedDescR8 {
    device bfloat* k_cache;
    device bfloat* v_cache;
    device bfloat* idx_k_cache;
    uint32_t row_off;
    uint32_t row_len;
    uint32_t start_pos;
    uint32_t sparse_len;
};

struct DsaRaggedParamsR8 {
    uint32_t n_slots;
    uint32_t max_row_len;
    uint32_t qkv_stride; // 4608
    uint32_t topk;       // 2048
    float    eps;        // 1e-6
    float    w_scale;    // 1 / sqrt(128 * 4)
    float    sdpa_scale; // 1 / sqrt(256)
    uint32_t pad;
};

// Single-dispatch fused DSA KV write + Indexer K/W write across ALL n_slots!
// Grid = (max_row_len, 1, n_slots), TG = (256)
kernel void dsa_kv_idx_write_ragged_r8(
    device const bfloat* qkv             [[buffer(0)]],
    device const bfloat* kw_in           [[buffer(1)]],
    device const bfloat* kn_w            [[buffer(2)]],
    device const bfloat* kn_b            [[buffer(3)]],
    device float* idx_w_out              [[buffer(4)]],
    device const DsaRaggedDescR8* descs  [[buffer(5)]],
    constant DsaRaggedParamsR8& p        [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.x;
    const uint si = tgid.z;
    if (si >= p.n_slots) return;
    const DsaRaggedDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    device const bfloat* qrow = qkv + (uint64_t)row * p.qkv_stride;
    const uint k_off = p.qkv_stride - 512u;
    d.k_cache[(uint64_t)pos * 256ull + tid] = qrow[k_off + tid];
    d.v_cache[(uint64_t)pos * 256ull + tid] = qrow[k_off + 256u + tid];

    // All 256 threads participate uniformly in threadgroup barriers (tid < 128 computes LayerNorm(idx_k[128]) + idx_w[4])!
    threadgroup float sbuf[4];
    float v = 0.0f;
    if (tid < 128u) {
        device const bfloat* krow = kw_in + (uint64_t)row * 132ull;
        v = (float)krow[tid];
    }
    const float s_v = simd_sum(v);
    if (sg < 4u && lane == 0u) sbuf[sg] = s_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / 128.0f;
    const float diff = (tid < 128u) ? (v - mean) : 0.0f;
    const float s_d2 = simd_sum(diff * diff);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u && lane == 0u) sbuf[sg] = s_d2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const float var = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / 128.0f;
        const float inv = rsqrt(var + p.eps);
        d.idx_k_cache[(uint64_t)pos * 128ull + tid] = (bfloat)(diff * inv * (float)kn_w[tid] + (float)kn_b[tid]);
        if (tid < 4u) {
            device const bfloat* krow = kw_in + (uint64_t)row * 132ull;
            idx_w_out[(uint64_t)row * 4ull + tid] = (float)krow[128u + tid] * p.w_scale;
        }
    }
}

// Single-dispatch 3D Ragged DSA MQA SDPA across ALL n_slots!
// Grid = (16 heads, max_row_len, n_slots), TG = (128 = 4 SGs)
kernel void dsa_sdpa_mqa_ragged_r8(
    device const bfloat* qkv             [[buffer(0)]],
    device const int32_t* sel            [[buffer(1)]],
    device bfloat* out                   [[buffer(2)]],
    device const DsaRaggedDescR8* descs  [[buffer(3)]],
    constant DsaRaggedParamsR8& p        [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint head = tgid.x;
    const uint b    = tgid.y;
    const uint si   = tgid.z;
    if (head >= 16u || si >= p.n_slots) return;
    const DsaRaggedDescR8 d = descs[si];
    if (b >= d.row_len) return;

    const uint row = d.row_off + b;
    const uint pos = d.start_pos + b;
    const uint d0 = lane * 8u;
    device const bfloat* qp = qkv + (uint64_t)row * p.qkv_stride + (uint64_t)head * 256ull + d0;
    const ulong2 qv = *(device const ulong2*)(qp);
    const float4 q0 = float4(as_type<bfloat4>(qv.x)) * p.sdpa_scale;
    const float4 q1 = float4(as_type<bfloat4>(qv.y)) * p.sdpa_scale;

    const uint count = (d.sparse_len > 0u) ? d.sparse_len : (pos + 1u);
    device const int32_t* sel_b = sel + (uint64_t)row * p.topk;
    device const bfloat* kc = d.k_cache;
    device const bfloat* vc = d.v_cache;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint idx = sg; idx < count; idx += 4u) {
        int32_t ki = (d.sparse_len > 0u) ? sel_b[idx] : (int32_t)idx;
        if (ki < 0 || (uint)ki > pos) continue;
        const ulong2 kv = *(device const ulong2*)(kc + (uint64_t)ki * 256ull + d0);
        const float4 k0 = float4(as_type<bfloat4>(kv.x));
        const float4 k1 = float4(as_type<bfloat4>(kv.y));
        const float sc = simd_sum(dot(q0, k0) + dot(q1, k1));

        const float m_new = max(m_i, sc);
        const float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
        const float w = metal::exp(sc - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;

        const ulong2 vv = *(device const ulong2*)(vc + (uint64_t)ki * 256ull + d0);
        o0 = fma(float4(as_type<bfloat4>(vv.x)), w, o0 * alpha);
        o1 = fma(float4(as_type<bfloat4>(vv.y)), w, o1 * alpha);
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    *(threadgroup float4*)(&sm_o[sg][d0])      = o0;
    *(threadgroup float4*)(&sm_o[sg][d0 + 4u]) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float lg = 0.0f;
        float4 og0 = float4(0.0f), og1 = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            if (sm_l[s] > 0.0f) {
                float w = metal::exp(sm_m[s] - mg);
                lg += sm_l[s] * w;
                og0 = fma(*(threadgroup const float4*)(&sm_o[s][d0]),      w, og0);
                og1 = fma(*(threadgroup const float4*)(&sm_o[s][d0 + 4u]), w, og1);
            }
        }
        const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        device bfloat* op = out + (uint64_t)row * 4096ull + (uint64_t)head * 256ull + d0;
        *(device bfloat4*)(op)      = bfloat4(og0 * inv);
        *(device bfloat4*)(op + 4u) = bfloat4(og1 * inv);
    }
}

// ============================================================================
// 5. Move 37 R8: 96-TG Full-80-Core Saturation Chunkwise WY-Parallel NAX GDP Scan
//    - Grid = (DV/16 = 4, H = 24, 1) -> 96 TGs (vs R7's 48 TGs leaving 40% of M5 Ultra idle!)
//    - TG = 128 (4 SGs), ONLY 6.13 KiB TG mem (smSbf[16][136] + smUt[48][20]) -> 4 TG/core!
//    - HALF the state accumulator registers (16 vs 32 floats/lane) -> ZERO spill!
// ============================================================================
struct GdpWy48R8Params {
    uint32_t B;
    uint32_t H;          // 24
    uint32_t DK;         // 128
    uint32_t DV;         // 64
    uint32_t cur_slot;
    uint32_t ring_slots;
    uint32_t snap_tok;   // 0 or multiple of 16
    uint32_t snap_slot;
    uint32_t n_chunks;   // ceil(B / 16)
    float    q_scale;    // 1 / sqrt(128)
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gdp_wy48_scan_nax_r8_dv16(
    device const bfloat* W_in    [[buffer(0)]],
    device const bfloat* U_in    [[buffer(1)]],
    device const bfloat* Kend_in [[buffer(2)]],
    device const bfloat* Qdec_in [[buffer(3)]],
    device const bfloat* Mqk_in  [[buffer(4)]],
    device const float*  Gend_in [[buffer(5)]],
    device float*        st_ring [[buffer(6)]],
    device bfloat*       Y_out   [[buffer(7)]],
    constant GdpWy48R8Params& p  [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint dv0 = tgid.x * 16u;
    const uint h   = tgid.y;
    if (dv0 >= p.DV || h >= p.H) return;

    const short2 home = r8_frag_home(lane);
    const uint dk_sg = sg * 32u;

    // 4.25 KiB + 2.50 KiB = 6.75 KiB TG memory -> MAX 4 TG/core occupancy!
    threadgroup bfloat smSbf[16][136];
    threadgroup bfloat smUt[64][20];

    constexpr auto nt16_desc = matmul2d_descriptor(16, 16, 32, false, true,  true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto nn16_desc = matmul2d_descriptor(16, 16, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto nn32_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nt16_desc, execution_simdgroup> nt16_op;
    matmul2d<nn16_desc, execution_simdgroup> nn16_op;
    matmul2d<nn32_desc, execution_simdgroup> nn32_op;

    auto pa16  = nt16_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb16  = nt16_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc16 = nt16_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa16)>, metal::remove_addrspace_t<decltype(pb16)>, float>();

    auto pa_nn16 = nn16_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb_nn16 = nn16_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    auto pa_t  = nn32_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb_nn = nn32_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_st = nn32_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(pb_nn)>, float>();

    // Zero-pad smUt[48..63] once
    if (sg == 3u) {
        const uint r0 = 48u + (uint)home.y;
        *(threadgroup bfloat4*)(&smUt[r0][home.x])      = bfloat4(0.0bf);
        *(threadgroup bfloat4*)(&smUt[r0 + 8u][home.x]) = bfloat4(0.0bf);
    }

    const uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK;
    const uint64_t s_base_cur = (uint64_t)p.cur_slot * slot_elems + ((uint64_t)h * p.DV + dv0) * p.DK + dk_sg;

    // Load initial FP32 state [16, 32] per SG into register-resident c0_st!
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint r_a = (uint)home.y + (uint)i * 8u;
        const float4 a0 = *(device const float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x);
        const float4 a1 = *(device const float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x + 16u);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            c0_st[i * 4 + j]     = a0[j];
            c0_st[8 + i * 4 + j] = a1[j];
        }
    }

    const uint64_t y_h_off = (uint64_t)h * 64ull + dv0;

    for (uint c = 0u; c < p.n_chunks; ++c) {
        const uint t0 = c * 16u;
        const uint L  = min(16u, p.B - t0);
        const uint M  = L * 3u;
        const uint64_t ch_idx = (uint64_t)c * p.H + h;

        // 1. Cast register-resident FP32 state [16, 32] -> smSbf[16][136] BF16
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r_a = (uint)home.y + (uint)i * 8u;
            *(threadgroup bfloat4*)(&smSbf[r_a][dk_sg + home.x])       = bfloat4((bfloat)c0_st[i*4+0], (bfloat)c0_st[i*4+1], (bfloat)c0_st[i*4+2], (bfloat)c0_st[i*4+3]);
            *(threadgroup bfloat4*)(&smSbf[r_a][dk_sg + home.x + 16u]) = bfloat4((bfloat)c0_st[8+i*4+0], (bfloat)c0_st[8+i*4+1], (bfloat)c0_st[8+i*4+2], (bfloat)c0_st[8+i*4+3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. 4-SG Parallel (K=32 -> ONLY 4 NAX ops for DK=128!):
        #pragma clang loop unroll(full)
        for (short e = 0; e < 8; ++e) acc16[e] = 0.0f;

        const bool is_q = (sg == 3u);
        const uint row_off = is_q ? 0u : (sg * 16u);
        device const bfloat* a_base = is_q
            ? (Qdec_in + ch_idx * (16ull * 128ull))
            : (W_in    + ch_idx * (48ull * 128ull) + (uint64_t)row_off * 128ull);
        device const bfloat* ar0 = a_base + (uint64_t)home.y * 128ull + home.x;
        device const bfloat* ar1 = a_base + (uint64_t)(home.y + 8) * 128ull + home.x;

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 128; kk += 32) {
            const bfloat4 a0 = *(device const bfloat4*)(ar0 + kk);
            const bfloat4 a1 = *(device const bfloat4*)(ar1 + kk);
            const bfloat4 a2 = *(device const bfloat4*)(ar0 + kk + 16);
            const bfloat4 a3 = *(device const bfloat4*)(ar1 + kk + 16);
            const bfloat4 b0 = *(threadgroup const bfloat4*)(&smSbf[home.y][kk + home.x]);
            const bfloat4 b1 = *(threadgroup const bfloat4*)(&smSbf[home.y + 8][kk + home.x]);
            const bfloat4 b2 = *(threadgroup const bfloat4*)(&smSbf[home.y][kk + 16 + home.x]);
            const bfloat4 b3 = *(threadgroup const bfloat4*)(&smSbf[home.y + 8][kk + 16 + home.x]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa16[0 + j]  = a0[j]; pa16[4 + j]  = a1[j];
                pa16[8 + j]  = a2[j]; pa16[12 + j] = a3[j];
                pb16[0 + j]  = b0[j]; pb16[4 + j]  = b1[j];
                pb16[8 + j]  = b2[j]; pb16[12 + j] = b3[j];
            }
            nt16_op.run(pa16, pb16, acc16);
        }

        if (!is_q) {
            device const bfloat* u_base = U_in + ch_idx * (48ull * 64ull);
            const uint col0 = (uint)home.x;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r_loc = row_off + (uint)home.y + (uint)i * 8u;
                if (r_loc < M) {
                    device const bfloat* ur = u_base + (uint64_t)r_loc * 64ull + dv0;
                    const float4 u0 = float4(*(device const bfloat4*)(ur + col0));
                    const float4 w0 = float4(acc16[i*4+0], acc16[i*4+1], acc16[i*4+2], acc16[i*4+3]);
                    *(threadgroup bfloat4*)(&smUt[r_loc][col0]) = bfloat4(u0 - w0);
                } else {
                    *(threadgroup bfloat4*)(&smUt[r_loc][col0]) = bfloat4(float4(0.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3a. SG 3 finishes Y_c[16, 16] = O_inter + M_qk[16, 48] @ smUt[48, 16] (ONLY 2 K=32 NAX ops!)
        if (is_q) {
            device const bfloat* mqk_base = Mqk_in + ch_idx * (16ull * 48ull);
            device const bfloat* mr0 = mqk_base + (uint64_t)home.y * 48ull + home.x;
            device const bfloat* mr1 = mqk_base + (uint64_t)(home.y + 8) * 48ull + home.x;
            // kk = 0..31
            {
                const bfloat4 a0 = *(device const bfloat4*)(mr0);
                const bfloat4 a1 = *(device const bfloat4*)(mr1);
                const bfloat4 a2 = *(device const bfloat4*)(mr0 + 16);
                const bfloat4 a3 = *(device const bfloat4*)(mr1 + 16);
                const bfloat4 b0 = *(threadgroup const bfloat4*)(&smUt[home.y][home.x]);
                const bfloat4 b1 = *(threadgroup const bfloat4*)(&smUt[home.y + 8][home.x]);
                const bfloat4 b2 = *(threadgroup const bfloat4*)(&smUt[home.y + 16][home.x]);
                const bfloat4 b3 = *(threadgroup const bfloat4*)(&smUt[home.y + 24][home.x]);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pa_nn16[0 + j]  = a0[j]; pa_nn16[4 + j]  = a1[j];
                    pa_nn16[8 + j]  = a2[j]; pa_nn16[12 + j] = a3[j];
                    pb_nn16[0 + j]  = b0[j]; pb_nn16[4 + j]  = b1[j];
                    pb_nn16[8 + j]  = b2[j]; pb_nn16[12 + j] = b3[j];
                }
                nn16_op.run(pa_nn16, pb_nn16, acc16);
            }
            // kk = 32..47 (cols 48..63 zeroed)
            {
                const bfloat4 a0 = *(device const bfloat4*)(mr0 + 32);
                const bfloat4 a1 = *(device const bfloat4*)(mr1 + 32);
                const bfloat4 b0 = *(threadgroup const bfloat4*)(&smUt[32 + home.y][home.x]);
                const bfloat4 b1 = *(threadgroup const bfloat4*)(&smUt[32 + home.y + 8][home.x]);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pa_nn16[0 + j]  = a0[j];  pa_nn16[4 + j]  = a1[j];
                    pa_nn16[8 + j]  = 0.0bf;  pa_nn16[12 + j] = 0.0bf;
                    pb_nn16[0 + j]  = b0[j];  pb_nn16[4 + j]  = b1[j];
                    pb_nn16[8 + j]  = 0.0bf;  pb_nn16[12 + j] = 0.0bf;
                }
                nn16_op.run(pa_nn16, pb_nn16, acc16);
            }
            const uint col0 = (uint)home.x;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r = (uint)home.y + (uint)i * 8u;
                if (r < L) {
                    device bfloat* yrow = Y_out + (uint64_t)(t0 + r) * 1536ull + y_h_off;
                    *(device bfloat4*)(yrow + col0) = bfloat4(
                        (bfloat)acc16[i*4+0], (bfloat)acc16[i*4+1], (bfloat)acc16[i*4+2], (bfloat)acc16[i*4+3]);
                }
            }
        }

        // 3b. ALL 4 SGs update register-resident FP32 state: c0_st[16, 32] = g * c0_st + smUt^T @ Kend!
        const float gend = Gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) c0_st[e] *= gend;

        device const bfloat* kend_base = Kend_in + ch_idx * (48ull * 128ull) + dk_sg;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 48; kk += 16) {
            device const bfloat* kr0 = kend_base + (uint64_t)(kk + home.y) * 128ull + home.x;
            device const bfloat* kr1 = kend_base + (uint64_t)(kk + home.y + 8) * 128ull + home.x;
            const bfloat4 b0 = *(device const bfloat4*)(kr0);
            const bfloat4 b1 = *(device const bfloat4*)(kr1);
            const bfloat4 b2 = *(device const bfloat4*)(kr0 + 16);
            const bfloat4 b3 = *(device const bfloat4*)(kr1 + 16);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pb_nn[0 + j]  = b0[j]; pb_nn[4 + j]  = b1[j];
                pb_nn[8 + j]  = b2[j]; pb_nn[12 + j] = b3[j];
            }
            const uint k0 = (uint)(kk + home.x);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa_t[j]     = smUt[k0 + (uint)j][home.y];
                pa_t[4 + j] = smUt[k0 + (uint)j][home.y + 8];
            }
            nn32_op.run(pa_t, pb_nn, c0_st);
        }

        if (p.snap_tok != 0u && (t0 + L) == p.snap_tok) {
            const uint64_t s_base_snap = (uint64_t)p.snap_slot * slot_elems + ((uint64_t)h * p.DV + dv0) * p.DK + dk_sg;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r_a = (uint)home.y + (uint)i * 8u;
                *(device float4*)(st_ring + s_base_snap + (uint64_t)r_a * 128u + home.x)       = float4(c0_st[i*4+0], c0_st[i*4+1], c0_st[i*4+2], c0_st[i*4+3]);
                *(device float4*)(st_ring + s_base_snap + (uint64_t)r_a * 128u + home.x + 16u) = float4(c0_st[8+i*4+0], c0_st[8+i*4+1], c0_st[8+i*4+2], c0_st[8+i*4+3]);
            }
        }
    }

    // Store final FP32 register-resident state directly to st_ring[cur_slot]
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint r_a = (uint)home.y + (uint)i * 8u;
        *(device float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x)       = float4(c0_st[i*4+0], c0_st[i*4+1], c0_st[i*4+2], c0_st[i*4+3]);
        *(device float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x + 16u) = float4(c0_st[8+i*4+0], c0_st[8+i*4+1], c0_st[8+i*4+2], c0_st[8+i*4+3]);
    }
}
