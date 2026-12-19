#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r6.metal — Move 37 Round 6 High-Throughput Metal 4.1 + NAX Kernels
//   1. Direct-Gather BM=128 BN=64 BK=128 8-SG Ws[64*136] Overlapped MXFP4 MoE
//      W1 (clamped_relu2) & W2 (scatter) — eliminates moe_gather_x DRAM copy,
//      zero TG bank conflicts, 1 MXFP4 scale group per thread (256 threads).
//      Adapted from @LazyLocalLLM (glm53-m5-ultra), @u1tra_instinct, @ashxhart.
//   2. Multi-Batch Q4 Draft LM-Head (B = 1..16): 2-row/sg (B=1..4) & 1-row/sg
//      single-pass (B=5..8, 2D grid for B=9..16) — fixes R5 c8 >4-slot bug!
// ============================================================================

struct MoeR6Params {
    uint32_t top_k;       // 10
    uint32_t N;           // 1024 (W1) or 768 (W2)
    uint32_t K;           // 768 (W1) or 1024 (W2)
    float    clamp_scale; // 16.0f
};

inline short2 r6_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

template <typename P>
inline void r6_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r6_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

inline void r6_dequant_mxfp4_32_bf4(uint4 v, uchar sc_u8, threadgroup bfloat4* dst) {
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

// --- 1a. Direct-Gather BM=128 BN=64 BK=128 8-SG Ws[64*136] MXFP4 MoE W1 + clamped_relu2 ---
// Indirect Grid = (N/64 = 16, n_work, 1), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_w1_relu2_r6(
    device const bfloat* lat_in     [[buffer(0)]], // [B, K=768] (DIRECT GATHER — ZERO moe_gather_x!)
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]], // sorted slot IDs (tok = slot / top_k)
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1_all      [[buffer(4)]], // [512, N=1024, K/2]
    device const uchar* s1_all      [[buffer(5)]], // [512, N=1024, K/32]
    device bfloat* mid_sorted       [[buffer(6)]], // [B*top_k, N=1024]
    constant MoeR6Params& p         [[buffer(7)]],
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
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    // Fast SIMD GEMV path for tiny expert tiles (mc <= 4)
    if (mc <= 4) {
        const uint row_start = n0 + sg * 8u;
        const uint row_end = min(row_start + 8u, p.N);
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

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, padded stride 136 = ZERO bank conflicts!

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r6_frag_home(lane);

    // Precompute direct-gather row base addresses in s_lat_in_
    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = lat_in + (uint64_t)(sorted_s[base + (uint)r0] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr1 = lat_in + (uint64_t)(sorted_s[base + (uint)r1] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr2 = lat_in + (uint64_t)(sorted_s[base + (uint)r2] / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr3 = lat_in + (uint64_t)(sorted_s[base + (uint)r3] / p.top_k) * p.K + (uint)home.x;

    // 256 threads = 64 rows x 4 groups of 32 elems -> EXACTLY 1 uint4 + 1 uchar scale per thread!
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
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r6_dequant_mxfp4_32_bf4(w4, sc, wdst);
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
                    r6_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r6_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r6_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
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

// --- 1b. Contiguous-Read Scatter-Write BM=128 BN=64 BK=128 8-SG Ws[64*136] MXFP4 MoE W2 ---
// Indirect Grid = (N/64 = 12, n_work, 1), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_w2_r6(
    device const bfloat* mid_sorted [[buffer(0)]], // [B*top_k, K=1024]
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]], // [512, N=768, K/2]
    device const uchar* s2_all      [[buffer(5)]], // [512, N=768, K/32]
    device bfloat* out              [[buffer(6)]], // [B*top_k, N=768]
    constant MoeR6Params& p         [[buffer(7)]],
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
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    if (mc <= 4) {
        const uint row_start = n0 + sg * 8u;
        const uint row_end = min(row_start + 8u, p.N);
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
        uint dst_slots[4];
        for (int i = 0; i < mc; ++i) dst_slots[i] = sorted_s[base + (uint)i];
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
                if (lane == 0u) out[(uint64_t)dst_slots[i] * p.N + r] = (bfloat)o;
            }
        }
        return;
    }

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, zero bank conflicts!

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r6_frag_home(lane);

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
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r6_dequant_mxfp4_32_bf4(w4, sc, wdst);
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
                    r6_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r6_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r6_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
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
                const uint dst_s = sorted_s[base + (uint)(tm + rr)];
                device bfloat* yrow = out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint dst_s = sorted_s[base + (uint)(tm + rr)];
                    device bfloat* yrow = out + (uint64_t)dst_s * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// --- 2. Multi-Batch Q4 Draft LM-Head (B = 1..16, Single-Pass for B=5..8!) ---
struct Q4HeadR6Params { uint32_t B, N, K, flags; };

inline half4 r6_unpack_q4_lo4(uint w) {
    ushort4 u = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}
inline half4 r6_unpack_q4_hi4(uint w) {
    ushort4 u = ushort4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}

template <uint NB>
inline void gemv_q4_head_r6_1r_impl(
    device const bfloat* X, device const uchar* w0,
    device const bfloat* s0, device const bfloat* b0_p,
    device float* Y, uint b0, uint r0, uint sub_g, uint l_col,
    constant Q4HeadR6Params& p, uint lane
) {
    float a0[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) a0[b] = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 1024u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint4 vw0 = *(device const uint4*)(w0 + (col >> 1));
        half4 q0 = r6_unpack_q4_lo4(vw0.x), q1 = r6_unpack_q4_hi4(vw0.x);
        half4 q2 = r6_unpack_q4_lo4(vw0.y), q3 = r6_unpack_q4_hi4(vw0.y);
        half4 q4 = r6_unpack_q4_lo4(vw0.z), q5 = r6_unpack_q4_hi4(vw0.z);
        half4 q6 = r6_unpack_q4_lo4(vw0.w), q7 = r6_unpack_q4_hi4(vw0.w);
        float sc0 = (float)s0[g], bi0 = (float)b0_p[g];

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            device const bfloat* xb = X + (uint64_t)(b0 + b) * p.K + col;
            ulong4 xa = *(device const ulong4*)(xb);
            ulong4 xb2 = *(device const ulong4*)(xb + 16u);
            half4 x0 = half4(float4(as_type<bfloat4>(xa.x))),  x1 = half4(float4(as_type<bfloat4>(xa.y)));
            half4 x2 = half4(float4(as_type<bfloat4>(xa.z))),  x3 = half4(float4(as_type<bfloat4>(xa.w)));
            half4 x4 = half4(float4(as_type<bfloat4>(xb2.x))), x5 = half4(float4(as_type<bfloat4>(xb2.y)));
            half4 x6 = half4(float4(as_type<bfloat4>(xb2.z))), x7 = half4(float4(as_type<bfloat4>(xb2.w)));
            half4 xsum = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float sx = (float)(xsum.x + xsum.y + xsum.z + xsum.w);
            float d0 = (float)(dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3)
                             + dot(q4, x4) + dot(q5, x5) + dot(q6, x6) + dot(q7, x7));
            a0[b] = fma(d0, sc0, fma(sx, bi0, a0[b]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        float o0 = simd_sum(a0[b]);
        if (lane == 0u) Y[(uint64_t)(b0 + b) * p.N + r0] = o0;
    }
}

// 1-row/sg, TG=256 (8 rows/TG), Grid = (ceil(N/8), ceil(B/8), 1) — reads Q4 head ONCE for B=5..8, TWICE for B=9..16!
kernel void gemv_q4_draft_head_r6_mb8(
    device const bfloat* X    [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const bfloat* S    [[buffer(2)]],
    device const bfloat* Bi   [[buffer(3)]],
    device float* Y           [[buffer(4)]],
    constant Q4HeadR6Params& p [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg;
    if (r0 >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint n_grp = p.K >> 6, row_b = p.K >> 1;
    device const uchar* w0 = W + (uint64_t)r0 * row_b;
    device const bfloat* s0 = S + (uint64_t)r0 * n_grp;
    device const bfloat* b0_p = Bi + (uint64_t)r0 * n_grp;
    uint sub_g = lane >> 1;
    uint l_col = (sub_g << 6) + ((lane & 1u) << 5);
    switch (nb) {
        case 1u: gemv_q4_head_r6_1r_impl<1u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
        case 2u: gemv_q4_head_r6_1r_impl<2u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
        case 3u: gemv_q4_head_r6_1r_impl<3u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
        case 4u: gemv_q4_head_r6_1r_impl<4u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
        case 5u: gemv_q4_head_r6_1r_impl<5u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
        case 6u: gemv_q4_head_r6_1r_impl<6u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
        case 7u: gemv_q4_head_r6_1r_impl<7u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
        default: gemv_q4_head_r6_1r_impl<8u>(X, w0, s0, b0_p, Y, b0, r0, sub_g, l_col, p, lane); break;
    }
}

// --- 3. Zero-Scatter Contiguous MoE W2 + Inverse-Gather Combine + Bucket Builder w/ inv_sorted ---
struct MoeBucketBuildR6Params {
    uint32_t total_slots;
    uint32_t num_experts;
    uint32_t n_tiles_w1;
    uint32_t n_tiles_w2;
    uint32_t tile_m;
};

kernel void moe_build_buckets_512_r6(
    device const uint32_t* exp_ids [[buffer(0)]],
    device uint32_t* offsets       [[buffer(1)]],
    device uint32_t* sorted_slots  [[buffer(2)]],
    device uint2* work_tiles       [[buffer(3)]],
    device uint32_t* ind_w1        [[buffer(4)]],
    device uint32_t* ind_w2        [[buffer(5)]],
    device uint32_t* inv_sorted    [[buffer(6)]],
    constant MoeBucketBuildR6Params& p [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint sg_tot_c[8];
    threadgroup uint sg_tot_t[8];
    threadgroup uint sg_base_c[8];
    threadgroup uint sg_base_t[8];

    atomic_store_explicit(&counts[2u * tid],      0u, memory_order_relaxed);
    atomic_store_explicit(&counts[2u * tid + 1u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = 2u * tid, e1 = e0 + 1u;
    uint c0 = atomic_load_explicit(&counts[e0], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&counts[e1], memory_order_relaxed);
    uint t0 = (c0 + p.tile_m - 1u) / p.tile_m;
    uint t1 = (c1 + p.tile_m - 1u) / p.tile_m;
    uint off_c_sg = simd_prefix_exclusive_sum(c0 + c1);
    uint off_t_sg = simd_prefix_exclusive_sum(t0 + t1);
    if (lane == 31u) {
        sg_tot_c[sg] = off_c_sg + c0 + c1;
        sg_tot_t[sg] = off_t_sg + t0 + t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint vc = (lane < 8u) ? sg_tot_c[lane] : 0u;
        uint vt = (lane < 8u) ? sg_tot_t[lane] : 0u;
        uint bc = simd_prefix_exclusive_sum(vc);
        uint bt = simd_prefix_exclusive_sum(vt);
        if (lane < 8u) { sg_base_c[lane] = bc; sg_base_t[lane] = bt; }
        if (lane == 7u) {
            offsets[512] = bc + vc;
            uint nw = bt + vt;
            ind_w1[0] = p.n_tiles_w1; ind_w1[1] = nw; ind_w1[2] = 1u;
            ind_w2[0] = p.n_tiles_w2; ind_w2[1] = nw; ind_w2[2] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0 = sg_base_c[sg] + off_c_sg;
    uint off1 = off0 + c0;
    uint w0   = sg_base_t[sg] + off_t_sg;
    uint w1   = w0 + t0;

    offsets[e0] = off0;
    offsets[e1] = off1;
    atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
    atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
    for (uint k = 0u; k < t0; ++k) work_tiles[w0 + k] = uint2(e0, off0 + k * p.tile_m);
    for (uint k = 0u; k < t1; ++k) work_tiles[w1 + k] = uint2(e1, off1 + k * p.tile_m);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
            inv_sorted[s] = pos;
        }
    }
}

// Zero-scatter contiguous-output BM=128 BN=64 BK=128 8-SG Ws[64*136] MXFP4 MoE W2!
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_w2_contig_r6(
    device const bfloat* mid_sorted [[buffer(0)]], // [B*top_k, K=1024]
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w2_all      [[buffer(3)]], // [512, N=768, K/2]
    device const uchar* s2_all      [[buffer(4)]], // [512, N=768, K/32]
    device bfloat* out_sorted       [[buffer(5)]], // [B*top_k, N=768] CONTIGUOUS!
    constant MoeR6Params& p         [[buffer(6)]],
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
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    if (mc <= 4) {
        const uint row_start = n0 + sg * 8u;
        const uint row_end = min(row_start + 8u, p.N);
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

    threadgroup bfloat Ws[64 * 136];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r6_frag_home(lane);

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
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 128u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r6_dequant_mxfp4_32_bf4(w4, sc, wdst);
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
                    r6_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r6_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r6_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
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

struct MoeCombInvR6Params { uint32_t B, top_k, N, K; float clamp_scale; };

// Inverse-gather combine + RMSNorm (exact bit-for-bit accumulation order k=0..9!)
kernel void moe_combine_inv_r6(
    device const bfloat* exp_out_sorted [[buffer(0)]], // [B*10, 768] contiguous by expert
    device const uint32_t* inv_sorted   [[buffer(1)]], // [B*10] slot -> sorted pos
    device const float* exp_w           [[buffer(2)]], // [B, 10]
    device const bfloat* norm_w         [[buffer(3)]], // [768]
    device bfloat* out_lat              [[buffer(4)]], // [B, 768]
    constant MoeCombInvR6Params& p      [[buffer(5)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint d = tid * 4u;
    float4 acc = float4(0.0f);
    if (d < p.N) {
        device const float* wb = exp_w + (uint64_t)b * p.top_k;
        device const uint32_t* ib = inv_sorted + (uint64_t)b * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint pos = ib[k];
            acc = fma(float4(*(device const bfloat4*)(exp_out_sorted + (uint64_t)pos * p.N + d)), wb[k], acc);
        }
        acc = float4(bfloat4(acc));
    }
    threadgroup float sbuf[8];
    float ss = block_sum<256>(dot(acc, acc), sbuf, lane, sg);
    if (d < p.N) {
        float inv = rsqrt(ss / (float)p.N + 1e-5f);
        float4 nw = float4(*(device const bfloat4*)(norm_w + d));
        *(device bfloat4*)(out_lat + (uint64_t)b * p.N + d) = bfloat4(acc * inv * nw);
    }
}

// --- 4. Gather last hidden state per slot for Multi-Slot Batched Cold Prefill ---
struct GatherRowsR6Params { uint32_t n_slots, H; };

kernel void gather_last_rows_bf16(
    device const bfloat* src        [[buffer(0)]], // [B_tot, H]
    device const uint32_t* row_idx  [[buffer(1)]], // [n_slots]
    device bfloat* dst              [[buffer(2)]], // [n_slots, H]
    constant GatherRowsR6Params& p  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x * 4u, s = gid.y;
    if (s >= p.n_slots || d >= p.H) return;
    uint r = row_idx[s];
    *(device bfloat4*)(dst + (uint64_t)s * p.H + d) = *(device const bfloat4*)(src + (uint64_t)r * p.H + d);
}

// --- 5. BN=128 BK=64 8-SG Zero-Scatter MXFP4 MoE W2 (HALVES mid_sorted DRAM reads: 12x -> 6x!) ---
// Indirect Grid = (N/128 = 6, n_work, 1), TG = (256), TG mem = 128*72*2 = 18.4 KB
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_w2_bn128_r6(
    device const bfloat* mid_sorted [[buffer(0)]], // [B*top_k, K=1024]
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w2_all      [[buffer(3)]], // [512, N=768, K/2]
    device const uchar* s2_all      [[buffer(4)]], // [512, N=768, K/32]
    device bfloat* out_sorted       [[buffer(5)]], // [B*top_k, N=768] CONTIGUOUS!
    constant MoeR6Params& p         [[buffer(6)]],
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
    const uint n0 = tgid.x * 128u;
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

    threadgroup bfloat Ws[128 * 72];

    const int sg_m = int(sg >> 1); // 0..3 (32 rows each -> BM=128)
    const int sg_n = int(sg & 1u); // 0..1 (64 cols each -> BN=128)
    const int tm = 32 * sg_m;
    const int tn = 64 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r6_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(base + (uint)r0) * p.K + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(base + (uint)r1) * p.K + home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(base + (uint)r2) * p.K + home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(base + (uint)r3) * p.K + home.x;

    // 256 threads dequant 128 rows x 64 cols = 256 MXFP4 blocks (1 block/thread!)
    const uint rw = tid >> 1; // 0..127
    const uint ch = tid & 1u; // 0..1 (32 cols each)
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w2_all + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s2_all + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 72u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb0 = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb1 = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c00 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb0)>, float>();
    auto c01 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb0)>, float>();
    auto c10 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb0)>, float>();
    auto c11 = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb0)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c00[i] = 0.0f; c01[i] = 0.0f; c10[i] = 0.0f; c11[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 64u) {
        const uint4 w4 = valid_w ? *(device const uint4*)(wrow + (k >> 1)) : uint4(0u);
        const uchar sc = valid_w ? srow[k >> 5] : (uchar)0u;
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            r6_dequant_mxfp4_32_bf4(w4, sc, wdst);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 8; ++u) wdst[u] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int koff = 0; koff < 64; koff += 16) {
                r6_load_b_tg(pb0, Ws, 72, tn,      koff, home);
                r6_load_b_tg(pb1, Ws, 72, tn + 32, koff, home);
                r6_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
                mma_op.run(pa, pb0, c00);
                mma_op.run(pa, pb1, c01);
                if (live > 16) {
                    r6_load_a_dev(pa, xr2 + k + koff, xr3 + k + koff);
                    mma_op.run(pa, pb0, c10);
                    mma_op.run(pa, pb1, c11);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        const uint col2 = col0 + 32u;
        const uint col3 = col0 + 48u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c00[i*4+0], (bfloat)c00[i*4+1], (bfloat)c00[i*4+2], (bfloat)c00[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c00[8+i*4+0], (bfloat)c00[8+i*4+1], (bfloat)c00[8+i*4+2], (bfloat)c00[8+i*4+3]);
                *(device bfloat4*)(yrow + col2) = bfloat4((bfloat)c01[i*4+0], (bfloat)c01[i*4+1], (bfloat)c01[i*4+2], (bfloat)c01[i*4+3]);
                *(device bfloat4*)(yrow + col3) = bfloat4((bfloat)c01[8+i*4+0], (bfloat)c01[8+i*4+1], (bfloat)c01[8+i*4+2], (bfloat)c01[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = out_sorted + (uint64_t)(base + (uint)(tm + rr)) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c10[i*4+0], (bfloat)c10[i*4+1], (bfloat)c10[i*4+2], (bfloat)c10[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c10[8+i*4+0], (bfloat)c10[8+i*4+1], (bfloat)c10[8+i*4+2], (bfloat)c10[8+i*4+3]);
                    *(device bfloat4*)(yrow + col2) = bfloat4((bfloat)c11[i*4+0], (bfloat)c11[i*4+1], (bfloat)c11[i*4+2], (bfloat)c11[i*4+3]);
                    *(device bfloat4*)(yrow + col3) = bfloat4((bfloat)c11[8+i*4+0], (bfloat)c11[8+i*4+1], (bfloat)c11[8+i*4+2], (bfloat)c11[8+i*4+3]);
                }
            }
        }
    }
}

