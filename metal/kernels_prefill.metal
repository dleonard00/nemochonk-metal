#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX Prefill & Bucketed MXFP4 MoE for NemoChonk
// ============================================================================

// --- 1. Direct Hardware NAX BF16 GEMM (UltraFusion-striped 64x64 + 16x64 + 32x64 -> ZERO B=9..32 cliff!) ---
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; }; // bit0: out_is_f32, bit1: clamped_relu2(16.0)

template <int BM, int BN, int NSG>
inline void gemm_bf16_nax_impl(
    device bfloat* A, device bfloat* B, device uchar* C_raw,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_n_tiles = ((uint)p.N + (uint)(BN - 1)) / (uint)BN;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n_tiles) * (uint)BN);
    int32_t m0 = (int32_t)(tgid.y * (uint)BM);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) Cf[(uint64_t)row * p.N + col] = cT[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool do_relu2 = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float v = do_relu2 ? clamped_relu2_f32(cT[i], 16.0f) : cT[i];
                Cb[(uint64_t)row * p.N + col] = (bfloat)v;
            }
        }
    }
}

// Grid = (ceil(N/64), ceil(M/64)), TG = (128)
kernel void gemm_bf16_nax(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C_raw [[buffer(2)]],
    constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_impl<64, 64, 4>(A, B, C_raw, p, tgid); }

// Grid = (ceil(N/32), ceil(M/16)), TG = (64) -> 2x more TGs on 80-core M5 Ultra for B=9..16!
kernel void gemm_bf16_nax_m16(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C_raw [[buffer(2)]],
    constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_impl<16, 32, 2>(A, B, C_raw, p, tgid); }

// Grid = (ceil(N/64), ceil(M/32)), TG = (128)
kernel void gemm_bf16_nax_m32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C_raw [[buffer(2)]],
    constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_impl<32, 64, 4>(A, B, C_raw, p, tgid); }

// --- 2. GPU Bucket Builder for 512 Experts ---
struct MoeBucketBuildParams {
    uint32_t total_slots; // B * 10
    uint32_t num_experts; // 512
    uint32_t n_tiles_w1;  // 4096/8=512 (verify) or 4096/128=32 (NAX)
    uint32_t n_tiles_w2;  // 768/8=96 (verify) or 768/64=12 (NAX)
    uint32_t tile_m;      // 16 (verify) or 64 (NAX)
};

// Grid = (1), TG = (256)
kernel void moe_build_buckets_512(
    device const uint32_t* exp_ids [[buffer(0)]], // [B * 10]
    device uint32_t* offsets       [[buffer(1)]], // [513]
    device uint32_t* sorted_slots  [[buffer(2)]], // [B * 10]
    device uint2* work_tiles       [[buffer(3)]], // [max_tiles] (expert_id, base_offset)
    device uint32_t* ind_w1        [[buffer(4)]], // [3]
    device uint32_t* ind_w2        [[buffer(5)]], // [3]
    constant MoeBucketBuildParams& p [[buffer(6)]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u, nw = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            atomic_store_explicit(&cursors[e], off, memory_order_relaxed);
            for (uint t = 0u; t < c; t += p.tile_m) {
                work_tiles[nw++] = uint2(e, off + t);
            }
            off += c;
        }
        offsets[512] = off;
        ind_w1[0] = p.n_tiles_w1; ind_w1[1] = nw; ind_w1[2] = 1u;
        ind_w2[0] = p.n_tiles_w2; ind_w2[1] = nw; ind_w2[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[dst] = s;
        }
    }
}

// --- 3. Bucketed MXFP4 Verify Kernels (B=2..95 -> c1 MTP & c4!) ---

struct MoeBucketParams { uint32_t top_k, N, K; float clamp_scale; };

template <uint NB>
inline void moe_mxfp4_w1_1r(
    device const bfloat* X_lat, device const uint32_t* sorted_s,
    device const uchar* w_row, device const uchar* s_row,
    device bfloat* mid, uint base, uint r, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB];
    device const bfloat* xp[NB];
    float acc[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        slots[i] = sorted_s[base + i];
        xp[i] = X_lat + (uint64_t)(slots[i] / p.top_k) * p.K;
        acc[i] = 0.0f;
    }
    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
        uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
        uint vw = *(device const uint*)(w_row + (col >> 1));
        float sc = e8m0_to_f32(s_row[g]);
        float4 q0 = unpack_fp4_lo4(vw), q1 = unpack_fp4_hi4(vw);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 xv = *(device const ulong2*)(xp[i] + col);
            float d = dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y)));
            acc[i] = fma(d, sc, acc[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(acc[i]);
        if (lane == 0u) mid[(uint64_t)slots[i] * p.N + r] = (bfloat)clamped_relu2_f32(o, p.clamp_scale);
    }
}

template <uint NB>
inline void moe_mxfp4_w2_1r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* w_row, device const uchar* s_row,
    device bfloat* out, uint base, uint r, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB];
    device const bfloat* mp[NB];
    float acc[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        slots[i] = sorted_s[base + i];
        mp[i] = mid + (uint64_t)slots[i] * p.K;
        acc[i] = 0.0f;
    }
    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
        uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
        uint vw = *(device const uint*)(w_row + (col >> 1));
        float sc = e8m0_to_f32(s_row[g]);
        float4 q0 = unpack_fp4_lo4(vw), q1 = unpack_fp4_hi4(vw);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 xv = *(device const ulong2*)(mp[i] + col);
            float d = dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y)));
            acc[i] = fma(d, sc, acc[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(acc[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

// 2-row simultaneous zero-spill MXFP4 MoE W1 + ClampedReLU2 (halves activation loads & doubles FMA ILP!)
template <uint NB>
inline void moe_mxfp4_w1_2r(
    device const bfloat* X_lat, device const uint32_t* sorted_s,
    device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
    device bfloat* mid, uint base, uint r0, uint r1, uint rb, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB];
    device const bfloat* xp[NB];
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        slots[i] = sorted_s[base + i];
        xp[i] = X_lat + (uint64_t)(slots[i] / p.top_k) * p.K;
        a0[i] = 0.0f; a1[i] = 0.0f;
    }
    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
        uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
        uint vw0 = *(device const uint*)(w0 + (col >> 1));
        uint vw1 = *(device const uint*)(w1 + (col >> 1));
        float sc0 = e8m0_to_f32(s0[g]), sc1 = e8m0_to_f32(s1[g]);
        float4 q0a = unpack_fp4_lo4(vw0), q0b = unpack_fp4_hi4(vw0);
        float4 q1a = unpack_fp4_lo4(vw1), q1b = unpack_fp4_hi4(vw1);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 xv = *(device const ulong2*)(xp[i] + col);
            float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
            a0[i] = fma(dot(q0a, x0) + dot(q0b, x1), sc0, a0[i]);
            a1[i] = fma(dot(q1a, x0) + dot(q1b, x1), sc1, a1[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slots[i] * p.N;
            dst[r0] = (bfloat)clamped_relu2_f32(o0, p.clamp_scale);
            if (rb + 1u < p.N) dst[r1] = (bfloat)clamped_relu2_f32(o1, p.clamp_scale);
        }
    }
}

// 2-row simultaneous zero-spill MXFP4 MoE W2 (halves activation loads & doubles FMA ILP!)
template <uint NB>
inline void moe_mxfp4_w2_2r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
    device bfloat* out, uint base, uint r0, uint r1, uint rb, constant MoeBucketParams& p, uint lane
) {
    uint slots[NB];
    device const bfloat* mp[NB];
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        slots[i] = sorted_s[base + i];
        mp[i] = mid + (uint64_t)slots[i] * p.K;
        a0[i] = 0.0f; a1[i] = 0.0f;
    }
    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
        uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
        uint vw0 = *(device const uint*)(w0 + (col >> 1));
        uint vw1 = *(device const uint*)(w1 + (col >> 1));
        float sc0 = e8m0_to_f32(s0[g]), sc1 = e8m0_to_f32(s1[g]);
        float4 q0a = unpack_fp4_lo4(vw0), q0b = unpack_fp4_hi4(vw0);
        float4 q1a = unpack_fp4_lo4(vw1), q1b = unpack_fp4_hi4(vw1);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 xv = *(device const ulong2*)(mp[i] + col);
            float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
            a0[i] = fma(dot(q0a, x0) + dot(q0b, x1), sc0, a0[i]);
            a1[i] = fma(dot(q1a, x0) + dot(q1b, x1), sc1, a1[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slots[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
    }
}

// Indirect Grid = (N/8, n_work, 1), TG = (128)
// Fused Router Top-10 + 512-Expert Bucket Builder for B <= 16 (ZERO barrier between router & bucket sort!)
// Grid = (1), TG = (256 = 8 simdgroups)
struct FusedRouterBucketParams {
    uint32_t B, E, top_k, n_tiles_w1, n_tiles_w2, tile_m;
    float    routed_scale;
};

kernel void router_topk_and_bucket_512(
    device const float* logits   [[buffer(0)]], // [B, 512]
    device const float* bias     [[buffer(1)]], // [512]
    device uint32_t* out_ids     [[buffer(2)]], // [B, 10]
    device float* out_w          [[buffer(3)]], // [B, 10]
    device uint32_t* offsets     [[buffer(4)]], // [513]
    device uint32_t* sorted_s    [[buffer(5)]], // [B * 10]
    device uint2* work_tiles     [[buffer(6)]], // [max_tiles]
    device uint32_t* ind_w1      [[buffer(7)]], // [3]
    device uint32_t* ind_w2      [[buffer(8)]], // [3]
    constant FusedRouterBucketParams& p [[buffer(9)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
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

    if (tid == 0u) {
        uint off = 0u, nw = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            atomic_store_explicit(&cursors[e], off, memory_order_relaxed);
            for (uint t = 0u; t < c; t += p.tile_m) {
                work_tiles[nw++] = uint2(e, off + t);
            }
            off += c;
        }
        offsets[512] = off;
        ind_w1[0] = p.n_tiles_w1; ind_w1[1] = nw; ind_w1[2] = 1u;
        ind_w2[0] = p.n_tiles_w2; ind_w2[1] = nw; ind_w2[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = out_ids[s];
        if (e < 512u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_s[pos] = s;
        }
    }
}

// Indirect Grid = (N/8, n_work, 1), TG = (128 = 4 sg * 2 rows/sg = 8 rows/TG!)
kernel void moe_mxfp4_verify_w1_relu2(
    device const bfloat* X_lat      [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid              [[buffer(6)]],
    constant MoeBucketParams& p     [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* w0 = w1_all + br0 * kb; device const uchar* w1 = w1_all + br1 * kb;
    device const uchar* s0 = s1_all + br0 * kg; device const uchar* s1 = s1_all + br1 * kg;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        device const bfloat* xb = X_lat + (uint64_t)(slot / p.top_k) * p.K;
        uint sub_g = lane >> 2, l_col = (sub_g << 5) + ((lane & 3u) << 3);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
            uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
            ulong2 xv = *(device const ulong2*)(xb + col);
            float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
            uint vw0 = *(device const uint*)(w0 + (col >> 1));
            uint vw1 = *(device const uint*)(w1 + (col >> 1));
            a0 = fma(dot(unpack_fp4_lo4(vw0), x0) + dot(unpack_fp4_hi4(vw0), x1), e8m0_to_f32(s0[g]), a0);
            a1 = fma(dot(unpack_fp4_lo4(vw1), x0) + dot(unpack_fp4_hi4(vw1), x1), e8m0_to_f32(s1[g]), a1);
        }
        float o0 = simd_sum(a0), o1 = simd_sum(a1);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)clamped_relu2_f32(o0, p.clamp_scale);
            if (rb + 1u < p.N) dst[r1] = (bfloat)clamped_relu2_f32(o1, p.clamp_scale);
        }
        return;
    }

    for (uint b_off = 0u; b_off < cnt; ) {
        uint rem = cnt - b_off;
        if (rem >= 4u)      { moe_mxfp4_w1_2r<4u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 4u; }
        else if (rem == 3u) { moe_mxfp4_w1_2r<3u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 3u; }
        else if (rem == 2u) { moe_mxfp4_w1_2r<2u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 2u; }
        else                { moe_mxfp4_w1_2r<1u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 1u; }
    }
}

// Indirect Grid = (N/8, n_work, 1), TG = (128 = 4 sg * 2 rows/sg = 8 rows/TG!)
kernel void moe_mxfp4_verify_w2(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]],
    device const uchar* s2_all      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeBucketParams& p     [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* w0 = w2_all + br0 * kb; device const uchar* w1 = w2_all + br1 * kb;
    device const uchar* s0 = s2_all + br0 * kg; device const uchar* s1 = s2_all + br1 * kg;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        device const bfloat* mp = mid + (uint64_t)slot * p.K;
        uint sub_g = lane >> 2, l_col = (sub_g << 5) + ((lane & 3u) << 3);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
            uint col0 = kb0 + l_col, g0 = (kb0 >> 5) + sub_g;
            ulong2 xv0 = *(device const ulong2*)(mp + col0);
            float4 x0a = float4(as_type<bfloat4>(xv0.x)), x0b = float4(as_type<bfloat4>(xv0.y));
            uint vw0a = *(device const uint*)(w0 + (col0 >> 1));
            uint vw1a = *(device const uint*)(w1 + (col0 >> 1));
            a0 = fma(dot(unpack_fp4_lo4(vw0a), x0a) + dot(unpack_fp4_hi4(vw0a), x0b), e8m0_to_f32(s0[g0]), a0);
            a1 = fma(dot(unpack_fp4_lo4(vw1a), x0a) + dot(unpack_fp4_hi4(vw1a), x0b), e8m0_to_f32(s1[g0]), a1);

            uint col1 = kb0 + 256u + l_col, g1 = g0 + 8u;
            if (col1 < p.K) {
                ulong2 xv1 = *(device const ulong2*)(mp + col1);
                float4 x1a = float4(as_type<bfloat4>(xv1.x)), x1b = float4(as_type<bfloat4>(xv1.y));
                uint vw0b = *(device const uint*)(w0 + (col1 >> 1));
                uint vw1b = *(device const uint*)(w1 + (col1 >> 1));
                a0 = fma(dot(unpack_fp4_lo4(vw0b), x1a) + dot(unpack_fp4_hi4(vw0b), x1b), e8m0_to_f32(s0[g1]), a0);
                a1 = fma(dot(unpack_fp4_lo4(vw1b), x1a) + dot(unpack_fp4_hi4(vw1b), x1b), e8m0_to_f32(s1[g1]), a1);
            }
        }
        float o0 = simd_sum(a0), o1 = simd_sum(a1);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
        return;
    }

    for (uint b_off = 0u; b_off < cnt; ) {
        uint rem = cnt - b_off;
        if (rem >= 4u)      { moe_mxfp4_w2_2r<4u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 4u; }
        else if (rem == 3u) { moe_mxfp4_w2_2r<3u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 3u; }
        else if (rem == 2u) { moe_mxfp4_w2_2r<2u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 2u; }
        else                { moe_mxfp4_w2_2r<1u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 1u; }
    }
}

// --- 4. NAX Prefill MXFP4 MoE (256-thread execution_simdgroups<8>, K=64, ZERO register spill!) ---

inline void dequant_mxfp4_16_to_bf16(
    device const uchar* w_row, uint k_off, float sc, threadgroup bfloat* dst
) {
    uint2 v = *(device const uint2*)(w_row + (k_off >> 1));
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(unpack_fp4_lo4(v.x) * sc);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(unpack_fp4_hi4(v.x) * sc);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(unpack_fp4_lo4(v.y) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(unpack_fp4_hi4(v.y) * sc);
}

// 64x128x64 MXFP4 W1 + ClampedReLU2(16.0) (N=4096, K=768 -> 12 iters of K=64!)
// Indirect Grid = (N/128 = 32, n_work, 1), TG = (256)
kernel void moe_mxfp4_bucket_w1_relu2_nax(
    device const bfloat* X_lat      [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid              [[buffer(6)]],
    constant MoeBucketParams& p     [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint n0 = tgid.x * 128u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[64];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 3u) {
        uint row_start = n0 + sg * 16u, row_end = min(row_start + 16u, p.N);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w1_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s1_all + es_base + (uint64_t)r * kg;
            if (cnt == 1u)      moe_mxfp4_w1_1r<1u>(X_lat, sorted_s, wr, sr, mid, base, r, p, lane);
            else if (cnt == 2u) moe_mxfp4_w1_1r<2u>(X_lat, sorted_s, wr, sr, mid, base, r, p, lane);
            else                moe_mxfp4_w1_1r<3u>(X_lat, sorted_s, wr, sr, mid, base, r, p, lane);
        }
        return;
    }

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[128][64];
    uint r_idx = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint g_sub = c_off >> 5;        // 0 (cols 0..31) or 1 (cols 32..63)
    uint row_g0 = n0 + r_idx, row_g1 = n0 + r_idx + 64u;
    bool valid_w0 = (row_g0 < p.N), valid_w1 = (row_g1 < p.N);
    uint64_t rw0 = ew_base + (uint64_t)row_g0 * kb, rs0 = es_base + (uint64_t)row_g0 * kg;
    uint64_t rw1 = ew_base + (uint64_t)row_g1 * kb, rs1 = es_base + (uint64_t)row_g1 * kg;
    uint a_tok = (r_idx < cnt) ? (sm_slot[r_idx] / p.top_k) : 0u;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 128>());

    if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<8>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r_idx < 32u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(X_lat + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(X_lat + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16(w1_all + rw0, k + c_off, e8m0_to_f32(s1_all[rs0 + g]), &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16(w1_all + rw1, k + c_off, e8m0_to_f32(s1_all[rs1 + g]), &smW[r_idx + 64u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx + 64u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx + 64u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<8>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r_idx < cnt) {
                uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(X_lat + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(X_lat + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16(w1_all + rw0, k + c_off, e8m0_to_f32(s1_all[rs0 + g]), &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16(w1_all + rw1, k + c_off, e8m0_to_f32(s1_all[rs1 + g]), &smW[r_idx + 64u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx + 64u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx + 64u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    }
}

// 64x64x64 MXFP4 W2 (N=768, K=4096 -> 12 N-tiles, 16 KB TG mem -> 2 TGs/core!)
// Indirect Grid = (N/64 = 12, n_work, 1), TG = (128)
kernel void moe_mxfp4_bucket_w2_nax(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]],
    device const uchar* s2_all      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeBucketParams& p     [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[64];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 3u) {
        uint row_start = n0 + sg * 16u, row_end = min(row_start + 16u, p.N);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w2_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s2_all + es_base + (uint64_t)r * kg;
            if (cnt == 1u)      moe_mxfp4_w2_1r<1u>(mid, sorted_s, wr, sr, out, base, r, p, lane);
            else if (cnt == 2u) moe_mxfp4_w2_1r<2u>(mid, sorted_s, wr, sr, out, base, r, p, lane);
            else                moe_mxfp4_w2_1r<3u>(mid, sorted_s, wr, sr, out, base, r, p, lane);
        }
        return;
    }

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[64][64];
    uint r_sub = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint g_sub = c_off >> 5;
    uint row_g0 = n0 + r_sub, row_g1 = n0 + r_sub + 32u;
    bool valid_w0 = (row_g0 < p.N), valid_w1 = (row_g1 < p.N);
    uint64_t rw0 = ew_base + (uint64_t)row_g0 * kb, rs0 = es_base + (uint64_t)row_g0 * kg;
    uint64_t rw1 = ew_base + (uint64_t)row_g1 * kb, rs1 = es_base + (uint64_t)row_g1 * kg;
    uint a_slot0 = (r_sub < cnt) ? sm_slot[r_sub] : 0u;
    uint a_slot1 = (r_sub + 32u < cnt) ? sm_slot[r_sub + 32u] : 0u;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r_sub < cnt) {
                uint64_t ao = (uint64_t)a_slot0 * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_sub][c_off]      = *(device const ulong2*)(mid + ao);
                *(threadgroup ulong2*)&smA[r_sub][c_off + 8u] = *(device const ulong2*)(mid + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_sub][c_off + 8u] = ulong2(0ull);
            }
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16(w2_all + rw0, k + c_off, e8m0_to_f32(s2_all[rs0 + g]), &smW[r_sub][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16(w2_all + rw1, k + c_off, e8m0_to_f32(s2_all[rs1 + g]), &smW[r_sub + 32u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            {
                uint64_t ao0 = (uint64_t)a_slot0 * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_sub][c_off]      = *(device const ulong2*)(mid + ao0);
                *(threadgroup ulong2*)&smA[r_sub][c_off + 8u] = *(device const ulong2*)(mid + ao0 + 8u);
            }
            if (r_sub + 32u < cnt) {
                uint64_t ao1 = (uint64_t)a_slot1 * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_sub + 32u][c_off]      = *(device const ulong2*)(mid + ao1);
                *(threadgroup ulong2*)&smA[r_sub + 32u][c_off + 8u] = *(device const ulong2*)(mid + ao1 + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_sub + 32u][c_off + 8u] = ulong2(0ull);
            }
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16(w2_all + rw0, k + c_off, e8m0_to_f32(s2_all[rs0 + g]), &smW[r_sub][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16(w2_all + rw1, k + c_off, e8m0_to_f32(s2_all[rs1 + g]), &smW[r_sub + 32u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    }
}

// --- 5. NAX Dense/Sparse MQA FlashAttention for DSA Prefill (16 Q heads, 1 KV head, D=256!) ---
// 1 TG handles 1 query token b (ALL 16 Q heads simultaneously in ONE 16x64 NAX tile!) -> 16x less KV reads!!
// Grid = (B, 1, 1), TG = (128)
struct DsaPrefillNaxParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len; // 0 = dense causal, else 2048
    uint32_t qkv_stride; // 4608
    float    scale;      // 1/16
};

kernel void dsa_sdpa_prefill_nax(
    device bfloat* qkv          [[buffer(0)]], // [B, 4608] (Q is [16, 256] at offset 0!)
    device bfloat* k_cache      [[buffer(1)]], // [max_ctx, 256]
    device bfloat* v_cache      [[buffer(2)]], // [max_ctx, 256]
    device const int32_t* sel   [[buffer(3)]], // [B, 2048]
    device bfloat* out          [[buffer(4)]], // [B, 16, 256]
    constant DsaPrefillNaxParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    bool use_sp = (p.sparse_len > 0u) && (pos + 1u > p.sparse_len);
    uint n_kv = use_sp ? p.sparse_len : (pos + 1u);

    // Cache Q[16][256] ONCE in TG memory (8 KB!), and stage K/V[64][256] in 64-dim chunks?
    // Even better: smQ[16][256] (8 KB) + smKV[32][256] (16 KB) -> 24 KB, 16x32x256 QK + 16x64x32 PV!
    threadgroup bfloat smQ[16][256];
    threadgroup bfloat smKV[32][256];
    threadgroup float  smS[16][32];
    threadgroup float  smM[16];
    threadgroup float  smL[16];

    // Load Q[16][256] ONCE (128 threads * 32 elems = 4096)
    device const bfloat* qb = qkv + (uint64_t)b * p.qkv_stride;
    for (uint i = tid; i < 512u; i += 128u) {
        uint h = i >> 5, c = (i & 31u) << 3;
        ulong2 v = *(device const ulong2*)(qb + (uint64_t)h * 256ull + c);
        *(threadgroup ulong2*)&smQ[h][c] = v;
    }
    if (tid < 16u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Output accumulator: 16 heads * 256 dims = 4096 floats -> 32 floats/thread in registers!
    // Map: 4 simdgroups -> each sg owns 4 heads (h = sg*4 .. sg*4+3), each lane owns 8 dims (d = lane*8)!
    float4 o0[4], o1[4];
    #pragma clang loop unroll(full)
    for (uint hh = 0u; hh < 4u; ++hh) { o0[hh] = float4(0.0f); o1[hh] = float4(0.0f); }

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 256, false, true, false);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline>(&smQ[0][0], extents<int32_t, 256, 16>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 256, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 256, 32>());

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;
    threadgroup int32_t sm_kj[32];

    for (uint k0 = 0u; k0 < n_kv; k0 += 32u) {
        uint kn = min(32u, n_kv - k0);
        if (tid < 32u) {
            int32_t kj = -1;
            if (tid < kn) {
                int32_t raw = use_sp ? sb[k0 + tid] : (int32_t)(k0 + tid);
                if (raw >= 0 && (uint)raw <= pos) kj = raw;
            }
            sm_kj[tid] = kj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load K[32][256] (128 threads -> 32 rows * 256 / 8 = 1024 ulong2s -> 8 per thread)
        for (uint i = tid; i < 1024u; i += 128u) {
            uint r = i >> 5, c = (i & 31u) << 3;
            int32_t kj = sm_kj[r];
            *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0) ? *(device const ulong2*)(k_cache + (uint64_t)kj * 256ull + c) : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 16x32x256 NAX QK^T!
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ, tK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS[row][col] = (sm_kj[col] >= 0) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over 32 keys for each of the 16 heads (16 threads -> 1 thread/head? Better: 4 sg * 4 heads, 32 lanes!)
        float alpha_h[4];
        #pragma clang loop unroll(full)
        for (uint hh = 0u; hh < 4u; ++hh) {
            uint h = sg * 4u + hh;
            float s = smS[h][lane];
            float m_blk = simd_max(s);
            float m_old = smM[h];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
            float w = (s == -INFINITY) ? 0.0f : metal::exp(s - m_new);
            float l_blk = simd_sum(w);
            smS[h][lane] = w;
            alpha_h[hh] = alpha;
            if (lane == 0u) {
                smM[h] = m_new;
                smL[h] = smL[h] * alpha + l_blk;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[32][256] into smKV[32][256]
        for (uint i = tid; i < 1024u; i += 128u) {
            uint r = i >> 5, c = (i & 31u) << 3;
            int32_t kj = sm_kj[r];
            *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0) ? *(device const ulong2*)(v_cache + (uint64_t)kj * 256ull + c) : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate O[4 heads][8 dims] in registers
        uint d0 = lane * 8u;
        #pragma clang loop unroll(full)
        for (uint hh = 0u; hh < 4u; ++hh) {
            o0[hh] *= alpha_h[hh];
            o1[hh] *= alpha_h[hh];
        }
        for (uint r = 0u; r < kn; ++r) {
            if (sm_kj[r] < 0) continue;
            ulong2 vr = *(threadgroup ulong2*)&smKV[r][d0];
            float4 v0 = float4(as_type<bfloat4>(vr.x)), v1 = float4(as_type<bfloat4>(vr.y));
            #pragma clang loop unroll(full)
            for (uint hh = 0u; hh < 4u; ++hh) {
                float w = smS[sg * 4u + hh][r];
                o0[hh] = fma(v0, w, o0[hh]);
                o1[hh] = fma(v1, w, o1[hh]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint d0 = lane * 8u;
    #pragma clang loop unroll(full)
    for (uint hh = 0u; hh < 4u; ++hh) {
        uint h = sg * 4u + hh;
        float inv = (smL[h] > 0.0f) ? (1.0f / smL[h]) : 0.0f;
        device bfloat* dst = out + (uint64_t)b * 4096ull + (uint64_t)h * 256ull + d0;
        *(device bfloat4*)(dst)      = bfloat4(o0[hh] * inv);
        *(device bfloat4*)(dst + 4u) = bfloat4(o1[hh] * inv);
    }
}
