#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r3.metal — Move 37 Round 3 Super-Kernels for NemoChonk-Nano-95B
// ============================================================================

struct GemvR3Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_f32, bit1: clamped_relu2(16.0)
};

// --- 1. Zero-Spill Compile-Time Template BF16 GEMV (M=2..8, TG=128) ---
// Exact same 512-elem 2x K-unroll reduction order as gemv_bf16_b1 -> 100% bit-exact parity!

template <uint NB>
inline void gemv_bf16_r3_2r(
    device const bfloat* X, device const bfloat* W, device uchar* Y_raw,
    constant GemvR3Params& p, uint2 tgid, uint sg, uint lane
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * NB;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;

    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    uint l_col = lane * 16u;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        if (col < p.K) {
            ulong2 u0a = *(device const ulong2*)(w0 + col);
            ulong2 u0b = *(device const ulong2*)(w0 + col + 8u);
            ulong2 u1a = *(device const ulong2*)(w1 + col);
            ulong2 u1b = *(device const ulong2*)(w1 + col + 8u);
            float4 f0a = float4(as_type<bfloat4>(u0a.x)), f0b = float4(as_type<bfloat4>(u0a.y));
            float4 f0c = float4(as_type<bfloat4>(u0b.x)), f0d = float4(as_type<bfloat4>(u0b.y));
            float4 f1a = float4(as_type<bfloat4>(u1a.x)), f1b = float4(as_type<bfloat4>(u1a.y));
            float4 f1c = float4(as_type<bfloat4>(u1b.x)), f1d = float4(as_type<bfloat4>(u1b.y));
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                ulong2 xva = *(device const ulong2*)(xp);
                ulong2 xvb = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xva.x)), x1 = float4(as_type<bfloat4>(xva.y));
                float4 x2 = float4(as_type<bfloat4>(xvb.x)), x3 = float4(as_type<bfloat4>(xvb.y));
                a0[i] += dot(f0a, x0) + dot(f0b, x1) + dot(f0c, x2) + dot(f0d, x3);
                a1[i] += dot(f1a, x0) + dot(f1b, x1) + dot(f1c, x2) + dot(f1d, x3);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)(b0 + i) * p.N;
            if (p.flags & 1u) {
                device float* yf = (device float*)Y_raw + ro;
                yf[r0] = o0;
                if (rb + 1u < p.N) yf[r1] = o1;
            } else {
                if (p.flags & 2u) { o0 = clamped_relu2_f32(o0, 16.0f); o1 = clamped_relu2_f32(o1, 16.0f); }
                device bfloat* yb = (device bfloat*)Y_raw + ro;
                yb[r0] = (bfloat)o0;
                if (rb + 1u < p.N) yb[r1] = (bfloat)o1;
            }
        }
    }
}

// 1-row/sg, TG=256 (8 rows/TG -> shares X in L2 across 8 rows, zero switch, zero spill for M=5..8!)
template <uint NB>
inline void gemv_bf16_r3_1r(
    device const bfloat* X, device const bfloat* W, device uchar* Y_raw,
    constant GemvR3Params& p, uint2 tgid, uint sg, uint lane
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg;
    if (r0 >= p.N) return;
    uint b0 = tgid.y * NB;
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;

    float a0[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a0[i] = 0.0f;

    uint l_col = lane * 16u;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        if (col < p.K) {
            ulong2 u0a = *(device const ulong2*)(w0 + col);
            ulong2 u0b = *(device const ulong2*)(w0 + col + 8u);
            float4 f0a = float4(as_type<bfloat4>(u0a.x)), f0b = float4(as_type<bfloat4>(u0a.y));
            float4 f0c = float4(as_type<bfloat4>(u0b.x)), f0d = float4(as_type<bfloat4>(u0b.y));
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                ulong2 xva = *(device const ulong2*)(xp);
                ulong2 xvb = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xva.x)), x1 = float4(as_type<bfloat4>(xva.y));
                float4 x2 = float4(as_type<bfloat4>(xvb.x)), x3 = float4(as_type<bfloat4>(xvb.y));
                a0[i] += dot(f0a, x0) + dot(f0b, x1) + dot(f0c, x2) + dot(f0d, x3);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)(b0 + i) * p.N;
            if (p.flags & 1u) {
                ((device float*)Y_raw + ro)[r0] = o0;
            } else {
                if (p.flags & 2u) o0 = clamped_relu2_f32(o0, 16.0f);
                ((device bfloat*)Y_raw + ro)[r0] = (bfloat)o0;
            }
        }
    }
}

kernel void gemv_bf16_m2(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_2r<2u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m3(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_2r<3u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m4(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_2r<4u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m5(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r<5u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m6(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r<6u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m7(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r<7u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m8(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r<8u>(X, W, Y, p, tgid, sg, lane); }

// --- 2. Split-K Hardware NAX BF16 GEMM (B=9..32 -> shatters B=12/16 cliff!) ---

struct Bf16SplitKParams {
    int32_t  M, N, K;
    uint32_t split_k;
    uint32_t k_per_split; // multiple of 64
    uint32_t flags;       // bit0: out_is_f32, bit1: clamped_relu2(16.0)
};

template <int BM, int BN, int NSG>
inline void gemm_bf16_nax_splitk_impl(
    device bfloat* A, device bfloat* B, device float* partial,
    constant Bf16SplitKParams& p, uint3 tgid
) {
    uint num_n_tiles = ((uint)p.N + (uint)(BN - 1)) / (uint)BN;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n_tiles) * (uint)BN);
    int32_t m0 = (int32_t)(tgid.y * (uint)BM);
    uint32_t sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;

    int32_t k0 = (int32_t)(sk * p.k_per_split);
    int32_t k_end = min(k0 + (int32_t)p.k_per_split, p.K);
    if (k0 >= k_end) return;

    constexpr auto desc = matmul2d_descriptor(BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA0 = tA.slice(k0, m0);
    auto mB0 = tB.slice(k0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (int32_t kk = k0; kk < k_end; kk += 64) {
        auto mA = tA.slice(kk, m0);
        auto mB = tB.slice(kk, n0);
        op.run(mA, mB, cT);
    }

    uint64_t plane = (uint64_t)sk * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
        if (row < p.M && col < p.N) {
            partial[plane + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
        }
    }
}

// Grid = (ceil(N/64), ceil(M/16), split_k), TG = (128)
kernel void gemm_bf16_nax_splitk_m16(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* partial [[buffer(2)]],
    constant Bf16SplitKParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_splitk_impl<16, 64, 4>(A, B, partial, p, tgid); }

// Grid = (ceil(N/64), ceil(M/32), split_k), TG = (128)
kernel void gemm_bf16_nax_splitk_m32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* partial [[buffer(2)]],
    constant Bf16SplitKParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_splitk_impl<32, 64, 4>(A, B, partial, p, tgid); }

// Direct M=16, N=64 NAX (SK=1, for large N like lm_head N=262144 -> 4096 TGs, zero partial buffer!)
struct Bf16NaxR3Params { int32_t M, N, K; uint32_t flags; };
kernel void gemm_bf16_nax_m16_bn64(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C_raw [[buffer(2)]],
    constant Bf16NaxR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint num_n_tiles = ((uint)p.N + 63u) >> 6;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n_tiles) * 64u);
    int32_t m0 = (int32_t)(tgid.y * 16u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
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

// Fused Split-K Reduction + optional clamped_relu2(16.0) / F32 store
// Grid = (ceil(M*N / 1024)), TG = (256)
kernel void splitk_reduce_bf16(
    device const float* partial [[buffer(0)]],
    device uchar* out_raw       [[buffer(1)]],
    constant Bf16SplitKParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = (uint64_t)p.M * (uint64_t)p.N;
    uint64_t i = (uint64_t)gid * 4ull;
    if (i >= total) return;
    if (i + 4ull <= total) {
        float4 acc = float4(0.0f);
        for (uint sk = 0u; sk < p.split_k; ++sk) {
            acc += *(device const float4*)(partial + (uint64_t)sk * total + i);
        }
        if (p.flags & 1u) {
            *(device float4*)((device float*)out_raw + i) = acc;
        } else {
            if (p.flags & 2u) {
                acc = float4(
                    clamped_relu2_f32(acc.x, 16.0f),
                    clamped_relu2_f32(acc.y, 16.0f),
                    clamped_relu2_f32(acc.z, 16.0f),
                    clamped_relu2_f32(acc.w, 16.0f)
                );
            }
            *(device bfloat4*)((device bfloat*)out_raw + i) = bfloat4(acc);
        }
    } else {
        for (uint64_t j = i; j < total; ++j) {
            float acc = 0.0f;
            for (uint sk = 0u; sk < p.split_k; ++sk) acc += partial[(uint64_t)sk * total + j];
            if (p.flags & 1u) ((device float*)out_raw)[j] = acc;
            else {
                if (p.flags & 2u) acc = clamped_relu2_f32(acc, 16.0f);
                ((device bfloat*)out_raw)[j] = (bfloat)acc;
            }
        }
    }
}

// --- 3. Magic-FP16 Q4 Draft LM-Head Turbo (BK=128, uint4 16B loads -> only 3 K-iters!) ---

inline half4 unpack_q4_lo4_h(uint w) {
    ushort4 u = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}

inline half4 unpack_q4_hi4_h(uint w) {
    ushort4 u = ushort4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu);
    return as_type<half4>(u | ushort4(0x6400u)) - half4(1024.0h);
}

template <uint NB>
inline void gemv_q4_head_r3_impl(
    device const bfloat* X, device const uchar* w0, device const uchar* w1,
    device const bfloat* s0, device const bfloat* b0_p,
    device const bfloat* s1, device const bfloat* b1_p,
    device float* Y, uint r0, uint r1, uint rb, uint sub_g, uint l_col,
    constant GemvR3Params& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    // 32 lanes * 32 weights/lane = 1024 K-elems/iter! (K=3072 -> ONLY 3 iters!)
    for (uint kb = 0u; kb < p.K; kb += 1024u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint4 vw0 = *(device const uint4*)(w0 + (col >> 1));
        uint4 vw1 = *(device const uint4*)(w1 + (col >> 1));
        half4 q0_0 = unpack_q4_lo4_h(vw0.x), q0_1 = unpack_q4_hi4_h(vw0.x);
        half4 q0_2 = unpack_q4_lo4_h(vw0.y), q0_3 = unpack_q4_hi4_h(vw0.y);
        half4 q0_4 = unpack_q4_lo4_h(vw0.z), q0_5 = unpack_q4_hi4_h(vw0.z);
        half4 q0_6 = unpack_q4_lo4_h(vw0.w), q0_7 = unpack_q4_hi4_h(vw0.w);

        half4 q1_0 = unpack_q4_lo4_h(vw1.x), q1_1 = unpack_q4_hi4_h(vw1.x);
        half4 q1_2 = unpack_q4_lo4_h(vw1.y), q1_3 = unpack_q4_hi4_h(vw1.y);
        half4 q1_4 = unpack_q4_lo4_h(vw1.z), q1_5 = unpack_q4_hi4_h(vw1.z);
        half4 q1_6 = unpack_q4_lo4_h(vw1.w), q1_7 = unpack_q4_hi4_h(vw1.w);

        float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
        float sc1 = (float)s1[g], bi1 = (float)b1_p[g];

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            device const bfloat* xb = X + (uint64_t)b * p.K + col;
            ulong4 xa = *(device const ulong4*)(xb);
            ulong4 xb2 = *(device const ulong4*)(xb + 16u);
            half4 x0 = half4(float4(as_type<bfloat4>(xa.x))),  x1 = half4(float4(as_type<bfloat4>(xa.y)));
            half4 x2 = half4(float4(as_type<bfloat4>(xa.z))),  x3 = half4(float4(as_type<bfloat4>(xa.w)));
            half4 x4 = half4(float4(as_type<bfloat4>(xb2.x))), x5 = half4(float4(as_type<bfloat4>(xb2.y)));
            half4 x6 = half4(float4(as_type<bfloat4>(xb2.z))), x7 = half4(float4(as_type<bfloat4>(xb2.w)));

            half4 xsum = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float sx = (float)(xsum.x + xsum.y + xsum.z + xsum.w);
            float d0 = (float)(dot(q0_0, x0) + dot(q0_1, x1) + dot(q0_2, x2) + dot(q0_3, x3)
                             + dot(q0_4, x4) + dot(q0_5, x5) + dot(q0_6, x6) + dot(q0_7, x7));
            float d1 = (float)(dot(q1_0, x0) + dot(q1_1, x1) + dot(q1_2, x2) + dot(q1_3, x3)
                             + dot(q1_4, x4) + dot(q1_5, x5) + dot(q1_6, x6) + dot(q1_7, x7));
            a0[b] = fma(d0, sc0, fma(sx, bi0, a0[b]));
            a1[b] = fma(d1, sc1, fma(sx, bi1, a1[b]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        float o0 = simd_sum(a0[b]), o1 = simd_sum(a1[b]);
        if (lane == 0u) {
            device float* yf = Y + (uint64_t)b * p.N;
            yf[r0] = o0;
            if (rb + 1u < p.N) yf[r1] = o1;
        }
    }
}

kernel void gemv_q4_draft_head_r3(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* Bi  [[buffer(3)]],
    device float* Y          [[buffer(4)]],
    constant GemvR3Params& p [[buffer(5)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint n_grp = p.K >> 6, row_b = p.K >> 1;
    device const uchar* w0 = W + (uint64_t)r0 * row_b, *w1 = W + (uint64_t)r1 * row_b;
    device const bfloat* s0 = S + (uint64_t)r0 * n_grp, *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S + (uint64_t)r1 * n_grp, *b1_p = Bi + (uint64_t)r1 * n_grp;

    uint sub_g = lane >> 1; // 0..15 (16 groups of 64 = 1024 elems!)
    uint l_col = (sub_g << 6) + ((lane & 1u) << 5); // 32 elems/lane!

    switch (min(p.B, 4u)) {
        case 1u: gemv_q4_head_r3_impl<1u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
        case 2u: gemv_q4_head_r3_impl<2u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
        case 3u: gemv_q4_head_r3_impl<3u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
        default: gemv_q4_head_r3_impl<4u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
    }
}

// --- 4. Parallel-Scan Fused 1-TG Router + 512-Expert Buckets (ZERO serial 512-loop!) ---

struct FusedRouterBucketR3Params {
    uint32_t B, E, top_k, n_tiles_w1, n_tiles_w2, tile_m;
    float    routed_scale;
};

kernel void router_topk_and_bucket_512_r3(
    device const float* logits   [[buffer(0)]],
    device const float* bias     [[buffer(1)]],
    device uint32_t* out_ids     [[buffer(2)]],
    device float* out_w          [[buffer(3)]],
    device uint32_t* offsets     [[buffer(4)]],
    device uint32_t* sorted_s    [[buffer(5)]],
    device uint2* work_tiles     [[buffer(6)]],
    device uint32_t* ind_w1      [[buffer(7)]],
    device uint32_t* ind_w2      [[buffer(8)]],
    constant FusedRouterBucketR3Params& p [[buffer(9)]],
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

    // Parallel SIMD prefix sum across 512 experts (2 experts/thread, ZERO serial 512-loop!)
    uint e0 = 2u * tid;
    uint e1 = e0 + 1u;
    uint c0 = atomic_load_explicit(&counts[e0], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&counts[e1], memory_order_relaxed);
    uint t0 = (c0 + p.tile_m - 1u) / p.tile_m;
    uint t1 = (c1 + p.tile_m - 1u) / p.tile_m;

    uint c_pair = c0 + c1;
    uint t_pair = t0 + t1;
    uint off_c_sg = simd_prefix_exclusive_sum(c_pair);
    uint off_t_sg = simd_prefix_exclusive_sum(t_pair);
    if (lane == 31u) {
        sg_tot_c[sg] = off_c_sg + c_pair;
        sg_tot_t[sg] = off_t_sg + t_pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint vc = (lane < 8u) ? sg_tot_c[lane] : 0u;
        uint vt = (lane < 8u) ? sg_tot_t[lane] : 0u;
        uint bc = simd_prefix_exclusive_sum(vc);
        uint bt = simd_prefix_exclusive_sum(vt);
        if (lane < 8u) {
            sg_base_c[lane] = bc;
            sg_base_t[lane] = bt;
        }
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

    uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = out_ids[s];
        if (e < 512u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_s[pos] = s;
        }
    }
}

// Parallel-scan 512-expert bucket builder for large B (prefill!)
struct MoeBucketBuildR3Params {
    uint32_t total_slots;
    uint32_t num_experts;
    uint32_t n_tiles_w1;
    uint32_t n_tiles_w2;
    uint32_t tile_m;
};

kernel void moe_build_buckets_512_r3(
    device const uint32_t* exp_ids [[buffer(0)]],
    device uint32_t* offsets       [[buffer(1)]],
    device uint32_t* sorted_slots  [[buffer(2)]],
    device uint2* work_tiles       [[buffer(3)]],
    device uint32_t* ind_w1        [[buffer(4)]],
    device uint32_t* ind_w2        [[buffer(5)]],
    constant MoeBucketBuildR3Params& p [[buffer(6)]],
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

    uint off0 = sg_base_c[sg] + off_c_sg, off1 = off0 + c0;
    uint w0 = sg_base_t[sg] + off_t_sg, w1 = w0 + t0;
    offsets[e0] = off0; offsets[e1] = off1;
    atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
    atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
    for (uint k = 0u; k < t0; ++k) work_tiles[w0 + k] = uint2(e0, off0 + k * p.tile_m);
    for (uint k = 0u; k < t1; ++k) work_tiles[w1 + k] = uint2(e1, off1 + k * p.tile_m);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 512u) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[dst] = s;
        }
    }
}

// --- 5. Unpack-Once Zero-Spill MXFP4 Verify (cnt=1..8 read weights ONCE!) ---

struct MoeBucketR3Params { uint32_t top_k, N, K; float clamp_scale; };

template <uint NB>
inline void moe_mxfp4_w1_1r_r3(
    device const bfloat* X_lat, device const uint32_t* sorted_s,
    device const uchar* w_row, device const uchar* s_row,
    device bfloat* mid, uint base, uint r, constant MoeBucketR3Params& p, uint lane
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
            acc[i] = fma(dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y))), sc, acc[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(acc[i]);
        if (lane == 0u) mid[(uint64_t)slots[i] * p.N + r] = (bfloat)clamped_relu2_f32(o, p.clamp_scale);
    }
}

template <uint NB>
inline void moe_mxfp4_w2_1r_r3(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* w_row, device const uchar* s_row,
    device bfloat* out, uint base, uint r, constant MoeBucketR3Params& p, uint lane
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
            acc[i] = fma(dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y))), sc, acc[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(acc[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

template <uint NB>
inline void moe_mxfp4_w1_2r_r3(
    device const bfloat* X_lat, device const uint32_t* sorted_s,
    device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
    device bfloat* mid, uint base, uint r0, uint r1, uint rb, constant MoeBucketR3Params& p, uint lane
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

template <uint NB>
inline void moe_mxfp4_w2_2r_r3(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
    device bfloat* out, uint base, uint r0, uint r1, uint rb, constant MoeBucketR3Params& p, uint lane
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

// Indirect Grid = (N/8, n_work, 1), TG = (128): unpack-once for cnt=1..8!
kernel void moe_mxfp4_verify_w1_r3(
    device const bfloat* X_lat      [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid              [[buffer(6)]],
    constant MoeBucketR3Params& p   [[buffer(7)]],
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

    if (cnt <= 4u) {
        if (cnt == 1u)      moe_mxfp4_w1_2r_r3<1u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base, r0, r1, rb, p, lane);
        else if (cnt == 2u) moe_mxfp4_w1_2r_r3<2u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base, r0, r1, rb, p, lane);
        else if (cnt == 3u) moe_mxfp4_w1_2r_r3<3u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base, r0, r1, rb, p, lane);
        else                moe_mxfp4_w1_2r_r3<4u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base, r0, r1, rb, p, lane);
        return;
    }
    for (uint b_off = 0u; b_off < cnt; ) {
        uint rem = cnt - b_off;
        if (rem >= 8u) {
            moe_mxfp4_w1_1r_r3<8u>(X_lat, sorted_s, w0, s0, mid, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w1_1r_r3<8u>(X_lat, sorted_s, w1, s1, mid, base + b_off, r1, p, lane);
            b_off += 8u;
        } else if (rem == 7u) {
            moe_mxfp4_w1_1r_r3<7u>(X_lat, sorted_s, w0, s0, mid, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w1_1r_r3<7u>(X_lat, sorted_s, w1, s1, mid, base + b_off, r1, p, lane);
            b_off += 7u;
        } else if (rem == 6u) {
            moe_mxfp4_w1_1r_r3<6u>(X_lat, sorted_s, w0, s0, mid, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w1_1r_r3<6u>(X_lat, sorted_s, w1, s1, mid, base + b_off, r1, p, lane);
            b_off += 6u;
        } else if (rem == 5u) {
            moe_mxfp4_w1_1r_r3<5u>(X_lat, sorted_s, w0, s0, mid, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w1_1r_r3<5u>(X_lat, sorted_s, w1, s1, mid, base + b_off, r1, p, lane);
            b_off += 5u;
        } else if (rem == 4u) { moe_mxfp4_w1_2r_r3<4u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 4u; }
        else if (rem == 3u)   { moe_mxfp4_w1_2r_r3<3u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 3u; }
        else if (rem == 2u)   { moe_mxfp4_w1_2r_r3<2u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 2u; }
        else                  { moe_mxfp4_w1_2r_r3<1u>(X_lat, sorted_s, w0, w1, s0, s1, mid, base + b_off, r0, r1, rb, p, lane); b_off += 1u; }
    }
}

kernel void moe_mxfp4_verify_w2_r3(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]],
    device const uchar* s2_all      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeBucketR3Params& p   [[buffer(7)]],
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
    if (cnt <= 4u) {
        if (cnt == 2u)      moe_mxfp4_w2_2r_r3<2u>(mid, sorted_s, w0, w1, s0, s1, out, base, r0, r1, rb, p, lane);
        else if (cnt == 3u) moe_mxfp4_w2_2r_r3<3u>(mid, sorted_s, w0, w1, s0, s1, out, base, r0, r1, rb, p, lane);
        else                moe_mxfp4_w2_2r_r3<4u>(mid, sorted_s, w0, w1, s0, s1, out, base, r0, r1, rb, p, lane);
        return;
    }
    for (uint b_off = 0u; b_off < cnt; ) {
        uint rem = cnt - b_off;
        if (rem >= 8u) {
            moe_mxfp4_w2_1r_r3<8u>(mid, sorted_s, w0, s0, out, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w2_1r_r3<8u>(mid, sorted_s, w1, s1, out, base + b_off, r1, p, lane);
            b_off += 8u;
        } else if (rem == 7u) {
            moe_mxfp4_w2_1r_r3<7u>(mid, sorted_s, w0, s0, out, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w2_1r_r3<7u>(mid, sorted_s, w1, s1, out, base + b_off, r1, p, lane);
            b_off += 7u;
        } else if (rem == 6u) {
            moe_mxfp4_w2_1r_r3<6u>(mid, sorted_s, w0, s0, out, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w2_1r_r3<6u>(mid, sorted_s, w1, s1, out, base + b_off, r1, p, lane);
            b_off += 6u;
        } else if (rem == 5u) {
            moe_mxfp4_w2_1r_r3<5u>(mid, sorted_s, w0, s0, out, base + b_off, r0, p, lane);
            if (rb + 1u < p.N) moe_mxfp4_w2_1r_r3<5u>(mid, sorted_s, w1, s1, out, base + b_off, r1, p, lane);
            b_off += 5u;
        } else if (rem == 4u) { moe_mxfp4_w2_2r_r3<4u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 4u; }
        else if (rem == 3u)   { moe_mxfp4_w2_2r_r3<3u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 3u; }
        else if (rem == 2u)   { moe_mxfp4_w2_2r_r3<2u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 2u; }
        else                  { moe_mxfp4_w2_2r_r3<1u>(mid, sorted_s, w0, w1, s0, s1, out, base + b_off, r0, r1, rb, p, lane); b_off += 1u; }
    }
}

// ============================================================================
// EXP 2A: Zero-smA Sorted-Contiguous BM=128 MXFP4 MoE Prefill + NAX PV DSA
// ============================================================================

// Gather [B, K] -> [B*top_k, K] contiguous in sorted expert order (eliminates smA & scatter reads!)
// Grid = (B * top_k, 1, 1), TG = (128) -> K=768 => 768/8 = 96 ulong2s (1 iter/thread!)
struct MoeGatherParams { uint32_t total_slots, top_k, K; };

kernel void moe_gather_sorted_x(
    device const bfloat* X_lat      [[buffer(0)]], // [B, K]
    device const uint32_t* sorted_s [[buffer(1)]], // [total_slots]
    device bfloat* X_sorted         [[buffer(2)]], // [total_slots, K]
    constant MoeGatherParams& p     [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint pos = tgid;
    if (pos >= p.total_slots) return;
    uint tok = sorted_s[pos] / p.top_k;
    device const bfloat* src = X_lat + (uint64_t)tok * p.K;
    device bfloat* dst = X_sorted + (uint64_t)pos * p.K;
    for (uint c = tid * 8u; c < p.K; c += 128u * 8u) {
        *(device ulong2*)(dst + c) = *(device const ulong2*)(src + c);
    }
}

inline void dequant_mxfp4_16_to_bf16_r3(
    device const uchar* w_row, uint k_off, float sc, threadgroup bfloat* dst
) {
    uint2 v = *(device const uint2*)(w_row + (k_off >> 1));
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(unpack_fp4_lo4(v.x) * sc);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(unpack_fp4_hi4(v.x) * sc);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(unpack_fp4_lo4(v.y) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(unpack_fp4_hi4(v.y) * sc);
}

// Zero-smA Sorted-Contiguous BM=128 MXFP4 W1 + ClampedReLU2(16.0)
// TG mem = ONLY smW[128][64] = 16 KB (2x occupancy!) + contiguous device tA + contiguous mid_sorted write!
// Indirect Grid = (N/128 = 32, n_work, 1), TG = (256)
kernel void moe_mxfp4_w1_relu2_nax_sorted(
    device bfloat* X_sorted         [[buffer(0)]], // [total_slots, 768] contiguous!
    device const uint32_t* offsets  [[buffer(1)]], // [513]
    device const uint2* work_tiles  [[buffer(2)]], // [n_work] (e, base)
    device const uchar* w1_all      [[buffer(3)]], // [512, 4096, 384]
    device const uchar* s1_all      [[buffer(4)]], // [512, 4096, 24]
    device bfloat* mid_sorted       [[buffer(5)]], // [total_slots, 4096] contiguous!
    constant MoeBucketR3Params& p   [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(128u, end - base);
    uint n0 = tgid.x * 128u;
    if (n0 >= p.N) return;

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 4u) {
        // Fast register GEMV directly on contiguous X_sorted -> contiguous mid_sorted!
        uint row_start = n0 + sg * 16u, row_end = min(row_start + 16u, p.N);
        uint sub_g = lane >> 2, l_col = (sub_g << 5) + ((lane & 3u) << 3);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w1_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s1_all + es_base + (uint64_t)r * kg;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
                uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
                uint vw = *(device const uint*)(wr + (col >> 1));
                float sc = e8m0_to_f32(sr[g]);
                float4 q0 = unpack_fp4_lo4(vw), q1 = unpack_fp4_hi4(vw);
                for (uint i = 0u; i < cnt; ++i) {
                    ulong2 xv = *(device const ulong2*)(X_sorted + (uint64_t)(base + i) * p.K + col);
                    acc[i] = fma(dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y))), sc, acc[i]);
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                float o = simd_sum(acc[i]);
                if (lane == 0u) mid_sorted[(uint64_t)(base + i) * p.N + r] = (bfloat)clamped_relu2_f32(o, p.clamp_scale);
            }
        }
        return;
    }

    threadgroup bfloat smW[128][64]; // ONLY 16 KB (ZERO smA!)
    uint r_idx = tid >> 2;           // 0..63
    uint c_off = (tid & 3u) << 4;    // 0, 16, 32, 48
    uint g_sub = c_off >> 5;         // 0 or 1
    uint row_g0 = n0 + r_idx, row_g1 = n0 + r_idx + 64u;
    bool valid_w0 = (row_g0 < p.N), valid_w1 = (row_g1 < p.N);
    uint64_t rw0 = ew_base + (uint64_t)row_g0 * kb, rs0 = es_base + (uint64_t)row_g0 * kg;
    uint64_t rw1 = ew_base + (uint64_t)row_g1 * kb, rs1 = es_base + (uint64_t)row_g1 * kg;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 128>());

    if (cnt <= 32u) {
        constexpr auto desc = matmul2d_descriptor(32, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16_r3(w1_all + rw0, k + c_off, e8m0_to_f32(s1_all[rs0 + g]), &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16_r3(w1_all + rw1, k + c_off, e8m0_to_f32(s1_all[rs1 + g]), &smW[r_idx + 64u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx + 64u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx + 64u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0);
            op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else if (cnt <= 64u) {
        constexpr auto desc = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16_r3(w1_all + rw0, k + c_off, e8m0_to_f32(s1_all[rs0 + g]), &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16_r3(w1_all + rw1, k + c_off, e8m0_to_f32(s1_all[rs1 + g]), &smW[r_idx + 64u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx + 64u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx + 64u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0);
            op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else {
        // BM=128 (two 64-row halves sharing the EXACT same dequantized smW[128][64] -> 2x less FP4 dequant & W DRAM!)
        constexpr auto desc = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT0 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        auto cT1 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) { cT0[i] = 0.0f; cT1[i] = 0.0f; }
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16_r3(w1_all + rw0, k + c_off, e8m0_to_f32(s1_all[rs0 + g]), &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16_r3(w1_all + rw1, k + c_off, e8m0_to_f32(s1_all[rs1 + g]), &smW[r_idx + 64u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx + 64u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx + 64u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA_lo = tA_dev.slice((int32_t)k, 0);
            auto mA_hi = tA_dev.slice((int32_t)k, 64);
            op.run(mA_lo, tW, cT0);
            op.run(mA_hi, tW, cT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) {
            auto idx = cT0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (col < p.N) {
                mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT0[i], p.clamp_scale);
                if (rr + 64u < cnt) {
                    mid_sorted[(uint64_t)(base + rr + 64u) * p.N + col] = (bfloat)clamped_relu2_f32(cT1[i], p.clamp_scale);
                }
            }
        }
    }
}

// Zero-smA Sorted-Contiguous BM=128 MXFP4 W2 (N=768, K=4096 -> ONLY 8 KB smW -> 4 TGs/core!!)
// Indirect Grid = (N/64 = 12, n_work, 1), TG = (128)
kernel void moe_mxfp4_w2_nax_sorted(
    device bfloat* mid_sorted       [[buffer(0)]], // [total_slots, 4096] contiguous!
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]],
    device const uchar* s2_all      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]], // [total_slots, 768] scattered to original slot
    constant MoeBucketR3Params& p   [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(128u, end - base);
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[128];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 4u) {
        uint row_start = n0 + sg * 16u, row_end = min(row_start + 16u, p.N);
        uint sub_g = lane >> 2, l_col = (sub_g << 5) + ((lane & 3u) << 3);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* wr = w2_all + ew_base + (uint64_t)r * kb;
            device const uchar* sr = s2_all + es_base + (uint64_t)r * kg;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
                uint col = kb0 + l_col, g = (kb0 >> 5) + sub_g;
                uint vw = *(device const uint*)(wr + (col >> 1));
                float sc = e8m0_to_f32(sr[g]);
                float4 q0 = unpack_fp4_lo4(vw), q1 = unpack_fp4_hi4(vw);
                for (uint i = 0u; i < cnt; ++i) {
                    ulong2 xv = *(device const ulong2*)(mid_sorted + (uint64_t)(base + i) * p.K + col);
                    acc[i] = fma(dot(q0, float4(as_type<bfloat4>(xv.x))) + dot(q1, float4(as_type<bfloat4>(xv.y))), sc, acc[i]);
                }
            }
            for (uint i = 0u; i < cnt; ++i) {
                float o = simd_sum(acc[i]);
                if (lane == 0u) out[(uint64_t)sm_slot[i] * p.N + r] = (bfloat)o;
            }
        }
        return;
    }

    threadgroup bfloat smW[64][64]; // ONLY 8 KB (ZERO smA -> 4 TGs/core!!)
    uint r_sub = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint g_sub = c_off >> 5;
    uint row_g0 = n0 + r_sub, row_g1 = n0 + r_sub + 32u;
    bool valid_w0 = (row_g0 < p.N), valid_w1 = (row_g1 < p.N);
    uint64_t rw0 = ew_base + (uint64_t)row_g0 * kb, rs0 = es_base + (uint64_t)row_g0 * kg;
    uint64_t rw1 = ew_base + (uint64_t)row_g1 * kb, rs1 = es_base + (uint64_t)row_g1 * kg;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    if (cnt <= 32u) {
        constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16_r3(w2_all + rw0, k + c_off, e8m0_to_f32(s2_all[rs0 + g]), &smW[r_sub][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16_r3(w2_all + rw1, k + c_off, e8m0_to_f32(s2_all[rs1 + g]), &smW[r_sub + 32u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0);
            op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else if (cnt <= 64u) {
        constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16_r3(w2_all + rw0, k + c_off, e8m0_to_f32(s2_all[rs0 + g]), &smW[r_sub][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16_r3(w2_all + rw1, k + c_off, e8m0_to_f32(s2_all[rs1 + g]), &smW[r_sub + 32u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0);
            op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT0 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        auto cT1 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) { cT0[i] = 0.0f; cT1[i] = 0.0f; }
        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = (k >> 5) + g_sub;
            if (valid_w0) dequant_mxfp4_16_to_bf16_r3(w2_all + rw0, k + c_off, e8m0_to_f32(s2_all[rs0 + g]), &smW[r_sub][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull); }
            if (valid_w1) dequant_mxfp4_16_to_bf16_r3(w2_all + rw1, k + c_off, e8m0_to_f32(s2_all[rs1 + g]), &smW[r_sub + 32u][c_off]);
            else { *(threadgroup ulong2*)&smW[r_sub + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA_lo = tA_dev.slice((int32_t)k, 0);
            auto mA_hi = tA_dev.slice((int32_t)k, 64);
            op.run(mA_lo, tW, cT0);
            op.run(mA_hi, tW, cT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) {
            auto idx = cT0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (col < p.N) {
                out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT0[i];
                if (rr + 64u < cnt) out[(uint64_t)sm_slot[rr + 64u] * p.N + col] = (bfloat)cT1[i];
            }
        }
    }
}

// --- Full-NAX DSA FlashPrefill (NAX for BOTH QK^T AND PV -> 16x less KV reads & hardware NAX PV!) ---
// Grid = (B, 1, 1), TG = (128)
struct DsaPrefillR3Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    uint32_t qkv_stride;
    float    scale;
};

kernel void dsa_sdpa_prefill_nax_r3(
    device bfloat* qkv          [[buffer(0)]], // [B, 4608]
    device bfloat* k_cache      [[buffer(1)]], // [max_ctx, 256]
    device bfloat* v_cache      [[buffer(2)]], // [max_ctx, 256]
    device const int32_t* sel   [[buffer(3)]], // [B, 2048]
    device bfloat* out          [[buffer(4)]], // [B, 16, 256]
    constant DsaPrefillR3Params& p [[buffer(5)]],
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

    threadgroup bfloat smQ[16][256];   // 8 KB
    threadgroup bfloat smKV[32][256];  // 16 KB
    threadgroup float  smS[16][32];    // 2 KB
    threadgroup bfloat smP[16][32];    // 1 KB
    // Total TG mem WITHOUT smO = 8 + 16 + 2 + 1 = 27 KB (< 32 KB!)
    threadgroup float  smM[16];
    threadgroup float  smL[16];
    threadgroup float  smAlpha[16];
    threadgroup int32_t sm_kj[32];

    device const bfloat* qb = qkv + (uint64_t)b * p.qkv_stride;
    for (uint i = tid; i < 512u; i += 128u) {
        uint h = i >> 5, c = (i & 31u) << 3;
        *(threadgroup ulong2*)&smQ[h][c] = *(device const ulong2*)(qb + (uint64_t)h * 256ull + c);
    }
    if (tid < 16u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 256, false, true, false);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline>(&smQ[0][0], extents<int32_t, 256, 16>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 256, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 256, 32>());

    // PV via Hardware NAX: P[16, 32] @ V[32, 256] -> O[16, 256]!
    constexpr auto desc_pv = matmul2d_descriptor(16, 256, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smP[0][0], extents<int32_t, 32, 16>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 256, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 256, 32>());

    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;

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

        for (uint i = tid; i < 1024u; i += 128u) {
            uint r = i >> 5, c = (i & 31u) << 3;
            int32_t kj = sm_kj[r];
            *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0) ? *(device const ulong2*)(k_cache + (uint64_t)kj * 256ull + c) : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
            smP[h][lane] = (bfloat)w;
            if (lane == 0u) {
                smM[h] = m_new;
                smL[h] = smL[h] * alpha + l_blk;
                smAlpha[h] = alpha;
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

        // Rescale cO by smAlpha[row] + accumulate Hardware NAX P @ V!
        auto cPV = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        op_pv.run(tP, tV, cPV);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint row = (uint)idx[1];
            cO[i] = fma(cO[i], smAlpha[row], cPV[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
        auto idx = cO.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        float inv = (smL[row] > 0.0f) ? (1.0f / smL[row]) : 0.0f;
        out[(uint64_t)b * 4096ull + (uint64_t)row * 256ull + col] = (bfloat)(cO[i] * inv);
    }
}

// ============================================================================
// WAVE 3A: NAX 32x64 Lightning Indexer + GPU Exact Top-Candidates + Top-4 Conf
//          + Zero-Spill Bit-Exact B=9..16 BF16 GEMV
// ============================================================================

// --- 1. Hardware NAX 32x64x128 Lightning Indexer Score (32x fewer idx_k_cache reads!) ---
// Grid = (ceil(total_len / 64), ceil(B / 32), 1), TG = (128 = 4 sg)
// TG mem = smQ[32][128] (8 KB) + smAcc[32][64] (8 KB) = 16 KB (2x occupancy, ZERO smK!)
struct IdxScoreNaxParams { uint32_t B, start_pos, total_len, _pad; };

kernel void dsa_indexer_score_nax(
    device const bfloat* q_idx   [[buffer(0)]], // [B, 4, 128]
    device bfloat* k_cache       [[buffer(1)]], // [total_len, 128]
    device const float* w_idx    [[buffer(2)]], // [B, 4]
    device float* scores         [[buffer(3)]], // [B, total_len]
    constant IdxScoreNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint j0 = tgid.x * 64u;
    uint b0 = tgid.y * 32u;
    if (b0 >= p.B || j0 >= p.total_len) return;
    uint bm = min(32u, p.B - b0);
    uint kn = min(64u, p.total_len - j0);
    uint max_pos = p.start_pos + b0 + bm - 1u;

    // Fast causal skip: entire 32x64 tile is above diagonal!
    if (j0 > max_pos) {
        for (uint i = tid; i < bm * kn; i += 128u) {
            uint r = i / kn, c = i - r * kn;
            scores[(uint64_t)(b0 + r) * p.total_len + (j0 + c)] = -INFINITY;
        }
        return;
    }

    threadgroup bfloat smQ[32][128];   // 8 KB
    threadgroup float  smAcc[32][64];  // 8 KB -> total 16 KB!

    for (uint i = tid; i < 32u * 64u; i += 128u) {
        smAcc[i >> 6][i & 63u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smQ[0][0], extents<int32_t, 128, 32>());
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        k_cache + (uint64_t)j0 * 128ull, dextents<int32_t, 2>(128, (int32_t)kn));
    auto mK = tK.slice(0, 0);

    for (uint h = 0u; h < 4u; ++h) {
        // Load Q[b0..b0+bm-1, h, 0..127] into smQ[32][128] (128 threads * 4 ulong2 = 32*128 bf16)
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, c = (i & 15u) << 3;
            if (r < bm) {
                *(threadgroup ulong2*)(&smQ[r][c]) = *(device const ulong2*)(q_idx + (uint64_t)(b0 + r) * 512ull + (uint64_t)h * 128ull + c);
            } else {
                *(threadgroup ulong2*)(&smQ[r][c]) = ulong2(0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = op.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op.run(tQ, mK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            if (row < bm && col < kn) {
                float wh = w_idx[(uint64_t)(b0 + row) * 4ull + h];
                smAcc[row][col] = fma(wh, max(0.0f, cS[i]), smAcc[row][col]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < bm * kn; i += 128u) {
        uint r = i / kn, c = i - r * kn;
        uint pos = p.start_pos + b0 + r;
        uint key = j0 + c;
        scores[(uint64_t)(b0 + r) * p.total_len + key] = (key <= pos) ? smAcc[r][c] : -INFINITY;
    }
}

// --- 2. Exact GPU Candidate Extraction for Lossless T>0 Sampling (eliminates 262K CPU scan!) ---
// Uses existing argmax_f32_stage1 blk_val to find exact row max_l, then extracts ALL tokens
// with logits[v] >= max_l - margin into a compact [B, MAX_CAND=512] list (with exact overflow flag!).

struct FilterCandParams {
    uint32_t B;
    uint32_t V;
    uint32_t n_blocks; // 256
    uint32_t max_cand; // 512
    float    margin;   // min(18.0, -log(min_p)) * T
};

// Stage 2a: compute exact row max_l[b] from argmax_f32_stage1 blk_val AND zero cand_cnt[b]!
// Grid = (B), TG = (256)
kernel void filter_cand_max(
    device const float* blk_val [[buffer(0)]],
    device float* row_max       [[buffer(1)]],
    device uint32_t* cand_cnt   [[buffer(2)]],
    constant FilterCandParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float v = (tid < p.n_blocks) ? blk_val[(uint64_t)b * p.n_blocks + tid] : -INFINITY;
    float sm = simd_max(v);
    threadgroup float sv[8];
    if (lane == 0u) sv[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float lv = (lane < 8u) ? sv[lane] : -INFINITY;
        float gm = simd_max(lv);
        if (lane == 0u) {
            row_max[b] = gm;
            cand_cnt[b] = 0u;
        }
    }
}

// Stage 2b: scan V=262144 in parallel across 128 TGs/row -> append ALL tokens >= max_l - margin!
// Grid = (128, B), TG = (256)
kernel void filter_cand_extract(
    device const float* logits      [[buffer(0)]],
    device const float* row_max     [[buffer(1)]],
    device atomic_uint* cand_cnt    [[buffer(2)]],
    device float* out_val           [[buffer(3)]], // [B, max_cand]
    device int32_t* out_idx         [[buffer(4)]], // [B, max_cand]
    constant FilterCandParams& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint blk = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    float thresh = row_max[b] - p.margin;
    device const float* row = logits + (uint64_t)b * p.V;
    uint chunk = (p.V + 127u) >> 7;
    uint start = blk * chunk, end = min(start + chunk, p.V);
    uint64_t base = (uint64_t)b * p.max_cand;

    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v >= thresh) {
            uint pos = atomic_fetch_add_explicit(&cand_cnt[b], 1u, memory_order_relaxed);
            if (pos < p.max_cand) {
                out_val[base + pos] = v;
                out_idx[base + pos] = (int32_t)i;
            }
        }
    }
}

// --- 3. Exact Top-4 + Softmax Confidence (p1..p4) in 2-Stage GPU Reduction (~0.04 ms!) ---
struct Top4ConfOut {
    int32_t id[4];
    float   p[4];
};

struct Top4Blk {
    float   m[4];
    int32_t id[4];
    float   sum_exp;
    float   _pad;
};

inline void top4_insert(thread float m[4], thread int32_t id[4], float v, int32_t idx) {
    if (v > m[0] || (v == m[0] && idx < id[0])) {
        m[3] = m[2]; id[3] = id[2]; m[2] = m[1]; id[2] = id[1]; m[1] = m[0]; id[1] = id[0];
        m[0] = v; id[0] = idx;
    } else if (v > m[1] || (v == m[1] && idx < id[1])) {
        m[3] = m[2]; id[3] = id[2]; m[2] = m[1]; id[2] = id[1];
        m[1] = v; id[1] = idx;
    } else if (v > m[2] || (v == m[2] && idx < id[2])) {
        m[3] = m[2]; id[3] = id[2];
        m[2] = v; id[2] = idx;
    } else if (v > m[3] || (v == m[3] && idx < id[3])) {
        m[3] = v; id[3] = idx;
    }
}

struct Top4Params { uint32_t B, V, n_blocks; };

kernel void top4_conf_f32_stage1(
    device const float* logits [[buffer(0)]],
    device Top4Blk* blk_out    [[buffer(1)]],
    constant Top4Params& p     [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint blk = tgid.x, b = tgid.y;
    if (b >= p.B || blk >= p.n_blocks) return;
    device const float* row = logits + (uint64_t)b * p.V;
    uint chunk = (p.V + p.n_blocks - 1u) / p.n_blocks;
    uint start = blk * chunk, end = min(start + chunk, p.V);

    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t id[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    for (uint i = start + tid; i < end; i += 256u) {
        top4_insert(m, id, row[i], (int32_t)i);
    }

    // Extract simdgroup top-4 by 4 sequential simd_max/simd_min passes
    float sm[4];
    int32_t si[4];
    for (uint k = 0u; k < 4u; ++k) {
        float best_v = simd_max(m[0]);
        int32_t best_i = simd_min((m[0] == best_v) ? id[0] : 0x7fffffff);
        sm[k] = best_v;
        si[k] = best_i;
        if (id[0] == best_i) {
            m[0] = m[1]; id[0] = id[1];
            m[1] = m[2]; id[1] = id[2];
            m[2] = m[3]; id[2] = id[3];
            m[3] = -INFINITY; id[3] = 0x7fffffff;
        }
    }

    threadgroup float tm[8][4];
    threadgroup int32_t ti[8][4];
    threadgroup float tsum[8];
    if (lane == 0u) {
        for (uint k = 0u; k < 4u; ++k) { tm[sg][k] = sm[k]; ti[sg][k] = si[k]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t gi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
        for (uint s = 0u; s < 8u; ++s) {
            for (uint k = 0u; k < 4u; ++k) top4_insert(gm, gi, tm[s][k], ti[s][k]);
        }
        for (uint k = 0u; k < 4u; ++k) { tm[0][k] = gm[k]; ti[0][k] = gi[k]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bm1 = tm[0][0];

    float lsum = 0.0f;
    for (uint i = start + tid; i < end; i += 256u) lsum += metal::exp(row[i] - bm1);
    float bsum = block_sum<256>(lsum, tsum, lane, sg);
    if (tid == 0u) {
        Top4Blk out_b;
        for (uint k = 0u; k < 4u; ++k) { out_b.m[k] = tm[0][k]; out_b.id[k] = ti[0][k]; }
        out_b.sum_exp = bsum;
        out_b._pad = 0.0f;
        blk_out[(uint64_t)b * p.n_blocks + blk] = out_b;
    }
}

kernel void top4_conf_f32_stage2(
    device const Top4Blk* blk_in [[buffer(0)]],
    device Top4ConfOut* out_conf [[buffer(1)]],
    constant Top4Params& p       [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    Top4Blk bk;
    if (tid < p.n_blocks) bk = blk_in[(uint64_t)b * p.n_blocks + tid];
    else {
        for (uint k = 0u; k < 4u; ++k) { bk.m[k] = -INFINITY; bk.id[k] = 0x7fffffff; }
        bk.sum_exp = 0.0f;
    }

    float m[4]; int32_t id[4];
    for (uint k = 0u; k < 4u; ++k) { m[k] = bk.m[k]; id[k] = bk.id[k]; }

    float sm[4]; int32_t si[4];
    for (uint k = 0u; k < 4u; ++k) {
        float best_v = simd_max(m[0]);
        int32_t best_i = simd_min((m[0] == best_v) ? id[0] : 0x7fffffff);
        sm[k] = best_v; si[k] = best_i;
        if (id[0] == best_i) {
            m[0] = m[1]; id[0] = id[1]; m[1] = m[2]; id[1] = id[2];
            m[2] = m[3]; id[2] = id[3]; m[3] = -INFINITY; id[3] = 0x7fffffff;
        }
    }
    threadgroup float tm[8][4];
    threadgroup int32_t ti[8][4];
    threadgroup float tsum[8];
    if (lane == 0u) {
        for (uint k = 0u; k < 4u; ++k) { tm[sg][k] = sm[k]; ti[sg][k] = si[k]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t gi[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
        for (uint s = 0u; s < 8u; ++s) {
            for (uint k = 0u; k < 4u; ++k) top4_insert(gm, gi, tm[s][k], ti[s][k]);
        }
        for (uint k = 0u; k < 4u; ++k) { tm[0][k] = gm[k]; ti[0][k] = gi[k]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm1 = tm[0][0];
    float scaled = (tid < p.n_blocks && bk.sum_exp > 0.0f) ? (bk.sum_exp * metal::exp(bk.m[0] - gm1)) : 0.0f;
    float gsum = block_sum<256>(scaled, tsum, lane, sg);
    if (tid == 0u) {
        Top4ConfOut res;
        float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            res.id[k] = ti[0][k];
            res.p[k]  = (k == 0u) ? inv : (metal::exp(tm[0][k] - gm1) * inv);
        }
        out_conf[b] = res;
    }
}

// --- 4. Zero-Spill Bit-Exact BF16 GEMV for B=9..16 (reads W ONCE, bit-exact with B=1!) ---
// 1 row/sg, TG=128 (4 rows/TG -> 2x more TGs & half reg pressure/TG!), exact 512-elem 2x K-unroll!
template <uint NB>
inline void gemv_bf16_r3_1r_tg128(
    device const bfloat* X, device const bfloat* W, device uchar* Y_raw,
    constant GemvR3Params& p, uint2 tgid, uint sg, uint lane
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (r0 >= p.N) return;
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;

    float a0[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a0[i] = 0.0f;

    uint l_col = lane * 16u;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        if (col < p.K) {
            ulong2 u0a = *(device const ulong2*)(w0 + col);
            ulong2 u0b = *(device const ulong2*)(w0 + col + 8u);
            float4 f0a = float4(as_type<bfloat4>(u0a.x)), f0b = float4(as_type<bfloat4>(u0a.y));
            float4 f0c = float4(as_type<bfloat4>(u0b.x)), f0d = float4(as_type<bfloat4>(u0b.y));
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)i * p.K + col;
                ulong2 xva = *(device const ulong2*)(xp);
                ulong2 xvb = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xva.x)), x1 = float4(as_type<bfloat4>(xva.y));
                float4 x2 = float4(as_type<bfloat4>(xvb.x)), x3 = float4(as_type<bfloat4>(xvb.y));
                a0[i] += dot(f0a, x0) + dot(f0b, x1) + dot(f0c, x2) + dot(f0d, x3);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)i * p.N;
            if (p.flags & 1u) {
                ((device float*)Y_raw + ro)[r0] = o0;
            } else {
                if (p.flags & 2u) o0 = clamped_relu2_f32(o0, 16.0f);
                ((device bfloat*)Y_raw + ro)[r0] = (bfloat)o0;
            }
        }
    }
}

kernel void gemv_bf16_m9 (device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<9u >(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m10(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<10u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m11(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<11u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m12(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<12u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m13(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<13u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m14(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<14u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m15(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<15u>(X, W, Y, p, tgid, sg, lane); }
kernel void gemv_bf16_m16(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device uchar* Y [[buffer(2)]], constant GemvR3Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { gemv_bf16_r3_1r_tg128<16u>(X, W, Y, p, tgid, sg, lane); }

// ============================================================================
// WAVE 4B: Split-KV Full-NAX DSA FlashPrefill (saturates 80 cores for B=16..63 warm cache!)
// ============================================================================

struct DsaSplitKvParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    uint32_t qkv_stride;
    float    scale;
    uint32_t num_splits; // e.g. 4
};

// Stage 1: Grid = (B, num_splits, 1), TG = (128) -> writes partial [B, num_splits, 16, 256] O + [B, num_splits, 16] M, L
kernel void dsa_sdpa_prefill_nax_splitkv(
    device bfloat* qkv          [[buffer(0)]],
    device bfloat* k_cache      [[buffer(1)]],
    device bfloat* v_cache      [[buffer(2)]],
    device const int32_t* sel   [[buffer(3)]],
    device float* part_o        [[buffer(4)]], // [B, num_splits, 16, 256]
    device float* part_m        [[buffer(5)]], // [B, num_splits, 16]
    device float* part_l        [[buffer(6)]], // [B, num_splits, 16]
    constant DsaSplitKvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.x, sp_id = tgid.y;
    if (b >= p.B || sp_id >= p.num_splits) return;
    uint pos = p.start_pos + b;
    bool use_sp = (p.sparse_len > 0u) && (pos + 1u > p.sparse_len);
    uint n_kv = use_sp ? p.sparse_len : (pos + 1u);

    uint total_blks = (n_kv + 31u) >> 5;
    uint blk_per_sp = (total_blks + p.num_splits - 1u) / p.num_splits;
    uint b_start = sp_id * blk_per_sp;
    uint b_end   = min(b_start + blk_per_sp, total_blks);

    uint64_t ml_base = ((uint64_t)b * p.num_splits + sp_id) * 16ull;
    uint64_t o_base  = ml_base * 256ull;
    if (b_start >= b_end) {
        if (tid < 16u) { part_m[ml_base + tid] = -INFINITY; part_l[ml_base + tid] = 0.0f; }
        return;
    }

    threadgroup bfloat smQ[16][256];
    threadgroup bfloat smKV[32][256];
    threadgroup float  smS[16][32];
    threadgroup bfloat smP[16][32];
    threadgroup float  smM[16];
    threadgroup float  smL[16];
    threadgroup float  smAlpha[16];
    threadgroup int32_t sm_kj[32];

    device const bfloat* qb = qkv + (uint64_t)b * p.qkv_stride;
    for (uint i = tid; i < 512u; i += 128u) {
        uint h = i >> 5, c = (i & 31u) << 3;
        *(threadgroup ulong2*)&smQ[h][c] = *(device const ulong2*)(qb + (uint64_t)h * 256ull + c);
    }
    if (tid < 16u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 256, false, true, false);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 256, 16>, tensor_inline>(&smQ[0][0], extents<int32_t, 256, 16>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 256, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 256, 32>());

    constexpr auto desc_pv = matmul2d_descriptor(16, 256, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smP[0][0], extents<int32_t, 32, 16>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 256, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 256, 32>());

    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;

    for (uint bi = b_start; bi < b_end; ++bi) {
        uint k0 = bi * 32u;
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

        for (uint i = tid; i < 1024u; i += 128u) {
            uint r = i >> 5, c = (i & 31u) << 3;
            int32_t kj = sm_kj[r];
            *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0) ? *(device const ulong2*)(k_cache + (uint64_t)kj * 256ull + c) : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
            smP[h][lane] = (bfloat)w;
            if (lane == 0u) {
                smM[h] = m_new;
                smL[h] = smL[h] * alpha + l_blk;
                smAlpha[h] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 1024u; i += 128u) {
            uint r = i >> 5, c = (i & 31u) << 3;
            int32_t kj = sm_kj[r];
            *(threadgroup ulong2*)&smKV[r][c] = (kj >= 0) ? *(device const ulong2*)(v_cache + (uint64_t)kj * 256ull + c) : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cPV = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        op_pv.run(tP, tV, cPV);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint row = (uint)idx[1];
            cO[i] = fma(cO[i], smAlpha[row], cPV[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 16u) {
        part_m[ml_base + tid] = smM[tid];
        part_l[ml_base + tid] = smL[tid];
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
        auto idx = cO.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        part_o[o_base + (uint64_t)row * 256ull + col] = cO[i];
    }
}

// Stage 2: Merge num_splits LSE -> [B, 16, 256] BF16 (Grid = (16, B, 1), TG = (256))
kernel void dsa_sdpa_splitkv_merge(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device bfloat* out         [[buffer(3)]],
    constant DsaSplitKvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= 16u || b >= p.B) return;
    float gm = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float m = part_m[((uint64_t)b * p.num_splits + s) * 16ull + h];
        if (m > gm) gm = m;
    }
    float gl = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        uint64_t ml = ((uint64_t)b * p.num_splits + s) * 16ull + h;
        float l = part_l[ml];
        if (l > 0.0f) {
            float e = metal::exp(part_m[ml] - gm);
            gl += l * e;
            acc = fma(part_o[ml * 256ull + tid], e, acc);
        }
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out[(uint64_t)b * 4096ull + (uint64_t)h * 256ull + tid] = (bfloat)(acc * inv);
}
