#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r7.metal — NemoChonk Move 37 Round 7 M5 Ultra Super-Kernels
//   1. Move 37 Exact Chunkwise WY-Parallel NAX GDP Prefill (C=16, M=3C=48):
//      - gdp_wy48_prep_r7:     100% parallel across (n_chunks x 24 heads) TGs,
//                              NAX M_kk & M_qk, zero-barrier 48-col T=(I+A)^-1,
//                              NAX W_c & U_c, ZERO extra RSS (aliased u_pool!).
//      - gdp_wy48_scan_nax_r7: 4-SG all-NAX register-resident FP32 state scan
//                              (12.25 KiB TG mem, 2 barriers / 16 tokens, 16x
//                              shorter serial chain + in-pass prefix snapshot!).
//   2. Move 37 Count-Split Double-Buffered BM=16 MXFP4 NAX MoE (B=2..128):
//      - moe_rtr_bkt_split_r7: 1-TG fused Router Top-10 + 512E Count-Split.
//      - moe_mxfp4_nax16_db_w1 / w2: 2-SG 17.0 KiB Ws[2][64*68] BM=16 BN=64
//                              BK=64 MXFP4 NAX running CONCURRENTLY with
//                              zero-barrier 2-row GEMV (ver_w1/w2_r3)!
// ============================================================================

inline short2 r7_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline void r7_dequant_mxfp4_32_bf4(uint4 v, uchar sc_u8, threadgroup bfloat4* dst) {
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

template <typename P>
inline void r7_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r7_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. Move 37 Exact Chunkwise WY-Parallel NAX GDP Prefill (C = 16, M = 48)
// ============================================================================
struct GdpWy48Params {
    uint32_t B;
    uint32_t H;          // 24
    uint32_t DK;         // 128
    uint32_t DV;         // 64
    uint32_t cur_slot;
    uint32_t ring_slots;
    uint32_t snap_tok;   // 0 or multiple of 16
    uint32_t snap_slot;  // RING_SLOTS - 1
    uint32_t n_chunks;   // (B + 15) / 16
    float    q_scale;    // 1 / sqrt(128)
};

// Grid = (n_chunks, H=24, 1), TG = (128 = 4 SGs)
// Outputs per (chunk c, head h) where idx = c * H + h:
//   W_out:    [n_chunks * H, 48, 128] BF16
//   U_out:    [n_chunks * H, 48, 64]  BF16
//   Kend_out: [n_chunks * H, 48, 128] BF16
//   Qdec_out: [n_chunks * H, 16, 128] BF16
//   Mqk_out:  [n_chunks * H, 16, 48]  BF16
//   Gend_out: [n_chunks * H]          FP32
[[max_total_threads_per_threadgroup(128)]]
kernel void gdp_wy48_prep_r7(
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
    constant GdpWy48Params& p     [[buffer(10)]],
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

    // 13.0 + 9.0 + 4.3 + 0.3 = 26.6 KiB TG memory (ZERO spill!)
    threadgroup bfloat smK[48][136]; // [48, 128] normalized K_hat (reused for K_scaled & V_scaled!)
    threadgroup bfloat smQ[16][136]; // [16, 128] normalized Q_hat (reused for T_bf[48, 48]? No, smT is 9 KiB!)
    threadgroup float  smT[48][48];  // lower(i>j) = A[i,j], upper(j<i) = T[i,j] -> then full BF16 T in smTbf
    threadgroup float  smG[16];      // cumulative log-decay G_cum[r] <= 0
    threadgroup float  smBeta[48];   // beta[3*r + j]

    const uint64_t QKV_STRIDE = 16896ull;
    const uint64_t DB_STRIDE  = 96ull;
    const uint64_t q_h_off    = (uint64_t)h * 128ull;
    const uint64_t k_h_off    = 3072ull + (uint64_t)h * 384ull;
    const uint64_t v_h_off    = 12288ull + (uint64_t)h * 192ull;

    // 1. Load & L2-normalize K[48, 128] + Q[16, 128] + compute G_cum[16] & Beta[48]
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
        float g_cum = simd_prefix_inclusive_sum(lg);
        if (lane < 16u) smG[lane] = g_cum;
        if (lane == L - 1u) Gend_out[ch_idx] = metal::exp(g_cum);
    }

    // 4 SGs normalize 48 K-rows (12 rows/SG) and 16 Q-rows (4 rows/SG) using exact FP32 simd_sum!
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

    // 2. Write Kend_out[48, 128] & Qdec_out[16, 128] AND compute NAX A = stril(K @ K^T) & M_qk = Q @ K^T!
    const float g_end = smG[L - 1u];
    device bfloat* kend_base = Kend_out + ch_idx * (48ull * 128ull);
    device bfloat* qdec_base = Qdec_out + ch_idx * (16ull * 128ull);
    for (uint s = sg; s < 48u; s += 4u) {
        const uint r = s / 3u;
        const float sc = (r < L) ? metal::exp(g_end - smG[r]) : 0.0f;
        const float4 kv = float4(*(threadgroup const bfloat4*)(&smK[s][lane * 4u]));
        *(device bfloat4*)(kend_base + (uint64_t)s * 128ull + lane * 4u) = bfloat4(kv * sc);
    }
    for (uint r = sg; r < 16u; r += 4u) {
        const float sc = (r < L) ? metal::exp(smG[r]) : 0.0f;
        const float4 qv = float4(*(threadgroup const bfloat4*)(&smQ[r][lane * 4u]));
        *(device bfloat4*)(qdec_base + (uint64_t)r * 128ull + lane * 4u) = bfloat4(qv * sc);
    }

    const short2 home = r7_frag_home(lane);
    constexpr auto nt_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nt_desc, execution_simdgroup> nt_op;
    auto pa = nt_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = nt_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = nt_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();

    // Compute 6 lower-block tiles of K @ K^T (M=48 -> 3x16, N=48 -> {0..31, 32..47}) + 2 tiles of Q @ K^T = 8 tiles across 4 SGs (2 tiles/SG!)
    // Tile mapping (ti = 0..7):
    //   0: K[0..15]  @ K[0..31]^T   (col 0..31)
    //   1: K[16..31] @ K[0..31]^T   (col 0..31)
    //   2: K[32..47] @ K[0..31]^T   (col 0..31)
    //   3: K[32..47] @ K[32..47]^T  (col 32..47 -> load K[32..47] into tn=0, mask col<16)
    //   4: Q[0..15]  @ K[0..31]^T   (Mqk col 0..31)
    //   5: Q[0..15]  @ K[32..47]^T  (Mqk col 32..47)
    // Note: tile (1, 1) K[16..31] @ K[16..31]^T is ALREADY covered by tile 1 (cols 16..31)!
    // So ONLY 6 tiles TOTAL!
    for (uint ti = sg; ti < 6u; ti += 4u) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

        const bool is_q = (ti >= 4u);
        const uint row_base = (ti == 0u || is_q) ? 0u : ((ti == 1u) ? 16u : 32u);
        const uint col_base = (ti == 3u || ti == 5u) ? 32u : 0u;

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 128; kk += 16) {
            const bfloat4 a0 = is_q
                ? *(threadgroup const bfloat4*)(&smQ[home.y][kk + home.x])
                : *(threadgroup const bfloat4*)(&smK[row_base + (uint)home.y][kk + home.x]);
            const bfloat4 a1 = is_q
                ? *(threadgroup const bfloat4*)(&smQ[home.y + 8][kk + home.x])
                : *(threadgroup const bfloat4*)(&smK[row_base + (uint)home.y + 8u][kk + home.x]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) { pa[j] = a0[j]; pa[4 + j] = a1[j]; }

            if (col_base == 0u) {
                r7_load_b_tg(pb, &smK[0][0], 136, 0, kk, home);
            } else {
                // Only rows 32..47 exist; rows 16..31 of B are 0
                const bfloat4 b0 = *(threadgroup const bfloat4*)(&smK[32 + home.y][kk + home.x]);
                const bfloat4 b1 = *(threadgroup const bfloat4*)(&smK[32 + home.y + 8][kk + home.x]);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pb[j] = b0[j]; pb[4 + j] = b1[j];
                    pb[8 + j] = 0.0bf; pb[12 + j] = 0.0bf;
                }
            }
            nt_op.run(pa, pb, acc);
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
                        smT[r][col0] = bi * metal::exp(gr - smG[col0 / 3u]) * acc[i * 4 + j];
                    }
                    const uint col1 = c1_g + (uint)j;
                    if (col1 < 48u && col1 < r) {
                        smT[r][col1] = bi * metal::exp(gr - smG[col1 / 3u]) * acc[8 + i * 4 + j];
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
                    if (rt < L && col0 <= max_s) {
                        v0[j] = metal::exp(gr - smG[col0 / 3u]) * acc[i * 4 + j];
                    }
                    const uint col1 = c1_g + (uint)j;
                    if (rt < L && col1 < 48u && col1 <= max_s) {
                        v1[j] = metal::exp(gr - smG[col1 / 3u]) * acc[8 + i * 4 + j];
                    }
                }
                *(device bfloat4*)(mqk_base + (uint64_t)rt * 48ull + c0_g) = bfloat4(v0);
                if (c1_g < 48u) *(device bfloat4*)(mqk_base + (uint64_t)rt * 48ull + c1_g) = bfloat4(v1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. ZERO-BARRIER 48-thread column-parallel exact FP32 inverse T = (I + A)^-1!
    //    Reads strictly lower triangle A[i][m] (i > m) and writes strictly upper triangle smT[j][i] = T[i][j] (j < i)!
    //    In parallel, scale smK[s][d] *= Beta[s] * exp(G_cum[s/3]) for W_c = T @ K_scaled!
    if (tid < 48u) {
        const uint j = tid;
        smT[j][j] = 1.0f;
        for (uint i = j + 1u; i < 48u; ++i) {
            float sum = smT[i][j]; // A[i][j]
            for (uint m = j + 1u; m < i; ++m) {
                sum = fma(smT[i][m], smT[j][m], sum);
            }
            smT[j][i] = -sum;
        }
    }
    // Scale smK in place using threads 64..127 (SGs 2,3) — zero conflict with smT!
    if (sg >= 2u) {
        const uint s_sg = sg - 2u;
        for (uint s = s_sg; s < 48u; s += 2u) {
            const uint r = s / 3u;
            const float sc = (r < L) ? (smBeta[s] * metal::exp(smG[r])) : 0.0f;
            const float4 kv = float4(*(threadgroup const bfloat4*)(&smK[s][lane * 4u]));
            *(threadgroup bfloat4*)(&smK[s][lane * 4u]) = bfloat4(kv * sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. NAX W_c[48, 128] = T[48, 48] @ smK_scaled[48, 128] using nn_op!
    //    3 M-tiles (16) x 4 N-tiles (32) = 12 tiles across 4 SGs -> 3 tiles/SG!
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

        // T is lower-triangular -> only kk <= mb needed!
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
        const uint col0 = nb + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r = mb + (uint)home.y + (uint)i * 8u;
            device bfloat* wr = w_base + (uint64_t)r * 128ull;
            *(device bfloat4*)(wr + col0) = bfloat4((bfloat)acc[i*4+0], (bfloat)acc[i*4+1], (bfloat)acc[i*4+2], (bfloat)acc[i*4+3]);
            *(device bfloat4*)(wr + col1) = bfloat4((bfloat)acc[8+i*4+0], (bfloat)acc[8+i*4+1], (bfloat)acc[8+i*4+2], (bfloat)acc[8+i*4+3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Load V_scaled[48, 64] into smK[48, 0..63], then NAX U_c[48, 64] = T[48, 48] @ V_scaled[48, 64]!
    for (uint s = sg; s < 48u; s += 4u) {
        const uint r = s / 3u;
        const uint j = s - r * 3u;
        if (lane < 16u) {
            if (r < L) {
                device const bfloat* vp = qkv_conv + (uint64_t)(t0 + r) * QKV_STRIDE + v_h_off + (uint64_t)j * 64ull + lane * 4u;
                const float4 vv = float4(*(device const bfloat4*)vp) * smBeta[s];
                *(threadgroup bfloat4*)(&smK[s][lane * 4u]) = bfloat4(vv);
            } else {
                *(threadgroup bfloat4*)(&smK[s][lane * 4u]) = bfloat4(float4(0.0f));
            }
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
        const uint col0 = nb + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r = mb + (uint)home.y + (uint)i * 8u;
            device bfloat* ur = u_base + (uint64_t)r * 64ull;
            *(device bfloat4*)(ur + col0) = bfloat4((bfloat)acc[i*4+0], (bfloat)acc[i*4+1], (bfloat)acc[i*4+2], (bfloat)acc[i*4+3]);
            *(device bfloat4*)(ur + col1) = bfloat4((bfloat)acc[8+i*4+0], (bfloat)acc[8+i*4+1], (bfloat)acc[8+i*4+2], (bfloat)acc[8+i*4+3]);
        }
    }
}

// Grid = (DV/32 = 2, H = 24, 1) -> 48 TGs, TG = (128 = 4 SGs)
// 12.25 KiB TG memory -> MAX occupancy, ZERO register spill, 2 barriers / 16 tokens!
[[max_total_threads_per_threadgroup(128)]]
kernel void gdp_wy48_scan_nax_r7(
    device const bfloat* W_in    [[buffer(0)]],
    device const bfloat* U_in    [[buffer(1)]],
    device const bfloat* Kend_in [[buffer(2)]],
    device const bfloat* Qdec_in [[buffer(3)]],
    device const bfloat* Mqk_in  [[buffer(4)]],
    device const float*  Gend_in [[buffer(5)]],
    device float*        st_ring [[buffer(6)]],
    device bfloat*       Y_out   [[buffer(7)]],
    constant GdpWy48Params& p    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint dv0 = tgid.x * 32u;
    const uint h   = tgid.y;
    if (dv0 >= p.DV || h >= p.H) return;

    const short2 home = r7_frag_home(lane);
    const uint dk_sg = sg * 32u;

    // 8.50 KiB + 3.38 KiB = 11.88 KiB TG memory!
    threadgroup bfloat smSbf[32][136];
    threadgroup bfloat smUt[48][36];

    constexpr auto nt_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto nn_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nt_desc, execution_simdgroup> nt_op;
    matmul2d<nn_desc, execution_simdgroup> nn_op;

    auto pa    = nt_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb    = nt_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pa_t  = nn_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb_nn = nn_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_st = nn_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(pb_nn)>, float>();
    auto c1_st = nn_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(pb_nn)>, float>();
    auto acc = nt_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();

    const uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK;
    const uint64_t s_base_cur = (uint64_t)p.cur_slot * slot_elems + ((uint64_t)h * p.DV + dv0) * p.DK + dk_sg;

    // Load initial FP32 state [32, 32] per SG into register-resident c0_st / c1_st!
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint r_a = (uint)home.y + (uint)i * 8u;
        const uint r_b = 16u + r_a;
        const float4 a0 = *(device const float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x);
        const float4 a1 = *(device const float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x + 16u);
        const float4 b0 = *(device const float4*)(st_ring + s_base_cur + (uint64_t)r_b * 128u + home.x);
        const float4 b1 = *(device const float4*)(st_ring + s_base_cur + (uint64_t)r_b * 128u + home.x + 16u);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            c0_st[i*4+j] = a0[j]; c0_st[8+i*4+j] = a1[j];
            c1_st[i*4+j] = b0[j]; c1_st[8+i*4+j] = b1[j];
        }
    }

    const uint64_t y_h_off = (uint64_t)h * 64ull + dv0;

    for (uint c = 0u; c < p.n_chunks; ++c) {
        const uint t0 = c * 16u;
        const uint L  = min(16u, p.B - t0);
        const uint M  = L * 3u;
        const uint64_t ch_idx = (uint64_t)c * p.H + h;

        // 1. Cast register-resident FP32 state -> smSbf[32][136] BF16
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r_a = (uint)home.y + (uint)i * 8u;
            const uint r_b = 16u + r_a;
            *(threadgroup bfloat4*)(&smSbf[r_a][dk_sg + home.x])       = bfloat4((bfloat)c0_st[i*4+0], (bfloat)c0_st[i*4+1], (bfloat)c0_st[i*4+2], (bfloat)c0_st[i*4+3]);
            *(threadgroup bfloat4*)(&smSbf[r_a][dk_sg + home.x + 16u]) = bfloat4((bfloat)c0_st[8+i*4+0], (bfloat)c0_st[8+i*4+1], (bfloat)c0_st[8+i*4+2], (bfloat)c0_st[8+i*4+3]);
            *(threadgroup bfloat4*)(&smSbf[r_b][dk_sg + home.x])       = bfloat4((bfloat)c1_st[i*4+0], (bfloat)c1_st[i*4+1], (bfloat)c1_st[i*4+2], (bfloat)c1_st[i*4+3]);
            *(threadgroup bfloat4*)(&smSbf[r_b][dk_sg + home.x + 16u]) = bfloat4((bfloat)c1_st[8+i*4+0], (bfloat)c1_st[8+i*4+1], (bfloat)c1_st[8+i*4+2], (bfloat)c1_st[8+i*4+3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. PERFECT 4-SG PARALLELISM:
        //    SG 0,1,2 -> U_tilde[sg*16 .. sg*16+15, 0..31] = U_c - W_c @ S^T
        //    SG 3     -> O_inter[0..15, 0..31]             = Q_dec @ S^T
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

        const bool is_q = (sg == 3u);
        const uint row_off = is_q ? 0u : (sg * 16u);
        device const bfloat* a_base = is_q
            ? (Qdec_in + ch_idx * (16ull * 128ull))
            : (W_in    + ch_idx * (48ull * 128ull) + (uint64_t)row_off * 128ull);
        device const bfloat* ar0 = a_base + (uint64_t)home.y * 128ull + home.x;
        device const bfloat* ar1 = a_base + (uint64_t)(home.y + 8) * 128ull + home.x;

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 128; kk += 16) {
            r7_load_a_dev(pa, ar0 + kk, ar1 + kk);
            r7_load_b_tg(pb, &smSbf[0][0], 136, 0, kk, home);
            nt_op.run(pa, pb, acc);
        }

        if (!is_q) {
            device const bfloat* u_base = U_in + ch_idx * (48ull * 64ull);
            const uint col0 = (uint)home.x;
            const uint col1 = col0 + 16u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r_loc = row_off + (uint)home.y + (uint)i * 8u;
                if (r_loc < M) {
                    device const bfloat* ur = u_base + (uint64_t)r_loc * 64ull + dv0;
                    const float4 u0 = float4(*(device const bfloat4*)(ur + col0));
                    const float4 u1 = float4(*(device const bfloat4*)(ur + col1));
                    const float4 w0 = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
                    const float4 w1 = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
                    *(threadgroup bfloat4*)(&smUt[r_loc][col0]) = bfloat4(u0 - w0);
                    *(threadgroup bfloat4*)(&smUt[r_loc][col1]) = bfloat4(u1 - w1);
                } else {
                    *(threadgroup bfloat4*)(&smUt[r_loc][col0]) = bfloat4(float4(0.0f));
                    *(threadgroup bfloat4*)(&smUt[r_loc][col1]) = bfloat4(float4(0.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3a. SG 3 finishes Y_c = O_inter + M_qk[16, 48] @ smUt[48, 32] -> Y_out!
        if (is_q) {
            device const bfloat* mqk = Mqk_in + ch_idx * (16ull * 48ull);
            device const bfloat* mr0 = mqk + (uint64_t)home.y * 48ull + home.x;
            device const bfloat* mr1 = mqk + (uint64_t)(home.y + 8) * 48ull + home.x;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 48; kk += 16) {
                r7_load_a_dev(pa_t, mr0 + kk, mr1 + kk);
                const bfloat4 b0 = *(threadgroup const bfloat4*)(&smUt[kk + home.y][home.x]);
                const bfloat4 b1 = *(threadgroup const bfloat4*)(&smUt[kk + home.y + 8][home.x]);
                const bfloat4 b2 = *(threadgroup const bfloat4*)(&smUt[kk + home.y][home.x + 16]);
                const bfloat4 b3 = *(threadgroup const bfloat4*)(&smUt[kk + home.y + 8][home.x + 16]);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pb_nn[0 + j]  = b0[j]; pb_nn[4 + j]  = b1[j];
                    pb_nn[8 + j]  = b2[j]; pb_nn[12 + j] = b3[j];
                }
                nn_op.run(pa_t, pb_nn, acc);
            }
            const uint col0 = (uint)home.x;
            const uint col1 = col0 + 16u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint rt = (uint)home.y + (uint)i * 8u;
                if (rt < L) {
                    device bfloat* yrow = Y_out + (uint64_t)(t0 + rt) * 1536ull + y_h_off;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)acc[i*4+0], (bfloat)acc[i*4+1], (bfloat)acc[i*4+2], (bfloat)acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)acc[8+i*4+0], (bfloat)acc[8+i*4+1], (bfloat)acc[8+i*4+2], (bfloat)acc[8+i*4+3]);
                }
            }
        }

        // 3b. ALL 4 SGs update register-resident c0_st/c1_st <- S * gamma_end + smUt^T[32, 48] @ K_end[48, dk_sg..dk_sg+31]!
        const float ge = Gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) {
            c0_st[e] *= ge;
            c1_st[e] *= ge;
        }
        device const bfloat* kend = Kend_in + ch_idx * (48ull * 128ull) + dk_sg;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 48; kk += 16) {
            const uint tk0 = (uint)(kk + home.y);
            const uint tk1 = tk0 + 8u;
            bfloat4 b0 = bfloat4(float4(0.0f)), b1 = bfloat4(float4(0.0f));
            bfloat4 b2 = bfloat4(float4(0.0f)), b3 = bfloat4(float4(0.0f));
            if (tk0 < M) {
                device const bfloat* kp0 = kend + (uint64_t)tk0 * 128ull;
                b0 = *(device const bfloat4*)(kp0 + home.x);
                b2 = *(device const bfloat4*)(kp0 + home.x + 16u);
            }
            if (tk1 < M) {
                device const bfloat* kp1 = kend + (uint64_t)tk1 * 128ull;
                b1 = *(device const bfloat4*)(kp1 + home.x);
                b3 = *(device const bfloat4*)(kp1 + home.x + 16u);
            }
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pb_nn[0 + j]  = b0[j]; pb_nn[4 + j]  = b1[j];
                pb_nn[8 + j]  = b2[j]; pb_nn[12 + j] = b3[j];
            }
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa_t[j]     = smUt[kk + home.x + j][home.y];
                pa_t[4 + j] = smUt[kk + home.x + j][home.y + 8];
            }
            nn_op.run(pa_t, pb_nn, c0_st);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa_t[j]     = smUt[kk + home.x + j][16 + home.y];
                pa_t[4 + j] = smUt[kk + home.x + j][24 + home.y];
            }
            nn_op.run(pa_t, pb_nn, c1_st);
        }

        // In-pass prefix cache snapshot at exact chunk boundary!
        if (p.snap_tok != 0u && (t0 + L) == p.snap_tok) {
            const uint64_t s_base_snap = (uint64_t)p.snap_slot * slot_elems + ((uint64_t)h * p.DV + dv0) * p.DK + dk_sg;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r_a = (uint)home.y + (uint)i * 8u;
                const uint r_b = 16u + r_a;
                *(device float4*)(st_ring + s_base_snap + (uint64_t)r_a * 128u + home.x)       = float4(c0_st[i*4+0], c0_st[i*4+1], c0_st[i*4+2], c0_st[i*4+3]);
                *(device float4*)(st_ring + s_base_snap + (uint64_t)r_a * 128u + home.x + 16u) = float4(c0_st[8+i*4+0], c0_st[8+i*4+1], c0_st[8+i*4+2], c0_st[8+i*4+3]);
                *(device float4*)(st_ring + s_base_snap + (uint64_t)r_b * 128u + home.x)       = float4(c1_st[i*4+0], c1_st[i*4+1], c1_st[i*4+2], c1_st[i*4+3]);
                *(device float4*)(st_ring + s_base_snap + (uint64_t)r_b * 128u + home.x + 16u) = float4(c1_st[8+i*4+0], c1_st[8+i*4+1], c1_st[8+i*4+2], c1_st[8+i*4+3]);
            }
        }
    }

    // Store final FP32 register-resident state directly to st_ring[cur_slot]
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint r_a = (uint)home.y + (uint)i * 8u;
        const uint r_b = 16u + r_a;
        *(device float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x)       = float4(c0_st[i*4+0], c0_st[i*4+1], c0_st[i*4+2], c0_st[i*4+3]);
        *(device float4*)(st_ring + s_base_cur + (uint64_t)r_a * 128u + home.x + 16u) = float4(c0_st[8+i*4+0], c0_st[8+i*4+1], c0_st[8+i*4+2], c0_st[8+i*4+3]);
        *(device float4*)(st_ring + s_base_cur + (uint64_t)r_b * 128u + home.x)       = float4(c1_st[i*4+0], c1_st[i*4+1], c1_st[i*4+2], c1_st[i*4+3]);
        *(device float4*)(st_ring + s_base_cur + (uint64_t)r_b * 128u + home.x + 16u) = float4(c1_st[8+i*4+0], c1_st[8+i*4+1], c1_st[8+i*4+2], c1_st[8+i*4+3]);
    }
}

// ============================================================================
// 2. Move 37 Count-Split Double-Buffered BM=16 MXFP4 NAX MoE (512E, B=2..128)
// ============================================================================
struct RouterBktSplitR7Params {
    uint32_t B;
    uint32_t E;            // 512
    uint32_t top_k;        // 10
    uint32_t split_thresh; // c <= split_thresh -> ver_r3; c > split_thresh -> nax16_db
    uint32_t hi_tile_off;  // 2048
    float    routed_scale; // 3.16f
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_rtr_bkt_split_r7(
    device const float* logits   [[buffer(0)]],
    device const float* bias     [[buffer(1)]],
    device uint32_t* out_ids     [[buffer(2)]],
    device float* out_w          [[buffer(3)]],
    device uint32_t* offsets     [[buffer(4)]],
    device uint32_t* sorted_s    [[buffer(5)]],
    device uint2* work_tiles     [[buffer(6)]],
    device uint32_t* ind_lo_w1   [[buffer(7)]],
    device uint32_t* ind_lo_w2   [[buffer(8)]],
    device uint32_t* ind_hi_w1   [[buffer(9)]],
    device uint32_t* ind_hi_w2   [[buffer(10)]],
    constant RouterBktSplitR7Params& p [[buffer(11)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint sg_tot_c[8], sg_base_c[8];
    threadgroup uint sg_tot_lo[8], sg_base_lo[8];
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
    uint hi0 = (c0 > p.split_thresh) ? ((c0 + 15u) >> 4) : 0u;
    uint hi1 = (c1 > p.split_thresh) ? ((c1 + 15u) >> 4) : 0u;

    uint off_c_sg  = simd_prefix_exclusive_sum(c0 + c1);
    uint off_lo_sg = simd_prefix_exclusive_sum(lo0 + lo1);
    uint off_hi_sg = simd_prefix_exclusive_sum(hi0 + hi1);
    if (lane == 31u) {
        sg_tot_c[sg]  = off_c_sg  + c0 + c1;
        sg_tot_lo[sg] = off_lo_sg + lo0 + lo1;
        sg_tot_hi[sg] = off_hi_sg + hi0 + hi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 8u) {
        uint vc = sg_tot_c[lane], vlo = sg_tot_lo[lane], vhi = sg_tot_hi[lane];
        uint bc = simd_prefix_exclusive_sum(vc);
        uint blo = simd_prefix_exclusive_sum(vlo);
        uint bhi = simd_prefix_exclusive_sum(vhi);
        sg_base_c[lane] = bc; sg_base_lo[lane] = blo; sg_base_hi[lane] = bhi;
        if (lane == 7u) {
            uint tot_lo = blo + vlo;
            uint tot_hi = bhi + vhi;
            offsets[512u] = bc + vc;
            ind_lo_w1[0] = 4096u >> 3; ind_lo_w1[1] = tot_lo; ind_lo_w1[2] = 1u;
            ind_lo_w2[0] = 768u  >> 3; ind_lo_w2[1] = tot_lo; ind_lo_w2[2] = 1u;
            ind_hi_w1[0] = 4096u >> 6; ind_hi_w1[1] = tot_hi; ind_hi_w1[2] = 1u;
            ind_hi_w2[0] = 768u  >> 6; ind_hi_w2[1] = tot_hi; ind_hi_w2[2] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_c0  = sg_base_c[sg]  + off_c_sg;
    uint base_c1  = base_c0 + c0;
    uint base_lo0 = sg_base_lo[sg] + off_lo_sg;
    uint base_lo1 = base_lo0 + lo0;
    uint base_hi0 = sg_base_hi[sg] + off_hi_sg;
    uint base_hi1 = base_hi0 + hi0;

    offsets[e0] = base_c0;
    offsets[e1] = base_c1;
    atomic_store_explicit(&cursors[e0], base_c0, memory_order_relaxed);
    atomic_store_explicit(&cursors[e1], base_c1, memory_order_relaxed);

    for (uint t = 0u; t < lo0; ++t) work_tiles[base_lo0 + t] = uint2(e0, base_c0 + t * 16u);
    for (uint t = 0u; t < lo1; ++t) work_tiles[base_lo1 + t] = uint2(e1, base_c1 + t * 16u);
    for (uint t = 0u; t < hi0; ++t) work_tiles[p.hi_tile_off + base_hi0 + t] = uint2(e0, base_c0 + t * 16u);
    for (uint t = 0u; t < hi1; ++t) work_tiles[p.hi_tile_off + base_hi1 + t] = uint2(e1, base_c1 + t * 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = out_ids[s];
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_s[dst] = s;
    }
}

struct MoeNax16DbR7Params {
    uint32_t top_k;       // 10
    uint32_t N;           // 4096 (W1) or 768 (W2)
    uint32_t K;           // 768 (W1) or 4096 (W2)
    uint32_t hi_tile_off; // 2048
    float    clamp_scale; // 16.0f
};

// 2-SG Double-Buffered BM=16 BN=64 BK=64 MXFP4 NAX MoE W1 + clamped_relu2(16.0)
// Indirect Grid = (N/64 = 64, n_hi, 1), TG = (64 = 2 SGs)
// Writes UNSORTED mid[slot * N] -> runs CONCURRENTLY with moe_mxfp4_verify_w1_r3!
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_mxfp4_nax16_db_w1(
    device const bfloat* lat_in     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1_all      [[buffer(4)]],
    device const uchar* s1_all      [[buffer(5)]],
    device bfloat* mid              [[buffer(6)]],
    constant MoeNax16DbR7Params& p  [[buffer(7)]],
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
    const int mc = (int)min(16u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    // 2 x 64 x 68 x 2 = 17.0 KiB double-buffered TG weights (1 barrier / K64!)
    threadgroup bfloat Ws[2][64 * 68];

    const short2 home = r7_frag_home(lane);
    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint s0 = sorted_s[base + (uint)r0];
    const uint s1 = sorted_s[base + (uint)r1];
    device const bfloat* xr0 = lat_in + (uint64_t)(s0 / p.top_k) * p.K + (uint)home.x;
    device const bfloat* xr1 = lat_in + (uint64_t)(s1 / p.top_k) * p.K + (uint)home.x;

    // 64 threads = 64 N-rows, each thread dequants 2 groups of 32 (64 elems) per K64!
    const uint row_g = n0 + tid;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w1_all + ew_base + (uint64_t)row_g * kb;
    device const uchar* srow = s1_all + es_base + (uint64_t)row_g * kg;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int tn = int(sg) * 32;

    // Prologue: load K=0..63 into buffer 0
    {
        threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[0][tid * 68u]);
        if (valid_w) {
            r7_dequant_mxfp4_32_bf4(*(device const uint4*)(wrow + 0u),  srow[0u], wdst);
            r7_dequant_mxfp4_32_bf4(*(device const uint4*)(wrow + 16u), srow[1u], wdst + 8);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 16; ++u) wdst[u] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        const uint k_next = k + 64u;
        const uint nxt = buf ^ 1u;
        uint4 w4_0 = uint4(0u), w4_1 = uint4(0u);
        uchar sc_0 = 0u, sc_1 = 0u;
        if (k_next < p.K && valid_w) {
            w4_0 = *(device const uint4*)(wrow + (k_next >> 1) + 0u);
            w4_1 = *(device const uint4*)(wrow + (k_next >> 1) + 16u);
            sc_0 = srow[(k_next >> 5) + 0u];
            sc_1 = srow[(k_next >> 5) + 1u];
        }

        // Compute current K64 from Ws[buf]
        #pragma clang loop unroll(full)
        for (int koff = 0; koff < 64; koff += 16) {
            r7_load_b_tg(pb, &Ws[buf][0], 68, tn, koff, home);
            r7_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
            mma_op.run(pa, pb, acc);
        }

        // Store prefetched next K64 into Ws[nxt] and sync ONCE!
        if (k_next < p.K) {
            threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[nxt][tid * 68u]);
            if (valid_w) {
                r7_dequant_mxfp4_32_bf4(w4_0, sc_0, wdst);
                r7_dequant_mxfp4_32_bf4(w4_1, sc_1, wdst + 8);
            } else {
                #pragma clang loop unroll(full)
                for (short u = 0; u < 16; ++u) wdst[u] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    const uint col0 = n0 + (uint)tn + (uint)home.x;
    const uint col1 = col0 + 16u;
    if ((int)home.y < mc) {
        device bfloat* yrow = mid + (uint64_t)s0 * p.N;
        *(device bfloat4*)(yrow + col0) = bfloat4(
            (bfloat)clamped_relu2_f32(acc[0], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[1], p.clamp_scale),
            (bfloat)clamped_relu2_f32(acc[2], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[3], p.clamp_scale));
        *(device bfloat4*)(yrow + col1) = bfloat4(
            (bfloat)clamped_relu2_f32(acc[8], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[9], p.clamp_scale),
            (bfloat)clamped_relu2_f32(acc[10], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[11], p.clamp_scale));
    }
    if ((int)home.y + 8 < mc) {
        device bfloat* yrow = mid + (uint64_t)s1 * p.N;
        *(device bfloat4*)(yrow + col0) = bfloat4(
            (bfloat)clamped_relu2_f32(acc[4], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[5], p.clamp_scale),
            (bfloat)clamped_relu2_f32(acc[6], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[7], p.clamp_scale));
        *(device bfloat4*)(yrow + col1) = bfloat4(
            (bfloat)clamped_relu2_f32(acc[12], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[13], p.clamp_scale),
            (bfloat)clamped_relu2_f32(acc[14], p.clamp_scale), (bfloat)clamped_relu2_f32(acc[15], p.clamp_scale));
    }
}

// 2-SG Double-Buffered BM=16 BN=64 BK=64 MXFP4 NAX MoE W2
// Indirect Grid = (N/64 = 12, n_hi, 1), TG = (64 = 2 SGs)
// Reads UNSORTED mid[slot * K] & writes UNSORTED out[slot * N] -> runs CONCURRENTLY with moe_mxfp4_verify_w2_r3!
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_mxfp4_nax16_db_w2(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]],
    device const uchar* s2_all      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeNax16DbR7Params& p  [[buffer(7)]],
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
    const int mc = (int)min(16u, end - base);
    const uint n0 = stripe_tile_id(tgid.x, ng.x) * 64u;
    if (n0 >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)e * p.N * kb;
    const uint64_t es_base = (uint64_t)e * p.N * kg;

    threadgroup bfloat Ws[2][64 * 68];

    const short2 home = r7_frag_home(lane);
    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint s0 = sorted_s[base + (uint)r0];
    const uint s1 = sorted_s[base + (uint)r1];
    device const bfloat* xr0 = mid + (uint64_t)s0 * p.K + (uint)home.x;
    device const bfloat* xr1 = mid + (uint64_t)s1 * p.K + (uint)home.x;

    const uint row_g = n0 + tid;
    const bool valid_w = (row_g < p.N);
    device const uchar* wrow = w2_all + ew_base + (uint64_t)row_g * kb;
    device const uchar* srow = s2_all + es_base + (uint64_t)row_g * kg;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int tn = int(sg) * 32;

    {
        threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[0][tid * 68u]);
        if (valid_w) {
            r7_dequant_mxfp4_32_bf4(*(device const uint4*)(wrow + 0u),  srow[0u], wdst);
            r7_dequant_mxfp4_32_bf4(*(device const uint4*)(wrow + 16u), srow[1u], wdst + 8);
        } else {
            #pragma clang loop unroll(full)
            for (short u = 0; u < 16; ++u) wdst[u] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        const uint k_next = k + 64u;
        const uint nxt = buf ^ 1u;
        uint4 w4_0 = uint4(0u), w4_1 = uint4(0u);
        uchar sc_0 = 0u, sc_1 = 0u;
        if (k_next < p.K && valid_w) {
            w4_0 = *(device const uint4*)(wrow + (k_next >> 1) + 0u);
            w4_1 = *(device const uint4*)(wrow + (k_next >> 1) + 16u);
            sc_0 = srow[(k_next >> 5) + 0u];
            sc_1 = srow[(k_next >> 5) + 1u];
        }

        #pragma clang loop unroll(full)
        for (int koff = 0; koff < 64; koff += 16) {
            r7_load_b_tg(pb, &Ws[buf][0], 68, tn, koff, home);
            r7_load_a_dev(pa, xr0 + k + koff, xr1 + k + koff);
            mma_op.run(pa, pb, acc);
        }

        if (k_next < p.K) {
            threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[nxt][tid * 68u]);
            if (valid_w) {
                r7_dequant_mxfp4_32_bf4(w4_0, sc_0, wdst);
                r7_dequant_mxfp4_32_bf4(w4_1, sc_1, wdst + 8);
            } else {
                #pragma clang loop unroll(full)
                for (short u = 0; u < 16; ++u) wdst[u] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    const uint col0 = n0 + (uint)tn + (uint)home.x;
    const uint col1 = col0 + 16u;
    if ((int)home.y < mc) {
        device bfloat* yrow = out + (uint64_t)s0 * p.N;
        *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)acc[0], (bfloat)acc[1], (bfloat)acc[2], (bfloat)acc[3]);
        *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)acc[8], (bfloat)acc[9], (bfloat)acc[10], (bfloat)acc[11]);
    }
    if ((int)home.y + 8 < mc) {
        device bfloat* yrow = out + (uint64_t)s1 * p.N;
        *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)acc[4], (bfloat)acc[5], (bfloat)acc[6], (bfloat)acc[7]);
        *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)acc[12], (bfloat)acc[13], (bfloat)acc[14], (bfloat)acc[15]);
    }
}
