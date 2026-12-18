#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r4.metal — Move 37 Round 4 Super-Kernels for NemoChonk-Nano-95B
//   1. Single-Pass Register-Cached Wide Residual (inspired by @Chipthecaptain9 & oMLX PR #6580 @dsif2012)
//   2. Gram-Matrix Tiled-Token Householder-3 GDP Prefill w/ In-Pass Prefix Snapshot (inspired by oMLX PR #6593 @jundotkim)
//   3. Zero-TG-Mem Register-Resident NAX DSA FlashPrefill (inspired by oMLX PR #6580 @dsif2012)
//   4. 8-SG Large-Tile NAX BF16 GEMM (128x64 & 64x128)
//   5. BK=128 uint4-Load Sorted MXFP4 MoE W2 + uint4-Load W1 + BM=16 Fast Path + UltraFusion Striping
// ============================================================================

// --- 1. Single-Pass Register-Cached Wide Residual Write + Read(1..2) + RMSNorm (H <= 4096) ---
struct WideResR4Params {
    uint32_t B;
    uint32_t H;          // 3072
    uint32_t flags;      // bit0: do_write, bit1: has_extra_upd, bit2: do_read1, bit3: do_read2
    float    max_forget; // 0.1
    float    eps;        // 1e-5
};

// Grid = (B, 1, 1), TG = (256) -> H=3072 => exactly 3 bfloat4 iterations/thread, ZERO Pass-2 stream DRAM reads!
kernel void wide_res_write_read_norm_1pass(
    device bfloat* streams          [[buffer(0)]], // [B, 3, H]
    device const bfloat* update     [[buffer(1)]], // [B, H]
    device const bfloat* extra_upd  [[buffer(2)]], // [B, H]
    device const bfloat* write_lg   [[buffer(3)]], // [3]
    device const bfloat* ret_lg     [[buffer(4)]], // [3]
    device const bfloat* read1_lg   [[buffer(5)]], // [3]
    device const bfloat* norm1_w    [[buffer(6)]], // [H]
    device bfloat* out1             [[buffer(7)]], // [B, H]
    device const bfloat* read2_lg   [[buffer(8)]], // [3]
    device const bfloat* norm2_w    [[buffer(9)]], // [H]
    device bfloat* out2             [[buffer(10)]],// [B, H]
    constant WideResR4Params& p     [[buffer(11)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    bool do_write = (p.flags & 1u) != 0u;
    bool has_ext  = (p.flags & 2u) != 0u;
    bool do_r1    = (p.flags & 4u) != 0u;
    bool do_r2    = (p.flags & 8u) != 0u;

    float w_s[3], r_s[3], f1[3], f2[3];
    if (do_write) {
        for (uint s = 0u; s < 3u; ++s) {
            w_s[s] = (float)(bfloat)(2.0f * sigmoid_f32((float)write_lg[s]));
            r_s[s] = (float)(bfloat)(1.0f - p.max_forget * sigmoid_f32(-(float)ret_lg[s]));
        }
    }
    if (do_r1) {
        for (uint s = 0u; s < 3u; ++s) f1[s] = (float)(bfloat)sigmoid_f32((float)read1_lg[s]);
    }
    if (do_r2) {
        for (uint s = 0u; s < 3u; ++s) f2[s] = (float)(bfloat)sigmoid_f32((float)read2_lg[s]);
    }

    device bfloat* sb0 = streams + (uint64_t)b * 3u * p.H;
    device bfloat* sb1 = sb0 + p.H;
    device bfloat* sb2 = sb1 + p.H;
    device const bfloat* ub = update + (uint64_t)b * p.H;
    device const bfloat* eb = extra_upd + (uint64_t)b * p.H;

    // Exact 16-bit BF16 bit-packed register cache (H=3072 -> exactly 3 scalar ulongs, ZERO dynamic array!)
    ulong m1_0 = 0ull, m1_1 = 0ull, m1_2 = 0ull;
    ulong m2_0 = 0ull, m2_1 = 0ull, m2_2 = 0ull;
    float ss1 = 0.0f, ss2 = 0.0f;

    uint d0 = tid * 4u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 3u; ++k) {
        uint d = d0 + k * 1024u;
        float4 x0 = float4(*(device const bfloat4*)(sb0 + d));
        float4 x1 = float4(*(device const bfloat4*)(sb1 + d));
        float4 x2 = float4(*(device const bfloat4*)(sb2 + d));
        if (do_write) {
            float4 u = float4(*(device const bfloat4*)(ub + d));
            if (has_ext) u += float4(*(device const bfloat4*)(eb + d));
            u = float4(bfloat4(u));
            bfloat4 n0 = bfloat4(fma(u, w_s[0], x0 * r_s[0]));
            bfloat4 n1 = bfloat4(fma(u, w_s[1], x1 * r_s[1]));
            bfloat4 n2 = bfloat4(fma(u, w_s[2], x2 * r_s[2]));
            *(device bfloat4*)(sb0 + d) = n0;
            *(device bfloat4*)(sb1 + d) = n1;
            *(device bfloat4*)(sb2 + d) = n2;
            x0 = float4(n0); x1 = float4(n1); x2 = float4(n2);
        }
        if (do_r1) {
            bfloat4 bm1 = bfloat4(x0 * f1[0] + x1 * f1[1] + x2 * f1[2]);
            ulong pk = as_type<ulong>(bm1);
            if (k == 0u) m1_0 = pk; else if (k == 1u) m1_1 = pk; else m1_2 = pk;
            float4 m1 = float4(as_type<bfloat4>(pk));
            ss1 += dot(m1, m1);
        }
        if (do_r2) {
            bfloat4 bm2 = bfloat4(x0 * f2[0] + x1 * f2[1] + x2 * f2[2]);
            ulong pk = as_type<ulong>(bm2);
            if (k == 0u) m2_0 = pk; else if (k == 1u) m2_1 = pk; else m2_2 = pk;
            float4 m2 = float4(as_type<bfloat4>(pk));
            ss2 += dot(m2, m2);
        }
    }

    threadgroup float sbuf[8];
    float inv1 = 0.0f, inv2 = 0.0f;
    if (do_r1) {
        float tot1 = block_sum<256>(ss1, sbuf, lane, sg);
        inv1 = rsqrt(tot1 / (float)p.H + p.eps);
    }
    if (do_r2) {
        float tot2 = block_sum<256>(ss2, sbuf, lane, sg);
        inv2 = rsqrt(tot2 / (float)p.H + p.eps);
    }
    if (!do_r1 && !do_r2) return;

    device bfloat* o1 = out1 + (uint64_t)b * p.H;
    device bfloat* o2 = out2 + (uint64_t)b * p.H;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 3u; ++k) {
        uint d = d0 + k * 1024u;
        if (do_r1) {
            ulong pk = (k == 0u) ? m1_0 : ((k == 1u) ? m1_1 : m1_2);
            float4 nw = float4(*(device const bfloat4*)(norm1_w + d));
            *(device bfloat4*)(o1 + d) = bfloat4(float4(as_type<bfloat4>(pk)) * inv1 * nw);
        }
        if (do_r2) {
            ulong pk = (k == 0u) ? m2_0 : ((k == 1u) ? m2_1 : m2_2);
            float4 nw = float4(*(device const bfloat4*)(norm2_w + d));
            *(device bfloat4*)(o2 + d) = bfloat4(float4(as_type<bfloat4>(pk)) * inv2 * nw);
        }
    }
}

// --- 2. Gram-Matrix Tiled-Token Householder-3 GDP Prefill (with optional In-Pass Snapshot!) ---
struct GdpGramParams {
    uint32_t B;
    uint32_t H;          // 24
    uint32_t DK;         // 128
    uint32_t DV;         // 64
    uint32_t HH;         // 3
    uint32_t cur_slot;   // 0..7
    uint32_t ring_slots; // 8
    uint32_t snap_tok;   // 0 = disabled, else 1-based token index inside [1..B] to snapshot into snap_slot!
    float    q_scale;    // 1 / sqrt(128)
    uint32_t snap_slot;  // 7
};

#define DEFINE_GDP_GRAM_KERNEL(NAME, DB_VAL) \
kernel void NAME( \
    device const bfloat* qkv_conv [[buffer(0)]], \
    device const bfloat* db_in    [[buffer(1)]], \
    device const bfloat* A_log    [[buffer(2)]], \
    device const bfloat* dt_bias  [[buffer(3)]], \
    device float* st_ring         [[buffer(4)]], \
    device bfloat* Y_out          [[buffer(5)]], \
    constant GdpGramParams& p     [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid   [[thread_index_in_threadgroup]], \
    uint sg    [[simdgroup_index_in_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]] \
) { \
    constexpr uint DB  = DB_VAL; \
    constexpr uint TB  = 8u; \
    constexpr uint NT  = DB * 8u; \
    constexpr uint NSG = NT / 32u; \
    uint dv0 = tgid.x * DB; \
    uint h   = tgid.y; \
    if (dv0 >= p.DV || h >= p.H) return; \
    uint rg  = tid >> 3; \
    uint seg = tid & 7u; \
    threadgroup bfloat k_s[TB][3][128]; \
    threadgroup bfloat q_s[TB][128]; \
    threadgroup float  v_s[TB][3][DB]; \
    threadgroup float  sc_s[TB][16]; \
    threadgroup bfloat y_s[TB][DB]; \
    uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK; \
    uint64_t row_off = ((uint64_t)h * p.DV + (dv0 + rg)) * 128ull; \
    float4 st[4]; \
    { \
        const device float4* s_in = (const device float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + row_off); \
        for (int i = 0; i < 4; ++i) st[i] = s_in[seg + 8 * i]; \
    } \
    float exp_A = metal::precise::exp((float)A_log[h]); \
    float dt_b  = (float)dt_bias[h]; \
    const uint64_t QKV_STRIDE = 16896ull; \
    const uint64_t DB_STRIDE  = 96ull; \
    const uint64_t q_h_off    = (uint64_t)h * 128ull; \
    const uint64_t k_h_off    = 3072ull + (uint64_t)h * 384ull; \
    const uint64_t v_h_off    = 12288ull + (uint64_t)h * 192ull + (uint64_t)dv0; \
    const uint64_t y_h_off    = (uint64_t)h * 64ull + (uint64_t)dv0; \
    for (uint t0 = 0u; t0 < p.B; t0 += TB) { \
        uint tt = min(TB, p.B - t0); \
        uint total_qk = tt * 128u; \
        for (uint idx = tid; idx < total_qk; idx += NT) { \
            uint r     = idx >> 7; \
            uint rem   = idx & 127u; \
            uint which = rem >> 5; \
            uint c4    = rem & 31u; \
            uint64_t tok_base = (uint64_t)(t0 + r) * QKV_STRIDE; \
            if (which < 3u) { \
                *(threadgroup bfloat4*)(&k_s[r][which][c4 * 4u]) = \
                    *(const device bfloat4*)(qkv_conv + tok_base + k_h_off + (uint64_t)which * 128ull + c4 * 4u); \
            } else { \
                *(threadgroup bfloat4*)(&q_s[r][c4 * 4u]) = \
                    *(const device bfloat4*)(qkv_conv + tok_base + q_h_off + c4 * 4u); \
            } \
        } \
        uint total_v = tt * 3u * DB; \
        for (uint idx = tid; idx < total_v; idx += NT) { \
            uint j   = idx % DB; \
            uint tmp = idx / DB; \
            uint hi  = tmp % 3u; \
            uint r   = tmp / 3u; \
            v_s[r][hi][j] = (float)qkv_conv[(uint64_t)(t0 + r) * QKV_STRIDE + v_h_off + (uint64_t)hi * 64ull + j]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint r = sg; r < tt; r += NSG) { \
            uint c = lane * 4u; \
            float4 k0 = float4(*(const threadgroup bfloat4*)(&k_s[r][0][c])); \
            float4 k1 = float4(*(const threadgroup bfloat4*)(&k_s[r][1][c])); \
            float4 k2 = float4(*(const threadgroup bfloat4*)(&k_s[r][2][c])); \
            float4 qv = float4(*(const threadgroup bfloat4*)(&q_s[r][c])); \
            float n0  = simd_sum(dot(k0, k0)); \
            float n1  = simd_sum(dot(k1, k1)); \
            float n2  = simd_sum(dot(k2, k2)); \
            float nq  = simd_sum(dot(qv, qv)); \
            float kq0 = simd_sum(dot(k0, qv)); \
            float kq1 = simd_sum(dot(k1, qv)); \
            float kq2 = simd_sum(dot(k2, qv)); \
            float g01 = simd_sum(dot(k0, k1)); \
            float g02 = simd_sum(dot(k0, k2)); \
            float g12 = simd_sum(dot(k1, k2)); \
            if (lane == 0u) { \
                float i0 = rsqrt(n0 + 1e-6f); \
                float i1 = rsqrt(n1 + 1e-6f); \
                float i2 = rsqrt(n2 + 1e-6f); \
                float iq = rsqrt(nq + 1e-6f) * p.q_scale; \
                sc_s[r][0] = i0; sc_s[r][1] = i1; sc_s[r][2] = i2; sc_s[r][3] = iq; \
                sc_s[r][4] = kq0 * i0 * iq; sc_s[r][5] = kq1 * i1 * iq; sc_s[r][6] = kq2 * i2 * iq; \
                sc_s[r][7] = g01 * i0 * i1; sc_s[r][8] = g02 * i0 * i2; sc_s[r][9] = g12 * i1 * i2; \
                device const bfloat* db_t = db_in + (uint64_t)(t0 + r) * DB_STRIDE; \
                float g = -exp_A * softplus_f32((float)db_t[h] + dt_b); \
                sc_s[r][10] = metal::exp(g); \
                sc_s[r][11] = sigmoid_f32((float)db_t[24u + h * 3u + 0u]); \
                sc_s[r][12] = sigmoid_f32((float)db_t[24u + h * 3u + 1u]); \
                sc_s[r][13] = sigmoid_f32((float)db_t[24u + h * 3u + 2u]); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint r = 0u; r < tt; ++r) { \
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), aq = float4(0.0f); \
            for (int i = 0; i < 4; ++i) { \
                uint c = 4u * (seg + 8u * (uint)i); \
                a0 = fma(st[i], float4(*(const threadgroup bfloat4*)(&k_s[r][0][c])), a0); \
                a1 = fma(st[i], float4(*(const threadgroup bfloat4*)(&k_s[r][1][c])), a1); \
                a2 = fma(st[i], float4(*(const threadgroup bfloat4*)(&k_s[r][2][c])), a2); \
                aq = fma(st[i], float4(*(const threadgroup bfloat4*)(&q_s[r][c])),    aq); \
            } \
            float d0 = (a0.x + a0.y) + (a0.z + a0.w); \
            float d1 = (a1.x + a1.y) + (a1.z + a1.w); \
            float d2 = (a2.x + a2.y) + (a2.z + a2.w); \
            float dq = (aq.x + aq.y) + (aq.z + aq.w); \
            d0 += simd_shuffle_xor(d0, 4); d1 += simd_shuffle_xor(d1, 4); d2 += simd_shuffle_xor(d2, 4); dq += simd_shuffle_xor(dq, 4); \
            d0 += simd_shuffle_xor(d0, 2); d1 += simd_shuffle_xor(d1, 2); d2 += simd_shuffle_xor(d2, 2); dq += simd_shuffle_xor(dq, 2); \
            d0 += simd_shuffle_xor(d0, 1); d1 += simd_shuffle_xor(d1, 1); d2 += simd_shuffle_xor(d2, 1); dq += simd_shuffle_xor(dq, 1); \
            float i0 = sc_s[r][0], i1 = sc_s[r][1], i2 = sc_s[r][2], iq = sc_s[r][3]; \
            float gt = sc_s[r][10]; \
            float u0 = sc_s[r][11] * (v_s[r][0][rg] - gt * d0 * i0); \
            float u1 = sc_s[r][12] * (v_s[r][1][rg] - gt * d1 * i1 - sc_s[r][7] * u0); \
            float u2 = sc_s[r][13] * (v_s[r][2][rg] - gt * d2 * i2 - sc_s[r][8] * u0 - sc_s[r][9] * u1); \
            float yv = gt * dq * iq + sc_s[r][4] * u0 + sc_s[r][5] * u1 + sc_s[r][6] * u2; \
            if (seg == 0u) y_s[r][rg] = (bfloat)yv; \
            float c0 = u0 * i0, c1 = u1 * i1, c2 = u2 * i2; \
            for (int i = 0; i < 4; ++i) { \
                uint c = 4u * (seg + 8u * (uint)i); \
                float4 s_new = st[i] * gt; \
                s_new = fma(float4(c0), float4(*(const threadgroup bfloat4*)(&k_s[r][0][c])), s_new); \
                s_new = fma(float4(c1), float4(*(const threadgroup bfloat4*)(&k_s[r][1][c])), s_new); \
                s_new = fma(float4(c2), float4(*(const threadgroup bfloat4*)(&k_s[r][2][c])), s_new); \
                st[i] = s_new; \
            } \
            if (p.snap_tok != 0u && (t0 + r + 1u) == p.snap_tok) { \
                device float4* s_snap = (device float4*)(st_ring + (uint64_t)p.snap_slot * slot_elems + row_off); \
                for (int i = 0; i < 4; ++i) s_snap[seg + 8 * i] = st[i]; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        uint total_y = tt * DB; \
        for (uint idx = tid; idx < total_y; idx += NT) { \
            uint r = idx / DB; \
            uint j = idx % DB; \
            Y_out[(uint64_t)(t0 + r) * 1536ull + y_h_off + j] = y_s[r][j]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    device float4* s_out = (device float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + row_off); \
    for (int i = 0; i < 4; ++i) s_out[seg + 8 * i] = st[i]; \
}

DEFINE_GDP_GRAM_KERNEL(gdp_delta_h3_gram_db16, 16u)
DEFINE_GDP_GRAM_KERNEL(gdp_delta_h3_gram_db8, 8u)

// Save final 3 conv tokens into cur_slot AND optional snap_tok tail into snap_slot (zero-split prefix cache!)
struct GdpConvTailSnapParams {
    uint32_t B;
    uint32_t D;          // 16896
    uint32_t in_stride;  // 18432
    uint32_t cur_slot;
    uint32_t ring_slots;
    uint32_t snap_tok;   // 0 = disabled, else >= 3
    uint32_t snap_slot;  // 7
};

kernel void gdp_conv1d_save_tail_snap(
    device const bfloat* qkv_in   [[buffer(0)]],
    device bfloat* st_ring        [[buffer(1)]],
    constant GdpConvTailSnapParams& p [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.D) return;
    uint64_t slot_elems = 3ull * p.D;
    device bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;
    st_cur[0u * p.D + ch] = qkv_in[(uint64_t)(p.B - 3u) * p.in_stride + ch];
    st_cur[1u * p.D + ch] = qkv_in[(uint64_t)(p.B - 2u) * p.in_stride + ch];
    st_cur[2u * p.D + ch] = qkv_in[(uint64_t)(p.B - 1u) * p.in_stride + ch];
    if (p.snap_tok >= 3u && p.snap_tok <= p.B) {
        device bfloat* st_sn = st_ring + (uint64_t)p.snap_slot * slot_elems;
        st_sn[0u * p.D + ch] = qkv_in[(uint64_t)(p.snap_tok - 3u) * p.in_stride + ch];
        st_sn[1u * p.D + ch] = qkv_in[(uint64_t)(p.snap_tok - 2u) * p.in_stride + ch];
        st_sn[2u * p.D + ch] = qkv_in[(uint64_t)(p.snap_tok - 1u) * p.in_stride + ch];
    }
}

// --- 3. Zero-TG-Mem Register-Resident NAX DSA FlashPrefill (2 KB TG mem, 64 threads!) ---
// Supports BOTH dense causal (sparse_len == 0 or pos+1 <= sparse_len) AND sparse top-2048!
struct DsaRegParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    uint32_t qkv_stride;
    float    scale;
};

// Grid = (B, 1, 1), TG = (64 = 2 simdgroups splitting D=256 into [0..127] and [128..255]!)
kernel void dsa_sdpa_prefill_nax_reg(
    device const bfloat* qkv    [[buffer(0)]], // [B, 4608]
    device const bfloat* k_cache[[buffer(1)]], // [max_ctx, 256]
    device const bfloat* v_cache[[buffer(2)]], // [max_ctx, 256]
    device const int32_t* sel   [[buffer(3)]], // [B, 2048]
    device bfloat* out          [[buffer(4)]], // [B, 16, 256]
    constant DsaRegParams& p    [[buffer(5)]],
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
    constexpr int SB  = 32;
    threadgroup float xchg[2][8 * 32]; // ONLY 2 KB TG memory!

    const ushort dh = (ushort)sg;
    const short qid = (short)(lane >> 2);
    const short fm  = (short)((qid & 4) | ((lane >> 1) & 3));
    const short fn  = (short)(((qid & 2) | (lane & 1)) * 4);
    const short fcol = 2 * fn;
    const float scale2 = p.scale * 1.44269504089f; // scale * log2(e) for fast::exp2!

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

    // Preload Q into registers ONCE (4 chunks of 8 bfloats for h0 and h1!)
    vec<bfloat, 8> q_reg0[4], q_reg1[4];
    #pragma clang loop unroll(full)
    for (short jj = 0; jj < 4; ++jj) {
        q_reg0[jj] = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        q_reg1[jj] = *(const device vec<bfloat, 8>*)(qp1 + 32 * jj);
    }

    float max_s[2] = {-INFINITY, -INFINITY};
    float sum_s[2] = {0.0f, 0.0f};

    int nrow[4];
    int ncol[2][4];
    auto fetch = [&](int s0) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
            int idx = s0 + 16 * (r >> 1) + fm + 8 * (r & 1);
            nrow[r] = (idx < n_kv) ? (use_sp ? sb[idx] : idx) : -1;
        }
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                int idx = s0 + 16 * f + fn + j;
                ncol[f][j] = (idx < n_kv) ? (use_sp ? sb[idx] : idx) : -1;
            }
        }
    };
    fetch(0);

    for (int s0 = 0; s0 < n_kv; s0 += SB) {
        uint krow[4];
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) krow[r] = (uint)clamp(nrow[r], 0, kL - 1);

        bool vis[2][4];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                vis[f][j] = (ncol[f][j] >= 0 && ncol[f][j] <= pos && ncol[f][j] < kL);
            }
        }
        if (s0 + SB < n_kv) fetch(s0 + SB);

        auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;

        #pragma clang loop unroll(full)
        for (short jj = 0; jj < TDH / 2; ++jj) {
            const vec<bfloat, 8> qa = q_reg0[jj];
            const vec<bfloat, 8> qb2 = q_reg1[jj];
            const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[0] * 256ull + 32 * jj));
            const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[1] * 256ull + 32 * jj));
            const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[2] * 256ull + 32 * jj));
            const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + ((uint64_t)krow[3] * 256ull + 32 * jj));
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

        vec<float, 8> s[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }

        // Combine the two D=128 halves across the 2 simdgroups!
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
            threadgroup float* mine = xchg[dh];
            const threadgroup float* peer = xchg[1 - dh];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) mine[lane * 8 + i] = s[f][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) s[f][i] += peer[lane * 8 + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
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
            for (short f = 0; f < 2; ++f) {
                m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float new_max = max(max_s[i], m);
            float rs = 0.0f;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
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
        for (short f = 0; f < 2; ++f) {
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

// --- 4. 8-SG Large-Tile NAX BF16 GEMMs (128x64 & 64x128 for large B prefill!) ---
struct Bf16NaxR4Params { int32_t M, N, K; uint32_t flags; };

template <int BM, int BN, int NSG>
inline void gemm_bf16_nax_r4_impl(
    device bfloat* A, device bfloat* B, device uchar* C_raw,
    constant Bf16NaxR4Params& p, uint2 tgid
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

// Grid = (ceil(N/64), ceil(M/128)), TG = (256)
kernel void gemm_bf16_nax_128x64(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C_raw [[buffer(2)]],
    constant Bf16NaxR4Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_r4_impl<128, 64, 8>(A, B, C_raw, p, tgid); }

// Grid = (ceil(N/128), ceil(M/64)), TG = (256)
kernel void gemm_bf16_nax_64x128(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C_raw [[buffer(2)]],
    constant Bf16NaxR4Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_r4_impl<64, 128, 8>(A, B, C_raw, p, tgid); }

// --- 5. R4 Sorted MXFP4 MoE Prefill (uint4 16B loads, 1 scale/32 elems, BK=128 W2, BM=16 fast path, UltraFusion striping!) ---
struct MoeBucketR4Params { uint32_t top_k, N, K; float clamp_scale; };

inline void dequant_mxfp4_32_to_bf16(
    device const uchar* w_row, uint k_off, uchar sc_u8, threadgroup bfloat* dst
) {
    uint4 v = *(device const uint4*)(w_row + (k_off >> 1));
    float sc = e8m0_to_f32(sc_u8);
    *(threadgroup bfloat4*)(dst +  0u) = bfloat4(unpack_fp4_lo4(v.x) * sc);
    *(threadgroup bfloat4*)(dst +  4u) = bfloat4(unpack_fp4_hi4(v.x) * sc);
    *(threadgroup bfloat4*)(dst +  8u) = bfloat4(unpack_fp4_lo4(v.y) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(unpack_fp4_hi4(v.y) * sc);
    *(threadgroup bfloat4*)(dst + 16u) = bfloat4(unpack_fp4_lo4(v.z) * sc);
    *(threadgroup bfloat4*)(dst + 20u) = bfloat4(unpack_fp4_hi4(v.z) * sc);
    *(threadgroup bfloat4*)(dst + 24u) = bfloat4(unpack_fp4_lo4(v.w) * sc);
    *(threadgroup bfloat4*)(dst + 28u) = bfloat4(unpack_fp4_hi4(v.w) * sc);
}

// W1 R4: smW[128][64] (16 KB), TG=256 -> 1 full 32-elem scale group (uint4 16B load) per thread, 0 redundant scale reads, BM=16/32/64/128!
// Indirect Grid = (N/128 = 32, n_work, 1), TG = (256)
kernel void moe_mxfp4_w1_relu2_nax_sorted_r4(
    device bfloat* X_sorted         [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w1_all      [[buffer(3)]],
    device const uchar* s1_all      [[buffer(4)]],
    device bfloat* mid_sorted       [[buffer(5)]],
    constant MoeBucketR4Params& p   [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint wy = stripe_tile_id(tgid.y, ng.y);
    uint2 tile = work_tiles[wy];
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

    threadgroup bfloat smW[128][64]; // 16 KB
    uint r_idx = tid >> 1;           // 0..127 (each thread owns ONE full 32-elem MXFP4 group!)
    uint g_sub = tid & 1u;           // 0 or 1
    uint c_off = g_sub << 5;         // 0 or 32
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t rw = ew_base + (uint64_t)row_g * kb;
    uint64_t rs = es_base + (uint64_t)row_g * kg;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 128>());

    auto load_w_tile = [&](uint k) {
        if (valid_w) {
            dequant_mxfp4_32_to_bf16(w1_all + rw, k + c_off, s1_all[rs + (k >> 5) + g_sub], &smW[r_idx][c_off]);
        } else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 32u; u += 8u) *(threadgroup ulong2*)&smW[r_idx][c_off + u] = ulong2(0ull);
        }
    };

    if (cnt <= 16u) {
        constexpr auto desc = matmul2d_descriptor(16, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else if (cnt <= 32u) {
        constexpr auto desc = matmul2d_descriptor(32, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 64u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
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
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT0 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        auto cT1 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) { cT0[i] = 0.0f; cT1[i] = 0.0f; }
        for (uint k = 0u; k < p.K; k += 64u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA0_k = tA_dev.slice((int32_t)k, 0); auto mA1_k = tA_dev.slice((int32_t)k, 64);
            op.run(mA0_k, tW, cT0);
            op.run(mA1_k, tW, cT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) {
            auto idx = cT0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (col < p.N) {
                mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT0[i], p.clamp_scale);
                if (rr + 64u < cnt) mid_sorted[(uint64_t)(base + rr + 64u) * p.N + col] = (bfloat)clamped_relu2_f32(cT1[i], p.clamp_scale);
            }
        }
    }
}

// W2 R4 BK=128: smW[64][128] (16 KB, 2 TGs/core), HALF the barriers (64 vs 128!), uint4 16B loads, BM=16/32/64/128, UltraFusion striping!
// Indirect Grid = (N/64 = 12, n_work, 1), TG = (128)
kernel void moe_mxfp4_w2_nax_sorted_bk128(
    device bfloat* mid_sorted       [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2_all      [[buffer(4)]],
    device const uchar* s2_all      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeBucketR4Params& p   [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint wy = stripe_tile_id(tgid.y, ng.y);
    uint2 tile = work_tiles[wy];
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

    threadgroup bfloat smW[64][128]; // 16 KB -> 2 TGs/core, HALF the barriers!
    uint r_sub = tid >> 2;           // 0..31
    uint g_sub = tid & 3u;           // 0..3 (4 scale groups of 32 = 128 K-elems!)
    uint c_off = g_sub << 5;         // 0, 32, 64, 96
    uint row_g0 = n0 + r_sub, row_g1 = n0 + r_sub + 32u;
    bool valid_w0 = (row_g0 < p.N), valid_w1 = (row_g1 < p.N);
    uint64_t rw0 = ew_base + (uint64_t)row_g0 * kb, rs0 = es_base + (uint64_t)row_g0 * kg;
    uint64_t rw1 = ew_base + (uint64_t)row_g1 * kb, rs1 = es_base + (uint64_t)row_g1 * kg;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 128, 64>());

    auto load_w_tile = [&](uint k) {
        uint g = (k >> 5) + g_sub;
        if (valid_w0) dequant_mxfp4_32_to_bf16(w2_all + rw0, k + c_off, s2_all[rs0 + g], &smW[r_sub][c_off]);
        else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 32u; u += 8u) *(threadgroup ulong2*)&smW[r_sub][c_off + u] = ulong2(0ull); }
        if (valid_w1) dequant_mxfp4_32_to_bf16(w2_all + rw1, k + c_off, s2_all[rs1 + g], &smW[r_sub + 32u][c_off]);
        else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 32u; u += 8u) *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + u] = ulong2(0ull); }
    };

    if (cnt <= 16u) {
        constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else if (cnt <= 32u) {
        constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else if (cnt <= 64u) {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT0 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        auto cT1 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) { cT0[i] = 0.0f; cT1[i] = 0.0f; }
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA0_k = tA_dev.slice((int32_t)k, 0); auto mA1_k = tA_dev.slice((int32_t)k, 64);
            op.run(mA0_k, tW, cT0);
            op.run(mA1_k, tW, cT1);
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

// ============================================================================
// WAVE 1B: Unrolled Register-Resident TB=16 Gram GDP + FP4 Byte-Pair LUT + W1 BK=128 + 128x128 NAX
// ============================================================================

// Unrolled Register-Resident TB=16, DB=16 Gram-Matrix Householder-3 GDP (ZERO st[] array spill, HALF barriers!)
// Grid = (DV/16 = 4, H = 24, 1), TG = (128 = 4 sg)
kernel void gdp_delta_h3_gram_db16_tb16(
    device const bfloat* qkv_conv [[buffer(0)]],
    device const bfloat* db_in    [[buffer(1)]],
    device const bfloat* A_log    [[buffer(2)]],
    device const bfloat* dt_bias  [[buffer(3)]],
    device float* st_ring         [[buffer(4)]],
    device bfloat* Y_out          [[buffer(5)]],
    constant GdpGramParams& p     [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint DB  = 16u;
    constexpr uint TB  = 16u;
    constexpr uint NT  = 128u;
    constexpr uint NSG = 4u;

    uint dv0 = tgid.x * DB;
    uint h   = tgid.y;
    if (dv0 >= p.DV || h >= p.H) return;

    uint rg  = tid >> 3;  // 0..15
    uint seg = tid & 7u;  // 0..7

    // TG mem: k_s(12 KB) + q_s(4 KB) + v_s(3 KB) + sc_s(1 KB) + y_s(0.5 KB) = 20.5 KB!
    threadgroup bfloat k_s[TB][3][128];
    threadgroup bfloat q_s[TB][128];
    threadgroup float  v_s[TB][3][DB];
    threadgroup float  sc_s[TB][16];
    threadgroup bfloat y_s[TB][DB];

    uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK;
    uint64_t row_off = ((uint64_t)h * p.DV + (dv0 + rg)) * 128ull;

    // Explicit scalar float4 registers -> ZERO local memory spill!
    const device float4* s_in = (const device float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + row_off);
    float4 st0 = s_in[seg + 0u];
    float4 st1 = s_in[seg + 8u];
    float4 st2 = s_in[seg + 16u];
    float4 st3 = s_in[seg + 24u];

    const uint c0_off = 4u * (seg + 0u);
    const uint c1_off = 4u * (seg + 8u);
    const uint c2_off = 4u * (seg + 16u);
    const uint c3_off = 4u * (seg + 24u);

    float exp_A = metal::precise::exp((float)A_log[h]);
    float dt_b  = (float)dt_bias[h];

    const uint64_t QKV_STRIDE = 16896ull;
    const uint64_t DB_STRIDE  = 96ull;
    const uint64_t q_h_off    = (uint64_t)h * 128ull;
    const uint64_t k_h_off    = 3072ull + (uint64_t)h * 384ull;
    const uint64_t v_h_off    = 12288ull + (uint64_t)h * 192ull + (uint64_t)dv0;
    const uint64_t y_h_off    = (uint64_t)h * 64ull + (uint64_t)dv0;

    for (uint t0 = 0u; t0 < p.B; t0 += TB) {
        uint tt = min(TB, p.B - t0);

        // Load q & k using ulong2 (8 bfloats/load -> 2x fewer loads!)
        uint total_qk = tt * 64u; // tt * 4 * 16 ulong2s
        for (uint idx = tid; idx < total_qk; idx += NT) {
            uint r     = idx >> 6;
            uint rem   = idx & 63u;
            uint which = rem >> 4;   // 0..2: k0..2, 3: q
            uint c8    = (rem & 15u) << 3;
            uint64_t tok_base = (uint64_t)(t0 + r) * QKV_STRIDE;
            if (which < 3u) {
                *(threadgroup ulong2*)(&k_s[r][which][c8]) =
                    *(const device ulong2*)(qkv_conv + tok_base + k_h_off + (uint64_t)which * 128ull + c8);
            } else {
                *(threadgroup ulong2*)(&q_s[r][c8]) =
                    *(const device ulong2*)(qkv_conv + tok_base + q_h_off + c8);
            }
        }
        // Load v[tt][3][16] as bfloat4 (4 per row -> tt * 12 bfloat4s!)
        uint total_v4 = tt * 12u;
        for (uint idx = tid; idx < total_v4; idx += NT) {
            uint j4  = (idx & 3u) << 2;
            uint tmp = idx >> 2;
            uint hi  = tmp % 3u;
            uint r   = tmp / 3u;
            float4 vf = float4(*(const device bfloat4*)(qkv_conv + (uint64_t)(t0 + r) * QKV_STRIDE + v_h_off + (uint64_t)hi * 64ull + j4));
            *(threadgroup float4*)(&v_s[r][hi][j4]) = vf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Precompute norms + Gram + kq + gt + beta for all tt tokens in parallel across 4 SGs!
        for (uint r = sg; r < tt; r += NSG) {
            uint c = lane * 4u;
            float4 k0 = float4(*(const threadgroup bfloat4*)(&k_s[r][0][c]));
            float4 k1 = float4(*(const threadgroup bfloat4*)(&k_s[r][1][c]));
            float4 k2 = float4(*(const threadgroup bfloat4*)(&k_s[r][2][c]));
            float4 qv = float4(*(const threadgroup bfloat4*)(&q_s[r][c]));
            float n0  = simd_sum(dot(k0, k0));
            float n1  = simd_sum(dot(k1, k1));
            float n2  = simd_sum(dot(k2, k2));
            float nq  = simd_sum(dot(qv, qv));
            float kq0 = simd_sum(dot(k0, qv));
            float kq1 = simd_sum(dot(k1, qv));
            float kq2 = simd_sum(dot(k2, qv));
            float g01 = simd_sum(dot(k0, k1));
            float g02 = simd_sum(dot(k0, k2));
            float g12 = simd_sum(dot(k1, k2));
            if (lane == 0u) {
                float i0 = rsqrt(n0 + 1e-6f);
                float i1 = rsqrt(n1 + 1e-6f);
                float i2 = rsqrt(n2 + 1e-6f);
                float iq = rsqrt(nq + 1e-6f) * p.q_scale;
                sc_s[r][0] = i0; sc_s[r][1] = i1; sc_s[r][2] = i2; sc_s[r][3] = iq;
                sc_s[r][4] = kq0 * i0 * iq; sc_s[r][5] = kq1 * i1 * iq; sc_s[r][6] = kq2 * i2 * iq;
                sc_s[r][7] = g01 * i0 * i1; sc_s[r][8] = g02 * i0 * i2; sc_s[r][9] = g12 * i1 * i2;
                device const bfloat* db_t = db_in + (uint64_t)(t0 + r) * DB_STRIDE;
                float g = -exp_A * softplus_f32((float)db_t[h] + dt_b);
                sc_s[r][10] = metal::exp(g);
                sc_s[r][11] = sigmoid_f32((float)db_t[24u + h * 3u + 0u]);
                sc_s[r][12] = sigmoid_f32((float)db_t[24u + h * 3u + 1u]);
                sc_s[r][13] = sigmoid_f32((float)db_t[24u + h * 3u + 2u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fully register-resident recurrence over tt tokens!
        for (uint r = 0u; r < tt; ++r) {
            float4 k0_0 = float4(*(const threadgroup bfloat4*)(&k_s[r][0][c0_off]));
            float4 k0_1 = float4(*(const threadgroup bfloat4*)(&k_s[r][0][c1_off]));
            float4 k0_2 = float4(*(const threadgroup bfloat4*)(&k_s[r][0][c2_off]));
            float4 k0_3 = float4(*(const threadgroup bfloat4*)(&k_s[r][0][c3_off]));
            float4 k1_0 = float4(*(const threadgroup bfloat4*)(&k_s[r][1][c0_off]));
            float4 k1_1 = float4(*(const threadgroup bfloat4*)(&k_s[r][1][c1_off]));
            float4 k1_2 = float4(*(const threadgroup bfloat4*)(&k_s[r][1][c2_off]));
            float4 k1_3 = float4(*(const threadgroup bfloat4*)(&k_s[r][1][c3_off]));
            float4 k2_0 = float4(*(const threadgroup bfloat4*)(&k_s[r][2][c0_off]));
            float4 k2_1 = float4(*(const threadgroup bfloat4*)(&k_s[r][2][c1_off]));
            float4 k2_2 = float4(*(const threadgroup bfloat4*)(&k_s[r][2][c2_off]));
            float4 k2_3 = float4(*(const threadgroup bfloat4*)(&k_s[r][2][c3_off]));
            float4 q_0  = float4(*(const threadgroup bfloat4*)(&q_s[r][c0_off]));
            float4 q_1  = float4(*(const threadgroup bfloat4*)(&q_s[r][c1_off]));
            float4 q_2  = float4(*(const threadgroup bfloat4*)(&q_s[r][c2_off]));
            float4 q_3  = float4(*(const threadgroup bfloat4*)(&q_s[r][c3_off]));

            float4 a0 = fma(st3, k0_3, fma(st2, k0_2, fma(st1, k0_1, st0 * k0_0)));
            float4 a1 = fma(st3, k1_3, fma(st2, k1_2, fma(st1, k1_1, st0 * k1_0)));
            float4 a2 = fma(st3, k2_3, fma(st2, k2_2, fma(st1, k2_1, st0 * k2_0)));
            float4 aq = fma(st3, q_3,  fma(st2, q_2,  fma(st1, q_1,  st0 * q_0)));

            float d0 = (a0.x + a0.y) + (a0.z + a0.w);
            float d1 = (a1.x + a1.y) + (a1.z + a1.w);
            float d2 = (a2.x + a2.y) + (a2.z + a2.w);
            float dq = (aq.x + aq.y) + (aq.z + aq.w);

            d0 += simd_shuffle_xor(d0, 4); d1 += simd_shuffle_xor(d1, 4); d2 += simd_shuffle_xor(d2, 4); dq += simd_shuffle_xor(dq, 4);
            d0 += simd_shuffle_xor(d0, 2); d1 += simd_shuffle_xor(d1, 2); d2 += simd_shuffle_xor(d2, 2); dq += simd_shuffle_xor(dq, 2);
            d0 += simd_shuffle_xor(d0, 1); d1 += simd_shuffle_xor(d1, 1); d2 += simd_shuffle_xor(d2, 1); dq += simd_shuffle_xor(dq, 1);

            float i0 = sc_s[r][0], i1 = sc_s[r][1], i2 = sc_s[r][2], iq = sc_s[r][3];
            float gt = sc_s[r][10];
            float u0 = sc_s[r][11] * (v_s[r][0][rg] - gt * d0 * i0);
            float u1 = sc_s[r][12] * (v_s[r][1][rg] - gt * d1 * i1 - sc_s[r][7] * u0);
            float u2 = sc_s[r][13] * (v_s[r][2][rg] - gt * d2 * i2 - sc_s[r][8] * u0 - sc_s[r][9] * u1);
            float yv = gt * dq * iq + sc_s[r][4] * u0 + sc_s[r][5] * u1 + sc_s[r][6] * u2;
            if (seg == 0u) y_s[r][rg] = (bfloat)yv;

            float c0 = u0 * i0, c1 = u1 * i1, c2 = u2 * i2;
            st0 = fma(float4(c2), k2_0, fma(float4(c1), k1_0, fma(float4(c0), k0_0, st0 * gt)));
            st1 = fma(float4(c2), k2_1, fma(float4(c1), k1_1, fma(float4(c0), k0_1, st1 * gt)));
            st2 = fma(float4(c2), k2_2, fma(float4(c1), k1_2, fma(float4(c0), k0_2, st2 * gt)));
            st3 = fma(float4(c2), k2_3, fma(float4(c1), k1_3, fma(float4(c0), k0_3, st3 * gt)));

            if (p.snap_tok != 0u && (t0 + r + 1u) == p.snap_tok) {
                device float4* s_snap = (device float4*)(st_ring + (uint64_t)p.snap_slot * slot_elems + row_off);
                s_snap[seg + 0u]  = st0;
                s_snap[seg + 8u]  = st1;
                s_snap[seg + 16u] = st2;
                s_snap[seg + 24u] = st3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced bfloat4 store of Y[tt][16] (tt * 4 bfloat4s!)
        uint total_y4 = tt * 4u;
        for (uint idx = tid; idx < total_y4; idx += NT) {
            uint r  = idx >> 2;
            uint j4 = (idx & 3u) << 2;
            *(device bfloat4*)(Y_out + (uint64_t)(t0 + r) * 1536ull + y_h_off + j4) = *(threadgroup bfloat4*)(&y_s[r][j4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4* s_out = (device float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + row_off);
    s_out[seg + 0u]  = st0;
    s_out[seg + 8u]  = st1;
    s_out[seg + 16u] = st2;
    s_out[seg + 24u] = st3;
}

// Fast 4dv GDP with In-Pass Snapshot support (100% bit-identical to R3 gdp_delta_h3_4dv!)
kernel void gdp_delta_h3_4dv_snap(
    device const bfloat* qkv_conv [[buffer(0)]],
    device const bfloat* db_in    [[buffer(1)]],
    device const bfloat* A_log    [[buffer(2)]],
    device const bfloat* dt_bias  [[buffer(3)]],
    device float* st_ring         [[buffer(4)]],
    device bfloat* Y_out          [[buffer(5)]],
    constant GdpGramParams& p     [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint dv0 = tgid.x * 8u + sg * 4u;
    uint h   = tgid.y;
    if (dv0 >= p.DV || h >= p.H) return;

    uint dk0 = lane * 4u;
    uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK;
    uint64_t row_off = ((uint64_t)h * p.DV + dv0) * p.DK + dk0;
    uint64_t base_st = (uint64_t)p.cur_slot * slot_elems + row_off;
    float4 st0 = *(device const float4*)(st_ring + base_st + 0ull * p.DK);
    float4 st1 = *(device const float4*)(st_ring + base_st + 1ull * p.DK);
    float4 st2 = *(device const float4*)(st_ring + base_st + 2ull * p.DK);
    float4 st3 = *(device const float4*)(st_ring + base_st + 3ull * p.DK);

    float exp_A = metal::precise::exp((float)A_log[h]);
    float dt_b  = (float)dt_bias[h];

    const uint64_t QKV_STRIDE = 16896ull;
    const uint64_t DB_STRIDE  = 96ull;

    for (uint t = 0u; t < p.B; ++t) {
        device const bfloat* qkv_t = qkv_conv + (uint64_t)t * QKV_STRIDE;
        device const bfloat* db_t  = db_in    + (uint64_t)t * DB_STRIDE;

        float g = -exp_A * softplus_f32((float)db_t[h] + dt_b);
        float eg = metal::exp(g);
        st0 *= eg; st1 *= eg; st2 *= eg; st3 *= eg;

        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 3u; ++hi) {
            uint64_t k_off = 3072ull + ((uint64_t)h * 3u + hi) * 128ull + dk0;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + k_off));
            float k_inv = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            kv *= k_inv;

            uint64_t v_off = 12288ull + ((uint64_t)h * 3u + hi) * 64ull + dv0;
            float4 v4 = float4(*(device const bfloat4*)(qkv_t + v_off));
            float beta = sigmoid_f32((float)db_t[24u + h * 3u + hi]);

            float d0 = (v4.x - simd_sum(dot(st0, kv))) * beta;
            float d1 = (v4.y - simd_sum(dot(st1, kv))) * beta;
            float d2 = (v4.z - simd_sum(dot(st2, kv))) * beta;
            float d3 = (v4.w - simd_sum(dot(st3, kv))) * beta;
            st0 = fma(kv, d0, st0);
            st1 = fma(kv, d1, st1);
            st2 = fma(kv, d2, st2);
            st3 = fma(kv, d3, st3);
        }

        float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)h * 128ull + dk0));
        float q_inv = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
        qv *= q_inv;
        float o0 = simd_sum(dot(st0, qv));
        float o1 = simd_sum(dot(st1, qv));
        float o2 = simd_sum(dot(st2, qv));
        float o3 = simd_sum(dot(st3, qv));
        if (lane == 0u) {
            *(device bfloat4*)(Y_out + (uint64_t)t * 1536ull + h * 64u + dv0) = bfloat4(float4(o0, o1, o2, o3));
        }

        if (p.snap_tok != 0u && (t + 1u) == p.snap_tok) {
            uint64_t sn_st = (uint64_t)p.snap_slot * slot_elems + row_off;
            *(device float4*)(st_ring + sn_st + 0ull * p.DK) = st0;
            *(device float4*)(st_ring + sn_st + 1ull * p.DK) = st1;
            *(device float4*)(st_ring + sn_st + 2ull * p.DK) = st2;
            *(device float4*)(st_ring + sn_st + 3ull * p.DK) = st3;
        }
    }

    *(device float4*)(st_ring + base_st + 0ull * p.DK) = st0;
    *(device float4*)(st_ring + base_st + 1ull * p.DK) = st1;
    *(device float4*)(st_ring + base_st + 2ull * p.DK) = st2;
    *(device float4*)(st_ring + base_st + 3ull * p.DK) = st3;
}

// 128x128 8-SG NAX BF16 GEMM for large prefill matrices!
kernel void gemm_bf16_nax_128x128(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device uchar* C_raw [[buffer(2)]],
    constant Bf16NaxR4Params& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_r4_impl<128, 128, 8>(A, B, C_raw, p, tgid); }

// W1 R4B BK=128 (BN=64, BK=128, smW[64][128]=16KB, TG=128 -> ONLY 6 K-iters / 12 barriers for K=768!)
// Indirect Grid = (N/64 = 64, n_work, 1), TG = (128)
kernel void moe_mxfp4_w1_relu2_nax_bk128(
    device bfloat* X_sorted         [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint2* work_tiles  [[buffer(2)]],
    device const uchar* w1_all      [[buffer(3)]],
    device const uchar* s1_all      [[buffer(4)]],
    device bfloat* mid_sorted       [[buffer(5)]],
    constant MoeBucketR4Params& p   [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ng   [[threadgroups_per_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint wy = stripe_tile_id(tgid.y, ng.y);
    uint2 tile = work_tiles[wy];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(128u, end - base);
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 4u) {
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

    threadgroup bfloat smW[64][128]; // 16 KB
    uint r_sub = tid >> 2;           // 0..31
    uint g_sub = tid & 3u;           // 0..3
    uint c_off = g_sub << 5;         // 0, 32, 64, 96
    uint row_g0 = n0 + r_sub, row_g1 = n0 + r_sub + 32u;
    bool valid_w0 = (row_g0 < p.N), valid_w1 = (row_g1 < p.N);
    uint64_t rw0 = ew_base + (uint64_t)row_g0 * kb, rs0 = es_base + (uint64_t)row_g0 * kg;
    uint64_t rw1 = ew_base + (uint64_t)row_g1 * kb, rs1 = es_base + (uint64_t)row_g1 * kg;

    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)base * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 128, 64>());

    auto load_w_tile = [&](uint k) {
        uint g = (k >> 5) + g_sub;
        if (valid_w0) dequant_mxfp4_32_to_bf16(w1_all + rw0, k + c_off, s1_all[rs0 + g], &smW[r_sub][c_off]);
        else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 32u; u += 8u) *(threadgroup ulong2*)&smW[r_sub][c_off + u] = ulong2(0ull);
        }
        if (valid_w1) dequant_mxfp4_32_to_bf16(w1_all + rw1, k + c_off, s1_all[rs1 + g], &smW[r_sub + 32u][c_off]);
        else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 32u; u += 8u) *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + u] = ulong2(0ull);
        }
    };

    if (cnt <= 16u) {
        constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else if (cnt <= 32u) {
        constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else if (cnt <= 64u) {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_dev.slice((int32_t)k, 0); op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT[i], p.clamp_scale);
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA0 = tA_dev.slice(0, 0);
        auto cT0 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        auto cT1 = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) { cT0[i] = 0.0f; cT1[i] = 0.0f; }
        for (uint k = 0u; k < p.K; k += 128u) {
            load_w_tile(k);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA0_k = tA_dev.slice((int32_t)k, 0); auto mA1_k = tA_dev.slice((int32_t)k, 64);
            op.run(mA0_k, tW, cT0);
            op.run(mA1_k, tW, cT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) {
            auto idx = cT0.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (col < p.N) {
                mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)clamped_relu2_f32(cT0[i], p.clamp_scale);
                if (rr + 64u < cnt) mid_sorted[(uint64_t)(base + rr + 64u) * p.N + col] = (bfloat)clamped_relu2_f32(cT1[i], p.clamp_scale);
            }
        }
    }
}

// ============================================================================
// WAVE 2B + WAVE 3: Fused MTP Embed+NormConcat, Dual RMSNorm, Unrolled W2 B=1,
//                   Single-CB GPU Stochastic Candidate Sampler (Exact min_p / T>0!)
// ============================================================================

// Fused Token Embedding + [RMSNorm(e, we), RMSNorm(h, wh)] -> [B, 2*D] (saves 1 dispatch + 1 barrier/draft step!)
struct MtpEmbCatParams { uint32_t B, D; float eps; };

// Grid = (B), TG = (256)
kernel void mtp_embed_norm_concat_bf16(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device const bfloat* h        [[buffer(2)]],
    device const bfloat* we       [[buffer(3)]],
    device const bfloat* wh       [[buffer(4)]],
    device bfloat* out            [[buffer(5)]],
    constant MtpEmbCatParams& p   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint32_t token_id = (uint32_t)tok_ids[b];
    device const bfloat* eb = table + (uint64_t)token_id * p.D;
    device const bfloat* hb = h + (uint64_t)b * p.D;
    device bfloat* ob = out + (uint64_t)b * (2u * p.D);

    bfloat4 e_reg[4], h_reg[4];
    float sse = 0.0f, ssh = 0.0f;
    uint k = 0u;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u, ++k) {
        bfloat4 be = *(device const bfloat4*)(eb + d);
        bfloat4 bh = *(device const bfloat4*)(hb + d);
        e_reg[k] = be; h_reg[k] = bh;
        float4 ve = float4(be), vh = float4(bh);
        sse += dot(ve, ve);
        ssh += dot(vh, vh);
    }
    threadgroup float sbuf[8];
    float inve = rsqrt(block_sum<256>(sse, sbuf, lane, sg) / (float)p.D + p.eps);
    float invh = rsqrt(block_sum<256>(ssh, sbuf, lane, sg) / (float)p.D + p.eps);
    k = 0u;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u, ++k) {
        float4 nwe = float4(*(device const bfloat4*)(we + d));
        float4 nwh = float4(*(device const bfloat4*)(wh + d));
        *(device bfloat4*)(ob + d)       = bfloat4(float4(e_reg[k]) * inve * nwe);
        *(device bfloat4*)(ob + p.D + d) = bfloat4(float4(h_reg[k]) * invh * nwh);
    }
}

// Fused Dual RMSNorm on the SAME input x -> y1 = RMSNorm(x, w1), y2 = RMSNorm(x, w2) (1-pass register cached!)
// Grid = (B), TG = (256)
kernel void rms_norm2_bf16(
    device const bfloat* x  [[buffer(0)]],
    device const bfloat* w1 [[buffer(1)]],
    device const bfloat* w2 [[buffer(2)]],
    device bfloat* y1       [[buffer(3)]],
    device bfloat* y2       [[buffer(4)]],
    constant MtpEmbCatParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xb = x + (uint64_t)b * p.D;
    device bfloat* o1 = y1 + (uint64_t)b * p.D;
    device bfloat* o2 = y2 + (uint64_t)b * p.D;

    bfloat4 x_reg[4];
    float ss = 0.0f;
    uint k = 0u;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u, ++k) {
        bfloat4 bx = *(device const bfloat4*)(xb + d);
        x_reg[k] = bx;
        float4 vx = float4(bx);
        ss += dot(vx, vx);
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    k = 0u;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u, ++k) {
        float4 vx = float4(x_reg[k]) * inv;
        *(device bfloat4*)(o1 + d) = bfloat4(vx * float4(*(device const bfloat4*)(w1 + d)));
        *(device bfloat4*)(o2 + d) = bfloat4(vx * float4(*(device const bfloat4*)(w2 + d)));
    }
}

// 2x K-unrolled B=1 MXFP4 MoE W2 (K=4096 -> kb0 += 512, matches verify_w2_r3 fast path!)
// Grid = (ceil(N/8), top_k=10), TG = (128)
struct MoeB1R4Params { uint32_t B, top_k, N, K; float clamp_scale; };

kernel void moe_mxfp4_w2_b1_r4(
    device const bfloat* mid     [[buffer(0)]],
    device const uint32_t* eids  [[buffer(1)]],
    device const uchar* w2_all   [[buffer(2)]],
    device const uchar* s2_all   [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    constant MoeB1R4Params& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint k_slot = tgid.y;
    if (rb >= p.N || k_slot >= p.top_k) return;
    uint e = eids[k_slot];
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* w0 = w2_all + br0 * kb; device const uchar* w1 = w2_all + br1 * kb;
    device const uchar* s0 = s2_all + br0 * kg; device const uchar* s1 = s2_all + br1 * kg;
    device const bfloat* mp = mid + (uint64_t)k_slot * p.K;

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 5) + ((lane & 3u) << 3);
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
        device bfloat* dst = out + (uint64_t)k_slot * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

// Single-CB Exact GPU Stochastic Candidate Sampler for T>0 (top_p==1, top_k==0, min_p>=0)!
// Reads extracted candidates from row `dst_row` (max 512), computes exact exp((v - rmax)/T) >= min_p,
// samples 1 token using host-provided uniform u in [0, 1), writes sampled token ID to out_tok[0]!
// Grid = (1), TG = (256) -> < 5 microseconds!
struct GpuSampleCandParams {
    uint32_t max_cand; // 512
    float    inv_t;    // 1.0f / T
    float    min_p;    // e.g. 0.005f
    float    u_rand;   // uniform in [0, 1)
};

kernel void gpu_sample_filtered_cand(
    device const float* row_max     [[buffer(0)]], // &s_cand_rmax_[row]
    device const uint32_t* cand_cnt [[buffer(1)]], // &s_cand_cnt_[row]
    device const float* cand_val    [[buffer(2)]], // &s_cand_val_[row * 512]
    device const int32_t* cand_idx  [[buffer(3)]], // &s_cand_idx_[row * 512]
    device int32_t* out_tok         [[buffer(4)]], // &s_mtp_draft_ids_[k]
    constant GpuSampleCandParams& p [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint cnt = min(cand_cnt[0], p.max_cand);
    float rmax = row_max[0];
    threadgroup float sm_e[512];
    threadgroup int32_t sm_id[512];

    float local_sum = 0.0f;
    for (uint i = tid; i < cnt; i += 256u) {
        float v = cand_val[i];
        float e = metal::exp((v - rmax) * p.inv_t);
        if (e < p.min_p) e = 0.0f;
        sm_e[i] = e;
        sm_id[i] = cand_idx[i];
        local_sum += e;
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(local_sum, sbuf, lane, sg);
    if (tid == 0u) {
        if (cnt == 0u || total <= 1e-30f) {
            out_tok[0] = (cnt > 0u) ? sm_id[0] : 0;
            return;
        }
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
    }
}
