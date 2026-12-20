#include "common.metal"

// ============================================================================
// kernels_nemochonk.metal — Bare-Metal Metal 4.1 Kernels for NemoChonk-Nano-95B
// ============================================================================

// --- 0. GPU First-Touch ---
kernel void first_touch_pages(
    device const uint* base [[buffer(0)]],
    device uint* sink       [[buffer(1)]],
    constant uint64_t& n_pages [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    uint acc = 0u;
    for (uint64_t p = gid; p < n_pages; p += 65536ull) {
        acc ^= base[p * 4096ull];
    }
    if (gid == 0u) sink[0] = acc;
}

// --- 1. Embedding & Wide Residual (num_residuals = 3) ---

struct EmbedParams { uint32_t B, H, num_streams; };

// Reads tok_embeddings[tok_ids[b]] -> writes replicated into [B, num_streams, H]
// Grid = (ceil(H/4 / 256), B, 1), TG = (256)
kernel void embed_wide_init(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant EmbedParams& p       [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint d = gid.x * 4u, b = gid.y;
    if (b >= p.B || d >= p.H) return;
    uint32_t tid = (uint32_t)tok_ids[b];
    bfloat4 v = *(device const bfloat4*)(table + (uint64_t)tid * p.H + d);
    uint64_t dst_b = (uint64_t)b * p.num_streams * p.H;
    for (uint s = 0u; s < p.num_streams; ++s) {
        *(device bfloat4*)(out + dst_b + (uint64_t)s * p.H + d) = v;
    }
}

struct WideResParams {
    uint32_t B;
    uint32_t H;          // 3072
    uint32_t flags;      // bit0: do_write, bit1: has_extra_upd, bit2: do_read1, bit3: do_read2
    float    max_forget; // 0.1
    float    eps;        // 1e-5
};

// Fused Wide Residual Write (+ optional extra_update) + up to 2 Read + RMSNorm!
// Matches MistralLarge5 WideResidualConnection + WideResidualReadout bit-for-bit!
// Grid = (B, 1, 1), TG = (256)
kernel void wide_res_write_read_norm(
    device bfloat* streams          [[buffer(0)]], // [B, 3, H] in-place updated if do_write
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
    constant WideResParams& p       [[buffer(11)]],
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

    // Pass 1: update streams in-place + accumulate sum-of-squares for read1 & read2
    float ss1 = 0.0f, ss2 = 0.0f;
    for (uint d = tid * 4u; d < p.H; d += 256u * 4u) {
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
            float4 m1 = float4(bfloat4(x0 * f1[0] + x1 * f1[1] + x2 * f1[2]));
            ss1 += dot(m1, m1);
        }
        if (do_r2) {
            float4 m2 = float4(bfloat4(x0 * f2[0] + x1 * f2[1] + x2 * f2[2]));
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
    for (uint d = tid * 4u; d < p.H; d += 256u * 4u) {
        float4 x0 = float4(*(device const bfloat4*)(sb0 + d));
        float4 x1 = float4(*(device const bfloat4*)(sb1 + d));
        float4 x2 = float4(*(device const bfloat4*)(sb2 + d));
        if (do_r1) {
            float4 m1 = float4(bfloat4(x0 * f1[0] + x1 * f1[1] + x2 * f1[2]));
            float4 nw = float4(*(device const bfloat4*)(norm1_w + d));
            *(device bfloat4*)(o1 + d) = bfloat4(m1 * inv1 * nw);
        }
        if (do_r2) {
            float4 m2 = float4(bfloat4(x0 * f2[0] + x1 * f2[1] + x2 * f2[2]));
            float4 nw = float4(*(device const bfloat4*)(norm2_w + d));
            *(device bfloat4*)(o2 + d) = bfloat4(m2 * inv2 * nw);
        }
    }
}

// --- 2. Basic Norms, Elementwise, MTP Norm+Concat ---

struct RmsParams { uint32_t B, D; float eps; };

// Grid = (B), TG = (256)
kernel void rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsParams& p  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xb = x + (uint64_t)b * p.D;
    device bfloat* yb = y + (uint64_t)b * p.D;
    float ss = 0.0f;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(xb + d));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(xb + d));
        float4 nw = float4(*(device const bfloat4*)(w + d));
        *(device bfloat4*)(yb + d) = bfloat4(v * inv * nw);
    }
}

// Fused residual += delta; out = RMSNorm(residual, w) for MTP single residual!
// Grid = (B), TG = (256)
kernel void rms_norm_res_add_bf16(
    device const bfloat* delta [[buffer(0)]],
    device bfloat* residual    [[buffer(1)]],
    device const bfloat* w     [[buffer(2)]],
    device bfloat* out         [[buffer(3)]],
    constant RmsParams& p      [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* db = delta + (uint64_t)b * p.D;
    device bfloat* rb = residual + (uint64_t)b * p.D;
    device bfloat* ob = out + (uint64_t)b * p.D;
    float ss = 0.0f;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        bfloat4 r = bfloat4(float4(*(device const bfloat4*)(rb + d)) + float4(*(device const bfloat4*)(db + d)));
        *(device bfloat4*)(rb + d) = r;
        float4 rf = float4(r);
        ss += dot(rf, rf);
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 rf = float4(*(device const bfloat4*)(rb + d));
        float4 nw = float4(*(device const bfloat4*)(w + d));
        *(device bfloat4*)(ob + d) = bfloat4(rf * inv * nw);
    }
}

// Fused residual += (a + b); out = RMSNorm(residual, w) (exact BF16 rounding match to vec_add + rms_norm_res_add!)
// Grid = (B), TG = (256)
kernel void rms_norm_res_add2_bf16(
    device const bfloat* a     [[buffer(0)]],
    device const bfloat* b_in  [[buffer(1)]],
    device bfloat* residual    [[buffer(2)]],
    device const bfloat* w     [[buffer(3)]],
    device bfloat* out         [[buffer(4)]],
    constant RmsParams& p      [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* ab = a + (uint64_t)b * p.D;
    device const bfloat* bb = b_in + (uint64_t)b * p.D;
    device bfloat* rb = residual + (uint64_t)b * p.D;
    device bfloat* ob = out + (uint64_t)b * p.D;
    float ss = 0.0f;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        bfloat4 sum = bfloat4(float4(*(device const bfloat4*)(ab + d)) + float4(*(device const bfloat4*)(bb + d)));
        bfloat4 r = bfloat4(float4(*(device const bfloat4*)(rb + d)) + float4(sum));
        *(device bfloat4*)(rb + d) = r;
        float4 rf = float4(r);
        ss += dot(rf, rf);
    }
    threadgroup float sbuf[8];
    float inv = rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 rf = float4(*(device const bfloat4*)(rb + d));
        float4 nw = float4(*(device const bfloat4*)(w + d));
        *(device bfloat4*)(ob + d) = bfloat4(rf * inv * nw);
    }
}

// MTP Megatron norm + concat: [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> [B, 2*D]
// Grid = (B), TG = (256)
kernel void mtp_norm_concat_bf16(
    device const bfloat* e     [[buffer(0)]],
    device const bfloat* h     [[buffer(1)]],
    device const bfloat* we    [[buffer(2)]],
    device const bfloat* wh    [[buffer(3)]],
    device bfloat* out         [[buffer(4)]],
    constant RmsParams& p      [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* eb = e + (uint64_t)b * p.D;
    device const bfloat* hb = h + (uint64_t)b * p.D;
    device bfloat* ob = out + (uint64_t)b * (2u * p.D);
    float sse = 0.0f, ssh = 0.0f;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 ve = float4(*(device const bfloat4*)(eb + d));
        float4 vh = float4(*(device const bfloat4*)(hb + d));
        sse += dot(ve, ve);
        ssh += dot(vh, vh);
    }
    threadgroup float sbuf[8];
    float inve = rsqrt(block_sum<256>(sse, sbuf, lane, sg) / (float)p.D + p.eps);
    float invh = rsqrt(block_sum<256>(ssh, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 ve = float4(*(device const bfloat4*)(eb + d));
        float4 vh = float4(*(device const bfloat4*)(hb + d));
        float4 nwe = float4(*(device const bfloat4*)(we + d));
        float4 nwh = float4(*(device const bfloat4*)(wh + d));
        *(device bfloat4*)(ob + d)       = bfloat4(ve * inve * nwe);
        *(device bfloat4*)(ob + p.D + d) = bfloat4(vh * invh * nwh);
    }
}

struct ElemParams { uint32_t n; float scale; };

// In-place clamped_relu2(16.0) on BF16 tensor
// Grid = (ceil(n / 1024)), TG = (256)
kernel void clamped_relu2_bf16(
    device bfloat* x        [[buffer(0)]],
    constant ElemParams& p  [[buffer(1)]],
    uint gid                [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i >= p.n) return;
    float4 v = float4(*(device const bfloat4*)(x + i));
    float4 y = float4(
        clamped_relu2_f32(v.x, p.scale),
        clamped_relu2_f32(v.y, p.scale),
        clamped_relu2_f32(v.z, p.scale),
        clamped_relu2_f32(v.w, p.scale)
    );
    *(device bfloat4*)(x + i) = bfloat4(y);
}

kernel void vec_add_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant uint32_t& n   [[buffer(3)]],
    uint gid               [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i >= n) return;
    float4 va = float4(*(device const bfloat4*)(a + i));
    float4 vb = float4(*(device const bfloat4*)(b + i));
    *(device bfloat4*)(out + i) = bfloat4(va + vb);
}

// --- 3. UltraFusion-Striped BF16 GEMV (B=1 & B=2..8) + SLC-Resident Q4 Draft LM-Head ---

struct GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_f32
};

// Fast 128-thread BF16 GEMV (B=1): 4 sg * 2 rows/sg = 8 rows/TG, 2x K-unroll (512 elems/iter = 16 BF16/lane!)
// flags bit0: out_is_f32, bit1: apply clamped_relu2(16.0) before BF16 store
// Grid = (ceil(N/8), 1), TG = (128)
kernel void gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device uchar* Y_raw      [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    uint l_col = lane * 16u;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        if (col < p.K) {
            ulong2 xv0 = *(device const ulong2*)(X + col);
            ulong2 xv1 = *(device const ulong2*)(X + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xv0.x)), x1 = float4(as_type<bfloat4>(xv0.y));
            float4 x2 = float4(as_type<bfloat4>(xv1.x)), x3 = float4(as_type<bfloat4>(xv1.y));
            ulong2 u0a = *(device const ulong2*)(w0 + col);
            ulong2 u0b = *(device const ulong2*)(w0 + col + 8u);
            ulong2 u1a = *(device const ulong2*)(w1 + col);
            ulong2 u1b = *(device const ulong2*)(w1 + col + 8u);
            a0 += dot(float4(as_type<bfloat4>(u0a.x)), x0) + dot(float4(as_type<bfloat4>(u0a.y)), x1)
                + dot(float4(as_type<bfloat4>(u0b.x)), x2) + dot(float4(as_type<bfloat4>(u0b.y)), x3);
            a1 += dot(float4(as_type<bfloat4>(u1a.x)), x0) + dot(float4(as_type<bfloat4>(u1a.y)), x1)
                + dot(float4(as_type<bfloat4>(u1b.x)), x2) + dot(float4(as_type<bfloat4>(u1b.y)), x3);
        }
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.flags & 1u) {
            device float* yf = (device float*)Y_raw;
            yf[r0] = o0;
            if (rb + 1u < p.N) yf[r1] = o1;
        } else {
            if (p.flags & 2u) { o0 = clamped_relu2_f32(o0, 16.0f); o1 = clamped_relu2_f32(o1, 16.0f); }
            device bfloat* yb = (device bfloat*)Y_raw;
            yb[r0] = (bfloat)o0;
            if (rb + 1u < p.N) yb[r1] = (bfloat)o1;
        }
    }
}

template <uint NB>
inline void gemv_bf16_mb_unrolled(
    device const bfloat* X, device const bfloat* w0, device const bfloat* w1,
    device uchar* Y_raw, uint b0, uint r0, uint r1, uint rb, constant GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    if (NB <= 4u) {
        // 2x K-unroll (512 elems/iter = 16 BF16/lane, matching gemv_bf16_b1 reduction order & latency hiding!)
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
    } else {
        uint l_col = lane * 8u;
        for (uint kb = 0u; kb < p.K; kb += 256u) {
            uint col = kb + l_col;
            if (col < p.K) {
                ulong2 u0 = *(device const ulong2*)(w0 + col);
                ulong2 u1 = *(device const ulong2*)(w1 + col);
                float4 f0a = float4(as_type<bfloat4>(u0.x)), f0b = float4(as_type<bfloat4>(u0.y));
                float4 f1a = float4(as_type<bfloat4>(u1.x)), f1b = float4(as_type<bfloat4>(u1.y));
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < NB; ++i) {
                    ulong2 xv = *(device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + col);
                    float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
                    a0[i] += dot(f0a, x0) + dot(f0b, x1);
                    a1[i] += dot(f1a, x0) + dot(f1b, x1);
                }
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

template <uint NB>
inline void gemv_bf16_mb_1r_unrolled(
    device const bfloat* X, device const bfloat* w0,
    device uchar* Y_raw, uint b0, uint r0, constant GemvParams& p, uint lane
) {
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

// Zero-spill 1-row/sg BF16 GEMV for B=5..8: 8 sg * 1 row/sg = 8 rows/TG, 2x K-unroll (matches gemv_bf16_b1 reduction!)
// Grid = (ceil(N/8), ceil(B/8)), TG = (256)
kernel void gemv_bf16_mb_8(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device uchar* Y_raw      [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg;
    if (r0 >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    switch (nb) {
        case 5u: gemv_bf16_mb_1r_unrolled<5u>(X, w0, Y_raw, b0, r0, p, lane); break;
        case 6u: gemv_bf16_mb_1r_unrolled<6u>(X, w0, Y_raw, b0, r0, p, lane); break;
        case 7u: gemv_bf16_mb_1r_unrolled<7u>(X, w0, Y_raw, b0, r0, p, lane); break;
        default: gemv_bf16_mb_1r_unrolled<8u>(X, w0, Y_raw, b0, r0, p, lane); break;
    }
}

// Grid = (ceil(N/8), ceil(B/8)), TG = (128)
kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device uchar* Y_raw      [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_unrolled<1u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_bf16_mb_unrolled<2u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_bf16_mb_unrolled<3u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 4u: gemv_bf16_mb_unrolled<4u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 5u: gemv_bf16_mb_unrolled<5u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_bf16_mb_unrolled<6u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_bf16_mb_unrolled<7u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_mb_unrolled<8u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q4_head_unrolled(
    device const bfloat* X, device const uchar* w0, device const uchar* w1,
    device const bfloat* s0, device const bfloat* b0_p,
    device const bfloat* s1, device const bfloat* b1_p,
    device float* Y, uint r0, uint r1, uint rb, uint sub_g, uint l_col,
    constant GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint2 vw0 = *(device const uint2*)(w0 + (col >> 1));
        uint2 vw1 = *(device const uint2*)(w1 + (col >> 1));
        float4 q0a = unpack_q4_lo4(vw0.x), q0b = unpack_q4_hi4(vw0.x);
        float4 q0c = unpack_q4_lo4(vw0.y), q0d = unpack_q4_hi4(vw0.y);
        float4 q1a = unpack_q4_lo4(vw1.x), q1b = unpack_q4_hi4(vw1.x);
        float4 q1c = unpack_q4_lo4(vw1.y), q1d = unpack_q4_hi4(vw1.y);
        float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
        float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            device const bfloat* xb = X + (uint64_t)b * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(xb);
            ulong2 xr1 = *(device const ulong2*)(xb + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;
            float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
            float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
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

// Fast SLC-resident Q4 affine draft LM-head (g=64) for MTP drafter ONLY!
// B=1: 0.44 ms; B=2..4: zero-spill templated, reads 0.43 GB Q4 weights ONCE for all B slots!
// Grid = (ceil(N/8), 1), TG = (128)
kernel void gemv_q4_draft_head(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]], // [N, K/2]
    device const bfloat* S   [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi  [[buffer(3)]], // [N, K/64]
    device float* Y          [[buffer(4)]], // [B, N] F32
    constant GemvParams& p   [[buffer(5)]],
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

    uint sub_g = lane >> 2; // 0..7
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);

    switch (min(p.B, 4u)) {
        case 1u: gemv_q4_head_unrolled<1u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
        case 2u: gemv_q4_head_unrolled<2u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
        case 3u: gemv_q4_head_unrolled<3u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
        default: gemv_q4_head_unrolled<4u>(X, w0, w1, s0, b0_p, s1, b1_p, Y, r0, r1, rb, sub_g, l_col, p, lane); break;
    }
}

// --- 4. Latent Shortcut MoE Router & B=1 MXFP4 Experts (512 experts, top_k=10, latent=768) ---

struct RouterParams { uint32_t B, E, top_k; float routed_scale; };

// Exact ML5 Nano routing: scores = sigmoid(logits), keys = scores + router_biases (score space!),
// top-10 by keys (lowest id wins ties), weights = scores[ids] / sum * 3.16!
// Grid = (B), TG = (32)
kernel void router_topk_nemochonk(
    device const float* logits   [[buffer(0)]], // [B, 512] F32
    device const float* bias     [[buffer(1)]], // [512] F32
    device uint32_t* out_ids     [[buffer(2)]], // [B, 10]
    device float* out_w          [[buffer(3)]], // [B, 10]
    constant RouterParams& p     [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* lg = logits + (uint64_t)b * p.E;

    // 512 / 32 = 16 experts per lane!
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
        // Warp-wide argmax with lowest-id tie-break
        float gmax = simd_max(best_k);
        uint cand_e = (best_k == gmax) ? best_e : 512u;
        uint win_e = simd_min(cand_e);
        float win_s = simd_max((best_e == win_e) ? best_s : -1e30f);

        chosen_ids[k] = win_e;
        chosen_w[k] = win_s;
        sum_w += win_s;

        // Mask out winner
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
        }
    }
}

struct MoeMxFp4Params { uint32_t B, top_k, N, K; float clamp_scale; };

// B=1 MXFP4 MoE W1 (N=4096, K=768) + ClampedReLU2(16.0)!
// 100% lane utilization: 4 lanes/group32 -> 8 groups (256 elems)/iter -> 3 iters for K=768!
// Grid = (ceil(N/8), top_k=10), TG = (128) (4 sg * 2 rows/sg = 8 rows/TG!)
kernel void moe_mxfp4_w1_relu2_b1(
    device const bfloat* X_lat   [[buffer(0)]], // [1, 768]
    device const uint32_t* eids  [[buffer(1)]], // [10]
    device const uchar* w1_all   [[buffer(2)]], // [512, 4096, 384] U8
    device const uchar* s1_all   [[buffer(3)]], // [512, 4096, 24]  U8 E8M0
    device bfloat* mid           [[buffer(4)]], // [10, 4096]
    constant MoeMxFp4Params& p   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint k_slot = tgid.y;
    if (rb >= p.N || k_slot >= p.top_k) return;
    uint e = eids[k_slot];
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* w0 = w1_all + br0 * kb; device const uchar* w1 = w1_all + br1 * kb;
    device const uchar* s0 = s1_all + br0 * kg; device const uchar* s1 = s1_all + br1 * kg;

    uint sub_g = lane >> 2;               // 0..7 (group offset inside 256-elem stripe)
    uint l_col = (sub_g << 5) + ((lane & 3u) << 3); // 8 elems/lane
    float a0 = 0.0f, a1 = 0.0f;

    for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
        uint col = kb0 + l_col;
        uint g = (kb0 >> 5) + sub_g;
        ulong2 xv = *(device const ulong2*)(X_lat + col);
        float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
        uint vw0 = *(device const uint*)(w0 + (col >> 1));
        uint vw1 = *(device const uint*)(w1 + (col >> 1));
        float d0 = dot(unpack_fp4_lo4(vw0), x0) + dot(unpack_fp4_hi4(vw0), x1);
        float d1 = dot(unpack_fp4_lo4(vw1), x0) + dot(unpack_fp4_hi4(vw1), x1);
        a0 = fma(d0, e8m0_to_f32(s0[g]), a0);
        a1 = fma(d1, e8m0_to_f32(s1[g]), a1);
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = mid + (uint64_t)k_slot * p.N;
        dst[r0] = (bfloat)clamped_relu2_f32(o0, p.clamp_scale);
        if (rb + 1u < p.N) dst[r1] = (bfloat)clamped_relu2_f32(o1, p.clamp_scale);
    }
}

// B=1 MXFP4 MoE W2 (N=768, K=4096)
// Grid = (ceil(N/8), top_k=10), TG = (128)
kernel void moe_mxfp4_w2_b1(
    device const bfloat* mid     [[buffer(0)]], // [10, 4096]
    device const uint32_t* eids  [[buffer(1)]], // [10]
    device const uchar* w2_all   [[buffer(2)]], // [512, 768, 2048] U8
    device const uchar* s2_all   [[buffer(3)]], // [512, 768, 128]  U8 E8M0
    device bfloat* out           [[buffer(4)]], // [10, 768]
    constant MoeMxFp4Params& p   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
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

    for (uint kb0 = 0u; kb0 < p.K; kb0 += 256u) {
        uint col = kb0 + l_col;
        uint g = (kb0 >> 5) + sub_g;
        ulong2 xv = *(device const ulong2*)(mp + col);
        float4 x0 = float4(as_type<bfloat4>(xv.x)), x1 = float4(as_type<bfloat4>(xv.y));
        uint vw0 = *(device const uint*)(w0 + (col >> 1));
        uint vw1 = *(device const uint*)(w1 + (col >> 1));
        float d0 = dot(unpack_fp4_lo4(vw0), x0) + dot(unpack_fp4_hi4(vw0), x1);
        float d1 = dot(unpack_fp4_lo4(vw1), x0) + dot(unpack_fp4_hi4(vw1), x1);
        a0 = fma(d0, e8m0_to_f32(s0[g]), a0);
        a1 = fma(d1, e8m0_to_f32(s1[g]), a1);
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = out + (uint64_t)k_slot * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

// Fused weighted sum of 10 routed experts in latent space + RMSNorm (routed_expert_norm, D=768)!
// Grid = (B), TG = (192) -> 768 / 4 = 192 threads = 1 float4 per thread!
kernel void moe_combine_norm_latent(
    device const bfloat* exp_out [[buffer(0)]], // [B, 10, 768]
    device const float* exp_w    [[buffer(1)]], // [B, 10]
    device const bfloat* norm_w  [[buffer(2)]], // [768]
    device bfloat* out_lat       [[buffer(3)]], // [B, 768]
    constant MoeMxFp4Params& p   [[buffer(4)]], // N=768, top_k=10
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint d = tid * 4u;
    float4 acc = float4(0.0f);
    if (d < p.N) {
        device const float* wb = exp_w + (uint64_t)b * p.top_k;
        device const bfloat* eb = exp_out + (uint64_t)b * p.top_k * p.N;
        for (uint k = 0u; k < p.top_k; ++k) {
            acc = fma(float4(*(device const bfloat4*)(eb + (uint64_t)k * p.N + d)), wb[k], acc);
        }
        acc = float4(bfloat4(acc)); // match exact PyTorch .to(bfloat16) before RMSNorm!
    }
    threadgroup float sbuf[8];
    float ss = block_sum<256>(dot(acc, acc), sbuf, lane, sg);
    if (d < p.N) {
        float inv = rsqrt(ss / (float)p.N + 1e-5f);
        float4 nw = float4(*(device const bfloat4*)(norm_w + d));
        *(device bfloat4*)(out_lat + (uint64_t)b * p.N + d) = bfloat4(acc * inv * nw);
    }
}

// --- 5. GDP Linear Attention (32 layers: Conv1d k=4 + SiLU + Householder-3 Delta + RMSNormGated) ---

struct GdpConvParams {
    uint32_t B;
    uint32_t D;          // 16896 (3072 + 9216 + 4608)
    uint32_t in_stride;  // 18432
    uint32_t cur_slot;   // 0..6
    uint32_t ring_slots; // 7
    uint32_t do_snap;    // 0: write final to cur_slot, 1: snapshot each token t to (cur_slot + 1 + t) % ring_slots!
    uint32_t tree_parent_packed; // 0: linear, else 4-bit parent slot offset per node t in [0..7]!
};

// Causal depthwise Conv1d(k=4) + SiLU over fused [q|k|v] = 16896 channels with Zero-Replay Ring Snapshots!
// Grid = (16896 / 64 = 264, 1, 1), TG = (64)
kernel void gdp_conv1d_silu(
    device const bfloat* qkv_in   [[buffer(0)]], // [B, in_stride]
    device bfloat* qkv_out        [[buffer(1)]], // [B, 16896]
    device const bfloat* cw       [[buffer(2)]], // [16896, 4]
    device bfloat* st_ring        [[buffer(3)]], // [7, 3, 16896]
    constant GdpConvParams& p     [[buffer(4)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.D) return;
    device const bfloat* cwp = cw + (uint64_t)ch * 4u;
    float w0 = (float)cwp[0], w1 = (float)cwp[1], w2 = (float)cwp[2], w3 = (float)cwp[3];
    uint64_t slot_elems = 3ull * p.D;
    device bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;
    float s0 = (float)st_cur[0u * p.D + ch];
    float s1 = (float)st_cur[1u * p.D + ch];
    float s2 = (float)st_cur[2u * p.D + ch];

    for (uint t = 0u; t < p.B; ++t) {
        if (p.tree_parent_packed != 0u && t > 0u) {
            uint p_off = (p.tree_parent_packed >> (t * 4u)) & 0xFu;
            if (p_off != t) {
                uint p_slot = (p.cur_slot + p_off) % p.ring_slots;
                device bfloat* st_a = st_ring + (uint64_t)p_slot * slot_elems;
                s0 = (float)st_a[0u * p.D + ch];
                s1 = (float)st_a[1u * p.D + ch];
                s2 = (float)st_a[2u * p.D + ch];
            }
        }
        float x = (float)qkv_in[(uint64_t)t * p.in_stride + ch];
        float c = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(uint64_t)t * p.D + ch] = (bfloat)silu_f32(c);
        s0 = s1; s1 = s2; s2 = x;
        if (p.do_snap != 0u) {
            uint dst_slot = (p.cur_slot + 1u + t) % p.ring_slots;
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

// Parallel-in-L Causal Depthwise Conv1d(k=4) + SiLU for Prefill (B >= 32, do_snap == 0)!
// Grid = (ceil(D/64), ceil(B/16), 1), TG = (64) -> 10-20x faster than serial loop!
kernel void gdp_conv1d_silu_prefill(
    device const bfloat* qkv_in   [[buffer(0)]], // [B, in_stride]
    device bfloat* qkv_out        [[buffer(1)]], // [B, 16896]
    device const bfloat* cw       [[buffer(2)]], // [16896, 4]
    device const bfloat* st_ring  [[buffer(3)]], // [7, 3, 16896] (read-only here!)
    constant GdpConvParams& p     [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t0 = gid.y * 16u;
    if (ch >= p.D || t0 >= p.B) return;
    uint t_end = min(t0 + 16u, p.B);

    device const bfloat* cwp = cw + (uint64_t)ch * 4u;
    float w0 = (float)cwp[0], w1 = (float)cwp[1], w2 = (float)cwp[2], w3 = (float)cwp[3];
    uint64_t slot_elems = 3ull * p.D;
    device const bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;

    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = (float)st_cur[0u * p.D + ch];
        s1 = (float)st_cur[1u * p.D + ch];
        s2 = (float)st_cur[2u * p.D + ch];
    } else {
        s0 = (float)qkv_in[(uint64_t)(t0 - 3u) * p.in_stride + ch];
        s1 = (float)qkv_in[(uint64_t)(t0 - 2u) * p.in_stride + ch];
        s2 = (float)qkv_in[(uint64_t)(t0 - 1u) * p.in_stride + ch];
    }
    for (uint t = t0; t < t_end; ++t) {
        float x = (float)qkv_in[(uint64_t)t * p.in_stride + ch];
        float c = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(uint64_t)t * p.D + ch] = (bfloat)silu_f32(c);
        s0 = s1; s1 = s2; s2 = x;
    }
}

// Save final 3 tokens into conv_ring[cur_slot] after gdp_conv1d_silu_prefill (zero race, ~2 us!)
// Grid = (ceil(D/64), 1, 1), TG = (64)
kernel void gdp_conv1d_save_tail(
    device const bfloat* qkv_in   [[buffer(0)]], // [B, in_stride]
    device bfloat* st_ring        [[buffer(1)]], // [7, 3, 16896]
    constant GdpConvParams& p     [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.D) return;
    uint64_t slot_elems = 3ull * p.D;
    device bfloat* st_cur = st_ring + (uint64_t)p.cur_slot * slot_elems;
    st_cur[0u * p.D + ch] = qkv_in[(uint64_t)(p.B - 3u) * p.in_stride + ch];
    st_cur[1u * p.D + ch] = qkv_in[(uint64_t)(p.B - 2u) * p.in_stride + ch];
    st_cur[2u * p.D + ch] = qkv_in[(uint64_t)(p.B - 1u) * p.in_stride + ch];
}

struct GdpDeltaParams {
    uint32_t B;
    uint32_t H;          // 24
    uint32_t DK;         // 128
    uint32_t DV;         // 64
    uint32_t HH;         // 3 (num_householder)
    uint32_t cur_slot;   // 0..6
    uint32_t ring_slots; // 7
    uint32_t do_snap;    // 0: write final to cur_slot, 1: snapshot each token t to (cur_slot + 1 + t) % ring_slots!
    float    q_scale;    // 1 / sqrt(128)
    uint32_t tree_parent_packed; // 0: linear, else 4-bit parent slot offset per node t in [0..7]!
};

// Exact Register-Resident Householder-3 Gated DeltaProduct Recurrence with Zero-Replay Ring Snapshots!
// Grid = (DV/4 = 16, H = 24), TG = (128 = 4 simdgroups, 1 dv row/sg!)
kernel void gdp_delta_h3_step(
    device const bfloat* qkv_conv [[buffer(0)]], // [B, 16896]
    device const bfloat* db_in    [[buffer(1)]], // [B, 96]
    device const bfloat* A_log    [[buffer(2)]], // [24]
    device const bfloat* dt_bias  [[buffer(3)]], // [24]
    device float* st_ring         [[buffer(4)]], // [7, 24, 64, 128] F32
    device bfloat* Y_out          [[buffer(5)]], // [B, 24, 64]
    constant GdpDeltaParams& p    [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint dv = tgid.x * 4u + sg;
    uint h  = tgid.y;
    if (dv >= p.DV || h >= p.H) return;

    uint dk0 = lane * 4u;
    uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK;
    uint64_t st_off = ((uint64_t)h * p.DV + dv) * p.DK + dk0;
    float4 st = *(device const float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + st_off);

    float exp_A = metal::precise::exp((float)A_log[h]);
    float dt_b  = (float)dt_bias[h];

    const uint64_t QKV_STRIDE = 16896ull;
    const uint64_t DB_STRIDE  = 96ull;

    for (uint t = 0u; t < p.B; ++t) {
        if (p.tree_parent_packed != 0u && t > 0u) {
            uint p_off = (p.tree_parent_packed >> (t * 4u)) & 0xFu;
            if (p_off != t) {
                uint p_slot = (p.cur_slot + p_off) % p.ring_slots;
                st = *(device const float4*)(st_ring + (uint64_t)p_slot * slot_elems + st_off);
            }
        }
        device const bfloat* qkv_t = qkv_conv + (uint64_t)t * QKV_STRIDE;
        device const bfloat* db_t  = db_in    + (uint64_t)t * DB_STRIDE;

        float g = -exp_A * softplus_f32((float)db_t[h] + dt_b);
        st *= metal::exp(g);

        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 3u; ++hi) {
            uint64_t k_off = 3072ull + ((uint64_t)h * 3u + hi) * 128ull + dk0;
            float4 kv = float4(*(device const bfloat4*)(qkv_t + k_off));
            float k_inv = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            kv *= k_inv;

            uint64_t v_off = 12288ull + ((uint64_t)h * 3u + hi) * 64ull + dv;
            float v_dv = (float)qkv_t[v_off];
            float beta = sigmoid_f32((float)db_t[24u + h * 3u + hi]);

            float kv_mem = simd_sum(dot(st, kv));
            float delta = (v_dv - kv_mem) * beta;
            st = fma(kv, delta, st);
        }

        float4 qv = float4(*(device const bfloat4*)(qkv_t + (uint64_t)h * 128ull + dk0));
        float q_inv = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.q_scale;
        qv *= q_inv;
        float out = simd_sum(dot(st, qv));
        if (lane == 0u) Y_out[(uint64_t)t * 1536ull + h * 64u + dv] = (bfloat)out;

        if (p.do_snap != 0u) {
            uint dst_slot = (p.cur_slot + 1u + t) % p.ring_slots;
            *(device float4*)(st_ring + (uint64_t)dst_slot * slot_elems + st_off) = st;
        }
    }

    if (p.do_snap == 0u) {
        *(device float4*)(st_ring + (uint64_t)p.cur_slot * slot_elems + st_off) = st;
    }
}

// 4-dv-rows-per-simdgroup Householder-3 GDP Recurrence for Prefill (B >= 16, do_snap == 0)!
// 4x fewer q/k/db loads & rsqrt/simd_sum reductions + vectorized bfloat4 V loads & Y stores!
// Grid = (DV/8 = 8, H = 24), TG = (64 = 2 simdgroups, 4 dv rows/sg = 8 dv rows/TG -> 192 TGs across 80 cores!)
kernel void gdp_delta_h3_4dv(
    device const bfloat* qkv_conv [[buffer(0)]], // [B, 16896]
    device const bfloat* db_in    [[buffer(1)]], // [B, 96]
    device const bfloat* A_log    [[buffer(2)]], // [24]
    device const bfloat* dt_bias  [[buffer(3)]], // [24]
    device float* st_ring         [[buffer(4)]], // [7, 24, 64, 128] F32
    device bfloat* Y_out          [[buffer(5)]], // [B, 24, 64]
    constant GdpDeltaParams& p    [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint dv0 = tgid.x * 8u + sg * 4u;
    uint h   = tgid.y;
    if (dv0 >= p.DV || h >= p.H) return;

    uint dk0 = lane * 4u;
    uint64_t slot_elems = (uint64_t)p.H * p.DV * p.DK;
    uint64_t base_st = (uint64_t)p.cur_slot * slot_elems + ((uint64_t)h * p.DV + dv0) * p.DK + dk0;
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
    }

    *(device float4*)(st_ring + base_st + 0ull * p.DK) = st0;
    *(device float4*)(st_ring + base_st + 1ull * p.DK) = st1;
    *(device float4*)(st_ring + base_st + 2ull * p.DK) = st2;
    *(device float4*)(st_ring + base_st + 3ull * p.DK) = st3;
}

struct GdpONormParams { uint32_t B, H, DV, gate_stride, gate_off; float eps; };

// Exact RMSNormGated(norm_before_gate=False, group_size=64, activation="silu"):
// x_g = Y * silu(gate), then per-head 64-dim RMSNorm(x_g) * o_norm_w!
// Grid = (24 heads, B), TG = (64)
kernel void gdp_onorm_gated(
    device bfloat* Y             [[buffer(0)]], // [B, 1536] in-place
    device const bfloat* qkvg    [[buffer(1)]], // [B, gate_stride] (gate at +16896!)
    device const bfloat* w       [[buffer(2)]], // [1536]
    constant GdpONormParams& p   [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.H || b >= p.B) return;
    uint ch = h * p.DV + tid;
    float yv = (float)Y[(uint64_t)b * 1536ull + ch];
    float gv = (float)qkvg[(uint64_t)b * p.gate_stride + p.gate_off + ch];
    float xg = yv * silu_f32(gv);
    threadgroup float sbuf[4];
    float ss = block_sum<64>(xg * xg, sbuf, lane, sg);
    float inv = rsqrt(ss / (float)p.DV + p.eps);
    Y[(uint64_t)b * 1536ull + ch] = (bfloat)(xg * inv * (float)w[ch]);
}

// --- 6. DSA Sparse MQA Attention (8 backbone + 1 MTP, NoPE, 16 Q heads, 1 KV head, D=256) ---

struct DsaKvWriteParams { uint32_t B, start_pos, qkv_stride; };

// Copies K(256) and V(256) from fused wqkv output [B, 4608] into KV cache [max_ctx, 256]
// Grid = (B), TG = (256)
kernel void dsa_kv_write(
    device const bfloat* qkv [[buffer(0)]], // [B, 4608] (Q=0..4096, K=4096..4352, V=4352..4608)
    device bfloat* k_cache   [[buffer(1)]], // [max_ctx, 256]
    device bfloat* v_cache   [[buffer(2)]], // [max_ctx, 256]
    constant DsaKvWriteParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    device const bfloat* row = qkv + (uint64_t)b * p.qkv_stride;
    uint k_off = p.qkv_stride - 512u;
    k_cache[(uint64_t)pos * 256ull + tid] = row[k_off + tid];
    v_cache[(uint64_t)pos * 256ull + tid] = row[k_off + 256u + tid];
}

struct LayerNormParams { uint32_t B, D; float eps; };

// LayerNorm(x, w, b, eps=1e-6) — used for indexer q_input_norm (D=3072)
// Grid = (B), TG = (256)
kernel void layer_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b_p [[buffer(2)]],
    device bfloat* y       [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.B) return;
    device const bfloat* xb = x + (uint64_t)row * p.D;
    device bfloat* yb = y + (uint64_t)row * p.D;
    float s1 = 0.0f;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(xb + d));
        s1 += v.x + v.y + v.z + v.w;
    }
    threadgroup float sbuf[8];
    float mean = block_sum<256>(s1, sbuf, lane, sg) / (float)p.D;
    float s2 = 0.0f;
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(xb + d)) - mean;
        s2 += dot(v, v);
    }
    float inv = rsqrt(block_sum<256>(s2, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint d = tid * 4u; d < p.D; d += 256u * 4u) {
        float4 v = float4(*(device const bfloat4*)(xb + d));
        float4 nw = float4(*(device const bfloat4*)(w + d));
        float4 nb = float4(*(device const bfloat4*)(b_p + d));
        *(device bfloat4*)(yb + d) = bfloat4((v - mean) * inv * nw + nb);
    }
}

struct IdxKWriteParams { uint32_t B, start_pos; float eps, w_scale; };

// LayerNorm(k_idx[128]) -> idx_k_cache[pos, 128] + scale w_idx[4] by 128^-0.5 * 4^-0.5!
// Grid = (B), TG = (128)
kernel void dsa_indexer_k_write(
    device const bfloat* kw_in  [[buffer(0)]], // [B, 132] (k=0..128, w=128..132)
    device const bfloat* kn_w   [[buffer(1)]], // [128]
    device const bfloat* kn_b   [[buffer(2)]], // [128]
    device bfloat* idx_k_cache  [[buffer(3)]], // [max_ctx, 128]
    device float* idx_w_out     [[buffer(4)]], // [B, 4] F32
    constant IdxKWriteParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* row = kw_in + (uint64_t)b * 132ull;
    float v = (float)row[tid];
    threadgroup float sbuf[4];
    float mean = block_sum<128>(v, sbuf, lane, sg) / 128.0f;
    float d = v - mean;
    float var = block_sum<128>(d * d, sbuf, lane, sg) / 128.0f;
    float inv = rsqrt(var + p.eps);
    uint pos = p.start_pos + b;
    idx_k_cache[(uint64_t)pos * 128ull + tid] = (bfloat)(d * inv * (float)kn_w[tid] + (float)kn_b[tid]);
    if (tid < 4u) {
        idx_w_out[(uint64_t)b * 4ull + tid] = (float)row[128u + tid] * p.w_scale;
    }
}

struct IdxScoreParams { uint32_t B, start_pos, total_len, tree_n_nodes, tree_mask_lo, tree_mask_hi; };

// Compute Lightning Indexer scores: score(b, j) = sum_{h=0..3} w[b,h] * ReLU(dot(q[b,h], k[j]))
// Tiled 16 keys/sg = 64 keys/TG: loads Q[4,128] & W[4] ONCE per 16 keys (16x fewer Q reads & TGs!)
// Grid = (ceil(total_len / 64), B), TG = (128 = 4 sg)
kernel void dsa_indexer_score(
    device const bfloat* q_idx   [[buffer(0)]], // [B, 4, 128]
    device const bfloat* k_cache [[buffer(1)]], // [total_len, 128]
    device const float* w_idx    [[buffer(2)]], // [B, 4]
    device float* scores         [[buffer(3)]], // [B, total_len]
    constant IdxScoreParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint j0 = tgid.x * 64u + sg * 16u;
    uint b = tgid.y;
    if (b >= p.B || j0 >= p.total_len) return;
    uint pos = p.start_pos + b;
    uint j_end = min(j0 + 16u, p.total_len);
    device float* dst = scores + (uint64_t)b * p.total_len;
    uint node_mask = (p.tree_n_nodes != 0u) ? (((b < 4u) ? (p.tree_mask_lo >> (b * 8u)) : (p.tree_mask_hi >> ((b - 4u) * 8u))) & 0xFFu) : 0xFFu;

    if (j0 > pos) {
        if (lane == 0u) {
            for (uint j = j0; j < j_end; ++j) dst[j] = -INFINITY;
        }
        return;
    }

    uint d = lane * 4u;
    device const bfloat* qb = q_idx + (uint64_t)b * 512ull;
    float4 q0 = float4(*(device const bfloat4*)(qb + 0u   + d));
    float4 q1 = float4(*(device const bfloat4*)(qb + 128u + d));
    float4 q2 = float4(*(device const bfloat4*)(qb + 256u + d));
    float4 q3 = float4(*(device const bfloat4*)(qb + 384u + d));
    device const float* wb = w_idx + (uint64_t)b * 4ull;
    float w0 = wb[0], w1 = wb[1], w2 = wb[2], w3 = wb[3];

    for (uint j = j0; j < j_end; ++j) {
        bool tree_masked = (p.tree_n_nodes != 0u && j >= p.start_pos && ((node_mask >> (j - p.start_pos)) & 1u) == 0u);
        if (j > pos || tree_masked) {
            if (lane == 0u) dst[j] = -INFINITY;
            continue;
        }
        float4 kv = float4(*(device const bfloat4*)(k_cache + (uint64_t)j * 128ull + d));
        float s0 = max(0.0f, simd_sum(dot(q0, kv)));
        float s1 = max(0.0f, simd_sum(dot(q1, kv)));
        float s2 = max(0.0f, simd_sum(dot(q2, kv)));
        float s3 = max(0.0f, simd_sum(dot(q3, kv)));
        if (lane == 0u) {
            dst[j] = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3;
        }
    }
}

struct IdxTopkParams { uint32_t B, start_pos, total_len, topk; };

// Fast histogram-bucket top-2048 selector (1 TG per query token b, 256 threads!)
// Uses 256-bin float-order histogram to find exact top-2048 threshold in O(total_len / 256) passes!
// Grid = (B), TG = (256)
kernel void dsa_indexer_topk(
    device const float* scores [[buffer(0)]], // [B, total_len]
    device int32_t* out_idx    [[buffer(1)]], // [B, 2048]
    constant IdxTopkParams& p  [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    uint avail = min(pos + 1u, p.total_len);
    device int32_t* dst = out_idx + (uint64_t)b * p.topk;

    if (avail <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) {
            dst[i] = (i < avail) ? (int32_t)i : -1;
        }
        return;
    }

    device const float* sc = scores + (uint64_t)b * p.total_len;
    threadgroup atomic_uint hist[256];
    threadgroup uint prefix[256];
    threadgroup uint chosen_prefix;
    threadgroup uint rem_k;
    threadgroup atomic_uint out_cnt;

    // 2-pass radix top-k on IEEE754 sortable uint32 key (bits 31..24, then 23..16) -> narrows to exact threshold!
    // Sortable uint32: flip sign bit if positive, flip all bits if negative
    uint mask_val = 0u;
    uint k_left = p.topk;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = tid; j < avail; j += 256u) {
            uint bits = as_type<uint>(sc[j]);
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                uint bin = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = 0u;
            uint split_bin = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= k_left) {
                    split_bin = (uint)bin;
                    rem_k = k_left - acc;
                    chosen_prefix = mask_val | (split_bin << shift);
                    break;
                }
                acc += c;
            }
            prefix[0] = split_bin;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint split_bin = prefix[0];

        // Emit strictly greater elements in this pass
        for (uint j = tid; j < avail; j += 256u) {
            uint bits = as_type<uint>(sc[j]);
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (pass == 0u || ((key >> (shift + 8u)) == (mask_val >> (shift + 8u)))) {
                uint bin = (key >> shift) & 0xFFu;
                if (bin > split_bin) {
                    uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (idx < p.topk) dst[idx] = (int32_t)j;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mask_val = chosen_prefix;
        k_left = rem_k;
        if (k_left == 0u) break;
    }
    // Fill any exact-tie remainder at mask_val
    if (k_left > 0u) {
        for (uint j = tid; j < avail; j += 256u) {
            uint bits = as_type<uint>(sc[j]);
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (key == mask_val) {
                uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (idx < p.topk) dst[idx] = (int32_t)j;
            }
        }
    }
}

struct DsaSdpaParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len; // 0 = dense causal (pos+1 <= 2048), else 2048
    uint32_t qkv_stride; // 4608
    float    scale;      // 1 / sqrt(256) = 0.0625
    uint32_t tree_n_nodes;
    uint32_t tree_mask_lo;
    uint32_t tree_mask_hi;
};

// Exact Online-Softmax NoPE MQA SDPA (16 Q heads, 1 KV head, D=256) for Decode & Verify (with optional 2-branch tree mask)!
// 1 TG per (q_head, b): 128 threads = 4 simdgroups split KV sequence by 4, then merge LSE!
// Grid = (16 heads, B), TG = (128)
kernel void dsa_sdpa_mqa(
    device const bfloat* qkv     [[buffer(0)]], // [B, qkv_stride] (Q at 0..4096)
    device const bfloat* k_cache [[buffer(1)]], // [max_ctx, 256]
    device const bfloat* v_cache [[buffer(2)]], // [max_ctx, 256]
    device const int32_t* sel    [[buffer(3)]], // [B, 2048] (used when sparse_len > 0)
    device bfloat* out           [[buffer(4)]], // [B, 4096]
    constant DsaSdpaParams& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= 16u || b >= p.B) return;
    uint pos = p.start_pos + b;
    uint node_mask = (p.tree_n_nodes != 0u) ? (((b < 4u) ? (p.tree_mask_lo >> (b * 8u)) : (p.tree_mask_hi >> ((b - 4u) * 8u))) & 0xFFu) : 0xFFu;
    bool use_sp = (p.sparse_len > 0u) && (pos + 1u > p.sparse_len);
    uint n_kv = use_sp ? p.sparse_len : (pos + 1u);

    // Each lane holds 8 dims of Q and O (32 * 8 = 256)!
    uint d0 = lane * 8u;
    device const bfloat* qh = qkv + (uint64_t)b * p.qkv_stride + (uint64_t)h * 256ull + d0;
    ulong2 qraw = *(device const ulong2*)qh;
    float4 q0 = float4(as_type<bfloat4>(qraw.x)) * p.scale;
    float4 q1 = float4(as_type<bfloat4>(qraw.y)) * p.scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    device const int32_t* sb = sel + (uint64_t)b * p.sparse_len;

    // Preserve exact logical-index sg assignment on masked trees for 100% bit-exact parity!
    uint logical_n = n_kv;
    uint map_tree[8];
    uint n_tree_valid = 0u;
    if (!use_sp && p.tree_n_nodes != 0u) {
        for (uint j = 0u; j <= b && j < p.tree_n_nodes; ++j) {
            if ((node_mask >> j) & 1u) map_tree[n_tree_valid++] = p.start_pos + j;
        }
        logical_n = p.start_pos + n_tree_valid;
    }

    for (uint i = sg; i < logical_n; i += 4u) {
        int32_t kj;
        if (use_sp) {
            kj = sb[i];
            if (kj < 0 || (uint)kj > pos) continue;
            if (p.tree_n_nodes != 0u && (uint)kj >= p.start_pos && ((node_mask >> ((uint)kj - p.start_pos)) & 1u) == 0u) continue;
        } else if (p.tree_n_nodes != 0u && i >= p.start_pos) {
            kj = (int32_t)map_tree[i - p.start_pos];
        } else {
            kj = (int32_t)i;
        }
        ulong2 kraw = *(device const ulong2*)(k_cache + (uint64_t)kj * 256ull + d0);
        float4 k0 = float4(as_type<bfloat4>(kraw.x));
        float4 k1 = float4(as_type<bfloat4>(kraw.y));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1));

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : metal::exp(m_i - m_new);
        float w = metal::exp(score - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;

        ulong2 vraw = *(device const ulong2*)(v_cache + (uint64_t)kj * 256ull + d0);
        acc0 = fma(float4(as_type<bfloat4>(vraw.x)), w, acc0 * alpha);
        acc1 = fma(float4(as_type<bfloat4>(vraw.y)), w, acc1 * alpha);
    }

    // Merge 4 simdgroups via threadgroup memory
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    *(threadgroup float4*)(&sm_o[sg][d0])      = acc0;
    *(threadgroup float4*)(&sm_o[sg][d0 + 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float gl = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint s = 0u; s < 4u; ++s) {
            if (sm_l[s] > 0.0f) {
                float e = metal::exp(sm_m[s] - gm);
                gl += sm_l[s] * e;
                o0 = fma(*(threadgroup float4*)(&sm_o[s][d0]),      e, o0);
                o1 = fma(*(threadgroup float4*)(&sm_o[s][d0 + 4u]), e, o1);
            }
        }
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat* dst = out + (uint64_t)b * 4096ull + (uint64_t)h * 256ull + d0;
        *(device bfloat4*)(dst)      = bfloat4(o0 * inv);
        *(device bfloat4*)(dst + 4u) = bfloat4(o1 * inv);
    }
}

// --- 7. Two-Stage F32 Argmax (Vocab = 262,144) ---

struct ArgmaxParams { uint32_t B, V, n_blocks; };

// Stage 1: Grid = (256, B), TG = (256)
kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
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

    float mv = -INFINITY;
    int32_t mi = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > mv) { mv = v; mi = (int32_t)i; }
    }
    float sm = simd_max(mv);
    int32_t si = simd_min((mv == sm) ? mi : 0x7fffffff);
    threadgroup float sv[8];
    threadgroup int32_t si_buf[8];
    if (lane == 0u) { sv[sg] = sm; si_buf[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si_buf[lane] : 0x7fffffff;
        float gm = simd_max(v);
        int32_t gi = simd_min((v == gm) ? idx : 0x7fffffff);
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.n_blocks + blk] = gm;
            blk_idx[(uint64_t)b * p.n_blocks + blk] = gi;
        }
    }
}

// Stage 2: Grid = (B), TG = (256)
kernel void argmax_f32_stage2(
    device const float* blk_val [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_tok     [[buffer(2)]],
    constant ArgmaxParams& p    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float v = (tid < p.n_blocks) ? blk_val[(uint64_t)b * p.n_blocks + tid] : -INFINITY;
    int32_t idx = (tid < p.n_blocks) ? blk_idx[(uint64_t)b * p.n_blocks + tid] : 0x7fffffff;
    float sm = simd_max(v);
    int32_t si = simd_min((v == sm) ? idx : 0x7fffffff);
    threadgroup float sv[8];
    threadgroup int32_t si_buf[8];
    if (lane == 0u) { sv[sg] = sm; si_buf[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float lv = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t li = (lane < 8u) ? si_buf[lane] : 0x7fffffff;
        float gm = simd_max(lv);
        int32_t gi = simd_min((lv == gm) ? li : 0x7fffffff);
        if (lane == 0u) out_tok[b] = gi;
    }
}

// --- 8. Exact Top-2 + Softmax Confidence (p1, p2) in 2-Stage GPU Reduction (~0.04 ms!) ---
struct Top2ConfOut {
    int32_t id1;
    int32_t id2;
    float   p1;
    float   p2;
};

struct Top2Blk {
    float   m1;
    float   m2;
    float   sum_exp;
    int32_t i1;
    int32_t i2;
    int32_t _pad;
};

inline void top2_insert(thread float& m1, thread int32_t& i1, thread float& m2, thread int32_t& i2, float v, int32_t idx) {
    if (v > m1 || (v == m1 && idx < i1)) {
        m2 = m1; i2 = i1;
        m1 = v;  i1 = idx;
    } else if (v > m2 || (v == m2 && idx < i2)) {
        m2 = v;  i2 = idx;
    }
}

// Stage 1: Grid = (256, B), TG = (256)
kernel void top2_conf_f32_stage1(
    device const float* logits [[buffer(0)]],
    device Top2Blk* blk_out    [[buffer(1)]],
    constant ArgmaxParams& p   [[buffer(2)]],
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

    float m1 = -INFINITY, m2 = -INFINITY;
    int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
    for (uint i = start + tid; i < end; i += 256u) {
        top2_insert(m1, i1, m2, i2, row[i], (int32_t)i);
    }

    // Simdgroup top-2 reduction
    float sm1 = simd_max(m1);
    int32_t si1 = simd_min((m1 == sm1) ? i1 : 0x7fffffff);
    float cand2 = (i1 == si1) ? m2 : m1;
    int32_t ci2 = (i1 == si1) ? i2 : i1;
    float sm2 = simd_max(cand2);
    int32_t si2 = simd_min((cand2 == sm2) ? ci2 : 0x7fffffff);

    threadgroup float tm1[8], tm2[8], tsum[8];
    threadgroup int32_t ti1[8], ti2[8];
    if (lane == 0u) { tm1[sg] = sm1; ti1[sg] = si1; tm2[sg] = sm2; ti2[sg] = si2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm1 = -INFINITY, gm2 = -INFINITY;
        int32_t gi1 = 0x7fffffff, gi2 = 0x7fffffff;
        if (lane == 0u) {
            for (uint s = 0u; s < 8u; ++s) {
                top2_insert(gm1, gi1, gm2, gi2, tm1[s], ti1[s]);
                top2_insert(gm1, gi1, gm2, gi2, tm2[s], ti2[s]);
            }
            tm1[0] = gm1; ti1[0] = gi1; tm2[0] = gm2; ti2[0] = gi2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bm1 = tm1[0];

    float lsum = 0.0f;
    for (uint i = start + tid; i < end; i += 256u) {
        lsum += metal::exp(row[i] - bm1);
    }
    float bsum = block_sum<256>(lsum, tsum, lane, sg);
    if (tid == 0u) {
        Top2Blk out_b;
        out_b.m1 = bm1; out_b.m2 = tm2[0]; out_b.sum_exp = bsum;
        out_b.i1 = ti1[0]; out_b.i2 = ti2[0]; out_b._pad = 0;
        blk_out[(uint64_t)b * p.n_blocks + blk] = out_b;
    }
}

// Stage 2: Grid = (B), TG = (256)
kernel void top2_conf_f32_stage2(
    device const Top2Blk* blk_in [[buffer(0)]],
    device Top2ConfOut* out_conf [[buffer(1)]],
    constant ArgmaxParams& p     [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    Top2Blk bk = (tid < p.n_blocks) ? blk_in[(uint64_t)b * p.n_blocks + tid] : Top2Blk{-INFINITY, -INFINITY, 0.0f, 0x7fffffff, 0x7fffffff, 0};

    float sm1 = simd_max(bk.m1);
    int32_t si1 = simd_min((bk.m1 == sm1) ? bk.i1 : 0x7fffffff);
    float cand2 = (bk.i1 == si1) ? bk.m2 : bk.m1;
    int32_t ci2 = (bk.i1 == si1) ? bk.i2 : bk.i1;
    float sm2 = simd_max(cand2);
    int32_t si2 = simd_min((cand2 == sm2) ? ci2 : 0x7fffffff);

    threadgroup float tm1[8], tm2[8], tsum[8];
    threadgroup int32_t ti1[8], ti2[8];
    if (lane == 0u) { tm1[sg] = sm1; ti1[sg] = si1; tm2[sg] = sm2; ti2[sg] = si2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm1 = -INFINITY, gm2 = -INFINITY;
        int32_t gi1 = 0x7fffffff, gi2 = 0x7fffffff;
        for (uint s = 0u; s < 8u; ++s) {
            top2_insert(gm1, gi1, gm2, gi2, tm1[s], ti1[s]);
            top2_insert(gm1, gi1, gm2, gi2, tm2[s], ti2[s]);
        }
        tm1[0] = gm1; ti1[0] = gi1; tm2[0] = gm2; ti2[0] = gi2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm1 = tm1[0];
    float scaled = (tid < p.n_blocks && bk.sum_exp > 0.0f) ? (bk.sum_exp * metal::exp(bk.m1 - gm1)) : 0.0f;
    float gsum = block_sum<256>(scaled, tsum, lane, sg);
    if (tid == 0u) {
        Top2ConfOut res;
        res.id1 = ti1[0];
        res.id2 = ti2[0];
        res.p1  = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        res.p2  = (gsum > 0.0f) ? (metal::exp(tm2[0] - gm1) / gsum) : 0.0f;
        out_conf[b] = res;
    }
}
