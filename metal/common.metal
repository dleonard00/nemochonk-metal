#pragma once
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// ============================================================================
// common.metal — Shared math, UltraFusion striping, MXFP4/Q4 unpackers for NemoChonk
// ============================================================================

inline float silu_f32(float x) {
    return x / (1.0f + metal::fast::exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::fast::exp(-x));
}

inline float softplus_f32(float x) {
    return (x <= 20.0f) ? metal::log(1.0f + metal::exp(x)) : x;
}

// Exact ML5 tanh-clamped squared ReLU with exact BF16 rounding point (moe.py:198)!
inline float clamped_relu2_f32(float x, float clamp_scale) {
    float c = (float)(bfloat)(clamp_scale * metal::tanh(x / clamp_scale));
    float r = max(0.0f, c);
    return r * r;
}

// UltraFusion dual-die tile striping: interleaves even/odd tiles across both M5 Ultra dies
inline uint stripe_tile_id(uint tgid_x, uint num_tiles) {
    uint half_n = (num_tiles + 1u) >> 1;
    uint is_odd = tgid_x & 1u;
    uint idx = is_odd ? (half_n + (tgid_x >> 1)) : (tgid_x >> 1);
    return (idx < num_tiles) ? idx : tgid_x;
}

template <uint TG_SIZE>
inline float block_sum(float val, threadgroup float* sbuf, uint lane, uint sg) {
    val = simd_sum(val);
    if (lane == 0u) sbuf[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    constexpr uint NSG = TG_SIZE / 32u;
    if (sg == 0u) {
        float v = (lane < NSG) ? sbuf[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) sbuf[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = sbuf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// FP4 E2M1 LUT (sign-magnitude: bit3=sign, bits2..0={0,0.5,1,1.5,2,3,4,6})
constant float FP4_E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float e8m0_to_f32(uchar e) {
    return as_type<float>((uint)e << 23);
}

// Unpack 4 MXFP4 nibbles from low 16 bits of uint32 (byte0.lo, byte0.hi, byte1.lo, byte1.hi)
inline float4 unpack_fp4_lo4(uint w) {
    return float4(
        FP4_E2M1_LUT[ w        & 0xFu],
        FP4_E2M1_LUT[(w >>  4) & 0xFu],
        FP4_E2M1_LUT[(w >>  8) & 0xFu],
        FP4_E2M1_LUT[(w >> 12) & 0xFu]
    );
}

inline float4 unpack_fp4_hi4(uint w) {
    return float4(
        FP4_E2M1_LUT[(w >> 16) & 0xFu],
        FP4_E2M1_LUT[(w >> 20) & 0xFu],
        FP4_E2M1_LUT[(w >> 24) & 0xFu],
        FP4_E2M1_LUT[(w >> 28) & 0xFu]
    );
}

// Unsigned Q4 nibble unpacker for SLC-resident Q4 MTP draft lm_head (0..15)
inline float4 unpack_q4_lo4(uint w) {
    return float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
}

inline float4 unpack_q4_hi4(uint w) {
    return float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
}
