#pragma once
#include <cstdint>
#include <array>

namespace nemochonk {

enum MixerType : uint8_t { MIXER_GDP = 0, MIXER_DSA = 1 };
enum FfnType   : uint8_t { FFN_NONE = 0, FFN_DENSE = 1, FFN_MOE = 2 };

struct BlockSpec {
    uint8_t   mixer_sl;    // sublayer index in checkpoint for mixer (+ MoE if shortcut_moe_pos1)
    uint8_t   ffn_sl;      // sublayer index in checkpoint for dense FFN (else 255)
    MixerType mixer;
    FfnType   ffn;
    int8_t    gdp_idx;     // 0..31 if GDP else -1
    int8_t    dsa_idx;     // 0..7  if DSA else -1
};

struct NemoChonkConfig {
    static constexpr uint32_t H              = 3072u;
    static constexpr uint32_t NUM_STREAMS    = 3u;     // Wide Residual num_residuals=3
    static constexpr uint32_t WIDE_H         = H * NUM_STREAMS; // 9216
    static constexpr float    MAX_FORGET     = 0.1f;
    static constexpr float    RMS_EPS        = 1e-5f;
    static constexpr float    IDX_NORM_EPS   = 1e-6f;
    static constexpr float    RELU2_CLAMP    = 16.0f;

    static constexpr uint32_t VOCAB_SIZE     = 262144u;
    static constexpr uint32_t NUM_SUBLAYERS  = 72u;
    static constexpr uint32_t NUM_BLOCKS     = 40u;
    static constexpr uint32_t NUM_GDP_LAYERS = 32u;
    static constexpr uint32_t NUM_DSA_LAYERS = 8u;
    static constexpr uint32_t NUM_DENSE_FFN  = 4u;
    static constexpr uint32_t NUM_MOE_LAYERS = 28u;

    // Dense FFN ('-')
    static constexpr uint32_t DENSE_INTER    = 12288u;

    // Latent Shortcut MoE ('E')
    static constexpr uint32_t NUM_EXPERTS    = 512u;
    static constexpr uint32_t TOP_K          = 10u;
    static constexpr uint32_t LATENT_DIM     = 768u;
    static constexpr uint32_t MOE_INTER      = 4096u;
    static constexpr uint32_t SH_INTER       = 4096u;
    static constexpr float    ROUTED_SCALE   = 3.16f;

    // GDP Linear Attention ('M')
    static constexpr uint32_t GDP_HEADS      = 24u;
    static constexpr uint32_t GDP_HK         = 128u;
    static constexpr uint32_t GDP_HV         = 64u;
    static constexpr uint32_t GDP_HH         = 3u;     // num_householder=3
    static constexpr uint32_t GDP_Q_DIM      = GDP_HEADS * GDP_HK;            // 3072
    static constexpr uint32_t GDP_K_DIM      = GDP_HEADS * GDP_HH * GDP_HK;   // 9216
    static constexpr uint32_t GDP_V_DIM      = GDP_HEADS * GDP_HH * GDP_HV;   // 4608
    static constexpr uint32_t GDP_OUT_DIM    = GDP_HEADS * GDP_HV;            // 1536
    static constexpr uint32_t GDP_QKV_DIM    = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM; // 16896
    static constexpr uint32_t GDP_QKVG_DIM   = GDP_QKV_DIM + GDP_OUT_DIM;     // 18432
    static constexpr uint32_t GDP_DB_DIM     = GDP_HEADS + GDP_HEADS * GDP_HH;// 96
    static constexpr uint32_t GDP_CONV_K     = 4u;

    // DSA Sparse MQA Attention ('*') — NoPE!
    static constexpr uint32_t DSA_Q_HEADS    = 16u;
    static constexpr uint32_t DSA_KV_HEADS   = 1u;
    static constexpr uint32_t DSA_HD         = 256u;
    static constexpr uint32_t DSA_Q_DIM      = DSA_Q_HEADS * DSA_HD;          // 4096
    static constexpr uint32_t DSA_QKV_DIM    = DSA_Q_DIM + 2u * DSA_HD;       // 4608
    static constexpr uint32_t DSA_TOPK       = 2048u;
    static constexpr uint32_t IDX_HEADS      = 4u;
    static constexpr uint32_t IDX_HD         = 128u;
    static constexpr uint32_t IDX_Q_DIM      = IDX_HEADS * IDX_HD;            // 512
    static constexpr uint32_t IDX_KW_DIM     = IDX_HD + IDX_HEADS;            // 132

    // MTP (1 layer, depth=3, DSA + Shortcut Latent MoE)
    static constexpr uint32_t MTP_DEPTH      = 3u;

    // Special Tekken tokens
    static constexpr int32_t  BOS_ID         = 1;
    static constexpr int32_t  EOS_ID         = 2;
    static constexpr int32_t  THINK_START_ID = 34;
    static constexpr int32_t  THINK_END_ID   = 35;

    static constexpr const char* HYBRID_PATTERN =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    static std::array<BlockSpec, NUM_BLOCKS> make_blocks() {
        std::array<BlockSpec, NUM_BLOCKS> out{};
        uint32_t bi = 0;
        int8_t gi = 0, di = 0;
        for (uint32_t i = 0; i < NUM_SUBLAYERS; ) {
            BlockSpec s{};
            s.mixer_sl = (uint8_t)i;
            s.ffn_sl = 255u;
            if (HYBRID_PATTERN[i] == 'M') {
                s.mixer = MIXER_GDP;
                s.gdp_idx = gi++;
                s.dsa_idx = -1;
            } else {
                s.mixer = MIXER_DSA;
                s.gdp_idx = -1;
                s.dsa_idx = di++;
            }
            if (i + 1u < NUM_SUBLAYERS && (HYBRID_PATTERN[i + 1u] == '-' || HYBRID_PATTERN[i + 1u] == 'E')) {
                s.ffn_sl = (uint8_t)(i + 1u);
                s.ffn = (HYBRID_PATTERN[i + 1u] == '-') ? FFN_DENSE : FFN_MOE;
                i += 2u;
            } else {
                s.ffn = FFN_NONE;
                i += 1u;
            }
            out[bi++] = s;
        }
        return out;
    }
};

} // namespace nemochonk
