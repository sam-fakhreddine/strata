// include/strata/core/geometries/q4_lite_e12.hpp - q4_lite (Qwen4-35B-A3B) with 12 routed experts per token instead of
// the trained 8.  The prompt path and the verify window are compiled at this count, so the build runs the model with
// `--experts-used 12` (llama.cpp: --override-kv qwen4exp.expert_used_count=int:12).  Every other field is q4_lite's.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "q4_lite_e12";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 12;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.n_mtp_layers = 1;
    return g;
}();

}  // namespace strata::core
