// include/strata/core/geometries/qwen4_35b_a3b.hpp - Qwen4-35B-A3B (Qwen's open model, Unsloth's GGUFs): hidden 2048, 40 layers + one in-file MTP block,
// 16:2 heads of 256, 32 GDN value heads, 256 experts top-8 of 512 wide, gated residual of 4 streams at rank 256.  The same shape as q4_lite (the
// synthetic 35B-A3B target) with the MTP block the real files carry (nextn_predict_layers = 1, counted in block_count after the trunk).
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b_a3b";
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
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.n_mtp_layers = 1;
    return g;
}();

}  // namespace strata::core
