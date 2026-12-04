// include/strata/core/mtp_gguf.hpp - the MTP draft layer from the model's own GGUF (Qwen4-35B-A3B and later: `nextn_predict_layers = 1`).
//
// The drafter (core/mtp.hpp, MtpDrafter::load) reads a runtime directory: dense.txt / dense.bin (every non-expert tensor under its HF name: the big
// projections as Q8_0, the hyper-connection and router weights as BF16, the norms as F32 with their final values) and experts.txt / experts.bin (the
// routed experts, one blob each, [gate rows | up rows | down rows] in the GGUF's own block format).  tools/mtp_rt.py makes it from Strata's packed MTP
// file.  The newer GGUFs carry the layer inside the model (block `n_layers`: `blk.40.*`, llama.cpp's qwen4exp MTP graph) or in a standalone MTP GGUF
// (Unsloth's MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf); `mtp_rt_from_gguf` writes the same directory from either, so the drafter itself is unchanged.
//
// The mapping (GGUF name under blk.<n_layers>. -> the drafter's name):
//   nextn.eh_proj [2 n_embd, n_embd]   -> fc_embedding.weight (the first n_embd inputs of every row) and fc_hidden.weight (the last n_embd): the draft
//                                         layer's input is eh_proj(concat(enorm(embedding), hnorm(h))), which is fc_embedding(..) + fc_hidden(..)
//   nextn.enorm / nextn.hnorm          -> pre_fc_norm_embedding / pre_fc_norm_hidden (hnorm: one gamma per stream, hc * n_embd)
//   attn_q / k / v / output            -> self_attn.q_proj / k_proj / v_proj / o_proj ; attn_q_norm / attn_k_norm -> self_attn.q_norm / k_norm
//   ffn_gate_inp / ffn_gate_inp_shexp  -> mlp.gate / mlp.shared_expert_gate (BF16) ; ffn_{gate,up,down}_shexp -> mlp.shared_expert.{gate,up,down}_proj
//   hc_attn_{norm,down,up,inject}      -> attn_hyper_connection.{hc_norm, input_mix_weight_down, input_mix_weight_up, block_inject_weight}
//   hc_ffn_{...}                       -> mlp_hyper_connection.{...}
//   nextn.hc_head_{norm,down,up}       -> hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}
//   ffn_{gate,up,down}_exps            -> experts.bin (native blobs)
// The GGUF's norm weights are already the multipliers llama.cpp applies (the converter folded the Gemma "+1"), so they are written as they are.
// The indexer tensors are not used: the drafter attends densely (identical to the sparse selection below the indexer's budget).
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"

#include <string>

namespace strata::core {

/// "" when `m` holds the draft layer's tensors (block `g.n_layers`: attention, experts, hyper-connections, nextn.*), else what is missing.
std::string mtp_gguf_missing(const strata::GgufModel& m, const ModelGeometry& g);

/// Writes dense.txt, dense.bin, experts.txt and experts.bin of `m`'s draft layer into `out_dir` (created).  False with `err` on a missing or
/// unreadable tensor, a shape that is not `g`'s, or a type the converter cannot read.
bool mtp_rt_from_gguf(const strata::GgufModel& m, const ModelGeometry& g, const std::string& out_dir, std::string& err);

/// The directory `--mtp-gguf` converts into: under $STRATA_MTP_CACHE, else $XDG_CACHE_HOME/strata, else ~/.cache/strata, else the temp directory;
/// named by the file's path, size and modification time, so a changed file converts again.
std::string mtp_rt_cache_dir(const std::string& gguf_path);

}  // namespace strata::core
