// tests/core/qwen4_fused_views_test.cpp - Qwen4's newer GGUFs (llama.cpp's qwen4exp converter, Unsloth's Qwen4-35B-A3B) store three pairs of
// tensors fused: hc_*_down_inject, attn_qkv_gate and ssm_beta_alpha.  GgufModel indexes their parts under the older names, as runs of rows of
// the fused tensor (no copy); and an in-file MTP block (nextn_predict_layers) is counted after the trunk by read_geometry.  Synthetic GGUFs,
// no model, no GPU.
//
// `qwen4_fused_views_test --real SHARD1`: the geometry and the layout check of a real Qwen4-35B-A3B file (its first shard; the other shards beside it).
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
constexpr uint32_t kQ8_0 = 8;

// the bytes of the rows [row0, row0 + rows) of a tensor of `seed` with `row_bytes` a row, against what the view reads
bool rows_match(const strata::GgufModel& m, const std::string& name, uint8_t seed, uint64_t row_bytes, uint64_t row0, uint64_t rows) {
    size_t shard = 0;
    const strata::TensorInfo* v = m.find(name, &shard);
    if (!v) return false;
    const uint8_t* d = m.shard(shard).tensor_data(*v);
    for (uint64_t i = 0; i < rows * row_bytes; ++i)
        if (d[i] != fixture::pattern(seed, row0 * row_bytes + i)) return false;
    return true;
}

int real_file(const char* shard1) {
    try {
        strata::GgufModel m = strata::GgufModel::open(shard1);
        strata::core::ModelGeometry g;
        int64_t top_k = 0;
        std::string err;
        if (!strata::core::geometry_from_gguf(m.meta(), g, top_k, err)) { std::printf("geometry: %s\n", err.c_str()); return 1; }
        std::printf("geometry: %lld layers + %lld MTP, hidden %lld, %lld experts (%lld used) of %lld\n", (long long) g.n_layers, (long long) g.n_mtp_layers,
                    (long long) g.n_embd, (long long) g.n_expert, (long long) top_k, (long long) g.n_ff);
        const std::string mm = strata::core::compiled_geometry_mismatch(g);
        std::printf("against the compiled geometry (%s): %s\n", strata::core::kGeometryName, mm.empty() ? "none" : mm.c_str());
        size_t n = 0;
        const bool ok = strata::core::check_gguf_layout(m, g, err, &n);
        std::printf("layout: %s, %zu tensors checked %s\n", ok ? "ok" : "FAILED", n, ok ? "" : err.c_str());
        return mm.empty() && ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("%s\n", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--real") == 0) return real_file(argv[2]);
    const fs::path dir = fs::temp_directory_path() / ("strata-qwen4-views-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    using namespace fixture;
    // hc_dim 64 (rows of 64 Q8_0 values = 2 blocks of 34 bytes = 68 bytes), low rank 8, 4 streams; GDN value dim 16, 40 conv channels, 4 value heads
    const uint64_t row = 68;
    const std::vector<Kv> kv = {str("general.architecture", "qwen4exp"), u32("qwen4exp.hyper_connection.count", 4), u32("qwen4exp.ssm.inner_size", 16)};
    {
        const fs::path p = dir / "fused.gguf";
        write(p, kv, {{"blk.0.hc_attn_down_inject.weight", {64, 12}, kQ8_0, 3}, {"blk.0.attn_qkv_gate.weight", {64, 56}, kQ8_0, 5},
                      {"blk.0.ssm_beta_alpha.weight", {64, 8}, kQ8_0, 7}, {"blk.1.hc_ffn_down_inject.weight", {64, 12}, kQ8_0, 9}});
        strata::GgufModel m = strata::GgufModel::open(p.string());
        const strata::TensorInfo* down = m.find("blk.0.hc_attn_down.weight");
        const strata::TensorInfo* inj = m.find("blk.0.hc_attn_inject.weight");
        check(down && down->shape == std::vector<uint64_t>{64, 8} && inj && inj->shape == std::vector<uint64_t>{64, 4}, "hc_attn_down_inject [64, 12] = down [64, 8] + inject [64, 4]");
        check(rows_match(m, "blk.0.hc_attn_down.weight", 3, row, 0, 8) && rows_match(m, "blk.0.hc_attn_inject.weight", 3, row, 8, 4), "  the parts read the fused tensor's rows 0..7 and 8..11");
        const strata::TensorInfo* qkv = m.find("blk.0.attn_qkv.weight");
        const strata::TensorInfo* gate = m.find("blk.0.attn_gate.weight");
        check(qkv && qkv->shape == std::vector<uint64_t>{64, 40} && gate && gate->shape == std::vector<uint64_t>{64, 16}, "attn_qkv_gate [64, 56] = attn_qkv [64, 40] + attn_gate [64, 16] (inner_size 16)");
        check(rows_match(m, "blk.0.attn_qkv.weight", 5, row, 0, 40) && rows_match(m, "blk.0.attn_gate.weight", 5, row, 40, 16), "  the parts read rows 0..39 and 40..55");
        const strata::TensorInfo* beta = m.find("blk.0.ssm_beta.weight");
        const strata::TensorInfo* alpha = m.find("blk.0.ssm_alpha.weight");
        check(beta && beta->shape == std::vector<uint64_t>{64, 4} && alpha && alpha->shape == std::vector<uint64_t>{64, 4}, "ssm_beta_alpha [64, 8] = ssm_beta [64, 4] + ssm_alpha [64, 4]");
        check(rows_match(m, "blk.0.ssm_beta.weight", 7, row, 0, 4) && rows_match(m, "blk.0.ssm_alpha.weight", 7, row, 4, 4), "  beta first, then alpha");
        check(m.find("blk.1.hc_ffn_down.weight") && m.find("blk.1.hc_ffn_inject.weight"), "hc_ffn_down_inject of another layer");
        check(m.find("blk.0.hc_attn_down_inject.weight") != nullptr, "the fused tensor itself is still there");
    }
    {   // a file that already has the separate tensors keeps them (no view over them)
        const fs::path p = dir / "plain.gguf";
        write(p, kv, {{"blk.0.hc_attn_down.weight", {64, 8}, kQ8_0, 11}, {"blk.0.hc_attn_inject.weight", {64, 4}, kQ8_0, 13}});
        strata::GgufModel m = strata::GgufModel::open(p.string());
        check(rows_match(m, "blk.0.hc_attn_down.weight", 11, row, 0, 8) && rows_match(m, "blk.0.hc_attn_inject.weight", 13, row, 0, 4), "separate tensors are read as they are");
    }
    if constexpr (strata::core::kCompiledGeometry.n_mtp_layers > 0) {   // an in-file MTP block (a q4_lite build): block_count counts it, read_geometry puts it after the trunk
        const strata::core::ModelGeometry& c = strata::core::kCompiledGeometry;
        const fs::path p = dir / "mtp.gguf";
        const uint32_t trunk = (uint32_t) c.n_layers, total = trunk + (uint32_t) c.n_mtp_layers;
        std::vector<uint64_t> ratios(total, 0);
        for (uint32_t l = 3; l < total; l += 4) ratios[l] = 4;       // the trunk's full-attention layers
        write(p, {str("general.architecture", "qwen4exp"), u32("qwen4exp.block_count", total), u32("qwen4exp.embedding_length", (uint32_t) c.n_embd),
                  u32("qwen4exp.expert_count", (uint32_t) c.n_expert), u32("qwen4exp.expert_used_count", (uint32_t) c.n_expert_used),
                  u32("qwen4exp.attention.head_count", (uint32_t) c.n_head), u32("qwen4exp.attention.head_count_kv", (uint32_t) c.n_head_kv),
                  u32("qwen4exp.nextn_predict_layers", (uint32_t) c.n_mtp_layers), u32s("qwen4exp.attention.compress_ratios", ratios)}, {});
        strata::GgufFile f(p.string());
        strata::core::ModelGeometry g;
        const std::string err = strata::read_geometry(f, g);
        check(err.empty(), "read_geometry accepts the trunk plus its in-file MTP block" + (err.empty() ? "" : ": " + err));
        check(g.n_layers == c.n_layers && g.n_mtp_layers == c.n_mtp_layers, "  the trunk and the MTP block are counted apart");
    } else {
        std::printf("skip: the compiled geometry has no in-file MTP block (build with -DSTRATA_GEOMETRY=q4_lite)\n");
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    std::printf(g_fail ? "%d FAILED\n" : "qwen4_fused_views_test: all pass\n", g_fail);
    return g_fail ? 1 : 0;
}
