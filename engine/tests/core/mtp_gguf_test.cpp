// tests/core/mtp_gguf_test.cpp - the MTP draft layer's runtime files from a GGUF (core/mtp_gguf.hpp), on a synthetic model: no GPU.
//
// A tiny qwen4exp-shaped model (hidden 64, 2 streams of rank 32, 4 experts of 32, one trunk layer and the MTP block at blk.1), its tensors made of known
// floats (Q8_0 for the projections and experts, F32 for norms and the router).  Checked: the name, kind and shape of every file the drafter reads,
// eh_proj cut in two along its inputs, the hyper-connection parts (down and inject from one fused tensor), the BF16 router, the norms as they are, the
// experts' blobs ([gate | up | down] raw blocks), experts.txt, and the refusals.
//
// `mtp_gguf_test --real SHARD1`: the converter on a real Qwen4-35B-A3B first shard (and the others beside it) into a temp directory, with the sizes.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"
#include "strata/core/mtp_gguf.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
constexpr uint32_t kF32 = 0, kQ8_0 = 8;

// deterministic values in (-1, 1)
float val(uint64_t seed, uint64_t i) { return (float) (((seed * 7919u + i * 104729u) % 2001u) / 1000.0 - 1.0); }

std::vector<uint8_t> q8_bytes(uint64_t seed, int64_t rows, int64_t cols) {
    std::vector<uint8_t> out((size_t) rows * (size_t) (cols / 32) * 34);
    std::vector<float> row((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = 0; i < cols; ++i) row[(size_t) i] = val(seed, (uint64_t) (r * cols + i));
        strata::quant::quantize_q8_0_ref(row.data(), out.data() + (size_t) r * (size_t) (cols / 32) * 34, cols);
    }
    return out;
}
std::vector<uint8_t> f32_bytes(uint64_t seed, int64_t n) {
    std::vector<uint8_t> out((size_t) n * 4);
    for (int64_t i = 0; i < n; ++i) { const float f = val(seed, (uint64_t) i); std::memcpy(out.data() + (size_t) i * 4, &f, 4); }
    return out;
}

struct Entry { std::string kind; int64_t rows, cols; size_t off, bytes; };
std::map<std::string, Entry> read_dense_txt(const fs::path& p) {
    std::map<std::string, Entry> m;
    std::ifstream f(p);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string name;
        Entry e;
        is >> name >> e.kind >> e.rows >> e.cols >> e.off >> e.bytes;
        m[name] = e;
    }
    return m;
}
std::vector<uint8_t> slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int real_file(const char* shard1) {
    try {
        strata::GgufModel m = strata::GgufModel::open(shard1);
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        if (!strata::core::geometry_from_gguf(m.meta(), g, k, err)) { std::printf("geometry: %s\n", err.c_str()); return 1; }
        const std::string miss = strata::core::mtp_gguf_missing(m, g);
        std::printf("draft layer tensors: %s\n", miss.empty() ? "all there" : miss.c_str());
        if (!miss.empty()) return 1;
        const fs::path out = fs::temp_directory_path() / "strata-mtp-real";
        const auto t0 = std::chrono::steady_clock::now();
        if (!strata::core::mtp_rt_from_gguf(m, g, out.string(), err)) { std::printf("convert: %s\n", err.c_str()); return 1; }
        std::printf("converted in %.1f s into %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), out.string().c_str());
        for (const auto& kv : read_dense_txt(out / "dense.txt")) std::printf("  %-58s %-5s %6lld x %-6lld %10zu B\n", kv.first.c_str(), kv.second.kind.c_str(), (long long) kv.second.rows, (long long) kv.second.cols, kv.second.bytes);
        std::printf("%s", slurp(out / "experts.txt").empty() ? "" : std::string(slurp(out / "experts.txt").begin(), slurp(out / "experts.txt").end()).c_str());
        std::printf("experts.bin %zu B, dense.bin %zu B\n", (size_t) fs::file_size(out / "experts.bin"), (size_t) fs::file_size(out / "dense.bin"));
        return 0;
    } catch (const std::exception& e) {
        std::printf("%s\n", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--real") == 0) return real_file(argv[2]);
    using namespace fixture;
    const int64_t N = 64, HC = 2, LR = 32, NE = 4, FF = 32, HD = 32, NH = 2, NKV = 1, HCD = HC * N;
    const fs::path dir = fs::temp_directory_path() / ("strata-mtp-gguf-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    strata::core::ModelGeometry g;
    g.n_embd = N; g.n_layers = 1; g.n_mtp_layers = 1; g.hc = HC; g.hc_lr = LR; g.n_expert = NE; g.n_expert_used = 2; g.n_ff = FF; g.n_ff_shexp = FF;
    g.head_dim = HD; g.n_head = NH; g.n_head_kv = NKV;
    const std::string b = "blk.1.";
    auto q8t = [&](const std::string& n, std::vector<uint64_t> shape, uint64_t seed) {   // a Q8_0 tensor of known values: shape = GGUF order (ne0 = inputs)
        const int64_t cols = (int64_t) shape[0];
        int64_t rows = 1;
        for (size_t i = 1; i < shape.size(); ++i) rows *= (int64_t) shape[i];
        Tensor t; t.name = n; t.shape = std::move(shape); t.type = kQ8_0; t.bytes = q8_bytes(seed, rows, cols);
        return t;
    };
    auto f32t = [&](const std::string& n, std::vector<uint64_t> shape, uint64_t seed) {
        int64_t cnt = 1;
        for (uint64_t d : shape) cnt *= (int64_t) d;
        Tensor t; t.name = n; t.shape = std::move(shape); t.type = kF32; t.bytes = f32_bytes(seed, cnt);
        return t;
    };
    std::vector<Tensor> ts = {
        q8t(b + "nextn.eh_proj.weight", {(uint64_t) (2 * N), (uint64_t) N}, 1), f32t(b + "nextn.enorm.weight", {(uint64_t) N}, 2), f32t(b + "nextn.hnorm.weight", {(uint64_t) HCD}, 3),
        f32t(b + "nextn.hc_head_norm.weight", {(uint64_t) HCD}, 4), q8t(b + "nextn.hc_head_down.weight", {(uint64_t) HCD, (uint64_t) LR}, 5), q8t(b + "nextn.hc_head_up.weight", {(uint64_t) LR, (uint64_t) HCD}, 6),
        q8t(b + "attn_q.weight", {(uint64_t) N, (uint64_t) (2 * NH * HD)}, 7), q8t(b + "attn_k.weight", {(uint64_t) N, (uint64_t) (NKV * HD)}, 8), q8t(b + "attn_v.weight", {(uint64_t) N, (uint64_t) (NKV * HD)}, 9),
        q8t(b + "attn_output.weight", {(uint64_t) (NH * HD), (uint64_t) N}, 10), f32t(b + "attn_q_norm.weight", {(uint64_t) HD}, 11), f32t(b + "attn_k_norm.weight", {(uint64_t) HD}, 12),
        f32t(b + "ffn_gate_inp.weight", {(uint64_t) N, (uint64_t) NE}, 13), f32t(b + "ffn_gate_inp_shexp.weight", {(uint64_t) N}, 14),
        q8t(b + "ffn_gate_shexp.weight", {(uint64_t) N, (uint64_t) FF}, 15), q8t(b + "ffn_up_shexp.weight", {(uint64_t) N, (uint64_t) FF}, 16), q8t(b + "ffn_down_shexp.weight", {(uint64_t) FF, (uint64_t) N}, 17),
        q8t(b + "ffn_gate_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, 18), q8t(b + "ffn_up_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, 19), q8t(b + "ffn_down_exps.weight", {(uint64_t) FF, (uint64_t) N, (uint64_t) NE}, 20),
        f32t(b + "hc_attn_norm.weight", {(uint64_t) HCD}, 21), q8t(b + "hc_attn_down_inject.weight", {(uint64_t) HCD, (uint64_t) (LR + HC)}, 22), q8t(b + "hc_attn_up.weight", {(uint64_t) LR, (uint64_t) HCD}, 23),
        f32t(b + "hc_ffn_norm.weight", {(uint64_t) HCD}, 24), q8t(b + "hc_ffn_down_inject.weight", {(uint64_t) HCD, (uint64_t) (LR + HC)}, 25), q8t(b + "hc_ffn_up.weight", {(uint64_t) LR, (uint64_t) HCD}, 26),
    };
    const fs::path gp = dir / "mtp.gguf";
    write(gp, {str("general.architecture", "qwen4exp"), u32("qwen4exp.hyper_connection.count", (uint64_t) HC), u32("qwen4exp.ssm.inner_size", 16)}, ts);
    strata::GgufModel m = strata::GgufModel::open(gp.string());
    check(strata::core::mtp_gguf_missing(m, g).empty(), "the synthetic model has every tensor of the draft layer (the fused hc tensors as their parts)");
    const fs::path out = dir / "rt";
    std::string err;
    const bool ok = strata::core::mtp_rt_from_gguf(m, g, out.string(), err);
    check(ok, "mtp_rt_from_gguf" + (ok ? std::string() : ": " + err));
    if (ok) {
        const auto dense = read_dense_txt(out / "dense.txt");
        const std::vector<uint8_t> blob = slurp(out / "dense.bin");
        auto has = [&](const char* name, const char* kind, int64_t rows, int64_t cols) {
            const auto it = dense.find(name);
            return it != dense.end() && it->second.kind == kind && it->second.rows == rows && it->second.cols == cols && it->second.off % 256 == 0 && it->second.off + it->second.bytes <= blob.size();
        };
        check(has("fc_embedding.weight", "q8_0", N, N) && has("fc_hidden.weight", "q8_0", N, N), "fc_embedding / fc_hidden: q8_0 N x N");
        check(has("pre_fc_norm_embedding.weight", "f32", 1, N) && has("pre_fc_norm_hidden.weight", "f32", 1, HCD), "pre_fc norms: f32 (embedding N, hidden hc * N)");
        check(has("attn_hyper_connection.hc_norm.weight", "f32", 1, HCD) && has("attn_hyper_connection.input_mix_weight_down.weight", "bf16", LR, HCD) &&
              has("attn_hyper_connection.input_mix_weight_up.weight", "bf16", HCD, LR) && has("attn_hyper_connection.block_inject_weight.weight", "bf16", HC, HCD), "attention hyper-connection: norm f32, down / up / inject bf16");
        check(has("mlp_hyper_connection.hc_norm.weight", "f32", 1, HCD) && has("mlp_hyper_connection.block_inject_weight.weight", "bf16", HC, HCD), "MLP hyper-connection");
        check(has("hyper_connection_mixer.hc_norm.weight", "f32", 1, HCD) && has("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", LR, HCD) && has("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", HCD, LR), "final mixer (the nextn.hc_head_*)");
        check(has("self_attn.q_proj.weight", "q8_0", 2 * NH * HD, N) && has("self_attn.k_proj.weight", "q8_0", NKV * HD, N) && has("self_attn.v_proj.weight", "q8_0", NKV * HD, N) && has("self_attn.o_proj.weight", "q8_0", N, NH * HD), "attention projections: q8_0, rows = outputs");
        check(has("self_attn.q_norm.weight", "f32", 1, HD) && has("self_attn.k_norm.weight", "f32", 1, HD), "q / k norms: f32");
        check(has("mlp.gate.weight", "bf16", NE, N) && has("mlp.shared_expert_gate.weight", "bf16", 1, N), "router and shared-expert gate: bf16");
        check(has("mlp.shared_expert.gate_proj.weight", "q8_0", FF, N) && has("mlp.shared_expert.up_proj.weight", "q8_0", FF, N) && has("mlp.shared_expert.down_proj.weight", "q8_0", N, FF), "shared expert: q8_0");
        // eh_proj cut along its inputs: the first N inputs of every row are fc_embedding's, the last N fc_hidden's
        const std::vector<uint8_t> eh = q8_bytes(1, N, 2 * N);
        auto half = [&](const char* name) {
            std::vector<float> want((size_t) N * (size_t) N), got((size_t) N * (size_t) N);
            const Entry& e = dense.at(name);
            for (int64_t r = 0; r < N; ++r) strata::quant::dequant_row(strata::quant::Type::Q8_0, blob.data() + e.off + (size_t) r * (size_t) (N / 32) * 34, got.data() + (size_t) r * (size_t) N, N);
            for (int64_t r = 0; r < N; ++r) {
                std::vector<float> full((size_t) (2 * N));
                strata::quant::dequant_row(strata::quant::Type::Q8_0, eh.data() + (size_t) r * (size_t) (2 * N / 32) * 34, full.data(), 2 * N);
                const int64_t at = std::strcmp(name, "fc_embedding.weight") == 0 ? 0 : N;
                for (int64_t i = 0; i < N; ++i) want[(size_t) (r * N + i)] = full[(size_t) (at + i)];
            }
            double worst = 0;
            for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, (double) std::fabs(want[i] - got[i]));
            return worst;
        };
        check(half("fc_embedding.weight") < 1e-6 && half("fc_hidden.weight") < 1e-6, "eh_proj's two halves equal fc_embedding and fc_hidden (the Q8_0 round trip is exact)");
        // the F32 norms and the BF16 router as values
        auto f32_at = [&](const char* name, int64_t i) { float f; std::memcpy(&f, blob.data() + dense.at(name).off + (size_t) i * 4, 4); return f; };
        check(f32_at("pre_fc_norm_embedding.weight", 5) == val(2, 5) && f32_at("hyper_connection_mixer.hc_norm.weight", 100) == val(4, 100), "the norms are written as the file has them (no +1)");
        auto bf16_at = [&](const char* name, int64_t i) { uint16_t h; std::memcpy(&h, blob.data() + dense.at(name).off + (size_t) i * 2, 2); const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; };
        check(std::fabs(bf16_at("mlp.gate.weight", 3 * N + 7) - val(13, 3 * N + 7)) < 0.01, "the router is BF16 of the file's F32, row = expert");
        // the hyper-connection down / inject are the fused tensor's rows [0, LR) and [LR, LR + HC)
        {
            const std::vector<uint8_t> fused = q8_bytes(22, LR + HC, HCD);
            std::vector<float> row((size_t) HCD);
            strata::quant::dequant_row(strata::quant::Type::Q8_0, fused.data() + (size_t) (LR + 1) * (size_t) (HCD / 32) * 34, row.data(), HCD);   // inject row 1
            check(std::fabs(bf16_at("attn_hyper_connection.block_inject_weight.weight", 1 * HCD + 9) - row[9]) < 0.01, "block_inject_weight is the fused tensor's rows after the down rows");
            strata::quant::dequant_row(strata::quant::Type::Q8_0, fused.data() + (size_t) 2 * (size_t) (HCD / 32) * 34, row.data(), HCD);         // down row 2
            check(std::fabs(bf16_at("attn_hyper_connection.input_mix_weight_down.weight", 2 * HCD + 11) - row[11]) < 0.01, "input_mix_weight_down is the fused tensor's first rows");
        }
        // experts: blob e = gate e | up e | down e, raw
        const std::vector<uint8_t> eb = slurp(out / "experts.bin");
        const std::vector<uint8_t> ge = q8_bytes(18, NE * FF, N), ue = q8_bytes(19, NE * FF, N), de = q8_bytes(20, NE * N, FF);
        const size_t gu = (size_t) FF * (size_t) (N / 32) * 34, dn = (size_t) N * (size_t) (FF / 32) * 34, bl = 2 * gu + dn;
        bool same = eb.size() == (size_t) NE * bl;
        for (int64_t e = 0; same && e < NE; ++e)
            same = std::memcmp(eb.data() + (size_t) e * bl, ge.data() + (size_t) e * gu, gu) == 0 && std::memcmp(eb.data() + (size_t) e * bl + gu, ue.data() + (size_t) e * gu, gu) == 0 &&
                   std::memcmp(eb.data() + (size_t) e * bl + 2 * gu, de.data() + (size_t) e * dn, dn) == 0;
        check(same, "experts.bin: per expert [gate rows | up rows | down rows] raw blocks");
        const std::vector<uint8_t> et = slurp(out / "experts.txt");
        const std::string ets(et.begin(), et.end());
        check(ets.find("format native") != std::string::npos && ets.find("gu_type 8") != std::string::npos && ets.find("d_type 8") != std::string::npos &&
              ets.find("n_expert 4") != std::string::npos && ets.find("blob_bytes " + std::to_string(bl)) != std::string::npos, "experts.txt: native, types, counts, blob size");
    }
    {   // a model without the block
        strata::core::ModelGeometry g0 = g;
        g0.n_mtp_layers = 0;
        std::string e0;
        check(!strata::core::mtp_rt_from_gguf(m, g0, (dir / "rt0").string(), e0) && e0.find("no in-file MTP block") != std::string::npos, "a geometry without an MTP block is refused");
        strata::core::ModelGeometry g2 = g;
        g2.n_layers = 5;                                  // the block is not there
        std::string e2;
        check(!strata::core::mtp_rt_from_gguf(m, g2, (dir / "rt2").string(), e2) && e2.find("missing") != std::string::npos, "a missing block is named");
        strata::core::ModelGeometry g3 = g;
        g3.hc_lr = 64;                                    // a shape that is not the file's
        std::string e3;
        check(!strata::core::mtp_rt_from_gguf(m, g3, (dir / "rt3").string(), e3), "a shape that is not the file's is refused: " + e3);
    }
    {   // the cache directory depends on the file
        const std::string d1 = strata::core::mtp_rt_cache_dir(gp.string());
        check(!d1.empty() && d1 == strata::core::mtp_rt_cache_dir(gp.string()) && d1 != strata::core::mtp_rt_cache_dir((dir / "other.gguf").string()), "mtp_rt_cache_dir is stable and per file");
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    std::printf(g_fail ? "%d FAILED\n" : "mtp_gguf_test: all pass\n", g_fail);
    return g_fail ? 1 : 0;
}
