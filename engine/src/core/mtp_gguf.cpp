// src/core/mtp_gguf.cpp - the MTP draft layer's runtime files from a GGUF (include/strata/core/mtp_gguf.hpp).
#include "strata/core/mtp_gguf.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <vector>

namespace strata::core {
namespace {

namespace fs = std::filesystem;
namespace q = strata::quant;

// ggml type ids of the plain float formats (not in the quant layer's dequant list)
constexpr int kF32 = 0, kF16 = 1, kBF16 = 30;

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {                                      // a subnormal half
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t float_to_bf16(float f) {                   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

/// One tensor of the draft block: 2-D (ne0 = inputs, ne1 = rows) or 1-D (ne1 = 1), the bytes of row r, its type.
struct Src {
    const strata::TensorInfo* t = nullptr;
    const uint8_t* data = nullptr;
    int64_t ne0 = 0, ne1 = 1, ne2 = 1;
    int type = -1;
    size_t row_bytes = 0;
    const uint8_t* row(int64_t r, int64_t expert = 0) const { return data + (size_t) (expert * ne1 + r) * row_bytes; }
};

bool floats_of(const Src& s, int64_t r, int64_t first, int64_t n, float* out, std::string& err) {
    // n values of row r starting at element `first` (a whole number of the type's blocks)
    const uint8_t* p = s.row(r);
    if (s.type == kF32) { std::memcpy(out, p + (size_t) first * 4, (size_t) n * 4); return true; }
    if (s.type == kBF16 || s.type == kF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, p + (size_t) (first + i) * 2, 2);
            if (s.type == kBF16) { const uint32_t u = (uint32_t) h << 16; std::memcpy(&out[i], &u, 4); }
            else out[i] = half_to_float(h);
        }
        return true;
    }
    const q::TypeInfo* ti = q::type_info(s.type);
    if (!ti || !q::can_dequant((q::Type) s.type) || first % ti->blck != 0 || n % ti->blck != 0) {
        err = std::string(s.t->name) + ": type " + std::string(ti ? ti->name : std::to_string(s.type).c_str()) + " cannot be read here";
        return false;
    }
    return q::dequant_row((q::Type) s.type, p + (size_t) (first / ti->blck) * ti->bytes, out, n);
}

struct Writer {
    std::vector<uint8_t> blob;
    std::vector<std::string> lines;
    void align() { blob.resize((blob.size() + 255) / 256 * 256, 0); }
    void add(const std::string& name, const char* kind, int64_t rows, int64_t cols, const std::vector<uint8_t>& raw) {
        align();
        char buf[512];
        std::snprintf(buf, sizeof buf, "%s %s %lld %lld %zu %zu", name.c_str(), kind, (long long) rows, (long long) cols, blob.size(), raw.size());
        lines.push_back(buf);
        blob.insert(blob.end(), raw.begin(), raw.end());
    }
};

}  // namespace

std::string mtp_gguf_missing(const strata::GgufModel& m, const ModelGeometry& g) {
    if (g.n_mtp_layers < 1) return "the model has no in-file MTP block (nextn_predict_layers is 0)";
    const std::string b = "blk." + std::to_string(g.n_layers) + ".";
    const char* need[] = {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight",
                          "nextn.hc_head_up.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
                          "attn_k_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                          "ffn_down_shexp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "hc_attn_norm.weight",
                          "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight", "hc_ffn_norm.weight", "hc_ffn_down.weight",
                          "hc_ffn_up.weight", "hc_ffn_inject.weight"};
    std::string miss;
    for (const char* n : need)
        if (!m.find(b + n)) miss += (miss.empty() ? "" : ", ") + b + n;
    return miss.empty() ? std::string() : "missing " + miss;
}

bool mtp_rt_from_gguf(const strata::GgufModel& m, const ModelGeometry& g, const std::string& out_dir, std::string& err) {
    if (const std::string miss = mtp_gguf_missing(m, g); !miss.empty()) { err = "mtp gguf: " + miss; return false; }
    const int64_t N = g.n_embd, HC = g.hc, LR = g.hc_lr, NE = g.n_expert, FF = g.n_ff, HD = g.head_dim;
    const int64_t HCD = HC * N;
    const std::string b = "blk." + std::to_string(g.n_layers) + ".";

    auto get = [&](const std::string& name, std::initializer_list<int64_t> shape, Src& out) {
        size_t shard = 0;
        const strata::TensorInfo* t = m.find(name, &shard);
        if (!t) { err = "mtp gguf: missing " + name; return false; }
        std::vector<int64_t> want(shape);
        // GGUF order, trailing 1s are free (a 1-D tensor may be listed [n] or [n, 1])
        std::vector<int64_t> have(t->shape.begin(), t->shape.end());
        while (have.size() > 1 && have.back() == 1) have.pop_back();
        while (want.size() > 1 && want.back() == 1) want.pop_back();
        // a [n_embd, hc] norm is the same bytes as [hc * n_embd]
        auto prod = [](const std::vector<int64_t>& v) { int64_t p = 1; for (int64_t d : v) p *= d; return p; };
        bool same = have == want;
        if (!same && prod(have) == prod(want) && want.size() == 1) same = true;   // flattened vectors
        if (!same) {
            auto str = [](const std::vector<int64_t>& v) { std::string s; for (int64_t d : v) s += (s.empty() ? "" : ", ") + std::to_string(d); return s; };
            err = "mtp gguf: " + name + " is [" + str(have) + "], the draft layer wants [" + str(want) + "]";
            return false;
        }
        out.t = t;
        out.type = (int) t->type;
        out.ne0 = (int64_t) t->shape[0];
        out.ne1 = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
        out.ne2 = t->shape.size() > 2 ? (int64_t) t->shape[2] : 1;
        out.row_bytes = out.type == kF32 ? (size_t) out.ne0 * 4 : (out.type == kF16 || out.type == kBF16) ? (size_t) out.ne0 * 2 : q::row_bytes(out.type, out.ne0);
        if (out.row_bytes == 0) { err = "mtp gguf: " + name + " has a type with no known row size"; return false; }
        out.data = m.shard(shard).tensor_data(*t);
        if (!m.in_bounds(*t, shard)) { err = "mtp gguf: " + name + " lies outside its file"; return false; }
        return true;
    };

    Writer w;
    std::vector<float> row;
    std::vector<uint8_t> raw;

    // a Q8_0 projection: rows [row0, row0 + rows) of `s`, elements [first, first + cols) of each
    auto q8 = [&](const std::string& name, const Src& s, int64_t row0, int64_t rows, int64_t first, int64_t cols) {
        if (cols % 32 != 0) { err = "mtp gguf: " + name + " has " + std::to_string(cols) + " inputs, not a multiple of 32"; return false; }
        raw.clear();
        raw.resize((size_t) rows * (size_t) (cols / 32) * 34);
        row.resize((size_t) cols);
        for (int64_t r = 0; r < rows; ++r) {
            if (!floats_of(s, row0 + r, first, cols, row.data(), err)) return false;
            q::quantize_q8_0_ref(row.data(), raw.data() + (size_t) r * (size_t) (cols / 32) * 34, cols);
        }
        w.add(name, "q8_0", rows, cols, raw);
        return true;
    };
    // a BF16 matrix
    auto bf16 = [&](const std::string& name, const Src& s, int64_t row0, int64_t rows, int64_t cols) {
        raw.assign((size_t) rows * (size_t) cols * 2, 0);
        row.resize((size_t) cols);
        for (int64_t r = 0; r < rows; ++r) {
            if (!floats_of(s, row0 + r, 0, cols, row.data(), err)) return false;
            for (int64_t i = 0; i < cols; ++i) {
                const uint16_t h = float_to_bf16(row[(size_t) i]);
                std::memcpy(raw.data() + ((size_t) r * (size_t) cols + (size_t) i) * 2, &h, 2);
            }
        }
        w.add(name, "bf16", rows, cols, raw);
        return true;
    };
    // an F32 vector, as it is
    auto f32 = [&](const std::string& name, const Src& s, int64_t n) {
        raw.assign((size_t) n * 4, 0);
        row.resize((size_t) n);
        if (!floats_of(s, 0, 0, n, row.data(), err)) return false;
        std::memcpy(raw.data(), row.data(), (size_t) n * 4);
        w.add(name, "f32", 1, n, raw);
        return true;
    };

    Src s;
    // the draft layer's input
    if (!get(b + "nextn.eh_proj.weight", {2 * N, N}, s)) return false;
    if (!q8("fc_embedding.weight", s, 0, N, 0, N) || !q8("fc_hidden.weight", s, 0, N, N, N)) return false;
    if (!get(b + "nextn.enorm.weight", {N}, s) || !f32("pre_fc_norm_embedding.weight", s, N)) return false;
    if (!get(b + "nextn.hnorm.weight", {HCD}, s) || !f32("pre_fc_norm_hidden.weight", s, HCD)) return false;
    // the hyper-connections: attention, MLP, and the final mixer
    struct Hc { const char* gguf; const char* rt; };
    for (const Hc& h : {Hc{"hc_attn_", "attn_hyper_connection."}, Hc{"hc_ffn_", "mlp_hyper_connection."}}) {
        const std::string g0 = b + h.gguf, r0 = h.rt;
        if (!get(g0 + "norm.weight", {HCD}, s) || !f32(r0 + "hc_norm.weight", s, HCD)) return false;
        if (!get(g0 + "down.weight", {HCD, LR}, s) || !bf16(r0 + "input_mix_weight_down.weight", s, 0, LR, HCD)) return false;
        if (!get(g0 + "up.weight", {LR, HCD}, s) || !bf16(r0 + "input_mix_weight_up.weight", s, 0, HCD, LR)) return false;
        if (!get(g0 + "inject.weight", {HCD, HC}, s) || !bf16(r0 + "block_inject_weight.weight", s, 0, HC, HCD)) return false;
    }
    if (!get(b + "nextn.hc_head_norm.weight", {HCD}, s) || !f32("hyper_connection_mixer.hc_norm.weight", s, HCD)) return false;
    if (!get(b + "nextn.hc_head_down.weight", {HCD, LR}, s) || !bf16("hyper_connection_mixer.input_mix_weight_down.weight", s, 0, LR, HCD)) return false;
    if (!get(b + "nextn.hc_head_up.weight", {LR, HCD}, s) || !bf16("hyper_connection_mixer.input_mix_weight_up.weight", s, 0, HCD, LR)) return false;
    // attention (q_proj carries the output gate: 2 * heads * head width rows)
    if (!get(b + "attn_q.weight", {N, 2 * g.n_head * HD}, s) || !q8("self_attn.q_proj.weight", s, 0, s.ne1, 0, N)) return false;
    if (!get(b + "attn_k.weight", {N, g.n_head_kv * HD}, s) || !q8("self_attn.k_proj.weight", s, 0, s.ne1, 0, N)) return false;
    if (!get(b + "attn_v.weight", {N, g.n_head_kv * HD}, s) || !q8("self_attn.v_proj.weight", s, 0, s.ne1, 0, N)) return false;
    if (!get(b + "attn_output.weight", {g.n_head * HD, N}, s) || !q8("self_attn.o_proj.weight", s, 0, N, 0, g.n_head * HD)) return false;
    if (!get(b + "attn_q_norm.weight", {HD}, s) || !f32("self_attn.q_norm.weight", s, HD)) return false;
    if (!get(b + "attn_k_norm.weight", {HD}, s) || !f32("self_attn.k_norm.weight", s, HD)) return false;
    // the MoE's router and shared expert
    if (!get(b + "ffn_gate_inp.weight", {N, NE}, s) || !bf16("mlp.gate.weight", s, 0, NE, N)) return false;
    if (!get(b + "ffn_gate_inp_shexp.weight", {N}, s) || !bf16("mlp.shared_expert_gate.weight", s, 0, 1, N)) return false;
    const int64_t FS = g.n_ff_shexp;
    if (!get(b + "ffn_gate_shexp.weight", {N, FS}, s) || !q8("mlp.shared_expert.gate_proj.weight", s, 0, FS, 0, N)) return false;
    if (!get(b + "ffn_up_shexp.weight", {N, FS}, s) || !q8("mlp.shared_expert.up_proj.weight", s, 0, FS, 0, N)) return false;
    if (!get(b + "ffn_down_shexp.weight", {FS, N}, s) || !q8("mlp.shared_expert.down_proj.weight", s, 0, N, 0, FS)) return false;

    // the routed experts: [gate rows | up rows | down rows] per expert, in the GGUF's blocks
    Src gate, up, down;
    if (!get(b + "ffn_gate_exps.weight", {N, FF, NE}, gate) || !get(b + "ffn_up_exps.weight", {N, FF, NE}, up) || !get(b + "ffn_down_exps.weight", {FF, N, NE}, down)) return false;
    if (gate.type != up.type) { err = "mtp gguf: ffn_gate_exps and ffn_up_exps have different types"; return false; }
    const size_t gu_bytes = (size_t) FF * gate.row_bytes, dn_bytes = (size_t) N * down.row_bytes, blob = 2 * gu_bytes + dn_bytes;

    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) { err = "mtp gguf: cannot create " + out_dir + ": " + ec.message(); return false; }
    {
        std::ofstream f(fs::path(out_dir) / "experts.bin", std::ios::binary | std::ios::trunc);
        for (int64_t e = 0; e < NE; ++e) {
            f.write((const char*) gate.row(0, e), (std::streamsize) gu_bytes);
            f.write((const char*) up.row(0, e), (std::streamsize) gu_bytes);
            f.write((const char*) down.row(0, e), (std::streamsize) dn_bytes);
        }
        if (!f) { err = "mtp gguf: cannot write experts.bin"; return false; }
    }
    {
        std::ostringstream os;
        os << "format native\ngu_type " << gate.type << "\nd_type " << down.type << "\nn_expert " << NE << "\nn_embd " << N << "\nn_ff " << FF << "\nblob_bytes " << blob << "\n";
        std::ofstream f(fs::path(out_dir) / "experts.txt", std::ios::trunc);
        f << os.str();
        if (!f) { err = "mtp gguf: cannot write experts.txt"; return false; }
    }
    {
        std::ofstream f(fs::path(out_dir) / "dense.bin", std::ios::binary | std::ios::trunc);
        f.write((const char*) w.blob.data(), (std::streamsize) w.blob.size());
        if (!f) { err = "mtp gguf: cannot write dense.bin"; return false; }
        std::ofstream t(fs::path(out_dir) / "dense.txt", std::ios::trunc);
        for (const std::string& l : w.lines) t << l << "\n";
        if (!t) { err = "mtp gguf: cannot write dense.txt"; return false; }
    }
    return true;
}

std::string mtp_rt_cache_dir(const std::string& gguf_path) {
    fs::path root;
    if (const char* e = std::getenv("STRATA_MTP_CACHE"); e && *e) root = e;
    else if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) root = fs::path(x) / "strata";
    else if (const char* h = std::getenv("HOME"); h && *h) root = fs::path(h) / ".cache" / "strata";
    else root = fs::temp_directory_path() / "strata";
    std::error_code ec;
    const uintmax_t size = fs::file_size(gguf_path, ec);
    const auto mtime = fs::last_write_time(gguf_path, ec).time_since_epoch().count();
    uint64_t h = 1469598103934665603ull;                       // FNV-1a over the path, size and mtime
    auto mix = [&](const void* p, size_t n) { for (size_t i = 0; i < n; ++i) { h ^= ((const uint8_t*) p)[i]; h *= 1099511628211ull; } };
    mix(gguf_path.data(), gguf_path.size());
    mix(&size, sizeof size);
    mix(&mtime, sizeof mtime);
    char name[64];
    std::snprintf(name, sizeof name, "mtp-%016llx", (unsigned long long) h);
    return (root / name).string();
}

}  // namespace strata::core
