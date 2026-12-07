// tests/core/experts_used_test.cpp - `--experts-used N` (strata::core::apply_experts_used) on top of the geometry a
// model file declares (geometry_from_gguf), and the q4_lite expert-count shapes (q4_lite, q4_lite_e10, q4_lite_e12).
// Synthetic GGUFs: no model, no GPU.  Build it once per shape (-DSTRATA_GEOMETRY=...): every case holds for each.
//
// Catches: an --experts-used value that is silently ignored, or one the compiled kernels cannot run (the prompt path,
// prefill.cpp, and the verify window, verify.cpp, are compiled at kCompiledGeometry.n_expert_used) being accepted;
// and a q4_lite_e* shape that differs from q4_lite in anything but the experts per token.
#include "gguf_fixture.hpp"
#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using strata::core::ModelGeometry;
using strata::core::kCompiledGeometry;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-experts-used-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

/// The six keys the guard requires, at the compiled shape (a trunk view: no in-file MTP block), with `used` experts
/// per token.
fs::path model_file(const fs::path& dir, int64_t used) {
    using namespace fixture;
    const ModelGeometry& c = kCompiledGeometry;
    const std::string p = "qwen4exp.";
    const fs::path f = dir / ("m" + std::to_string(used) + ".gguf");
    write(f,
          {str("general.architecture", "qwen4exp"), u32(p + "block_count", (uint64_t) c.n_layers),
           u32(p + "embedding_length", (uint64_t) c.n_embd), u32(p + "expert_count", (uint64_t) c.n_expert),
           u32(p + "expert_used_count", (uint64_t) used), u32(p + "attention.head_count", (uint64_t) c.n_head),
           u32(p + "attention.head_count_kv", (uint64_t) c.n_head_kv)},
          {});
    return f;
}

struct Read {
    ModelGeometry g;
    int64_t top_k = 0;
    std::string err;
};
Read read(const fs::path& f) {
    Read r;
    const strata::GgufFile meta(f.string());
    strata::core::geometry_from_gguf(meta, r.g, r.top_k, r.err);
    return r;
}

std::string fmt(const char* f, long long a, long long b = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b);
    return buf;
}

/// The q4_lite expert-count shapes and the experts per token each is compiled for (0: not one of them).
int64_t q4_lite_shape_used(std::string_view name) {
    if (name == "q4_lite") return 8;
    if (name == "q4_lite_e10") return 10;
    if (name == "q4_lite_e12") return 12;
    return 0;
}
}  // namespace

int main() {
    std::printf("experts_used_test (shape %s, %lld experts per token)\n", strata::core::kGeometryName,
                (long long) kCompiledGeometry.n_expert_used);
    TempDir d;
    const int64_t C = kCompiledGeometry.n_expert_used;
    const int64_t file_used = C == 8 ? 10 : 8;   // a file that declares another count than the build's
    {
        Read r = read(model_file(d.path, file_used));
        check(r.err.empty() && r.top_k == file_used && r.g.n_expert_used == file_used,
              fmt("the file's expert_used_count (%lld) is read as the run-time count", file_used));
        const std::string why = strata::core::apply_experts_used(C, r.g, r.top_k);
        check(why.empty() && r.top_k == C && r.g.n_expert_used == C,
              fmt("--experts-used %lld (the compiled count) replaces it in both the geometry and top-k", C) +
                  (why.empty() ? "" : ": " + why));
    }
    {
        Read r = read(model_file(d.path, C));
        const int64_t other = C + 2;
        const std::string why = strata::core::apply_experts_used(other, r.g, r.top_k);
        const std::string want =
            fmt("--experts-used %lld: this engine's kernels are built for %lld experts per token", other, C) +
            " (the prompt path and the verify window run at that count): use a build of a shape compiled for " +
            std::to_string(other);
        check(why == want, "a count the kernels are not compiled for is refused: " + why);
        check(r.top_k == C && r.g.n_expert_used == C, "  and leaves the file's count in place");
    }
    {
        Read r = read(model_file(d.path, C));
        check(strata::core::apply_experts_used(0, r.g, r.top_k) == "--experts-used 0: must be at least 1",
              "--experts-used 0 is refused");
        const int64_t too_many = kCompiledGeometry.n_expert + 1;
        check(strata::core::apply_experts_used(too_many, r.g, r.top_k) ==
                  fmt("--experts-used %lld: the model has %lld experts", too_many, kCompiledGeometry.n_expert),
              fmt("--experts-used %lld (more than the model's experts) is refused", too_many));
        check(r.top_k == C && r.g.n_expert_used == C, "  and neither refusal changes the count");
    }
    if (const int64_t want_used = q4_lite_shape_used(strata::core::kGeometryName)) {
        // q4_lite's own literals (include/strata/core/geometries/q4_lite.hpp): an e* shape is q4_lite with another top-k
        const ModelGeometry& c = kCompiledGeometry;
        check(c.n_expert_used == want_used,
              std::string(strata::core::kGeometryName) + fmt(" routes %lld experts per token", want_used));
        check(c.n_embd == 2048 && c.n_layers == 40 && c.n_head == 16 && c.n_head_kv == 2 && c.ssm_v_heads == 32 &&
                  c.ssm_value_dim == c.ssm_state_size * 32 && c.hc_lr == 256 && c.n_expert == 256 && c.n_ff == 512 &&
                  c.n_ff_shexp == 512 && c.n_mtp_layers == 1,
              "  and every other field is q4_lite's");
    }
    std::printf(g_fail ? "experts_used_test: %d FAILED\n" : "experts_used_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
