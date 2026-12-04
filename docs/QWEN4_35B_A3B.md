# Qwen4-35B-A3B on this branch (`feature/q4-only`)

Qwen4-35B-A3B (Unsloth's GGUFs, architecture `qwen4exp`) is the Flash-Next shape at 2048 hidden, 40 layers, 256 experts (8 used) of 512, plus one in-file MTP block and an
Engram table (`per_layer_token_embd`, the second shard).  Its geometry is `include/strata/core/geometries/qwen4_35b_a3b.hpp`.

What this branch changes against `main` (the engine, the build and the other features are `main`'s):

- `qwen4_35b_a3b` geometry (select it with `-DSTRATA_GEOMETRY=qwen4_35b_a3b`).
- The fused tensors of the new files (`hc_attn_down_inject` / `hc_ffn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) are indexed under the names the older files use, as
  runs of rows of the fused tensor (`GgufModel`, no copy).
- The in-file MTP block (`nextn_predict_layers = 1`, counted in `block_count`) is read after the trunk, with its own tensor table (`nextn.*`, `hc_head_*`, its indexer).
- `qsa_pattn.cu` (opt-in, sm_6x) takes its query heads per KV head from the geometry (8 here, 12 for Flash-Next).

Checked: `qwen4_fused_views_test` (synthetic); `qwen4_fused_views_test --real SHARD1` on a real UD-Q4_K_M (geometry accepted, 1047 tensors checked, shards 1 and 2); the engine builds and
links on AlmaLinux 8 (glibc 2.28, CUDA 12.4, gcc-toolset-12) for sm_61, offline (the vendored ggml).
Not checked: a run on a card, speculative decoding with the in-file MTP block (not implemented), Engram on SSD.

No ggml / llama.cpp in this branch's engine: Strata's own prompt kernels (`strata_pf_own`) and its own CPU expert pool (`src/quant`).  That is the default as long as the tests are off
(`-DSTRATA_BUILD_TESTS=OFF`) and `STRATA_OWN_CPU_QUANT` stays ON; turning either the other way builds the vendored ggml again.  `tools/check_no_ggml.py` checks the binary (below).

Build (Pascal, CUDA 12.4):

    cd engine
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
          -DSTRATA_GEOMETRY=qwen4_35b_a3b -DSTRATA_BUILD_TESTS=OFF -DSTRATA_OWN_CPU_QUANT=ON
    cmake --build build --target strata -j4

Check that the binary holds no ggml / llama.cpp code:

    python3 ../tools/check_no_ggml.py build/strata
