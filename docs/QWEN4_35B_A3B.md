# Qwen4-35B-A3B on this branch (`feature/q4-only`)

Qwen4-35B-A3B (Unsloth's GGUFs, architecture `qwen4exp`) is the Flash-Next shape at 2048 hidden, 40 layers, 256 experts (8 used) of 512, plus one in-file MTP block and an
Engram table (`per_layer_token_embd`, the second shard).  Its geometry is `include/strata/core/geometries/qwen4_35b_a3b.hpp`.

What this branch changes against `main` (the engine, the build and the other features are `main`'s):

- `qwen4_35b_a3b` geometry (select it with `-DSTRATA_GEOMETRY=qwen4_35b_a3b`).
- The fused tensors of the new files (`hc_attn_down_inject` / `hc_ffn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) are indexed under the names the older files use, as
  runs of rows of the fused tensor (`GgufModel`, no copy).
- The in-file MTP block (`nextn_predict_layers = 1`, counted in `block_count`) is read after the trunk, with its own tensor table (`nextn.*`, `hc_head_*`, its indexer).
- `qsa_pattn.cu` (opt-in, sm_6x) takes its query heads per KV head from the geometry (8 here, 12 for Flash-Next).
- `--mtp-gguf auto|FILE`: the MTP draft layer from the model's own GGUF (below).

Checked: `qwen4_fused_views_test` (synthetic); `qwen4_fused_views_test --real SHARD1` on a real UD-Q4_K_M (geometry accepted, 1047 tensors checked, shards 1 and 2); the engine builds and
links on AlmaLinux 8 (glibc 2.28, CUDA 12.4, gcc-toolset-12) for sm_61, offline (the vendored ggml).
Not checked: a run on a card (so the drafter itself, its acceptance and the speed), Engram on SSD.

No ggml / llama.cpp in this branch's engine: Strata's own prompt kernels (`strata_pf_own`) and its own CPU expert pool (`src/quant`).  That is the default as long as the tests are off
(`-DSTRATA_BUILD_TESTS=OFF`) and `STRATA_OWN_CPU_QUANT` stays ON; turning either the other way builds the vendored ggml again.  `tools/check_no_ggml.py` checks the binary (below).

Build (Pascal, CUDA 12.4):

    cd engine
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
          -DSTRATA_GEOMETRY=qwen4_35b_a3b -DSTRATA_BUILD_TESTS=OFF -DSTRATA_OWN_CPU_QUANT=ON
    cmake --build build --target strata -j4

Check that the binary holds no ggml / llama.cpp code:

    python3 ../tools/check_no_ggml.py build/strata

## MTP (speculative decoding) from the GGUF

Every Qwen4 GGUF of Unsloth carries the MTP head (block `blk.40`: attention, 256 experts, hyper-connections, `nextn.*`); no separate file is needed.  The drafter
(`MtpDrafter`, the one Flash-Next uses) reads a runtime directory; `--mtp-gguf` makes it from the GGUF the first time and keeps it in a cache directory
(`$STRATA_MTP_CACHE`, else `$XDG_CACHE_HOME/strata`, else `~/.cache/strata`), then loads it like `--mtp DIR`:

    ./strata --native Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --spec 3 --mtp-gguf auto --mtp-draft-vocab terminal/data/draft_vocab_en.bin ...
    ./strata --native <model.gguf> --spec 3 --mtp-gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf ...     # the standalone MTP file, for a GGUF without the head

- `auto` reads the block from the model's own shards; a file path reads a standalone MTP GGUF of the same shape.  It does not take `--mtp DIR` as well.
- The converter (`src/core/mtp_gguf.cpp`, `include/strata/core/mtp_gguf.hpp` has the tensor map) writes the big projections as Q8_0, the hyper-connection and router weights as BF16, the
  norms as the file has them, and the experts as raw GGUF blocks (a Q5_K head: 528 MiB of experts + 65 MiB dense, about 0.6 GB of VRAM).  `mtp_gguf_test` checks it on a synthetic model;
  `mtp_gguf_test --real SHARD1` runs it on a real file.
- The hidden-state norm is applied per stream, as llama.cpp's MTP graph does (`--mtp-hnorm stream`; `--mtp-hnorm pooled` chooses the other).
- A draft only proposes: the verify window decides every token, so a draft layer that guesses worse costs speed, never the text.
- `--mtp-draft-vocab` gives the draft head its token subset (the files in `terminal/data/`); without one the draft head runs over the whole vocabulary.
- Unsloth reports about 1.3x in decode with llama.cpp (acceptance 0.89 at one draft token, 0.68 at two) and depth 2 as the default; the same measure has not been made here.
