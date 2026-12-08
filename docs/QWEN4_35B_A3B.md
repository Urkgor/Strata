# Qwen4-35B-A3B on this branch (`feature/q4-only`)

Qwen4-35B-A3B (Unsloth's GGUFs, architecture `qwen4exp`) is the Flash-Next shape at 2048 hidden, 40 layers, 256 experts (8 used) of 512, plus one in-file MTP block and an
Engram table (`per_layer_token_embd`, the second shard).  Its geometry is `include/strata/core/geometries/q4_lite.hpp` (`main`'s, 0.2.26).

What this branch changes against `main` (the engine, the build and the other features are `main`'s):

- Geometry: `main`'s `q4_lite` (select it with `-DSTRATA_GEOMETRY=q4_lite`); the in-file MTP tail and the QSA/MTP tables are `main`'s.
- The fused tensors of the new files (`hc_attn_down_inject` / `hc_ffn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) are indexed under the names the older files use, as
  runs of rows of the fused tensor (`GgufModel`, no copy).
- `--mtp-gguf auto|FILE`: the MTP draft layer from the model's own GGUF (below).

Checked: `qwen4_fused_views_test` (synthetic); `qwen4_fused_views_test --real SHARD1` on a real UD-Q4_K_M (geometry accepted, 1047 tensors checked, shards 1 and 2); the engine builds and
links on AlmaLinux 8 (glibc 2.28, CUDA 12.4, gcc-toolset-12) for sm_61, offline (the vendored ggml).
Not checked: a run on a card (so the drafter itself, its acceptance and the speed), Engram on SSD.

No ggml / llama.cpp in this branch's engine: Strata's own prompt kernels (`strata_pf_own`) and its own CPU expert pool (`src/quant`).  That is the default as long as the tests are off
(`-DSTRATA_BUILD_TESTS=OFF`) and `STRATA_OWN_CPU_QUANT` stays ON; turning either the other way builds the vendored ggml again.  `tools/check_no_ggml.py` checks the binary (below).

Build (Pascal, CUDA 12.4):

    cd engine
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
          -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF -DSTRATA_OWN_CPU_QUANT=ON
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

## ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-GGUF` (IQ2_S / Q2_K_XL / IQ3_XXS / IQ3_S)

`main` (0.2.29) runs these files itself: the IQ2_XXS / IQ2_XS / IQ2_S down experts and the IQ1_S gate/up kernels are in `iq_kernels.cu`, with parity tests, and `docs/QWEN4_35B.md` section 14 is the
recipe (trunk view `qwen4_split_gguf.py`, `iq_pack.py --compat-bf16`, the uniform expert profile, `--mtp` from `qwen4_mtp_rt.py --gguf`).  This branch had added the same kernels before `main` did;
the merge took `main`'s.  Section 14 lists Q2_K_XL as not checked; its header (read from the card) has IQ1_S in 1 gate/up and 1 down layer, which `main`'s kernels cover.

What this branch still adds for those files:

- the fused tensors are read in place, so `--native` takes the card's GGUF without `qwen4_split_gguf.py` (the experts' pack of `iq_pack.py` is still the way to run them);
- `--mtp-gguf auto` makes the drafter from the file's own `blk.40` (Q4_K here: `mtp_gguf_test --real` on the IQ3_XXS header gives 453 MB of experts + 68 MB dense), without Python.

The n-gram table is the card's second file (`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, 41 GB, one BF16 tensor, or the Q8_0 one, 22 GB); name it as the build's shard 2 with a symbolic link.

## `strata-engine/Qwen4-35B-A3B-Strata` (`.strata` packs: Compact 11.5 GB, Balanced 22.6 GB, Ultra 28.1 GB)

These are not GGUFs: they are read by the separate `strata-q4-lite` program of `main` (`src/q4lite`), not by `strata` above (`--mtp-gguf` and the fused-tensor views are for the GGUF path).  `strata-q4-lite` has Pascal
paths (plain-integer `__dp4a` below sm_61, the GDN chunk kernel's shared-memory limit, no tensor cores needed), and it sizes the routed experts' share of VRAM from what the card has left
(`--vram-reserve`, default 640 MB, 1000 MB with `--mtp`; `--vram-budget GB` to force it), the rest is read from RAM, so a pack larger than 11 GB runs on a 1080 Ti, slower.

Build (checked here, 0.2.29: the objects compile for sm_61 with nvcc 12.4 / gcc 13 and the program links; `check_no_ggml.py` finds nothing in the binary; not run on a card):

    cmake -S engine/src/q4lite -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DQ4LITE_CUDA_ARCH=61
    cmake --build build-q4lite -j

Run (the PLE table is required with every pack; the Q4 one is 11.5 GB, the Q8_0 one 21.8 GB, both read from disk / RAM, none of it in VRAM):

    build-q4lite/strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --info
    build-q4lite/strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --serve --mtp Qwen4-35B-A3B-MTP.strata --spec 2

`--loop N --loop-file Qwen4-35B-A3B-Loop.safetensors` runs the looped core (the card measured a third less speed for about the same quality).  With 32 GB of RAM, Compact + the Q4 table is the
combination that fits; Balanced and Ultra stream most of their experts from RAM and disk.
