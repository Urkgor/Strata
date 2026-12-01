#!/bin/sh
# Build Strata's CUDA engine on RHEL / CentOS 7 (docs/RHEL7.md).  Run it from a checkout, on the machine whose card
# will run the model, or in docker/rhel7:
#
#     tools/build_rhel7.sh                      # the card's architecture is read from nvidia-smi
#     tools/build_rhel7.sh --arch 61            # GTX 10 series; "61;75" for several cards
#     tools/build_rhel7.sh --help
#
# What RHEL 7 lacks, and what this does about it:
#   * GCC 4.8.5 (the engine is C++20): Red Hat's devtoolset-11 (or 12 / 10), switched on here when g++ is older than 10.
#   * CMake 2.8 / 3.17: the build needs 3.20 or newer.  Use one you have (--cmake), or Kitware's binary tarball (no root, no
#     pip); pip's cmake is tried only when none is found.
#   * CUDA: NVIDIA's RHEL 7 repository stops at 12.4.  Cards older than RTX 20 (GTX 10, Tesla P100/P40) need CUDA 12.x
#     anyway (CUDA 13 dropped them), so this is the "CUDA 12 engine" of docs/OLDER_GPUS.md.
#   * the prebuilt engines: they ask for glibc 2.35, RHEL 7 has 2.17.  An engine built here asks for nothing above it.
# The result is $BUILD_DIR/strata, or $BUILD_DIR/strata-q36 with --q36-only (and libstrata_kq.so beside it); the last step checks them with
# tools/check_glibc_symbols.sh.
set -eu
ORIG_PWD=$(pwd)
cd "$(dirname "$0")/.."

ARCH=""; CMAKE_ARG=""; CUDA_DIR=""; BUILD_DIR="build-rhel7"; JOBS=""; PORTABLE=""; GGML_DIR=""; GGML_TAG=""; FLOOR="${STRATA_ISA_FLOOR:-}"; TARGETS="strata"; Q36ONLY="1"; ENGINE_BIN="strata"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; cat <<'EOF'

options:
  --arch LIST        CUDA architectures without the dot, ';' or ',' between: 61 (GTX 10), 60 (P100), 70 (V100), 75, 86 ...
                     Default: the cards nvidia-smi lists.  Below 75 the experimental Pascal/Volta build is switched on.
  --cuda-home DIR    the CUDA toolkit (default: $CUDA_HOME, the newest /usr/local/cuda-12.*, /usr/local/cuda, nvcc on PATH)
  --cmake PATH       the cmake to use (default: the first cmake on PATH that is 3.20 or newer; pip is the last resort)
  --build-dir DIR    where to build (default build-rhel7)
  --jobs N           parallel compiles (default: half the CPUs; every compile of the engine can take 2-3 GB of RAM)
  --portable         an AVX2 baseline instead of this CPU's own instruction set: one binary for several machines
  --isa-floor avx|none   a CPU without AVX2 (Sandy/Ivy Bridge: avx; Nehalem/Westmere: none).  Default: read from /proc/cpuinfo
  --ggml DIR         a llama.cpp checkout to take ggml from (default: the commit in third_party/ggml/VERSION.txt, fetched by CMake
                     with git).  The pinned commit, v0.6.0 and v0.8.0 are built and checked; another one works if its
                     ggml-cuda/mmq.cuh has the interface of the pin or of v0.8.0 (probed below, and again by CMake)
  --ggml-tag TAG     fetch llama.cpp at this tag or commit instead of the pinned one, e.g. --ggml-tag v0.8.0 (needs git and network)
  --q36-only         build only strata-q36, the Qwen3.6-35B-A3B engine on its own (the entry `strata` switches to for that model), not the
                     `strata` program (generate.cpp, the other engines).  Run it with "exe": ".../strata-q36" in strata-<model>.json: the
                     server starts it as `strata-q36 --serve ...`, the same arguments
  --no-kq            leave out libstrata_kq.so, the prompt kernels for Unsloth's UD-Q4/Q5/Q6_K_XL files (default: built)
  --no-ggml          build without llama.cpp at all (no --ggml, no download, no libstrata_kq.so): with --q36-only the Qwen3.6 engine on its own
                     code.  What goes: llama.cpp's MMQ prompt kernels and the native (IQ) expert support through ggml-cpu; the FP16 expert
                     path stays.  For a machine with no network, or a llama.cpp this engine is not written for (v1.1.0 and later)
EOF
}
KQ=1; NOGGML=
while [ $# -gt 0 ]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --cuda-home) CUDA_DIR="$2"; shift 2 ;;
    --cmake) CMAKE_ARG="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --portable) PORTABLE=ON; shift ;;
    --isa-floor) FLOOR="$2"; shift 2 ;;
    --ggml) GGML_DIR="$2"; shift 2 ;;
    --ggml-tag) GGML_TAG="$2"; shift 2 ;;
    --no-kq) KQ=0; shift ;;
    --no-ggml) NOGGML=1; KQ=0; shift ;;
    --q36-only) Q36ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "build_rhel7: unknown option $1 (--help lists them)" >&2; exit 2 ;;
  esac
done
# paths given on the command line are relative to where the script was started, not to the checkout it moves to
abs() { case "$1" in ""|/*) printf '%s' "$1" ;; *) printf '%s/%s' "$ORIG_PWD" "$1" ;; esac; }
die() { echo "build_rhel7: $*" >&2; exit 1; }
note() { echo "build_rhel7: $*"; }
# version a >= b ?
ver_ge() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n 1)" = "$2" ]; }

GGML_DIR=$(abs "$GGML_DIR"); CUDA_DIR=$(abs "$CUDA_DIR")
[ -z "$GGML_DIR" ] || [ -z "$GGML_TAG" ] || die "--ggml (a checkout) and --ggml-tag (CMake fetches one) exclude each other"
case "$CMAKE_ARG" in */*) CMAKE_ARG=$(abs "$CMAKE_ARG") ;; esac

# ---- 1. the C++ compiler: C++20 means GCC 10 or newer
gcc_major() { "$1" -dumpversion 2>/dev/null | cut -d. -f1; }
CXX_BIN=${CXX:-g++}
if ! command -v "$CXX_BIN" >/dev/null 2>&1 || [ "$(gcc_major "$CXX_BIN" || echo 0)" -lt 10 ]; then
  for tool in devtoolset gcc-toolset; do   # RHEL 7: devtoolset-N; RHEL 8 / 9: gcc-toolset-N
    for v in 11 12 10 13; do
      if [ -f "/opt/rh/$tool-$v/enable" ]; then
        set +u; . "/opt/rh/$tool-$v/enable"; set -u      # Red Hat's script reads variables that may be unset
        CXX_BIN=g++; note "$tool-$v switched on"; break 2
      fi
    done
  done
fi
command -v "$CXX_BIN" >/dev/null 2>&1 || die "no C++ compiler.  RHEL 7: sudo yum install devtoolset-11-gcc-c++ devtoolset-11-binutils (CentOS 7: after yum install centos-release-scl); RHEL 8: sudo dnf install gcc-toolset-11-gcc-c++ gcc-toolset-11-binutils"
GCC_V=$(gcc_major "$CXX_BIN" || echo 0)
[ "$GCC_V" -ge 10 ] || die "$CXX_BIN is GCC $GCC_V; the engine is C++20 and needs GCC 10 or newer.  RHEL 7: sudo yum install devtoolset-11-gcc-c++ devtoolset-11-binutils (RHEL 8: gcc-toolset-11-gcc-c++), or point CXX at one"
CXX_PATH=$(command -v "$CXX_BIN")
CC_BIN=${CC:-gcc}; command -v "$CC_BIN" >/dev/null 2>&1 || CC_BIN=$(dirname "$CXX_PATH")/gcc
note "C++ compiler: $CXX_PATH (GCC $GCC_V)"

# ---- 2. the CUDA toolkit
NVCC=""
if [ -n "$CUDA_DIR" ]; then NVCC="$CUDA_DIR/bin/nvcc"
elif [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then NVCC="$CUDA_HOME/bin/nvcc"
else
  newest=$(ls -d /usr/local/cuda-12.* 2>/dev/null | sort -V | tail -n 1 || true)
  if [ -n "$newest" ] && [ -x "$newest/bin/nvcc" ]; then NVCC="$newest/bin/nvcc"
  elif [ -x /usr/local/cuda/bin/nvcc ]; then NVCC=/usr/local/cuda/bin/nvcc
  elif command -v nvcc >/dev/null 2>&1; then NVCC=$(command -v nvcc); fi
fi
[ -n "$NVCC" ] && [ -x "$NVCC" ] || die "nvcc not found.  Install NVIDIA's CUDA toolkit for RHEL 7 (12.0 to 12.4: sudo yum install cuda-nvcc-12-4 cuda-cudart-devel-12-4 cuda-driver-devel-12-4 libcublas-devel-12-4 cuda-cccl-12-4 from developer.download.nvidia.com/compute/cuda/repos/rhel7/x86_64) or pass --cuda-home"
CUDA_ROOT=$(cd "$(dirname "$NVCC")/.." && pwd -P)
CUDA_V=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)
[ -n "$CUDA_V" ] || die "could not read the version of $NVCC"
CUDA_MAJOR=${CUDA_V%%.*}
[ "$CUDA_MAJOR" -ge 12 ] || die "CUDA $CUDA_V is too old: the engine is C++20, nvcc takes that from 12.0.  NVIDIA's RHEL 7 repository has 12.0 to 12.4"
note "CUDA toolkit: $CUDA_ROOT (nvcc $CUDA_V)"

# ---- 3. the cards
if [ -z "$ARCH" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .\r' | sort -un | tr '\n' ';' | sed 's/;$//' || true)
  fi
  [ -n "$ARCH" ] || die "no --arch given and nvidia-smi lists no card.  Pass --arch (GTX 1080 Ti and the other GTX 10 cards: 61)"
  note "architectures from nvidia-smi: $ARCH"
fi
ARCH=$(printf '%s' "$ARCH" | tr ',' ';' | tr -d ' ')
case "$ARCH" in *[!0-9\;]*|"") die "--arch wants numbers like 61 or 61;75, not '$ARCH'" ;; esac
LOWEST=$(printf '%s' "$ARCH" | tr ';' '\n' | sort -n | head -n 1)
HIGHEST=$(printf '%s' "$ARCH" | tr ';' '\n' | sort -n | tail -n 1)
SM60=OFF
if [ "$LOWEST" -lt 75 ]; then
  [ "$LOWEST" -ge 60 ] || die "sm_$LOWEST: the engine needs compute capability 6.0 (Pascal) or newer"
  [ "$CUDA_MAJOR" -lt 13 ] || die "sm_$LOWEST needs a CUDA 12 toolkit (CUDA 13 dropped Pascal and Volta); this one is $CUDA_V"
  SM60=ON
  note "sm_$LOWEST is below the supported RTX 20 floor: the experimental Pascal/Volta build (docs/OLDER_GPUS.md)"
fi

# ---- 4. CMake 3.20 or newer (the project says 3.20; it adds nvcc's C++20 flag itself when CMake does not know it), ninja when there is one
CMAKE_MIN=3.20
cmake_ok() { v=$("$1" --version 2>/dev/null | sed -n '1s/.*version //p'); [ -n "$v" ] && ver_ge "$v" "$CMAKE_MIN"; }
CMAKE_BIN=""
if [ -n "$CMAKE_ARG" ]; then
  cmake_ok "$CMAKE_ARG" || die "--cmake $CMAKE_ARG: not a CMake $CMAKE_MIN or newer"
  CMAKE_BIN=$CMAKE_ARG
else
  for c in cmake cmake3 "$HOME/.local/bin/cmake"; do
    if command -v "$c" >/dev/null 2>&1 && cmake_ok "$c"; then CMAKE_BIN=$(command -v "$c"); break; fi
  done
fi
if [ -z "$CMAKE_BIN" ]; then
  PIP_PY=""
  for p in python3 python3.12 python3.11 python3.10 python3.9 python3.8 python3.6; do
    if command -v "$p" >/dev/null 2>&1; then PIP_PY=$p; break; fi
  done
  nocmake="CMake $CMAKE_MIN or newer is needed.  Without pip or root: unpack Kitware's binary (cmake-3.20.2-linux-x86_64.tar.gz from github.com/Kitware/CMake/releases; it asks for glibc 2.17) anywhere and pass --cmake DIR/bin/cmake.  RHEL 7's cmake3 package is 3.17, too old"
  [ -n "$PIP_PY" ] || die "no CMake $CMAKE_MIN or newer found.  $nocmake"
  note "no CMake $CMAKE_MIN or newer: trying pip (--user)"
  # RHEL 7's pip 9 does not know the manylinux2014 wheels CMake is shipped in; pip 21.3 is the last that runs on its Python 3.6
  "$PIP_PY" -m pip install --user --quiet --upgrade pip >/dev/null 2>&1 || true
  "$PIP_PY" -m pip install --user --quiet "cmake>=$CMAKE_MIN" ninja || die "pip could not install CMake.  $nocmake"
  # where pip puts a program: the user base (--user), or the interpreter's own scripts folder when it was installed already
  for d in "$("$PIP_PY" -m site --user-base 2>/dev/null)/bin" "$("$PIP_PY" -c 'import sysconfig; print(sysconfig.get_path("scripts"))' 2>/dev/null)"; do
    if [ -x "$d/cmake" ] && cmake_ok "$d/cmake"; then PATH="$d:$PATH"; export PATH; CMAKE_BIN="$d/cmake"; break; fi
  done
  [ -n "$CMAKE_BIN" ] || die "pip left no CMake $CMAKE_MIN or newer where it could be found.  $nocmake"
fi
GEN="Unix Makefiles"; command -v ninja >/dev/null 2>&1 && GEN=Ninja
note "CMake: $CMAKE_BIN ($("$CMAKE_BIN" --version | sed -n '1s/.*version //p')), generator $GEN"

# ---- 5. the CPU: AVX2 is the engine's floor; older CPUs get the experimental build
if [ -z "$FLOOR" ] && [ -r /proc/cpuinfo ]; then
  flags=$(sed -n 's/^flags[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -n 1)
  case " $flags " in
    *" avx2 "*) FLOOR="" ;;
    *" avx "*) FLOOR=avx ;;
    *" sse4_2 "*) FLOOR=none ;;
    *) die "this CPU has no AVX and no SSE4.2: the engine does not run on it" ;;
  esac
fi
case "$FLOOR" in ""|avx|none) ;; *) die "--isa-floor is avx or none, not '$FLOOR'" ;; esac
[ -z "$FLOOR" ] || note "this CPU has no AVX2: building for the '$FLOOR' floor (experimental, docs/DETAILS.md)"
[ -z "$FLOOR" ] || [ -z "$PORTABLE" ] || die "--portable (AVX2) and --isa-floor exclude each other"

# ---- 6. configure and build
if [ -n "$GGML_DIR" ]; then
  # the CUDA files that call ggml-cuda's mmq.cuh are written against two interfaces of it: the pinned commit's (also v0.6.0's) and
  # v0.8.0's (src/prefill/mmq_compat.cuh); any other stops at "no instance of function template ... mul_mat_q_case
  # matches the argument list".  The interface is read from the source, not guessed from a version.
  PIN=$(awk 'NR == 1 { print $1 }' third_party/ggml/VERSION.txt)
  MMQ_H="$GGML_DIR/ggml/src/ggml-cuda/mmq.cuh"
  [ -f "$GGML_DIR/ggml/CMakeLists.txt" ] || die "--ggml $GGML_DIR: no ggml/CMakeLists.txt there; it takes a llama.cpp checkout"
  if [ -f "$MMQ_H" ]; then
    if grep -q 'ggml_cuda_mm_id_tile_spec \* tile_spec;' "$MMQ_H"; then
      # llama.cpp from late 2026 (v1.1.0): the experts' column ranges became tiles (mmq_args.tile_spec); the MoE kernels here still read expert_bounds
      die "--ggml $GGML_DIR: its ggml-cuda/mmq.cuh takes the experts as tiles (mmq_args.tile_spec, llama.cpp v1.1.0 and later), an interface the prompt kernels (src/prefill/moe_mmq.cu, moe_mmq_tab.cuh) are not written for yet.  Build against the pinned commit $PIN or v0.8.0 instead: drop --ggml (CMake fetches the pinned commit with git) or use --ggml-tag v0.8.0"
    elif grep -q 'int64_t ncols_opt;' "$MMQ_H"; then MMQ_GEN=1
    elif grep -q 'int J_best;' "$MMQ_H"; then MMQ_GEN=2
    else MMQ_GEN=0; fi
    [ "$MMQ_GEN" != 0 ] || [ -n "${STRATA_ALLOW_GGML_MISMATCH:-}" ] || \
      die "--ggml $GGML_DIR: its ggml-cuda/mmq.cuh has neither the interface of the pinned commit $PIN (mmq_args.ncols_opt) nor that of llama.cpp v0.8.0 (mmq_args.J_best); use one of those (git checkout $PIN, or v0.8.0; a tarball: https://github.com/ggml-org/llama.cpp/archive/v0.8.0.tar.gz).  STRATA_ALLOW_GGML_MISMATCH=1 skips this check"
    [ "$MMQ_GEN" = 0 ] || note "llama.cpp in $GGML_DIR: ggml-cuda MMQ interface generation $MMQ_GEN (1: the pinned commit .. v0.6.0, 2: v0.8.0)"
  fi
fi
[ -z "$GGML_TAG" ] || note "llama.cpp will be fetched at $GGML_TAG (default: the pinned commit)"
[ -n "$JOBS" ] || { n=$(nproc 2>/dev/null || echo 4); JOBS=$((n / 2)); [ "$JOBS" -ge 2 ] || JOBS=2; }
set -- -S . -B "$BUILD_DIR" -G "$GEN" -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" "-DCMAKE_CUDA_COMPILER=$NVCC" "-DCUDAToolkit_ROOT=$CUDA_ROOT" \
  "-DCMAKE_C_COMPILER=$(command -v "$CC_BIN")" "-DCMAKE_CXX_COMPILER=$CXX_PATH" "-DCMAKE_CUDA_HOST_COMPILER=$CXX_PATH" \
  "-DSTRATA_EXPERIMENTAL_SM60=$SM60"
[ -z "$PORTABLE" ] || set -- "$@" -DSTRATA_PORTABLE=ON
[ -z "$FLOOR" ] || set -- "$@" "-DSTRATA_ISA_FLOOR=$FLOOR"
[ -z "$NOGGML" ] || { [ -z "$GGML_DIR" ] && [ -z "$GGML_TAG" ] || die "--no-ggml builds without llama.cpp: it excludes --ggml and --ggml-tag"; set -- "$@" -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_MMQ_KQUANTS=OFF; note "no llama.cpp: no MMQ prompt kernels, no native (IQ) experts through ggml-cpu"; }
[ -z "$GGML_DIR" ] || set -- "$@" "-DSTRATA_GGML_DIR=$GGML_DIR"
[ -z "$GGML_TAG" ] || set -- "$@" "-DSTRATA_GGML_TAG=$GGML_TAG"
[ -z "$Q36ONLY" ] || set -- "$@" -DSTRATA_Q36_ONLY=ON    # compile only the sources strata-q36 links (CMakeLists.txt, STRATA_Q36_ONLY)
[ "$KQ" = 1 ] && TARGETS="strata strata_kq"
if [ -n "$Q36ONLY" ]; then
  ENGINE_BIN="strata-q36"; TARGETS="strata-q36"
  [ "$KQ" = 1 ] && TARGETS="strata-q36 strata_kq"
fi
note "configuring $BUILD_DIR (sm_$(printf '%s' "$ARCH" | sed 's/;/, sm_/g'))"
"$CMAKE_BIN" "$@"
note "building $TARGETS with $JOBS jobs (a few minutes for one architecture, 10-30 for several)"
LOG="$BUILD_DIR/build.log"; RCF="$BUILD_DIR/.build-rc"
# A parallel make ends in "Error 2" lines that name no cause.  The whole output goes to a log, and after a failure the build is
# repeated on one job (only what failed is compiled again) so that the first real error is in the log, and shown.
{ "$CMAKE_BIN" --build "$BUILD_DIR" --target $TARGETS -j "$JOBS" && echo 0 > "$RCF" || echo $? > "$RCF"; } 2>&1 | tee "$LOG"
RC=$(cat "$RCF")
if [ "$RC" != 0 ]; then
  note "the build failed (exit $RC): repeating it on one job to find the first error ..."
  "$CMAKE_BIN" --build "$BUILD_DIR" --target $TARGETS -j 1 >> "$LOG" 2>&1 || true
  echo "build_rhel7: the first errors in $LOG:" >&2
  grep -n -B1 -A4 -m6 -E 'error:|fatal error|undefined reference|cannot find -l|nvcc fatal|No such file or directory|ld returned|internal compiler error|Killed|virtual memory exhausted|out of memory|Permission denied' "$LOG" | cut -c1-260 >&2 || true
  if grep -q 'no instance of function template.*mul_mat_q_case' "$LOG"; then
    echo "build_rhel7: that error is a llama.cpp of another version than the engine's ($(awk 'NR == 1 { print $1 }' third_party/ggml/VERSION.txt)): drop --ggml (CMake fetches the right one), or check out that commit in the directory --ggml names" >&2
  fi
  die "the build failed; the lines above are the cause (all of it: $LOG).  'Killed' or 'out of memory': too many jobs for the RAM, use --jobs 1"
fi

# ---- 7. will it run on RHEL 7?
OUT=""
for f in "$BUILD_DIR/$ENGINE_BIN" "$BUILD_DIR/libstrata_kq.so"; do [ -f "$f" ] && OUT="$OUT $f"; done
[ -n "$OUT" ] || die "the build finished without $BUILD_DIR/$ENGINE_BIN"
# the limits are those of the system this was built on: RHEL / CentOS 7 (glibc 2.17, the script's defaults), or RHEL 8 and its clones (2.28)
HOST_GLIBC=$(ldd --version 2>/dev/null | sed -n '1s/.* //p')
LIMITS=""; OS_NAME="RHEL 7"
if [ -n "$HOST_GLIBC" ] && ver_ge "$HOST_GLIBC" 2.28; then
  LIMITS="--max-glibc 2.28 --max-glibcxx 3.4.25 --max-cxxabi 1.3.11"; OS_NAME="RHEL 8"
  note "built on glibc $HOST_GLIBC: the check is against RHEL 8 (glibc 2.28), not RHEL 7"
fi
# shellcheck disable=SC2086
sh tools/check_glibc_symbols.sh $OUT $LIMITS || die "the engine asks for a newer C library than $OS_NAME has (above); build it on $OS_NAME or an older system"
note "done: $BUILD_DIR/$ENGINE_BIN  (CUDA libraries it loads: $CUDA_ROOT/lib64 or targets/x86_64-linux/lib; the NVIDIA driver provides libcuda.so.1)"
note "check: $BUILD_DIR/$ENGINE_BIN --help; the driver needs to be R525 or newer for a CUDA 12 engine"
