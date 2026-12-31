#!/bin/sh
# A relocatable copy of the emulated device for machines without this repository: the driver,
# NVML, NCCL and nvidia-smi (build.sh), the Lean libraries they load, the toolkit's ptxas, cuobjdump
# and nvdisasm (which every cuobjdump runs, from PATH) and the two other cuobjdumps the driver lists cubins with (cuobjdump.sh), jax_mesh.py,
# a capture's replay (bin/nvgpu-lean-replay), the PTX checker's typing of spellings (bin/nvgpu-lean-ptx-ops), tsim (bin/tsim),
# the accelerated mode's lifter (lift/), and env.sh, which points a shell at them:
#   sh tools/cudadev/bundle.sh OUT.tar.gz          # CUDA: the toolkit (default /usr/local/cuda)
#   tar xzf OUT.tar.gz && . nvgpu-lean/env.sh       # NVGPU_LEAN_GPU defaults to h100x2
#   python PROGRAM.py                              # JAX sees the emulated GPUs (python/sitecustomize.py)
# The libraries need the glibc of the machine that built them, or a newer one.
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
cuda=${CUDA:-/usr/local/cuda}
out=$1
[ -n "$out" ] || { echo "usage: sh tools/cudadev/bundle.sh OUT.tar.gz" >&2; exit 2; }
lib=$(CUDA="$cuda" sh "$root/tools/cudadev/build.sh" | tail -1)
[ -f "$lib" ] || { echo "bundle.sh: build.sh built no libcuda.so.1 (CUDA=$cuda)" >&2; exit 1; }
dir=$(dirname "$lib")
stage=$(mktemp -d)
b=$stage/nvgpu-lean
mkdir -p "$b/lib" "$b/bin" "$b/cuda/bin" "$b/python"
cp -L "$dir/libcuda.so.1" "$dir/libnccl.so.2" "$b/lib/"
for v in 13 12; do if [ -f "$dir/libcupti.so.$v" ]; then cp -L "$dir/libcupti.so.$v" "$b/lib/"; fi; done
ln -s libcuda.so.1 "$b/lib/libcuda.so"
if [ -f "$dir/libnvidia-ml.so.1" ]; then
  cp -L "$dir/libnvidia-ml.so.1" "$b/lib/" && ln -s libnvidia-ml.so.1 "$b/lib/libnvidia-ml.so"
  cp "$dir/nvidia-smi" "$b/bin/"
fi
# The Lean libraries the driver links by name (NV, Device, the runtime), and whatever of the Lean
# toolchain's own those load.
cp -L "$root"/.lake/build/lib/lib*NV.so "$root"/.lake/build/lib/lib*Device.so "$b/lib/"
prefix=$(lean --print-prefix)
for f in $(ldd "$b/lib/libcuda.so.1" | awk -v p="$prefix" 'index($3, p) == 1 {print $3}'); do cp -L "$f" "$b/lib/"; done
cp -L "$cuda/bin/ptxas" "$cuda/bin/cuobjdump" "$cuda/bin/nvdisasm" "$b/cuda/bin/"
# A capture's replay (NVGPU_LEAN_CAPTURE, `lake exe replay`), on a machine without this repository.
# The PTX checker's typing of instruction spellings, as JSON (`lake exe ptx-ops`). Each build on its own line: a
# failed one fails the bundle (`set -e` does not stop at a failure inside an `&&` list).
(cd "$root" && lake build replay ptx-ops >&2)
cp "$root/.lake/build/bin/replay" "$b/bin/nvgpu-lean-replay"
cp "$root/.lake/build/bin/ptx-ops" "$b/bin/nvgpu-lean-ptx-ops"
# tools/tsim, the engine's timing in C++ (NVGPU_LEAN_TSIM=$NVGPU_LEAN_HOME/bin/tsim times a timed launch with it).
c++ -std=c++17 -O2 -pthread -o "$b/bin/tsim" "$root/tools/tsim/main.cc"
old=$(sh "$root/tools/cudadev/cuobjdump.sh" 12.8 "$stage/fetch"); new=$(sh "$root/tools/cudadev/cuobjdump.sh" 13.5 "$stage/fetch")
mkdir -p "$b/cuobjdump-12.8" "$b/cuobjdump-13.5"
cp "$old" "$b/cuobjdump-12.8/"; cp "$new" "$b/cuobjdump-13.5/"
cp "$root/tools/cudadev/jax_mesh.py" "$root/tools/cudadev/jax_check.py" \
  "$root/tools/cudadev/emulated_jax.py" "$root/tools/cudadev/sitecustomize.py" "$b/python/"
mkdir -p "$b/python/nvgpu_lean" && cp "$root"/tools/cudadev/nvgpu_lean/*.py "$b/python/nvgpu_lean/"
# The accelerated mode on a host's GPU: its environment (accel.sh) and the pinned CUDA compiler tools'
# installer it runs once.
cp "$root/tools/cudadev/accel.sh" "$b/accel.sh"
cp "$root/tools/cuda/install.sh" "$b/cuda-install.sh"
cat > "$b/env.sh" <<'ENV'
# The emulated device from this directory: `. nvgpu-lean/env.sh` (bash, sh, zsh).
here=$(cd "$(dirname "${BASH_SOURCE:-${ZSH_ARGZERO:-$0}}")" 2>/dev/null && pwd)
[ -f "$here/lib/libcuda.so.1" ] || here=$(pwd)/nvgpu-lean
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$here/bin:$here/cuda/bin:$PATH"
export PYTHONPATH="$here/python${PYTHONPATH:+:$PYTHONPATH}"
export NVGPU_LEAN_GPU="${NVGPU_LEAN_GPU:-h100x2}"
# The host's GPUs as the process starts, kept before a program names its emulated devices in CUDA_VISIBLE_DEVICES: the
# accelerated mode's harness runs on one of these (harness.h's `hostSelect`).
# Set only where the variable is (an empty one allows no GPU, an unset one every GPU).
# The variable itself then goes: the program's devices are the emulated ones, which it would otherwise number by the
# host's list (a host's 3,5 left an emulated h100x2 none to a launcher that reads it).
if [ -z "${NVGPU_LEAN_HOST_DEVICES+x}" ] && [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
  export NVGPU_LEAN_HOST_DEVICES="$CUDA_VISIBLE_DEVICES"
  unset CUDA_VISIBLE_DEVICES
fi
export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1  # JAX checks its CUDA libraries' versions; the bundle's libcupti is no NVIDIA release
# The device's memory is the host's, taken as written: XLA's default of taking most of it at the start
# (and its collectives' pool beside) asks for more than a B200's 180 GB and fails.
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export NVGPU_LEAN_CUDA="$here/cuda"
export NVGPU_LEAN_CUOBJDUMP_OLD="$here/cuobjdump-12.8/cuobjdump"
export NVGPU_LEAN_CUOBJDUMP_NEW="$here/cuobjdump-13.5/cuobjdump"
export NVGPU_LEAN_CACHE="${NVGPU_LEAN_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/nvgpu-lean}"
# The accelerated mode (NVGPU_LEAN_ACCEL=sm_86 and the like, on a machine with a GPU): the lifter is here;
# nvcc is the host's (NVGPU_LEAN_ACCEL_NVCC, NVGPU_LEAN_ACCEL_NVCC_FLAGS), and so is its libcuda
# (NVGPU_LEAN_ACCEL_LIBRARY_PATH).
export NVGPU_LEAN_LIFT="${NVGPU_LEAN_LIFT:-$here/lift}"
ENV
# The accelerated mode's lifter and harness sources (NVGPU_LEAN_ACCEL; NVGPU_LEAN_LIFT names them), with the
# special-function tables generated here, where the repository's NV/Num/MufuTables.lean is.
mkdir -p "$b/lift"
cp "$root/tools/lift/lift.py" "$root/tools/lift/rules.json" "$root/tools/lift/rt.cuh" "$root/tools/lift/main.cu" "$b/lift/"
(cd "$root" && python3 tools/lift/lift.py --tables "$b/lift/mufu_tables.cuh")
git -C "$root" rev-parse HEAD > "$b/VERSION"
rm -rf "$stage/fetch"
tar czf "$out" -C "$stage" nvgpu-lean
rm -rf "$stage"
echo "$out"
