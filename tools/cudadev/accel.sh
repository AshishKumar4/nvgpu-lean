# The accelerated mode on this machine's own GPU (NVGPU_LEAN_ACCEL, tools/cudadev/README.md), for a bash
# shell: source it before the bundle's env.sh (which puts the emulated driver and its nvidia-smi first).
#   . nvgpu-lean/accel.sh TOOLS     # TOOLS: where the pinned CUDA compiler tools are, installed there once
#   . nvgpu-lean/env.sh
# It sets NVGPU_LEAN_ACCEL from the GPU's compute capability (sm_80, sm_89, sm_90, ...), the host's
# libcuda's directory for the harness (NVGPU_LEAN_ACCEL_LIBRARY_PATH, and as nvcc's -L), and nvcc from
# TOOLS (tools/cuda/install.sh, which the bundle carries as cuda-install.sh): CUDA 13's, or where the
# host's driver is older than CUDA 13 (nvidia-smi's "CUDA Version", e.g. 12.8 on a 570.x driver, which
# refuses CUDA 13's cubins) CUDA 12.9's, in TOOLS/cuda12. NVGPU_LEAN_ACCEL_CUDA=12 or 13 picks one. A
# machine with no GPU leaves the accelerated mode off and says so.

_nvgpu_tools=${1:?usage: . accel.sh TOOLS}
_nvgpu_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# (A caller under `set -eo pipefail` goes on where no nvidia-smi exists: the CPU-only case below.)
_nvgpu_cc=$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true) | head -1 | tr -d ' .')
if [ -z "$_nvgpu_cc" ]; then
  echo "accel.sh: no GPU here (nvidia-smi answered nothing): the accelerated mode stays off" >&2
else
  _nvgpu_arch=sm_$_nvgpu_cc
  _nvgpu_lib=
  for d in /usr/lib64-nvidia /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu; do
    [ -e "$d/libcuda.so.1" ] && { _nvgpu_lib=$d; break; }
  done
  [ -n "$_nvgpu_lib" ] || _nvgpu_lib=$(dirname "$(ldconfig -p | awk '/libcuda.so.1 /{print $NF; exit}')")
  _nvgpu_cuda=${NVGPU_LEAN_ACCEL_CUDA:-$( (nvidia-smi 2>/dev/null || true) | sed -n 's/.*CUDA Version: *\([0-9]*\)\..*/\1/p' | head -1)}
  if [ -n "$_nvgpu_cuda" ] && [ "$_nvgpu_cuda" -lt 13 ]; then
    _nvgpu_tools=$_nvgpu_tools/cuda12
    [ -x "$_nvgpu_tools/bin/nvcc" ] || sh "$_nvgpu_here/cuda-install.sh" "$_nvgpu_tools" 12 >&2
  else
    [ -x "$_nvgpu_tools/bin/nvcc" ] || sh "$_nvgpu_here/cuda-install.sh" "$_nvgpu_tools" >&2
  fi
  export NVGPU_LEAN_ACCEL=$_nvgpu_arch NVGPU_LEAN_ACCEL_NVCC=$_nvgpu_tools/bin/nvcc \
    NVGPU_LEAN_ACCEL_LIBRARY_PATH=$_nvgpu_lib NVGPU_LEAN_ACCEL_NVCC_FLAGS="-L$_nvgpu_lib"
  echo "accel.sh: lifted kernels run on this GPU as $_nvgpu_arch (libcuda in $_nvgpu_lib)" >&2
fi
unset _nvgpu_tools _nvgpu_here _nvgpu_cc _nvgpu_arch _nvgpu_lib _nvgpu_cuda
