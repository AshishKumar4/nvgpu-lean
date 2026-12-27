#!/bin/sh
# accel_sparse.cu on this machine's GPU in the accelerated mode, an emulated A100 of 80 GB whose program reserves the
# device's size and maps a granule of it: both launches run on the host's GPU (accelerated, not left to the simulator
# for want of room) and their results are right. Run with the bundle's env.sh and accel.sh sourced; NVCC the CUDA
# compiler accel.sh chose (the emulated libcuda, env.sh's first library directory, linked for the driver API).
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
${NVCC:-nvcc} -O3 -std=c++17 -arch=sm_80 -o "$work/accel_sparse" "$(dirname "$0")/accel_sparse.cu" \
  -L"${LD_LIBRARY_PATH%%:*}" -lcuda
NVGPU_LEAN_GPU=a100-80 NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_CACHE="$work/cache" "$work/accel_sparse" > "$work/out" 2> "$work/err" ||
  { echo "accel_sparse failed:"; cat "$work/out"; grep -v '^nvgpu-lean: \(memstat\|res \)' "$work/err" | tail -8; exit 1; }
n=$(grep -c 'launch of .*sum.*(accelerated' "$work/err" || true)
[ "$n" = 2 ] || { echo "accel_sparse: $n of 2 launches accelerated:"; grep 'no room\|launch of\|refused' "$work/err" | tail -6; exit 1; }
cat "$work/out"
