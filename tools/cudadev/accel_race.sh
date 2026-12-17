#!/bin/sh
# accel_race.cu on this machine's GPU in the accelerated mode, resident and checked against the simulator, each
# with a cache of its own (the kernel's first launch builds it): another thread's copies into the page the
# kernel writes, made while the kernel builds, survive, and the kernel's results are right. Run with the
# bundle's env.sh and accel.sh sourced (NVGPU_LEAN_ACCEL set); NVCC the CUDA compiler accel.sh chose.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
${NVCC:-nvcc} -O3 -std=c++17 -arch=sm_80 -o "$work/accel_race" "$(dirname "$0")/accel_race.cu"
for mode in resident checked; do
  set -- env -u NVGPU_LEAN_ACCEL_CHECK
  [ $mode = checked ] && set -- env NVGPU_LEAN_ACCEL_CHECK=doubled
  "$@" NVGPU_LEAN_GPU=a100-80 NVGPU_LEAN_CACHE="$work/cache-$mode" "$work/accel_race" 2> "$work/err-$mode" ||
    { echo "accel_race ($mode) failed:"; tail -5 "$work/err-$mode"; exit 1; }
  ! grep 'differs from the simulator' "$work/err-$mode" || exit 1
done
echo "accel_race: ok"
