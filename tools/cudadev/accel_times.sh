#!/bin/sh
# accel_times.cu on this machine's GPU in the accelerated mode, timed (tools/cudadev/README.md): its first
# launch simulated, the second (another buffer, the same loop) charged the first's kept cycles, the third
# (a loop sixteen times as long) simulated again and longer. Run with the bundle's env.sh and accel.sh
# sourced (NVGPU_LEAN_ACCEL set); NVCC the CUDA compiler accel.sh chose.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
${NVCC:-nvcc} -O3 -arch=sm_80 -o "$work/accel_times" "$(dirname "$0")/accel_times.cu"
NVGPU_LEAN_GPU=a100-80 NVGPU_LEAN_TIMED=1 NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_CACHE="$work/cache" "$work/accel_times" 2> "$work/err"
grep 'launch of _Z4spinPjj' "$work/err" > "$work/launches" || true
cat "$work/launches"
how() { sed -n "${1}p" "$work/launches" | sed 's/.*device cycles (\([^)]*\)).*/\1/'; }
cycles() { sed -n "${1}p" "$work/launches" | sed 's/.*host wall, \([0-9]*\) device cycles.*/\1/'; }
[ "$(wc -l < "$work/launches")" -eq 3 ] || { echo "accel_times: $(wc -l < "$work/launches") launches, not 3"; tail -20 "$work/err"; exit 1; }
[ "$(how 1)" = simulated ] || { echo "accel_times: the first launch $(how 1)"; exit 1; }
case "$(how 2)" in accelerated,\ cycles\ kept*) ;; *) echo "accel_times: the second launch $(how 2)"; exit 1 ;; esac
[ "$(cycles 2)" -ge "$(cycles 1)" ] || { echo "accel_times: kept $(cycles 2) cycles, below the simulated $(cycles 1)"; exit 1; }
[ "$(how 3)" = simulated ] || { echo "accel_times: the third launch (another loop count) $(how 3)"; exit 1; }
[ "$(cycles 3)" -gt "$(cycles 1)" ] || { echo "accel_times: 1024 loops $(cycles 3) cycles, 64 loops $(cycles 1)"; exit 1; }
echo "accel_times: ok"
