# The accelerated mode's lifter (tools/lift) against the simulator: every example spec's launches
# exported on the H100, A100 and B200 parts, each lifted from the simulator's own parse and the
# lifted kernel compiled by the pinned nvcc for sm_80 and sm_90a (tools/lift/check.sh --objects).
# The exports, lifted, are kept as an artifact (lift-exports.tgz): on a GPU, `check.sh` over them
# runs each launch there and compares it with the simulator's result byte for byte.
set -eu
lake build sim
out=$(mktemp -d)
# The examples each part runs (the examples row's lists), and the special-function sweep.
export_on() { # gpu spec...
  gpu=$1; shift
  for n in "$@"; do lake exe sim "examples/specs/$n.json" --gpu "$gpu" --functional --export "$out/$gpu/$n"; done
}
export_on h100 axpy reduce reduce_grid gemm_tma_wgmma wgmma_kinds cluster_dsmem tma_multicast special rounding mma_sync control welford intminmax bulk_multicast
export_on a100-40 axpy reduce reduce_grid special rounding mma_sync control welford
export_on b200 axpy reduce tcgen05_gemm tcgen05_pair tcgen05_pair128 tcgen05_ws tcgen05_sp tcgen05_kinds special rounding mma_sync control welford intminmax bulk_multicast tma_gather4
sh tools/lift/check.sh --objects --arch sm_80,sm_90a "$out"
# The harness itself, on the emulated H100 (tools/cudadev), over a real export (sim --export: axpy, its
# parameter block past its buffers at the end of the image, padded as the engine stages it): its launch
# runs bit for bit against the simulator's result; the same result declared at another base, and the
# result cut short, are refused as other ranges before anything runs.
CUDA="$HOME/cuda" sh tools/cudadev/build.sh > /dev/null
one=$(mktemp -d)
mkdir -p "$one/h100" && cp -r "$out/h100/axpy" "$one/h100/"
# The harness's object and axpy's cubin (no GPU here), the harness linked by the host compiler against
# the emulated device's libcuda and the CUDA runtime's shared library (the toolkit's, or its wheel's).
sh tools/lift/check.sh --objects --arch sm_90a "$one" > "$one/build.txt" 2>&1 ||
  { tail -5 "$one/build.txt"; cat "$one/compile-harness.txt" 2>/dev/null | head -20; exit 1; }
rt=$(ls "$HOME"/cuda/lib64/libcudart.so* "$HOME"/cuda/lib/libcudart.so* "$HOME"/cuda/targets/*/lib/libcudart.so* 2>/dev/null | head -1)
if [ -z "$rt" ]; then
  python3 -m pip install -q --target "$one/rt" "nvidia-cuda-runtime-cu$("$HOME/cuda/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')" > /dev/null 2>&1 ||
    python3 -m pip install -q --target "$one/rt" nvidia-cuda-runtime > /dev/null 2>&1 || true
  rt=$(find "$one/rt" -name 'libcudart.so*' | head -1)
fi
[ -n "$rt" ] || { echo "no CUDA runtime library"; exit 1; }
c++ -o "$one/lift-run" "$one/lift-run.o" "$rt" -L"$(pwd)/.lake/build/cudadev" -l:libcuda.so.1 \
  -Wl,-rpath,"$(dirname "$rt")" -ldl -lpthread -lrt
d=$(ls -d "$one"/h100/axpy/*/ | head -1)
emu() { LD_LIBRARY_PATH="$(pwd)/.lake/build/cudadev" NVGPU_LEAN_GPU=h100 NVGPU_LEAN_CUDA="$HOME/cuda" \
  NVGPU_LEAN_CACHE="$(pwd)/.lake/build/cudadev/cache" "$one/lift-run" "$d/sm_90a.cubin" "$d" 1; }
awk '$1 == "globalBase" || $1 == "globalSize"' "$d/meta.txt"; cat "$d/final.txt"
emu > "$one/exact.txt" 2>&1 || true
grep -q "BIT-EXACT" "$one/exact.txt" || { echo "lift-run on the emulated H100: axpy not bit-exact"; tail -5 "$one/exact.txt"; exit 1; }
refused() { # what
  if emu > "$one/bad.txt" 2>&1; then echo "lift-run accepted $1"; exit 1; fi
  grep -q "not the same range" "$one/bad.txt" || { echo "lift-run on $1:"; tail -5 "$one/bad.txt"; exit 1; }
}
cp "$d/final.txt" "$d/final.good"
awk '$1 == "finalBase" { print $1, $2 + 4096; next } { print }' "$d/final.good" > "$d/final.txt"
refused "the same-length result at another base"
cp "$d/final.good" "$d/final.txt"
head -c -4 "$d/final.bin" > "$d/final.short" && mv "$d/final.short" "$d/final.bin"
refused "a result 4 bytes short"
echo "lift-run: axpy bit-exact on the emulated H100; another base and a short result refused"
if [ -n "${ARMADA_ARTIFACTS:-}" ]; then
  find "$out" -name '*.o' -delete
  tar czf "$ARMADA_ARTIFACTS/lift-exports.tgz" -C "$out" .
fi
