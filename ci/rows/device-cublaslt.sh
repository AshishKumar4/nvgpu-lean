# cuBLASLt (CUDA 13's wheels) on the emulated CUDA device: tools/cudadev/cublaslt_check.c's heuristics and
# products against the host's in double: float32 and float64 on an H100 and a B200 and TF32 on the H100, which
# must agree; and the routes through TMA kernels not provided (bfloat16 on the H100, TF32 on the B200: README,
# "Not provided"), which must fail as not supported, not modelled or with the tensor map refused, naming why,
# or agree, never give a wrong product.
CUDA="$HOME/cuda" sh tools/cudadev/build.sh > /dev/null
dir=$(pwd)/.lake/build/cudadev
art=${ARMADA_ARTIFACTS:-$dir}
python3 -m venv "$HOME/cublasenv"
"$HOME/cublasenv/bin/pip" install -q "nvidia-cublas==13.10.1.6" "nvidia-cuda-runtime==13.5.37"
sp=$("$HOME/cublasenv/bin/python" -c "import site; print(site.getsitepackages()[0])")
lt=$(find "$sp/nvidia" -name "libcublasLt.so.13" | head -1)
rt=$(find "$sp/nvidia" -name "libcudart.so.13" | head -1)
cc -O1 -o "$dir/cublaslt_check" tools/cudadev/cublaslt_check.c -I"$(dirname "$(find "$sp/nvidia" -name cublasLt.h | head -1)")" \
  -I"$HOME/cuda/include" "$lt" "$rt" -lm \
  -Wl,-rpath,"$(dirname "$lt"):$(dirname "$rt")"
check() { # GPU CASE...: the device's run of the cases, its stderr kept
  gpu=$1; shift
  LD_LIBRARY_PATH="$dir" NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA="$HOME/cuda" NVGPU_LEAN_CACHE="$dir/cache" \
    NVGPU_LEAN_CUOBJDUMP_OLD=$(sh tools/cudadev/cuobjdump.sh 12.8 "$HOME/cuobjdumps") NVGPU_LEAN_CUOBJDUMP_NEW=$(sh tools/cudadev/cuobjdump.sh 13.5 "$HOME/cuobjdumps") \
    NVGPU_LEAN_TRACE=1 "$dir/cublaslt_check" "$@" 2> "$art/cublaslt-$gpu-$1.err"
}
check h100 f32 f64 f64-batch tf32 || { tail -20 "$art/cublaslt-h100-f32.err"; exit 1; }
check b200 f32 f64 f64-batch || { tail -20 "$art/cublaslt-b200-f32.err"; exit 1; }
for route in "h100 bf16" "b200 tf32"; do
  set -- $route
  if check $1 $2; then echo "$1 $2: agrees"; continue; fi
  why=$(grep -o "not supported: [^(]*\|[A-Za-z0-9_.]*: [^:]* is not modelled\|tensor map: [^(]*" "$art/cublaslt-$1-$2.err" | head -1)
  [ -n "$why" ] || { echo "$1 $2 failed otherwise:"; grep -v "^nvgpu-lean: cd \|^nvgpu-lean: rm " "$art/cublaslt-$1-$2.err" | tail -20; exit 1; }
  echo "$1 $2: $why"
done
