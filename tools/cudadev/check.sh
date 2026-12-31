#!/bin/sh
# Build the emulated device and run its checks on each part: the driver API (test.c), NVML, and
# the runtime API through cudart, which registers each program's fat binary with the driver and
# loads libcuda.so.1 from LD_LIBRARY_PATH (vectorAdd, and runtime.cu: symbols, streams, graphs,
# clusters). Each program checks its own results and exits nonzero on a wrong one.
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
cuda=${CUDA:-/usr/local/cuda}
lib=$(sh "$root/tools/cudadev/build.sh" | tail -1) || exit 1
[ -f "$lib" ] || { echo "build failed"; exit 1; }
dir=$(dirname "$lib")
# Every program loads the emulated driver: a caller's LD_LIBRARY_PATH is searched before a
# program's run path, and a Colab VM's names the machine's own driver.
export LD_LIBRARY_PATH="$dir"
cc -O2 -o "$dir/test" "$root/tools/cudadev/test.c" -pthread -I"$cuda/include" -L"$dir" -lcuda -Wl,-rpath,"$dir"
cc -O2 -o "$dir/nccl_xproc" "$root/tools/cudadev/nccl_xproc.c" -I"$cuda/include" -L"$dir" -lcuda -l:libnccl.so.2 \
  -Wl,-rpath,"$dir"
nvmlh=$(ls "$cuda"/include/nvml.h "$cuda"/targets/*/include/nvml.h /usr/include/nvml.h 2>/dev/null | head -1)
if [ -f "$dir/libnvidia-ml.so.1" ]; then
  cc -O2 -o "$dir/nvmltest" "$root/tools/cudadev/nvmltest.c" -I"$(dirname "$nvmlh")" -L"$dir" -lnvidia-ml -ldl \
    -Wl,-rpath,"$dir"
fi
# The runtime's library: the toolkit's, or its wheel's (NVIDIA's pip package of libcudart).
rt=$(ls "$cuda"/lib64/libcudart.so* "$cuda"/lib/libcudart.so* "$cuda"/targets/*/lib/libcudart.so* 2>/dev/null | head -1)
if [ -z "$rt" ]; then
  major=$("$cuda/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
  python3 -m pip install -q --target "$dir/rt" "nvidia-cuda-runtime-cu$major" >/dev/null 2>&1 || \
    python3 -m pip install -q --target "$dir/rt" "nvidia-cuda-runtime" >/dev/null 2>&1 || true
  rt=$(find "$dir/rt" -name 'libcudart.so*' 2>/dev/null | head -1)
fi
[ -n "$rt" ] || { echo "no CUDA runtime library"; exit 1; }
# Each runtime program for each part's target: compiled by nvcc, linked by the host compiler
# against the runtime's library.
for t in sm_90a sm_80 sm_100a sm_120a; do
  for p in vectoradd runtime; do
    "$cuda/bin/nvcc" -O2 -arch=$t -c -o "$dir/$p-$t.o" "$root/tools/cudadev/$p.cu"
    c++ -o "$dir/$p-$t" "$dir/$p-$t.o" "$rt" -Wl,-rpath,"$(dirname "$rt")" -ldl -lpthread
  done
done
# One module cache for the checks, fresh: every module is prepared from its image here.
export NVGPU_LEAN_CACHE="$dir/cache"
rm -rf "$NVGPU_LEAN_CACHE"
# A process whose context failed (`test failure` leaves its device failed and exits 0 when its checks hold): with
# NVGPU_LEAN_EXIT_STATUS=70 it exits 70; without, 0, as with CUDA.
st=0; NVGPU_LEAN_GPU=h200 NVGPU_LEAN_CUDA=$cuda NVGPU_LEAN_EXIT_STATUS=70 "$dir/test" failure > "$dir/exit-status.txt" 2>&1 || st=$?
[ "$st" = 70 ] && grep -q 'NVGPU_LEAN_EXIT_STATUS is set: exiting with status 70' "$dir/exit-status.txt" ||
  { echo "NVGPU_LEAN_EXIT_STATUS=70: test failure exited $st"; tail -5 "$dir/exit-status.txt"; exit 1; }
# A fault nothing waited for (`test fault-unwaited` exits 0 right after the launch): the exit waits for the work, finds
# the failure and exits 70.
st=0; NVGPU_LEAN_GPU=h200 NVGPU_LEAN_CUDA=$cuda NVGPU_LEAN_EXIT_STATUS=70 "$dir/test" fault-unwaited > "$dir/exit-unwaited.txt" 2>&1 || st=$?
[ "$st" = 70 ] || { echo "NVGPU_LEAN_EXIT_STATUS=70: test fault-unwaited exited $st"; tail -5 "$dir/exit-unwaited.txt"; exit 1; }
for gpu in h200 a100-80 b200 rtxpro6000; do
  for mode in "" graph legacy failure texture managed; do
    NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA=$cuda "$dir/test" $mode
  done
  if [ -x "$dir/nvmltest" ]; then
    NVGPU_LEAN_GPU=$gpu "$dir/nvmltest"
    NVGPU_LEAN_GPU=$gpu "$dir/nvidia-smi" --query-gpu=name,memory.total,compute_cap --format=csv,noheader
  fi
  t=$(case $gpu in a100*) echo sm_80 ;; b200) echo sm_100a ;; rtx*) echo sm_120a ;; *) echo sm_90a ;; esac)
  for p in vectoradd runtime; do
    NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA=$cuda "$dir/$p-$t"
  done
done
# NCCL across processes (nccl.c's `Shared`): two processes, a rank each, every collective and send/receive checked,
# the clique's directory removed after.
x=$(mktemp -d)
NVGPU_LEAN_GPU=h200 NVGPU_LEAN_CUDA=$cuda NVGPU_LEAN_NCCL_DIR="$x" timeout 600 "$dir/nccl_xproc"
rmdir "$x"
# The unwritten check (README, NVGPU_LEAN_FILL): unwritten.cu run twice, fresh memory 0 and 0xA5,
# its copies back logged: its first buffer's last 56 words (bytes 800 to 1024), and only they, found.
"$cuda/bin/nvcc" -O2 -arch=sm_90a -c -o "$dir/unwritten.o" "$root/tools/cudadev/unwritten.cu"
c++ -o "$dir/unwritten" "$dir/unwritten.o" "$rt" -Wl,-rpath,"$(dirname "$rt")" -ldl -lpthread
for fill in 0 0xA5; do
  rm -f "$dir/d2h-$fill"
  NVGPU_LEAN_GPU=h200 NVGPU_LEAN_CUDA=$cuda NVGPU_LEAN_FILL=$fill \
    NVGPU_LEAN_D2H_LOG="$dir/d2h-$fill" "$dir/unwritten"
done
if python3 "$root/tools/cudadev/unwritten.py" "$dir/d2h-0" "$dir/d2h-0xA5" > "$dir/unwritten.txt"; then
  echo "the unwritten check found nothing in unwritten.cu"; exit 1
fi
grep -q "^unwritten: copy 0, 1024 bytes from .*: 224 bytes at \[800, 1024)$" "$dir/unwritten.txt" &&
  ! grep -q "^unwritten: copy 1" "$dir/unwritten.txt" || { cat "$dir/unwritten.txt"; exit 1; }
# A mesh: a kernel reaching a peer's memory, on two of one part and on two different parts.
for gpu in h100x2 h100,h200; do
  NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA=$cuda "$dir/test" peer
  # Two devices' kernels that wait on each other run as one gang launch (stream.h's `runGang`); serialized, they
  # would wait forever.
  NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA=$cuda timeout 900 "$dir/test" gang
done
# Family-specific PTX is forward compatible inside its family, never into another family.
# The -arch shorthand also emits generic compute_100 PTX, which validly runs on sm_120.
# Request only compute_100f so this program tests the family restriction itself.
"$cuda/bin/nvcc" -O2 -fatbin --generate-code=arch=compute_100f,code=compute_100f \
  -o "$dir/family.fatbin" "$root/tools/cudadev/vectoradd.cu"
NVGPU_LEAN_GPU=b200 NVGPU_LEAN_CUDA=$cuda "$dir/test" family-ok "$dir/family.fatbin"
NVGPU_LEAN_GPU=rtxpro6000 NVGPU_LEAN_CUDA=$cuda "$dir/test" family-refused "$dir/family.fatbin"
# The stall report: a stream held 6 s by a host function, another's event wait behind it; with a 2 s limit the report
# names the host function running and the wait at the other stream's head.
stall=$(NVGPU_LEAN_GPU=h200 NVGPU_LEAN_CUDA=$cuda NVGPU_LEAN_STALL_SECONDS=2 "$dir/test" stall 2>&1)
echo "$stall" | grep -q "no stream operation has finished" &&
  echo "$stall" | grep -q "runs (.*) host function" && echo "$stall" | grep -q "at its head.*event wait for recording 1" ||
  { echo "the stall report: $stall"; exit 1; }
# What a TMA copy does to 4-byte floats under each float tensor-map type: the emulated H200 and B200 print what an
# H100 and a B200 printed (measurements/*/out/tmaconv.txt; TF32 maps' loads round to TF32).
for t in "sm_90a h200 h100-sxm5" "sm_100a b200 b200"; do
  set -- $t
  "$cuda/bin/nvcc" -O2 -arch=$1 -c -o "$dir/tmaconv-$1.o" "$root/measurements/h200/bench/tmaconv.cu"
  c++ -o "$dir/tmaconv-$1" "$dir/tmaconv-$1.o" "$rt" -L"$dir" -lcuda -Wl,-rpath,"$dir" -Wl,-rpath,"$(dirname "$rt")" -ldl -lpthread
  NVGPU_LEAN_GPU=$2 NVGPU_LEAN_CUDA=$cuda "$dir/tmaconv-$1" > "$dir/tmaconv-$2.txt"
  diff "$root/measurements/$3/out/tmaconv.txt" "$dir/tmaconv-$2.txt"
done
# sm_103a's K=96 NVFP4 MMA with absolute leading-dimension descriptors (Rime's emitter, GemmNeon's fixtures):
# each fixture's output against its references (measurements/b300/k96/k96check.c).
cc -O2 -o "$dir/k96check" "$root/measurements/b300/k96/k96check.c" -I"$cuda/include" -L"$dir" -lcuda -lm -Wl,-rpath,"$dir"
k96="$root/measurements/b300/k96"
NVGPU_LEAN_GPU=b300 NVGPU_LEAN_CUDA=$cuda "$dir/k96check" "$k96/1cta_128x128x768" 128 128 768 148 1 226304 128 128
NVGPU_LEAN_GPU=b300 NVGPU_LEAN_CUDA=$cuda "$dir/k96check" "$k96/1cta_128x128x1024_tail64" 128 128 1024 148 1 226304 128 128
# The pair's kernel reaches its peer only after a cluster barrier (Rime's rc.18 emitter, 0037b7cb9): its PTX,
# patched so, assembled here by the pinned ptxas.
mkdir -p "$dir/k96-2cta" && cp "$k96/2cta_256x256x768"/*.bin "$dir/k96-2cta/"
"$cuda/bin/ptxas" -arch=sm_103a "$k96/2cta_256x256x768/kernel.ptx" -o "$dir/k96-2cta/kernel.cubin"
NVGPU_LEAN_GPU=b300 NVGPU_LEAN_CUDA=$cuda "$dir/k96check" "$dir/k96-2cta" 256 256 768 148 2 199680 256 256
# A program built for another architecture than the part's has no kernel for it: refused as the
# driver refuses it.
if NVGPU_LEAN_GPU=a100-80 NVGPU_LEAN_CUDA=$cuda "$dir/vectoradd-sm_90a" 2>/dev/null; then
  echo "an sm_90a program ran on an sm_80 part"; exit 1
fi
# A capture (NVGPU_LEAN_CAPTURE): the program right with its kernel captured, and the capture replayed alone
# (`lake exe replay`) taking the cycles the timed program's launch took (its one launch, on a fresh machine).
mkdir -p "$dir/capture" && rm -f "$dir/capture"/*.nvcap
NVGPU_LEAN_GPU=b200 NVGPU_LEAN_CUDA=$cuda NVGPU_LEAN_CAPTURE=vectorAdd NVGPU_LEAN_CAPTURE_DIR="$dir/capture" \
  "$dir/vectoradd-sm_100a" > /dev/null
timed=$(NVGPU_LEAN_GPU=b200 NVGPU_LEAN_CUDA=$cuda NVGPU_LEAN_TIMED=1 NVGPU_LEAN_VERBOSE=1 "$dir/vectoradd-sm_100a" 2>&1 |
  sed -n 's/.*launch of .*vectorAdd.* \([0-9]*\) device cycles (simulated)$/\1/p')
replayed=$(cd "$root" && lake exe replay "$dir"/capture/0-*vectorAdd*.nvcap | sed -n 's/.*: \([0-9]*\) device cycles, .*/\1/p')
[ -n "$timed" ] && [ "$timed" = "$replayed" ] || { echo "capture: replayed $replayed cycles, timed $timed"; exit 1; }
echo "device checks: ok"
