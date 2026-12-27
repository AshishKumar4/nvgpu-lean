# Two devices in one process (tools/cudadev test.c): a kernel reaching a peer's memory (`test peer`), and two
# devices' kernels that each wait at system scope for the other's store to its memory (`test gang`), launched
# directly and through captured graphs, which run as one gang launch (stream.h's `runGang`); on two H100s and on an
# H100 with an H200; and on four H100s, gangs as the devices a launch reaches make them (`test gangs`): a pair beside
# two idle devices, two pairs at once, a ring of four, directly and through graphs.
lib=$(CUDA="$HOME/cuda" sh tools/cudadev/build.sh | tail -1)
dir=$(dirname "$lib")
cc -O2 -o "$dir/test" tools/cudadev/test.c -pthread -I"$HOME/cuda/include" -L"$dir" -lcuda -Wl,-rpath,"$dir"
for gpu in h100x2 h100,h200; do
  echo "== $gpu"
  LD_LIBRARY_PATH="$dir" NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA="$HOME/cuda" "$dir/test" peer
  LD_LIBRARY_PATH="$dir" NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA="$HOME/cuda" NVGPU_LEAN_VERBOSE=1 timeout 900 "$dir/test" gang \
    2> gang-err.txt || { tail -40 gang-err.txt; exit 1; }
  grep 'a gang of' gang-err.txt | head -3
done
# Its modules listed a function at a time (NVGPU_LEAN_LISTING_WHOLE=0, as a large library's are): a function known from its
# ELF attributes alone still says it may wait on another device, so the pair still runs as one gang.
LD_LIBRARY_PATH="$dir" NVGPU_LEAN_GPU=h100x2 NVGPU_LEAN_CUDA="$HOME/cuda" NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_LISTING_WHOLE=0 \
  timeout 900 "$dir/test" gang 2> gang-lazy-err.txt || { tail -40 gang-lazy-err.txt; exit 1; }
grep 'a gang of' gang-lazy-err.txt | head -3
echo "== h100x4"
LD_LIBRARY_PATH="$dir" NVGPU_LEAN_GPU=h100x4 NVGPU_LEAN_CUDA="$HOME/cuda" NVGPU_LEAN_VERBOSE=1 NVGPU_LEAN_GANG_MS=600000 \
  timeout 1800 "$dir/test" gangs 2> gangs-err.txt || { tail -40 gangs-err.txt; exit 1; }
grep 'a gang of' gangs-err.txt | head -5
