# Two devices in one process (tools/cudadev test.c): a kernel reaching a peer's memory (`test peer`), and two
# devices' kernels that each wait at system scope for the other's store to its memory (`test gang`), launched
# directly and through captured graphs, which run as one gang launch (stream.h's `runGang`); on two H100s and on an
# H100 with an H200.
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
