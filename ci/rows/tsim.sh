# tools/tsim, the C++ timing core, replays launches the engine's functional mode recorded
# (`lake exe sim SPEC --tsim DIR`, `NV.Core.Tsim`): it builds without warnings and reads every recording.
lake build sim
c++ -std=c++17 -O2 -Wall -Wextra -Werror -o /tmp/tsim tools/tsim/main.cc
rm -rf /tmp/tsim-runs
for gpu in h100 a100-40 b300; do
  for f in axpy reduce reduce_grid; do
    lake exe sim "examples/specs/$f.json" --gpu "$gpu" --fresh --tsim "/tmp/tsim-runs/$gpu-$f"
    /tmp/tsim /tmp/tsim-runs/$gpu-$f/*.tsim
  done
done
