# tools/tsim, the C++ timing core, replays launches the engine's functional mode recorded
# (`lake exe sim SPEC --tsim DIR`, `NV.Core.Tsim`) and must time them as the Lean engine does: its report
# (cycles, instructions, memory traffic, stalls) is the timed `lake exe sim`'s, line for line.
lake build sim
c++ -std=c++17 -O2 -Wall -Wextra -Werror -o /tmp/tsim tools/tsim/main.cc
# The report's lines, the stall list's items in a fixed order (sorted by share, ties in any order).
norm() {
  python3 - "$1" <<'PY'
import re, sys
keep = ("launch ", "  cycles ", "  SMs active ", "  instructions ", "  global ", "  L2 ", "  DRAM ", "  shared ", "  stalls ")
for line in open(sys.argv[1]):
    if not line.startswith(keep): continue
    if line.startswith("  stalls ") and "none" not in line:
        line = "  stalls        " + ", ".join(sorted(line[16:].strip().split(", "))) + "\n"
    sys.stdout.write(line)
PY
}
# Cases that must match; the tracked ones are reported (what tsim does not time as the engine does yet).
# reduce_grid is not replayable: its last CTA to finish (an atomic counter) sums the partials, so which CTA
# does that work depends on timing, and tsim replays the recorded run's path.
must="h100:axpy h100:reduce a100-40:axpy a100-40:reduce b300:axpy b300:reduce"
tracked="h100:gemm_tma_wgmma h100:welford h100:mma_sync h100:control h100:skipbranch h100:barred h100:barwg h100:popc_hist
  h100:special h100:v8 h100:min3 a100-40:welford a100-40:mma_sync a100-40:barred b200:fence_copies b200:tcgen05_gemm
  b300:tcgen05_gemm b300:welford b300:barred h100:cluster_dsmem h100:tma_multicast b200:tcgen05_pair b200:tcgen05_ws
  h100:reduce_grid"
fail=0
for case in ${TSIM_CASES:-$must $tracked}; do
  gpu=${case%%:*}; f=${case#*:}
  dir=/tmp/tsim-runs/$gpu-$f
  rm -rf "$dir"; mkdir -p "$dir"
  t0=$(date +%s%N)
  if ! lake exe sim "examples/specs/$f.json" --gpu "$gpu" > "$dir/lean.txt" 2>&1; then echo "tsim $gpu $f: the engine fails it"; continue; fi
  t1=$(date +%s%N)
  lake exe sim "examples/specs/$f.json" --gpu "$gpu" --tsim "$dir" > /dev/null 2>&1 || { echo "tsim $gpu $f: recording failed"; fail=1; continue; }
  t2=$(date +%s%N)
  required=0; case " $must " in *" $case "*) required=1;; esac
  if ! /tmp/tsim $(ls -v "$dir"/*.tsim) > "$dir/tsim.txt" 2> "$dir/tsim.err"; then
    echo "tsim $gpu $f: failed: $(cat "$dir/tsim.err")"; [ $required = 0 ] || fail=1; continue
  fi
  t3=$(date +%s%N)
  echo "tsim $gpu $f: timed engine $(( (t1 - t0) / 1000000 )) ms; recording $(( (t2 - t1) / 1000000 )) ms, tsim $(( (t3 - t2) / 1000000 )) ms"
  norm "$dir/lean.txt" > "$dir/lean.norm"
  norm "$dir/tsim.txt" > "$dir/tsim.norm"
  if diff "$dir/lean.norm" "$dir/tsim.norm" > "$dir/diff.txt"; then echo "tsim $gpu $f: identical"
  else echo "tsim $gpu $f: differs"; cat "$dir/diff.txt"; [ $required = 0 ] || fail=1; fi
done
if [ -n "$ARMADA_ARTIFACTS" ]; then cp -r /tmp/tsim-runs "$ARMADA_ARTIFACTS/"; fi
exit $fail
