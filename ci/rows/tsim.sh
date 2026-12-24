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
fail=0
for case in ${TSIM_CASES:-h100:axpy h100:reduce h100:reduce_grid a100-40:axpy a100-40:reduce b300:axpy b300:reduce b300:reduce_grid}; do
  gpu=${case%%:*}; f=${case#*:}
  dir=/tmp/tsim-runs/$gpu-$f
  rm -rf "$dir"; mkdir -p "$dir"
  t0=$(date +%s%N)
  lake exe sim "examples/specs/$f.json" --gpu "$gpu" > "$dir/lean.txt"
  t1=$(date +%s%N)
  lake exe sim "examples/specs/$f.json" --gpu "$gpu" --tsim "$dir" > /dev/null
  t2=$(date +%s%N)
  if ! /tmp/tsim $(ls -v "$dir"/*.tsim) > "$dir/tsim.txt" 2> "$dir/tsim.err"; then
    echo "tsim $gpu $f: failed: $(cat "$dir/tsim.err")"; fail=1; continue
  fi
  t3=$(date +%s%N)
  echo "tsim $gpu $f: timed engine $(( (t1 - t0) / 1000000 )) ms; recording $(( (t2 - t1) / 1000000 )) ms, tsim $(( (t3 - t2) / 1000000 )) ms"
  norm "$dir/lean.txt" > "$dir/lean.norm"
  norm "$dir/tsim.txt" > "$dir/tsim.norm"
  if diff "$dir/lean.norm" "$dir/tsim.norm" > "$dir/diff.txt"; then echo "tsim $gpu $f: identical"
  else echo "tsim $gpu $f: differs"; cat "$dir/diff.txt"; fail=1; fi
done
if [ -n "$ARMADA_ARTIFACTS" ]; then cp -r /tmp/tsim-runs "$ARMADA_ARTIFACTS/"; fi
exit $fail
