# A ptxas-compiled kernel runs end to end and checked on every part, built for each part's target;
# the larger run reports the simulator's speed.
lake build axpy sim && lake exe axpy --gpu all && lake exe axpy 65536 || exit 1
# Without the request machine's checks of shared-memory requests (`--unchecked`), the same run: a CTA
# pair's tcgen05 GEMM, warp-specialized MMAs, TMA multicast across a cluster and distributed shared
# memory, word for word the same report.
w=$(mktemp -d)
for s in tcgen05_pair:b200 tcgen05_ws:b300 tma_multicast:h200 cluster_dsmem:h200; do
  spec=examples/specs/${s%%:*}.json gpu=${s#*:}
  .lake/build/bin/sim "$spec" --gpu "$gpu" > "$w/checked.txt" 2>&1 || { cat "$w/checked.txt"; exit 1; }
  .lake/build/bin/sim "$spec" --gpu "$gpu" --unchecked > "$w/unchecked.txt" 2>&1 || { cat "$w/unchecked.txt"; exit 1; }
  cmp -s "$w/checked.txt" "$w/unchecked.txt" || { echo "$spec on $gpu: --unchecked differs"; diff "$w/checked.txt" "$w/unchecked.txt" | head; exit 1; }
done
echo "unchecked runs: the same"
