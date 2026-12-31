"""Convoy and turnover of bwilp-like launches from `tsim --clocks` output: python3 convoy.py CLOCKS [BYTES_PER_CTA]
Per launch: each CTA's start (its warps' first clock read) and end (their last), the CTAs' life percentiles, the launch's
read rate over its span (bytes a cycle), and the burstiness of the CTA starts: the coefficient of variation of the
starts counted in 500-cycle bins over the launch's middle 60% (near 0: starts spread evenly; large: convoys)."""
import collections, statistics, sys

per_cta = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
first, last = {}, {}
with open(sys.argv[1]) as f:
    for line in f:
        p = line.split()
        if len(p) < 6 or p[5] != "1": continue
        launch, cta, cyc = int(p[0]), int(p[1]), int(p[4])
        k = (launch, cta)
        if k not in first or cyc < first[k]: first[k] = cyc
        if k not in last or cyc > last[k]: last[k] = cyc
by = collections.defaultdict(list)
for k, s in first.items(): by[k[0]].append((s, last[k]))
pc = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
for launch in sorted(by):
    v = by[launch]
    starts = sorted(s for s, _ in v); lives = sorted(e - s for s, e in v)
    t0, t1 = starts[0], max(e for _, e in v)
    lo, hi = t0 + 0.2 * (t1 - t0), t0 + 0.8 * (t1 - t0)
    bins = collections.Counter(int((s - lo) // 500) for s in starts if lo <= s < hi)
    counts = [bins.get(b, 0) for b in range(int((hi - lo) // 500))]
    cv = statistics.pstdev(counts) / max(statistics.mean(counts), 1e-9) if counts else 0
    print(f"launch {launch} ctas={len(v)} span={t1 - t0} bytes_per_cycle={len(v) * per_cta / max(t1 - t0, 1):.0f} "
          f"life={pc(lives, .1)}/{pc(lives, .5)}/{pc(lives, .9)} start_cv={cv:.2f}")
