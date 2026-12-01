# Gap reports for every part (NV.Arch.parts): axpy compiled by the pinned ptxas for the part's
# target and, where the part has TMA and warpgroup MMA, the GEMM tile kernel from its launch spec,
# each run on the part against its bound with the run checked against the rate invariants; the
# production-size GEMM and attention bounds; the decode-layer floors on the H200; two launch specs
# against the bounds of their own SASS (`gap spec`).
lake build gap || exit 1
out="${CI_ARTIFACTS:-/tmp}/gap.md"
lake exe gap 65536 > "$out"; s=$?
# Any launch spec against its own SASS's bound: a reduction on the H200 and the tcgen05 GEMM on the B200.
lake exe gap --gpu h200 spec examples/specs/reduce.json >> "$out" || s=1
lake exe gap --gpu b200 spec examples/specs/tcgen05_gemm.json >> "$out" || s=1
# A kernel whose threads all skip a costly chain: its bound stays under its run (a bound over the
# fall-through path would not).
lake exe gap --gpu h200 spec examples/specs/skipbranch.json >> "$out" || s=1
cat "$out"
exit $s
