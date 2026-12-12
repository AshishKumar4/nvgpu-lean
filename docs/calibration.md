# Calibration

The timing model's parameters are facts about GPUs (`docs/facts-*.md`). Some come from vendor
documentation; most come from measurements on the GPU. Calibration checks the model against those
measurements, one benchmark value at a time.

## What it checks

`measurements/<part>/bench/*.cu` holds the microbenchmarks. Each is a CUDA program: its kernels
time one mechanism (a pipe's latency, an L2 hit, a TMA copy, a warpgroup MMA, a fence), and its host
code prints the values, one `key=value` group per line.

`lake exe calibrate` compiles each bench with the pinned `nvcc` for the part it measures. It runs the
bench's kernels through the engine with that part's parameters, then computes the value the bench's
host code prints from the simulated memory, the same way the host code does. It compares the result
with the value the bench printed on the GPU. A case passes within its tolerance (5% unless the case
says otherwise).

The cases live in `Tools/Calibrate.lean`. Each names the line and key of the results file it
reproduces (`out`, `key`), the bench, the part, and the SM clock the measurement ran at.

## Calibration cases and held-out cells

A **calibration case** is a value a parameter was fitted from or checked against while the model was
built. Passing one shows the model reproduces its own inputs; it does not show the model predicts.

A **held-out cell** is a program never used to fit anything: a production kernel (an attention or GEMM
kernel of a library), timed on the GPU, then simulated with the model as it stands. Its error is what
the model's predictions are worth. Held-out cells are kept apart from the cases in this tool. A
parameter is never fitted to one; once fitted to it, a cell stops counting as held out.

## Generating results on a GPU

```
measurements/run.sh PART DIR      # e.g. measurements/run.sh gh200 results
```

`run.sh` asks `calibrate --manifest` which results files the cases read for `PART`, with the bench
that produces each. It builds every bench with the flags `calibrate` compiles it with and runs it
with no arguments. It writes `DIR/PART/out/FILE` as one metadata line followed by the bench's output.

A GPU machine without Lean or nvcc measures from the calibration package instead: the manifest and
every bench built for its cases' targets, with `run.sh` (`measurements/run.sh --package FILE`; the
`calibration` workflow publishes one for a commit as the release `calibration-<commit>`).

```
tar xzf nvgpu-lean-calibration.tar.gz && PREBUILT=calibration sh calibration/run.sh PART DIR
```

```
# nvgpu-lean results part=gh200 gpu=NVIDIA_GH200_480GB sm_clock_mhz=1830 mem_clock_mhz=2619 driver=... nvcc=13.0 flags=... date=... bench=...
```

The SM and memory clocks are the medians nvidia-smi reported while the bench ran. Clocks matter: the
model counts cycles of the SM clock, and its memory latencies scale with the ratio of the SM clock
to the memory system's. A file the cases read under several benches came from a combined run. It is
listed and not generated.

Results generated this way are new measurements of the machine that ran them. They reproduce no
earlier measurement, and a comparison against them says how the model fits that machine.

## Replaying them

```
lake exe calibrate --results DIR [--gaps FILE] [--only S] [--strict]
```

`--results DIR` reads `DIR/<part>/out/<file>`; the default is `measurements`. Each file is read past
its leading comment lines. When its first line is `run.sh`'s metadata, the file must come from the
case's part. When the case sets an SM clock, the file's clock must be within 2% of it; otherwise the
file is refused. Receipts written before the metadata line existed carry none and are read as the
case's.

A known gap is a case outside its tolerance for a reason recorded with it. `--gaps FILE` names them,
one JSON object a line: `out`, `key`, `reason`, and optionally `ceiling`, the largest error the gap may
reach (default 0.6). A known gap within tolerance fails as stale, and a gap that names no case fails.
Without `--gaps`, every case outside its tolerance fails.

`--only S` checks the cases whose citation contains `S` (or one of its `|`-separated parts).
`--strict` also fails on pending cases, those the engine cannot run yet.

`lake exe calibrate --launch-cost PART NCU.csv` derives the launch cost from `launchcost.cu` profiled
under Nsight Compute.
