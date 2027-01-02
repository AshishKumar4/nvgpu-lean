---
title: Silicon calibration & timing
description: How nvgpu-lean sources architectural facts, calibrates 60 microbenchmarks against silicon, holds out production kernels, and accelerates cycle timing with tsim.
---

The timing engine (`NV/Core/` and `tools/tsim/`) models SM warp schedulers, scoreboards, register-file banks and reuse caches, L1/shared-memory banks, L2 slices, DRAM channels, TMA ports, `wgmma`, `tcgen05`, and thread-block clusters from sourced architectural facts checked against physical GPUs.

## Sourced hardware facts (`NV/Arch/`)

Every constant in `NV/Arch/` is wrapped in a `Fact` recording:

- **Kind:** `documented` (vendor manual), `published` (peer-reviewed or published microbenchmark study), `measured` (direct `measurements/<part>/bench/` capture), or `inferred` (explicitly marked where no source pins a value).
- **Role:** `engine` (affects single-GPU timing) or `mesh` (affects multi-GPU collective timing).
- **Source:** citation key indexed in `docs/sources.md` (NVIDIA whitepapers, PTX ISA 9.5, tuning guides, Huerta et al. 2025, Jarmusch & Chandrasekaran 2026, Khattak & Mikaitis 2025, and direct hardware captures).

`lake exe facts` regenerates `docs/facts-<key>.md` and `docs/facts-<key>.json` directly from `NV/Arch/`.

## Microbenchmarks and `lake exe calibrate`

Each CUDA program under `measurements/<part>/bench/*.cu` isolates one hardware mechanism: pipe latency, shared-memory bank throughput, L2 hit latency, loaded DRAM bandwidth, TMA copy throughput, `wgmma`, `tcgen05.mma`, or fence latency. `Tools/Calibrate.lean` defines 60 calibration cases across modeled GPUs.

To capture measurements on a physical GPU:

```sh
measurements/run.sh b200 results
```

On a GPU host without Lean or `nvcc`, run from a prebuilt calibration archive (`measurements/run.sh --package`):

```sh
tar xzf nvgpu-lean-calibration.tar.gz
PREBUILT=calibration sh calibration/run.sh b200 results
```

`run.sh` logs median SM and memory clocks from `nvidia-smi` in each output file's header. `lake exe calibrate` compiles each microbenchmark with the pinned `nvcc`, simulates it through `NV/Core/`, computes the summary metric the host program prints, checks that the recorded SM clock is within 2% of the case's clock, and verifies agreement within tolerance (default 5%):

```sh
lake exe calibrate --results results --strict
```

Known gaps are tracked explicitly via `--gaps FILE` (JSONL with reason and error ceiling); a gap that falls back inside tolerance fails as stale so obsolete exceptions cannot accumulate.

## Calibration cases vs held-out kernels

Fitting parameters to microbenchmarks only proves the simulator reproduces its inputs. Model accuracy is measured strictly on **held-out production kernels** (attention, grouped GEMM, norms, convolutions) timed on silicon and simulated without fitting any parameter to them. Once a parameter is fitted to a kernel, that kernel stops counting as held out.

Current held-out cycle error sits around **7.8%**, with ongoing modeling work focused on pushing held-out error below 7% across Blackwell and Hopper kernels.

## Simulator throughput and `tsim`

Pure Lean timing (`NV.Core.Engine`) runs at roughly 3,200 to 6,300 warp instructions/s (40,000 functional) on an 8-core EPYC container because shared-memory accesses allocate per-byte lists and reference counting dominates self time. Two optimizations already cut wall time substantially without changing outputs:

- **Direct SM shared-memory retirement (`NV.Flat.deliverShared`):** retires SM-local shared lanes directly on the SM instead of replaying a duplicate shared-memory copy on the L2 thread, proved equivalent by `NV.Flat.deliverShared_spec` (112 s down to 90 s on a timed 1024^3 H100 `wgmma` GEMM).
- **Word-level UE8M0 block-scaled MMA datapath (`Codec.encodeScaled` + `Datapath.dot`):** cut a 24k-cycle B300 MXFP8 grouped GEMM window from 607 s to 172 s with identical cycles and bytes.

For fast cycle-level timing, `tools/tsim` replays `NV.Core.Engine`'s timing rules in C++ from a recording of the Lean functional run (`lake exe sim SPEC --tsim DIR` or `NVGPU_LEAN_TSIM=.../tsim`):

- **Exact parity:** Lean remains the sole source of instruction semantics and hardware facts; CI checks that `tsim` matches `NV.Core.Engine` line for line across A100, H100, B200, and B300 example kernels.
- **Speed:** roughly 15x faster than pure Lean timing (for example, 42 s on 8 threads vs 661 s in Lean on a 270k-cycle H100 kernel).
- **Parameter sweeps and profiling:** `tsim --set config.NAME=N` or `--set timing.OPCODE.FIELD=N` tests architectural changes in minutes; `TSIM_PROFILE=1` prints per-instruction stall attribution like Nsight Compute; `lake exe replay --retime PART MHZ` retimes one recording at another clock.
- **Limit:** `tsim` replays the functional run's recorded control flow. It handles `mbarrier.try_wait` spin-loop length changes dynamically, but kernels whose control flow branches on atomic return values (such as work-stealing queues or last-CTA reductions) or clock/`%smid` reads follow the recorded path.
