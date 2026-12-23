---
title: Silicon calibration & timing
description: Where nvgpu-lean's hardware numbers come from, how microbenchmarks on real GPUs calibrate them, and which kernels are held out to test the result.
---

The simulator's timing rests on hardware numbers with a recorded source, checked against microbenchmarks run on real GPUs.

## Sourced hardware facts (`NV/Arch/`)

Every architectural number in `NV/Arch/` is wrapped as a `Fact` carrying its kind and citation (`docs/sources.md`), and the per-part fact tables (`docs/facts-<key>.md` and `docs/facts-<key>.json`) are generated directly from the Lean definitions by `lake exe facts`.

Sources include NVIDIA architecture whitepapers, tuning guides, datasheets, academic microbenchmarking studies (Ampere, Hopper, Blackwell), and direct microbenchmarks run on physical GPUs in `measurements/<part>/bench/`.

## Microbenchmarks and `lake exe calibrate`

Each file under `measurements/<part>/bench/*.cu` isolates one hardware mechanism: an execution pipe's latency, L1/shared-memory bank throughput, L2 hit latency, DRAM load latency under load, TMA copy throughput, `wgmma`, `tcgen05.mma`, or fence cost.

On a physical GPU:

```sh
measurements/run.sh b200 results
```

To measure on a GPU machine without Lean or `nvcc`, build or fetch a prebuilt calibration archive (`measurements/run.sh --package`):

```sh
tar xzf nvgpu-lean-calibration.tar.gz
PREBUILT=calibration sh calibration/run.sh b200 results
```

`run.sh` records median SM and memory clocks from `nvidia-smi` in the header of each result file. `lake exe calibrate` then compiles each microbenchmark with the pinned `nvcc`, simulates it through `NV/Core/`, computes the exact summary value the host bench printed, and checks agreement within tolerance (default 5%):

```sh
lake exe calibrate --results results --strict
```

## Calibration cases vs held-out kernels

Kernels used to fit the timing model are kept apart from kernels used to test it:

- A **calibration case** is a microbenchmark value used to fit or check a parameter in `NV/Arch/`. Passing calibration proves the simulator reproduces its inputs.
- A **held-out cell** is a real production kernel (for example an attention or grouped GEMM kernel from a training library) timed on silicon and simulated without fitting any parameter to it. Once a parameter is fitted to a kernel, that kernel no longer counts as held out. The `heldout` workflow times such kernels from [Dew](https://dewml.dev) on an emulated B300, on GitHub's CPU runners.

## Performance of the simulator itself

The timing core dispatches SMs across worker threads (`NVGPU_LEAN_WORKERS`) one TPC at a time and retires SM shared-memory accesses without duplicating shared memory inside the request machine (`Flat.deliverShared`, proved equivalent by `NV.Flat.deliverShared_spec`). For long runs where only cycle counts and output values are needed, `NVGPU_LEAN_UNCHECKED=1` (`sim --unchecked`) skips the serial L2 shared-request replay check while producing identical cycles and bytes.
