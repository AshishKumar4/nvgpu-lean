---
title: Silicon calibration & timing
description: Exact integer-only IEEE 754 and per-generation tensor-core rounding in NV/Num/, sourced NV/Arch/ facts, 60-case microbenchmark calibration vs held-out kernels, and C++ tsim timing.
---

Reliable GPU simulation depends on two orthogonal foundations: **bit-exact numerics** (reproducing IEEE 754, special functions, and generation-specific tensor-core accumulation windows with zero host floating point) and **calibrated cycle timing** (fitting architectural parameters strictly to isolated microbenchmarks and measuring accuracy strictly on held-out production kernels).

## Integer-only IEEE 754 and tensor-core numerics (`NV/Num/`)

Standard x86-64 floating point cannot reproduce NVIDIA tensor-core outputs:

- Tensor cores accumulate narrow dot products ($a_0 b_0 + \dots + a_{K-1} b_{K-1} + c$) in a **fused internal alignment window** whose exact width, subnormal flush, and truncation rules differ between Ampere (`sm_80`), Hopper (`sm_90a`), and Blackwell (`sm_100a`/`sm_103a`).
- Narrow and block-scaled formats (`E4M3`, `E5M2`, `E2M3`, `E3M2`, `E2M1`, `UE8M0`, `UE4M3`, `UE5M3`) do not exist natively on CPUs, and PTX special-function units (`MUFU`: `rcp`, `sqrt`, `rsqrt`, `lg2`, `ex2`, `sin`, `cos`) use fixed-point hardware lookup tables rather than `libm`.

`NV/Num/` represents every floating-point operand as its raw bit pattern (`Nat`) and computes every operation in **exact integer arithmetic followed by a single rounding step**:

1. **Exact decoding (`NV/Num/Format.lean`):** unpacks sign, biased exponent, and significand (handling implicit leading bit and subnormals) across all 13 formats (`f64` down to `e2m1` and `ue8m0`). Powers of two come from a proved table (`pow2`) rather than GMP `Nat.pow`.
2. **Exact accumulation (`NV/Num/Tensor.lean`):** selects the exact published `Datapath` (`Ampere`, `Hopper`, `Blackwell`) from the target SM version (`NV.PTX.Sem.Matrix.model`):
   - **FP16/BF16 -> FP32, FP16 -> FP16, TF32 -> FP32:** bit-accurate against Khattak & Mikaitis (2025) across `sm_80`, `sm_90a`, and `sm_100a`.
   - **Hopper FP8 `wgmma`:** bit-accurate `Hopper.f8f32` datapath; `mma.sync` with FP8 lowers to two chained FP16 MMAs over alternate K pairs plus `FADD` of C (`Matrix.loweredF8`).
   - **Blackwell FP8/FP6/FP4 and block-scaled `tcgen05.mma`:** aligns FP8, FP6, FP4, and `mxf8f6f4` scaled elements into a single 25-bit internal window with truncation (`Blackwell.f8f32`), and `mxf4`/`mxf4nvf4` in their wider scaled windows (`NV.Num.Scaled`).
   - **Fast word-level block-scaled path:** UE8M0 scale factors are exact powers of two, so `Codec.encodeScaled` shifts each element's exponent field once and sums the whole block through allocation-free machine-word loops (`Datapath.dot`), cutting a 24k-cycle B300 MXFP8 grouped GEMM simulation from 607 s to 172 s with identical cycles and bytes.
3. **Single rounding step (`NV/Num/Round.lean`, `NV/Num/Theorems.lean`):** collapses discarded low bits into one sticky bit (`shift_sticky`) and applies IEEE rounding (`rn`, `rna`, `rz`, `rm`, `rp`, or stochastic `.rs`) plus `.ftz`, `.sat`, `.relu`, or `.satfinite` overflow rules. Kernel-checked theorems prove nearest-even optimality (`Format.round_rn_nearest`) and lossless round-trips (`cvt_round_trip`) across all bit encodings.

<!-- ILLUSTRATION: Integer-Only IEEE 754 and Tensor-Core Accumulation Datapath - Bit-level flow showing FP16/BF16/FP8/MXFP4/NVFP4 inputs decoded to exact integers, shifted by UE8M0 block scales into generation-specific alignment windows (Ampere vs Hopper vs Blackwell 25-bit window), sticky-bit folded, and rounded once with zero host floating point. -->

## Sourced hardware facts (`NV/Arch/`)

Every microarchitectural parameter in `NV/Arch/` is wrapped in a typed `Fact` recording three metadata fields:

- **Kind:** `documented` (vendor manual), `published` (microbenchmark paper), `measured` (direct `measurements/<part>/bench/` capture), or `inferred` (explicitly tagged where no source pins the constant).
- **Role:** `engine` (affects single-GPU timing) or `mesh` (affects multi-GPU collective timing).
- **Source:** citation key indexed in `docs/sources.md` (NVIDIA whitepapers, PTX ISA 9.5, tuning guides, Huerta et al. 2025, Jarmusch & Chandrasekaran 2026, Khattak & Mikaitis 2025, and direct hardware captures).

`lake exe facts` regenerates `docs/facts-<key>.md` and `docs/facts-<key>.json` directly from `NV/Arch/`.

## Microbenchmarks and `lake exe calibrate`

Each CUDA program under `measurements/<part>/bench/*.cu` isolates a single hardware mechanism: execution pipe latency and issue interval, shared-memory bank throughput, L2 hit latency (near vs far slice), loaded DRAM bandwidth and latency, TMA copy throughput, `wgmma`, `tcgen05.mma`, or fence/barrier latency. `Tools/Calibrate.lean` checks 60 calibration cases across modeled GPUs.

Capture results on a physical GPU (or from a prebuilt archive built with `measurements/run.sh --package` when Lean/`nvcc` are absent):

```sh
measurements/run.sh b200 results
# or from a prebuilt calibration archive:
tar xzf nvgpu-lean-calibration.tar.gz
PREBUILT=calibration sh calibration/run.sh b200 results
```

`run.sh` logs median SM and memory clocks from `nvidia-smi` in each output file's header. Because the engine counts SM cycles and scales memory latencies by the ratio of SM clock to memory clock, `lake exe calibrate` refuses any receipt whose recorded SM clock deviates by more than **2%** from the case's clock, simulates each bench through `NV/Core/`, computes the exact summary statistic printed by the host program, and checks agreement within tolerance (default **5%**):

```sh
lake exe calibrate --results results --strict
```

Known gaps are listed explicitly via `--gaps FILE` (JSONL carrying `out`, `key`, `reason`, and error `ceiling`); any gap that falls back inside tolerance fails as **stale** so obsolete exceptions cannot hide regressions.

## Calibration cases vs held-out kernels

Passing calibration only proves the simulator reproduces its own inputs. Real predictive accuracy is evaluated strictly on **held-out production kernels** (attention, grouped GEMM, norms, convolutions) timed on silicon and simulated without fitting any parameter to them. Once any parameter is fitted to a kernel, that kernel stops counting as held out.

Current held-out cycle error is about **7.8%**.

<!-- ILLUSTRATION: Silicon Microbenchmark Calibration vs Held-Out Kernel Evaluation - Two-track workflow showing 60 isolated microbenchmarks (pipe latency, bank throughput, L2/DRAM, TMA, wgmma, tcgen05) fitting NV/Arch/ Fact tables within 5% tolerance and 2% SM clock match, strictly separated from held-out production kernels measuring real generalization error (~7.8%). -->

## Simulator throughput and `tsim` parameter sweeps

Pure Lean timing (`NV.Core.Engine`) runs at roughly 3,200 to 6,300 warp instructions/s (40,000 functional) on an 8-core EPYC container because per-byte list allocations dominate self time. Direct SM shared-memory retirement (`NV.Flat.deliverShared`, proved equivalent by `NV.Flat.deliverShared_spec`) cut a timed $1024^3$ H100 `wgmma` GEMM from 112 s to 90 s.

For fast cycle timing and architectural exploration, `tools/tsim` replays `NV.Core.Engine`'s exact timing rules in C++ from a recording of the Lean functional run (`lake exe sim SPEC --tsim DIR` or `NVGPU_LEAN_TSIM=.../tsim`):

- **Exact parity and ~15x speedup:** CI checks that `tsim` matches `NV.Core.Engine` line for line across A100, H100, B200, and B300 kernels (42 s on 8 threads vs 661 s in Lean on a 270k-cycle H100 kernel).
- **What-if sweeps in minutes:** `tsim --set config.NAME=N` or `--set timing.OPCODE.FIELD=N` overrides any architectural parameter or opcode latency/interval on an existing recording without rebuilding Lean; `lake exe replay --retime PART MHZ` retimes one recording at another clock; `tsim --clocks FILE` dumps every `%clock64` read by CTA, warp, and instruction so self-timed microbenchmarks can be swept in minutes.
- **Per-instruction stall profiling:** `TSIM_PROFILE=1` reports SM CTA balance, DRAM channel balance, issue mix, and the 30 SASS instructions where warps waited longest by stall cause (sampled per stalled cycle like Nsight Compute).
- **Control-flow boundary:** `tsim` dynamically retimes `mbarrier.try_wait` spin loops, while kernels whose branches depend on atomic return values (such as work-stealing queues or last-CTA reductions) or clock/`%smid` reads follow their recorded path.
