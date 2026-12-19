<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AshishKumar4/nvgpu-lean/main/docs/assets/banner-dark.svg">
  <img src="https://raw.githubusercontent.com/AshishKumar4/nvgpu-lean/main/docs/assets/banner-light.svg" alt="nvgpu-lean" width="960">
</picture>

# nvgpu-lean

Formally verified NVIDIA GPU simulator in Lean 4

[Documentation](https://nvgpu.dewml.dev) · [Tutorials](https://nvgpu.dewml.dev/tutorials/running-kernels/) · [Emulated CUDA](https://nvgpu.dewml.dev/guides/emulated-cuda/) · [Proofs](https://nvgpu.dewml.dev/guides/formal-proofs/) · [Dew](https://dewml.dev) · [Rime](https://rime.dewml.dev)
</div>

`nvgpu-lean` is a formally verified NVIDIA GPU simulator written in Lean 4. It executes PTX and compiled SASS (`sm_80`, `sm_90a`, `sm_100a`, `sm_120a`), models cycle-level microarchitecture calibrated against real silicon, lifts newer GPU instructions to run bit-exact on cheaper NVIDIA GPUs, exposes a drop-in emulated CUDA driver for unmodified CUDA, JAX, and PyTorch programs, and lets you prove kernel correctness against the PTX memory model.

Across 191 Lean files and 1,219 theorems and lemmas, the library contains zero `sorry`, zero extra `axiom`, zero `partial`, and zero `unsafe` definitions (checked on every commit by `scripts/check.sh`).

## Contents

- [What you can do with it](#what-you-can-do-with-it)
- [Supported GPUs](#supported-gpus)
- [Running a kernel on CPU](#running-a-kernel-on-cpu)
- [Running Blackwell and Hopper kernels on a cheaper GPU](#running-blackwell-and-hopper-kernels-on-a-cheaper-gpu)
- [Emulated CUDA device for JAX, PyTorch, and CUDA](#emulated-cuda-device-for-jax-pytorch-and-cuda)
- [Formally verifying kernels](#formally-verifying-kernels)
- [Calibration against silicon](#calibration-against-silicon)
- [Repository layout](#repository-layout)
- [Companion projects](#companion-projects)

## What you can do with it

- **Simulate PTX and SASS with no GPU or driver.** Compile `.cu`, `.ptx`, or `.cubin` inputs using NVIDIA's standalone compiler wheels (`ptxas`, `nvcc`, `cuobjdump`, `nvdisasm`) and run them functionally or cycle by cycle on any x86-64 Linux machine.
- **Inspect cycle-level stalls, hazards, and memory races.** Model warp schedulers, scoreboards, register banks, code caches, L1/shared memory, L2, DRAM, TMA, `wgmma`, `tcgen05`, and thread-block clusters across worker threads. Flag data races (`--races`), unwritten output bytes (`--unwritten`), writeback hazards, and invalid warpgroup MMA control codes (`sass-ctrl`). Compute resource lower bounds and gaps with `lake exe gap`.
- **Accelerate Blackwell and Hopper kernels on an older GPU.** `tools/lift` translates target SASS (`sm_90a` `wgmma` + TMA, `sm_100a` `tcgen05.mma` + tensor memory) into CUDA C and executes it on your local GPU (for example an A100 or L4) bit for bit equal to the Lean simulator.
- **Run unmodified CUDA, JAX, and PyTorch programs on emulated GPUs.** `tools/cudadev` provides a drop-in `libcuda.so.1`, `libnvidia-ml.so.1`, `nvidia-smi`, CUPTI, and NCCL driver. Point `NVGPU_LEAN_GPU` at a single chip (`h100`, `b200`) or a multi-GPU mesh (`b200x8`, up to 16 devices) and run full test suites unchanged.
- **Prove kernel theorems in Lean 4.** Verify outputs and synchronization protocols under every execution permitted by the PTX memory model (DRF-SC and request-machine soundness), including Hopper `wgmma` and Blackwell `tcgen05` K-loops.

## Supported GPUs

Each part lives in `NV/Arch/` where every hardware parameter is a `Fact` recording its kind and source (`docs/facts-<key>.md`, generated directly from code). Measured latencies and throughputs come from the microbenchmarks under `measurements/<part>/bench/` and are replayed by `lake exe calibrate` (`docs/calibration.md`).

| Key | GPU | Target | Notes |
|---|---|---|---|
| `a100-40`, `a100-80` | A100 SXM4 40 / 80 GB | `sm_80` | Ampere (`mma.sync`, `cp.async`) |
| `h100` | H100 SXM5 80 GB | `sm_90a` | Hopper (`wgmma`, TMA, clusters) |
| `h100-pcie` | H100 PCIe 80 GB | `sm_90a` | Hopper PCIe |
| `h100-nvl` | H100 NVL 94 GB | `sm_90a` | Hopper NVL |
| `h200` | H200 SXM 141 GB | `sm_90a` | Hopper HBM3e |
| `gh200` | GH200 480 GB | `sm_90a` | Grace Hopper GPU |
| `rtxpro6000` | RTX PRO 6000 Blackwell Server Edition | `sm_120a` | Consumer/Workstation Blackwell |
| `b200` | B200 | `sm_100a` | Tensor memory, 1-CTA and 2-CTA `tcgen05.mma`, MXFP8/NVFP4 |
| `b300` | B300 | `sm_103a` | Blackwell Ultra |

Instructions whose hardware units a part lacks (such as `wgmma` off `sm_90a`, or TMA and clusters before `sm_90`) are refused cleanly.

## Running a kernel on CPU

Install the pinned CUDA compiler tools (no GPU or driver required) and run a launch spec:

```sh
tools/cuda/install.sh ~/cuda
export PATH=~/cuda/bin:$PATH
lake build sim
lake exe sim examples/specs/axpy.json --gpu a100-40
```

A launch spec JSON names the kernel source (`.cu`, `.ptx`, or `.cubin`), grid and block dimensions, buffers, arguments, and expected outputs. `sim` prints active, launch, and drain cycles, instruction and memory counters, and warp stall causes.

Check a kernel for shared/global/async data races or unwritten output bytes:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --races --unwritten
```

## Running Blackwell and Hopper kernels on a cheaper GPU

When a host NVIDIA GPU is available, the accelerated lifter runs exported launches natively while matching the Lean simulator byte for byte:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --functional --export out/b200/tcgen05_gemm
sh tools/lift/check.sh out
```

`tools/lift/lift.py` lifts each kernel's SASS to CUDA C, compiles it for the host GPU, and verifies global memory against the simulator output. Large async operations (`wgmma`, `tcgen05.mma`, TMA, bulk copies) split into independent 16-row tiles and 4 KB copy chunks executed by the issuing warp plus helper CTAs on idle SMs. A B200 `tcgen05` GEMM runs on an A100 in 0.12 ms (down from 32 ms on a single issuing thread), bit-exact with the simulator. All 33 example launches across H100, A100, and B200 (clusters, distributed shared memory, TMA multicast, `mma.sync` with `ldmatrix`/`stmatrix`, divergent loops, `wgmma` across TF32/FP8/INT8, and `tcgen05.mma` dense, sparse, and tensor-memory variants) match bit for bit on A100 and GH200.

## Emulated CUDA device for JAX, PyTorch, and CUDA

Build the emulated CUDA driver and run unmodified programs against any supported GPU or multi-GPU mesh:

```sh
sh tools/cudadev/build.sh
sh tools/cudadev/check.sh

# Run a CUDA binary on an emulated H100
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 ./my_cuda_program

# Run JAX on an emulated H100 or 8-GPU B200 mesh
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 python tools/cudadev/jax_check.py run out.npz
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=b200x8 python tools/cudadev/jax_mesh.py

# Package a relocatable bundle for machines without Lean or this checkout
sh tools/cudadev/bundle.sh nvgpu-lean.tar.gz
tar xzf nvgpu-lean.tar.gz && . nvgpu-lean/env.sh && python program.py
```

Common runtime controls (see `tools/cudadev/README.md` for the full reference):

- `NVGPU_LEAN_GPU`: target GPU or mesh (`h100`, `b200`, `b300`, `h100,h100`, `b200x8`).
- `NVGPU_LEAN_TIMED=1` (or `NAME1,NAME2`): cycle-level timing for all launches or selected kernel substrings; `cuEventElapsedTime` returns simulated GPU time.
- `NVGPU_LEAN_ACCEL=sm_89`: execute lifted SASS on a local host GPU (such as L4, A100, or GH200) with resident memory and optional `NVGPU_LEAN_ACCEL_CHECK=1` bit-exact verification against the Lean simulator.
- `NVGPU_LEAN_RACES=1`, `NVGPU_LEAN_FILL=0xA5`, `NVGPU_LEAN_D2H_LOG=FILE`: whole-program data-race and unwritten-output verification.
- `NVGPU_LEAN_CAPTURE=NAME`: capture individual launches (`.nvcap`) for standalone `lake exe replay` timing.

## Formally verifying kernels

`Examples/` and `NV/Formal/` prove real GPU synchronization and tensor-core properties over every execution permitted by the PTX memory model:

- `Examples/SplitMergeProgram.lean`: a split-KV merge using an atomic counter (the last split performs the reduction) writes the exact sum of all partials for any split count under every PTX memory-model execution.
- `Examples/RingSafety.lean`: a TMA producer/consumer ring over full and empty mbarriers never faults.
- `Examples/Warps.lean` and `Examples/JoinBugs.lean`: named-barrier protocols, with broken barrier patterns rejected mechanically.
- `NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`) and `NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`): compose TMA 128-byte swizzled shared-memory boxes with Hopper `wgmma` and Blackwell `tcgen05.mma` K-loops, including `tcgen05.commit` (`UTCBAR`) release-arrival ordering.

See `docs/formal.md` and `docs/memory-model.md` for theorem statements, request-machine soundness, and explicit assumptions.

## Calibration against silicon

Every timing parameter is tied to hardware microbenchmarks in `measurements/<part>/bench/*.cu`:

```sh
# Measure microbenchmarks on a physical GPU
measurements/run.sh b200 results

# Replay results through the Lean timing core (default 5% tolerance)
lake exe calibrate --results results --strict
```

Calibration cases and held-out production kernels are kept strictly separate (`docs/calibration.md`): parameters are never fitted to held-out cells.

## Repository layout

| Path | Content |
|---|---|
| `NV/PTX/` | PTX parser, type checker, semantics, interpreter, and PTX memory model (`Memory/`) |
| `NV/SASS/` | SASS disassembler reader, semantics (`sm_80`, `sm_90a`, `sm_100a`, `sm_120a`), and queries |
| `NV/Num/` | IEEE 754 formats, rounding, NVIDIA approximate ops, tensor-core and MXFP8/NVFP4 arithmetic |
| `NV/Machine/`, `NV/Memory/` | Shared ISA effects, memory stores, textures, and the request machine |
| `NV/Core/` | Cycle-level timing engine, pipes, scoreboards, L1/L2/DRAM, TMA, `wgmma`, `tcgen05` |
| `NV/Arch/` | 10 GPU architectures, every hardware constant a sourced `Fact` |
| `NV/Formal/` | Outcomes, DRF-SC, simulator soundness, Hopper and Blackwell tensor-core proofs |
| `Examples/` | Verified GPU kernel proofs |
| `Device/`, `tools/cudadev/` | Lean C ABI and drop-in emulated `libcuda.so.1`, NVML, CUPTI, and NCCL drivers |
| `tools/lift/` | SASS-to-CUDA-C lifter and accelerated GPU test harness |
| `measurements/`, `Tools/Calibrate.lean` | Silicon microbenchmarks and calibration harness |
| `docs/` | Architecture notes, formal spec, coverage tables, and generated `facts-*.md` |

## Companion projects

- [Rime](https://rime.dewml.dev) ([AshishKumar4/rime](https://github.com/AshishKumar4/rime)): Formally verified GPU compiler in Rust and Lean 4; validates its generated Ampere, Hopper, and Blackwell PTX kernels on `nvgpu-lean`.
- [Dew](https://dewml.dev) ([AshishKumar4/dew](https://github.com/AshishKumar4/dew)): JAX/Flax training framework using `nvgpu-lean` for emulated Blackwell and Hopper kernel verification.
