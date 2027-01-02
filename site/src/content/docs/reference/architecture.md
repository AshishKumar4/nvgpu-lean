---
title: Supported GPUs & repository map
description: Modeled Ampere, Hopper, and Blackwell GPUs, Lake executables, prior-art comparison, and repository directory layout.
---

## Supported NVIDIA GPUs

Hardware parameters come from `NV/Arch/` and are exported by `lake exe facts` to `docs/facts-<key>.md` and `docs/facts-<key>.json`.

| Key | GPU | Target | SMs | L2 | DRAM BW | Clock | Features |
|---|---|---|---|---|---|---|---|
| `b300` | B300 | `sm_103a` | 148 | 126 MB | 6.14 TB/s | 2032 MHz | Blackwell Ultra, `tcgen05`, TMEM, MXFP8/NVFP4 |
| `b200` | B200 | `sm_100a` | 148 | 126 MB | 7.67 TB/s | 1965 MHz | Blackwell, 1-CTA and 2-CTA `tcgen05.mma`, TMEM |
| `rtxpro6000` | RTX PRO 6000 Blackwell Server Edition | `sm_120a` | 188 | 128 MB | 1.60 TB/s | 2377 MHz | Workstation Blackwell, GDDR7, `QMMA` |
| `gh200` | GH200 480 GB | `sm_90a` | 132 | 60 MB | 4.02 TB/s | 1980 MHz | Grace Hopper, HBM3e |
| `h200` | H200 SXM | `sm_90a` | 132 | 60 MB | 4.80 TB/s | 1980 MHz | Hopper, HBM3e |
| `h100` | H100 SXM5 | `sm_90a` | 132 | 50 MB | 3.35 TB/s | 1980 MHz | Hopper, `wgmma`, TMA, clusters, DSMEM |
| `h100-nvl` | H100 NVL 94 GB | `sm_90a` | 132 | 50 MB | 3.94 TB/s | 1785 MHz | Hopper NVL |
| `h100-pcie` | H100 PCIe 80 GB | `sm_90a` | 114 | 50 MB | 2.04 TB/s | 1755 MHz | Hopper PCIe |
| `a100-80` | A100 SXM4 80 GB | `sm_80` | 108 | 40 MB | 2.04 TB/s | 1410 MHz | Ampere, HBM2e |
| `a100-40` | A100 SXM4 40 GB | `sm_80` | 108 | 40 MB | 1.55 TB/s | 1410 MHz | Ampere, `mma.sync`, `cp.async`, `ldmatrix` |

## Lake executables

| Executable | Purpose |
|---|---|
| `lake exe sim` | Compile and run a JSON launch spec functionally or cycle by cycle (`--gpu`, `--races`, `--unwritten`, `--functional`, `--tsim`, `--export`, `--sms`, `--until`, `--clock`, `--unchecked`) |
| `lake exe calibrate` | Replay silicon microbenchmark cases against `NV/Core/` (`--results`, `--gaps`, `--strict`, `--only`) |
| `lake exe replay` | Replay a captured `.nvcap` launch standalone or retime a `.tsim` recording (`--retime PART MHZ`) |
| `lake exe gap` | Compute hardware resource lower bounds (compute, shared memory, L2, DRAM) against simulated cycles |
| `lake exe trace-check` | Replay timed non-blocking SASS warp traces against the blocking Lean semantics (`Trace.kernel_run`) |
| `lake exe sass-ctrl` | Static verification of warpgroup MMA fences, scoreboards, and control codes |
| `lake exe audit` | Verify every theorem in `NV` and `Examples` rests only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`) |
| `lake exe facts` | Regenerate `docs/facts-<key>.md` and `.json` from `NV/Arch/` |
| `lake exe ptx` | Parse and type-check `.ptx` files against PTX ISA 9.4 and target ISA constraints |
| `lake exe litmus` / `litmus-tests` | Run PTX memory-model litmus tests |
| `lake exe ptx-coverage` / `sass-coverage` | Regenerate per-target instruction coverage tables |

## Prior art comparison

| Tool | Execution model | Cycle timing | Live CUDA/JAX/PyTorch driver | Formal guarantees | Target span |
|---|---|---|---|---|---|
| **GPGPU-Sim / Accel-Sim** | Trace-driven C++ replaying NVBit silicon SASS traces | Yes | No | None | Through Hopper |
| **Barra / GPU Ocelot** | Historical functional PTX / Tesla SASS emulators | No | Legacy `libcudart` hooks | None | Pre-Volta |
| **`0x666c6f/cuda-emulator`** | C++ fiber functional emulator | No | Partial | None | GB10-focused |
| **ZLUDA** | PTX/CUDA runtime translator targeting AMD ROCm | No | Drop-in on AMD GPUs | None | AMD targets |
| **Faial / GPUVerify / GKLEE** | Static or symbolic CUDA/OpenCL race verifiers | No | No | Static/symbolic race freedom | Source-level CUDA/OpenCL |
| **Nsight Compute** | Hardware counter profiler | Exact silicon counters | Needs physical target GPU | None | Physical host GPU |
| **`nvgpu-lean`** | Single Lean 4 PTX + SASS spec, `tsim` C++ replay, SASS-to-CUDA lifter | Yes (~7.8% held-out error) | Yes (`libcuda`, NVML, CUPTI, NCCL, up to 16 GPUs) | PTX 9.4 DRF-SC, request-machine soundness, TMA/`wgmma`/`tcgen05` K-loops, trace refinement | Ampere, Hopper, Blackwell (`sm_80` to `sm_120a`) |

## Directory layout

| Path | Content |
|---|---|
| `NV/PTX/` | PTX 9.4 parser, type checker, semantics, interpreter, and PTX memory model (`Memory/`) |
| `NV/SASS/` | `cuobjdump`/`nvdisasm` reader, semantics for `sm_80`, `sm_90a`, `sm_100a`, `sm_120a`, and queries |
| `NV/Num/` | Integer-only IEEE 754, rounding proofs, MUFU, tensor-core, and MXFP8/NVFP4 arithmetic |
| `NV/Machine/`, `NV/Memory/` | Shared ISA effects, memory stores, textures, and operational request machine (`Flat`) |
| `NV/Core/` | Cycle-level microarchitectural timing engine |
| `NV/Arch/` | 10 GPU parameter sets, every value a sourced `Fact` |
| `NV/Formal/` | `Outcomes`, DRF-SC, `Sim.done_outcome`, `Trace.kernel_run`, Hopper and Blackwell tensor-core proofs |
| `Examples/` | Verified kernels (`SplitMergeProgram`, `RingSafety`, `RingProgram`, `JoinBugs`, `ElemAdd`) |
| `Device/`, `tools/cudadev/` | Lean C ABI and drop-in emulated CUDA, NVML, CUPTI, and NCCL driver |
| `tools/tsim/` | C++ cycle-timing replay engine matching `NV.Core.Engine` line for line |
| `tools/lift/` | SASS-to-CUDA-C lifter and accelerated resident-memory host-GPU harness |
| `measurements/`, `Tools/Calibrate.lean` | Silicon microbenchmarks and calibration harness |
| `docs/` | Layer specifications (`formal.md`, `memory-model.md`, `tsim.md`, `speed.md`), coverage tables, and `facts-*.md` |
