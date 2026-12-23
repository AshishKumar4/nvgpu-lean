---
title: Supported GPUs & repository map
description: Complete matrix of modeled NVIDIA GPUs, supported PTX/SASS targets, Lake executables, and directory structure.
---

## Supported NVIDIA GPUs

| Key | GPU | Target | Memory | Highlights |
|---|---|---|---|---|
| `a100-40` | A100 SXM4 40 GB | `sm_80` | HBM2 | `mma.sync`, `cp.async`, `ldmatrix` |
| `a100-80` | A100 SXM4 80 GB | `sm_80` | HBM2e | Higher DRAM bandwidth and capacity |
| `h100` | H100 SXM5 80 GB | `sm_90a` | HBM3 | `wgmma`, TMA, clusters, DSMEM |
| `h100-pcie` | H100 PCIe 80 GB | `sm_90a` | HBM2e | PCIe clocks and SM count |
| `h100-nvl` | H100 NVL 94 GB | `sm_90a` | HBM3 | NVL power/clock profile |
| `h200` | H200 SXM 141 GB | `sm_90a` | HBM3e | Higher HBM bandwidth and capacity |
| `gh200` | GH200 480 GB | `sm_90a` | HBM3e | Grace Hopper GPU parameters |
| `rtxpro6000` | RTX PRO 6000 Blackwell Server Edition | `sm_120a` | GDDR7 | Consumer/workstation Blackwell ISA |
| `b200` | B200 | `sm_100a` | HBM3e | Tensor memory, 1-CTA & 2-CTA `tcgen05.mma`, MXFP8/NVFP4 |
| `b300` | B300 | `sm_103a` | HBM3e | Blackwell Ultra |

## Key Lake executables

| Executable | Purpose |
|---|---|
| `lake exe sim` | Compile and run a JSON launch spec functionally or cycle by cycle (`--gpu`, `--races`, `--unwritten`, `--functional`, `--export`, `--sms`) |
| `lake exe calibrate` | Replay silicon microbenchmarks against the timing engine (`--results`, `--strict`, `--only`) |
| `lake exe replay` | Replay a captured `.nvcap` launch file standalone |
| `lake exe gap` | Compute hardware resource lower bounds and compare against simulated cycles |
| `lake exe facts` | Regenerate `docs/facts-<key>.md` and `.json` from `NV/Arch/` |
| `lake exe sass-ctrl` | Static verification of warpgroup MMA fences and control codes |
| `lake exe audit` | Audit Lean proof declarations |
| `lake exe litmus` | Run PTX memory-model litmus tests |

## Directory layout

| Path | Content |
|---|---|
| `NV/PTX/` | PTX parser, type checker, semantics, interpreter, and PTX memory model (`Memory/`) |
| `NV/SASS/` | SASS reader, semantics for `sm_80`, `sm_90a`, `sm_100a`, `sm_120a`, and queries |
| `NV/Num/` | IEEE 754 formats, rounding, NVIDIA approximate ops, tensor-core and MXFP8/NVFP4 arithmetic |
| `NV/Machine/`, `NV/Memory/` | Shared ISA requests/effects, memory stores, textures, and the request machine |
| `NV/Core/` | Cycle-level microarchitectural timing engine |
| `NV/Arch/` | 10 GPU parameter sets, every value a sourced `Fact` |
| `NV/Formal/` | Outcomes, DRF-SC, simulator soundness, Hopper and Blackwell tensor-core proofs |
| `Examples/` | Verified GPU kernel proofs |
| `Device/`, `tools/cudadev/` | Lean C ABI and emulated CUDA/NVML/CUPTI/NCCL driver |
| `tools/lift/` | SASS-to-CUDA-C lifter and accelerated GPU harness |
| `measurements/` | Silicon microbenchmarks and measurement scripts |
| `docs/` | Layer specifications, coverage tables, and generated `facts-*.md` |
