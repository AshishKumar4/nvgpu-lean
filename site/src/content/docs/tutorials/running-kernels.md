---
title: Running kernels on CPU
description: Compile and run Ampere, Hopper, and Blackwell kernels on CPU with dynamic race/hazard detection, dual-fill unwritten checks, hardware lower bounds, and C++ tsim per-instruction stall profiling.
---

`lake exe sim` compiles and runs `.cu`, `.ptx`, and `.cubin` kernels on x86-64 Linux with no physical GPU and no NVIDIA driver installed. One launch spec drives functional execution, dynamic race and unwritten-byte detection, cycle-level stall breakdowns, hardware resource gap analysis, and fast C++ `tsim` profiling.

<!-- ILLUSTRATION: Launch-to-Race-Check and tsim Stall Profile Pipeline - Step-by-step CPU execution flow from .cu/.ptx/.cubin and launch spec JSON through pinned NVIDIA compiler wheels into lake exe sim, branching into --races proxy/hazard detection, dual-fill 0x00/0xA5 --unwritten byte checking, and C++ tsim per-SASS-instruction stall profiling. -->

## 1. Install the pinned CUDA compiler tools

`nvgpu-lean` installs NVIDIA's standalone compiler wheels (`ptxas`, `nvcc`, `cicc`, CUDA headers 13.0.88, CCCL 13.0.85, and `cuobjdump`/`nvdisasm` 13.2.51) with pinned SHA-256 hashes:

```sh
git clone https://github.com/AshishKumar4/nvgpu-lean.git
cd nvgpu-lean
tools/cuda/install.sh ~/cuda
export PATH=~/cuda/bin:$PATH
```

## 2. Build and run a launch spec

Build `sim` with Lake and run `axpy.json` on the A100 model:

```sh
lake build sim
lake exe sim examples/specs/axpy.json --gpu a100-40
```

A launch spec JSON names the source file (`.cu`, `.ptx`, or `.cubin`), entry function, grid/block/cluster geometry, buffers, kernel arguments, and expected output files. For example, `examples/specs/tcgen05_gemm.json`:

```json
{
  "code": "tcgen05_gemm.cu",
  "function": "tcgen05_gemm",
  "grid": [1],
  "block": [128],
  "buffers": [{ "name": "out", "bytes": 32768 }],
  "params": [{ "ordinal": 0, "ptr": "out" }],
  "expect": [{ "buffer": "out", "file": "tcgen05_gemm.expected.bin" }]
}
```

`sim` compiles `.cu` or `.ptx` for the target part's exact ISA (`sm_80`, `sm_90a`, `sm_100a`, `sm_103a`, or `sm_120a`), disassembles the cubin, runs the kernel, and prints:

- active, launch, and drain cycle counts;
- executed instruction counts and L1/shared-memory, L2, and DRAM byte traffic;
- warp stall breakdowns by cause;
- byte-for-byte comparison against every expected output file.

## 3. Dynamic safety checks: `--races` and `--unwritten`

Run a Blackwell (`sm_100a`) `tcgen05.mma` GEMM on CPU with dynamic bug checks enabled:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --races --unwritten
```

How each flag works mechanically:

- **`--races`:** tracks per-address read and write provenance across generic shared/global memory and asynchronous proxy ops (`cp.async`, TMA, `wgmma`, `tcgen05`) against happens-before synchronization. Any conflicting accesses without proxy-preserved ordering (such as a missing `fence.proxy.async` before TMA slot reuse) are reported with the exact PCs and addresses. In timed mode, `--races` also flags **fixed-latency writeback hazards** where a consumer issues before its producer's register writeback cycle has landed.
- **`--unwritten`:** executes the launch twice from identical inputs except that output allocations start filled with `0x00` on pass 1 and `0xA5` on pass 2. Any byte reading back `0x00` on pass 1 and `0xA5` on pass 2 was never written by any thread or copy, catching silent boundary/tail off-by-one bugs that zero-initialized memory masks.
- **`--functional`:** skips cycle-level pipeline simulation for fast functional verification.
- **`--sms N`:** restricts the chip to its first `N` SMs while keeping the full L2/DRAM memory model, letting you debug persistent-kernel multi-tile loops at a fraction of full-chip wall time.
- **`--until CYCLE` / `--clock MHZ` / `--unchecked`:** cut off a long launch at a cycle count, override the SM clock frequency, or skip serial L2 shared-request replay checking (`NV.Flat.deliverShared`) while producing identical cycles and outputs.

## 4. Fast timing and per-instruction stalls with `tsim`

`tools/tsim` replays `NV.Core.Engine`'s exact timing rules in C++ roughly 15x faster while Lean stays the sole source of semantics and architectural constants:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --tsim out/tsim
TSIM_PROFILE=1 tsim out/tsim/*.tsim
```

`tsim` produces cycle, memory, and stall reports line for line identical to `NV.Core.Engine`. `TSIM_PROFILE=1` prints per-SM CTA balance, DRAM channel balance, issue mix, and the **30 SASS instructions where warps waited longest by stall cause** (sampled per stalled cycle, matching Nsight Compute's stall attribution). Add `TSIM_CODE=LO:HI` (hex byte offsets) to inspect the exact SASS instructions, control words, and register footprints inside a hot loop.

## 5. Hardware resource lower bounds, control codes, and trace checks

Compare simulated cycles against the target GPU's exact hardware lower bounds (compute pipes, shared memory, L2 slices, DRAM channels):

```sh
lake build gap
lake exe gap examples/specs/tcgen05_gemm.json --gpu b200
```

Statically verify Hopper warpgroup MMA control codes, scoreboard barriers, and minimum encoded producer-to-consumer distances on compiled SASS:

```sh
lake build sass-ctrl
lake exe sass-ctrl examples/specs/gemm_tma_wgmma.json
```

Replay recorded non-blocking engine traces against the blocking Lean semantics (`Trace.kernel_run`):

```sh
lake build trace-check
lake exe trace-check
```

## Next steps

- Run unmodified CUDA, JAX, and PyTorch programs on emulated GPUs in [Emulated CUDA with JAX & PyTorch](/tutorials/emulated-jax/).
- Verify kernel properties over every PTX memory-model execution in [Proving a GPU kernel in Lean 4](/tutorials/proving-a-kernel/).
