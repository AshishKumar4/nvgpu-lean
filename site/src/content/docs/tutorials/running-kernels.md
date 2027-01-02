---
title: Running kernels on CPU
description: Install the pinned CUDA compiler tools, run Ampere, Hopper, and Blackwell kernels through the Lean 4 simulator, and inspect races, stalls, and C++ tsim profiles.
---

`lake exe sim` runs `.cu`, `.ptx`, and `.cubin` kernels on x86-64 Linux with no physical GPU and no NVIDIA driver installed.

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

`sim` reports:

- active, launch, and drain cycle counts;
- executed instruction counts and L1/shared-memory, L2, and DRAM traffic;
- warp stall breakdowns by cause;
- byte-for-byte comparison against every expected output file.

## 3. Check Blackwell kernels for races and unwritten bytes

Run a Blackwell (`sm_100a`) `tcgen05.mma` GEMM on CPU with dynamic bug checks enabled:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --races --unwritten
```

Common flags on `lake exe sim`:

- `--races`: detects unsynchronized shared-memory, global-memory, and asynchronous proxy races (`cp.async`, TMA, `wgmma`, `tcgen05`), plus fixed-latency register writeback hazards in timed mode.
- `--unwritten`: runs allocations with two distinct fill patterns (`0x00` and `0xA5`) and flags any output byte that no kernel or copy ever wrote.
- `--functional`: skips cycle-level pipeline simulation for fast functional execution.
- `--sms N`: simulates the first `N` streaming multiprocessors while keeping the full memory system, cutting wall time when testing persistent kernels.
- `--until CYCLE`: stops a long timed launch at a cycle cutoff and prints its report up to that point.
- `--clock MHZ`: overrides the target SM clock frequency.
- `--unchecked`: skips serial L2 shared-request replay checking (`NV.Flat.deliverShared`) while producing identical cycles and outputs.

## 4. Fast timing and per-instruction stalls with `tsim`

Pure Lean timing executes around 3,200 to 6,300 warp instructions/s. To time larger launches roughly 15x faster while keeping Lean as the sole semantic and architectural source of truth, record a launch during functional execution and replay timing in C++ with `tools/tsim`:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --tsim out/tsim
TSIM_PROFILE=1 tsim out/tsim/*.tsim
```

`tsim` produces cycle, memory, and stall reports line for line identical to `NV.Core.Engine`. `TSIM_PROFILE=1` prints per-SM CTA balance, DRAM channel balance, issue mix, and the 30 SASS instructions where warps waited longest by stall cause (sampled per stalled cycle, like Nsight Compute).

## 5. Inspect lower bounds, control codes, and trace refinement

Compare simulated cycles against hardware compute, shared-memory, L2, and DRAM lower bounds:

```sh
lake build gap
lake exe gap examples/specs/tcgen05_gemm.json --gpu b200
```

Statically check Hopper warpgroup MMA control codes, scoreboards, and fence spacing on compiled SASS:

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
