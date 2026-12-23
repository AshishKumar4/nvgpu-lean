---
title: Running kernels on CPU
description: Install the pinned CUDA compiler tools, build the Lean 4 simulator, and run Ampere, Hopper, and Blackwell kernels with cycle timing and race checks.
---

This tutorial runs PTX and SASS kernels through the Lean 4 simulator on an ordinary x86-64 Linux CPU, with no GPU and no NVIDIA driver installed.

## 1. Install the pinned CUDA compiler tools

`nvgpu-lean` uses NVIDIA's standalone compiler wheels (`ptxas`, `nvcc`, `cuobjdump`, `nvdisasm`) to turn `.cu` or `.ptx` inputs into target SASS.

```sh
git clone https://github.com/AshishKumar4/nvgpu-lean.git
cd nvgpu-lean
tools/cuda/install.sh ~/cuda
export PATH=~/cuda/bin:$PATH
```

## 2. Build and run your first kernel

Build the `sim` executable with Lake and run `axpy.json` on an A100 model:

```sh
lake build sim
lake exe sim examples/specs/axpy.json --gpu a100-40
```

A launch spec JSON specifies the kernel source (`.cu`, `.ptx`, or `.cubin`), launch geometry (`grid`, `block`, optional `cluster`), memory buffers, kernel arguments, and expected output bytes. `sim` prints:

- active, launch, and drain cycle counts;
- executed instruction and memory-hierarchy counters (L1/shared memory, L2, DRAM);
- warp stall breakdowns by cause;
- byte-level comparison against the expected output file.

## 3. Run a Blackwell `tcgen05` GEMM with safety checks

You can run Blackwell (`sm_100a`) kernels with tensor memory (`tcgen05.mma`) on the same CPU machine and enable dynamic verification checks:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --races --unwritten
```

- `--races` checks for unsynchronized data races across a CTA's threads and asynchronous proxy copies (TMA, `cp.async`, `wgmma`, `tcgen05`).
- `--unwritten` fills allocations with two distinct byte patterns (`0x00` and `0xA5`) and flags any output byte that no kernel or copy ever wrote.
- `--functional` skips cycle-level pipeline simulation when you only want fast functional verification.
- `--sms N` simulates the first `N` streaming multiprocessors while keeping the full memory model intact, useful for checking persistent-kernel scheduling at a fraction of full-chip wall time.

## 4. Inspect lower bounds and stalls

To compare simulated cycles against a target GPU's theoretical resource lower bound (compute, shared memory, L2, DRAM), use `gap`:

```sh
lake build gap
lake exe gap examples/specs/tcgen05_gemm.json --gpu b200
```

For Hopper warpgroup MMA kernels, run static control-code and fence checks directly on compiled SASS:

```sh
lake build sass-ctrl
lake exe sass-ctrl examples/specs/gemm_tma_wgmma.json
```

## Next steps

- Run unmodified JAX or PyTorch programs on emulated GPUs in [Emulated CUDA with JAX & PyTorch](/tutorials/emulated-jax/).
- Read how `NV/Formal/` proves kernel properties in [Proving a GPU kernel in Lean 4](/tutorials/proving-a-kernel/).
