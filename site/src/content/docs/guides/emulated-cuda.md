---
title: Emulated CUDA & SASS lifting
description: Internals of tools/cudadev (libcuda, NVML, CUPTI, NCCL) and tools/lift (SASS-to-CUDA-C translation with helper CTAs).
---

`nvgpu-lean` supports two execution bridges above the Lean core: an offline/resident SASS-to-CUDA-C lifter (`tools/lift`) and a drop-in CUDA driver (`tools/cudadev`).

## SASS-to-CUDA-C lifting (`tools/lift`)

When simulating Hopper (`sm_90a`) or Blackwell (`sm_100a`) kernels on a host with an older NVIDIA GPU (such as an L4 or A100), pure CPU simulation is ideal for single launches and race checks, while full framework test suites benefit from native GPU execution.

`tools/lift/lift.py` parses target SASS and emits portable CUDA C representing the exact register state, predicate masks, shared memory, barriers, and tensor-core/TMA semantics of the target architecture:

- Large asynchronous operations (`wgmma`, `tcgen05.mma`, TMA copies, bulk copies) split into independent 16-row output tiles and 4 KB copy chunks.
- Both the issuing warp and helper CTAs scheduled on idle SMs cooperate on those tasks.
- A Blackwell B200 `tcgen05` GEMM runs on an A100 in 0.12 ms (versus 32 ms in one issuing thread), bit-for-bit equal to the Lean simulator.
- Export and cross-check any spec with:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --functional --export out/b200/tcgen05_gemm
sh tools/lift/check.sh out
```

## Emulated CUDA driver (`tools/cudadev`)

`tools/cudadev` links against Lean's `Device` shared library (`Device/Api.lean`, `Device/Cache.lean`) and implements:

- `cuda.c` and `module.h`: contexts, virtual memory, stream-ordered allocations, fat-binary selection (`sm_XYa` exact match), CUDA graphs, managed memory (`managed.h`), and textures/surfaces including BC1 through BC7 and sRGB (`tex.h`).
- `nvml.c` and `smi.c`: `libnvidia-ml.so.1` and `nvidia-smi` reporting the emulated chip's specs.
- `cupti.c`: kernel timing records backed by simulated cycles when `NVGPU_LEAN_TIMED=1`.
- `nccl.c`: multi-GPU collective emulation across meshes up to 16 devices (`NVGPU_LEAN_GPU=b200x8`).
- `accel.h` and `harness.h`: resident host-GPU memory keeping dirty 64 KB pages synced over a 64 MB shared-memory window with pipelined launches.

## Key environment variables

| Variable | Effect |
|---|---|
| `NVGPU_LEAN_GPU` | Target part or mesh (`h100`, `h200`, `a100-80`, `rtxpro6000`, `b200`, `b300`, `b200x8`) |
| `NVGPU_LEAN_TIMED` | `1` for all launches, or comma-separated kernel name substrings |
| `NVGPU_LEAN_ACCEL` | Host GPU SM target (`sm_80`, `sm_89`, `sm_90a`) for lifted execution |
| `NVGPU_LEAN_ACCEL_CHECK` | `1` or substrings: compare accelerated output byte for byte against Lean |
| `NVGPU_LEAN_RACES` | `1` to enable shared/global/async data-race checking |
| `NVGPU_LEAN_FILL` / `NVGPU_LEAN_D2H_LOG` | Whole-program unwritten-output detection across fresh allocations |
| `NVGPU_LEAN_CAPTURE` / `NVGPU_LEAN_CAPTURE_DIR` | Write `.nvcap` files for standalone `lake exe replay` |
| `NVGPU_LEAN_LAUNCH_CACHE` | Content-addressed launch result cache directory |
| `NVGPU_LEAN_SMS` | Simulate only the first `N` SMs while keeping the full memory system |
| `NVGPU_LEAN_TRACE` | `1` logs failing driver calls; `2` logs every driver, graph, and NCCL call |
