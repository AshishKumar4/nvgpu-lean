---
title: Emulated CUDA & SASS lifting
description: Internals of tools/lift (SASS-to-CUDA-C translation with helper CTAs) and tools/cudadev (drop-in libcuda.so.1, NVML, CUPTI, NCCL, and multi-GPU meshes).
---

Two runtime layers sit on top of the Lean specification: `tools/lift` compiles target SASS into portable CUDA C for fast bit-exact execution on an older host GPU, and `tools/cudadev` implements a drop-in CUDA, NVML, CUPTI, and NCCL driver stack.

## SASS-to-CUDA-C lifting (`tools/lift`)

Running single launches and race checks on CPU is straightforward, but running a full framework test suite of Hopper (`sm_90a`) or Blackwell (`sm_100a`/`sm_103a`) kernels on CPU is slow. `tools/lift/lift.py` parses disassembled target SASS and emits portable CUDA C preserving the target architecture's registers, predicates, uniform datapath, shared memory, convergence barriers, TMA transfers, `wgmma`, and `tcgen05.mma` + tensor memory semantics.

How lifted execution stays fast and bit-exact:

- Large asynchronous operations (`wgmma`, `tcgen05.mma`, TMA loads/stores, bulk copies) decompose into independent 16-row output tiles and 4 KB copy chunks executed cooperatively by the issuing warp and helper CTAs scheduled on idle SMs (`NVGPU_LEAN_ACCEL_HELPERS`).
- On an A100, a lifted B200 `tcgen05` GEMM runs in 0.12 ms (down from 32 ms on a single issuing thread) while matching the Lean simulator byte for byte.
- All 33 example launches across A100, H100, and B200 match bit for bit on physical A100 and GH200 GPUs.
- Export and cross-check any launch spec with:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --functional --export out/b200/tcgen05_gemm
sh tools/lift/check.sh out
```

## Emulated CUDA driver (`tools/cudadev`)

`tools/cudadev` links against Lean's `Device` C ABI (`Device/Api.lean`, `Device/Cache.lean`) and exposes the standard shared-library entry points:

- **`cuda.c`, `module.h`, `stream.h`, `graph.h`:** contexts, virtual memory reservations, stream-ordered allocations, fat-binary image selection (`sm_XYa` exact architecture match, else newest compatible PTX JITed by `ptxas`), lazy per-function disassembly for cubins above `NVGPU_LEAN_LISTING_WHOLE` (default 4 MB; avoids spending minutes disassembling multi-hundred-MB library cubins like NCCL), multi-stream queues, CUDA graphs (including conditional nodes and stream capture), managed/mapped host memory (`managed.h`), and textures/surfaces including BC1 through BC7 and sRGB (`tex.h`).
- **`accel.h` and `harness.h`:** resident host-GPU memory syncing only dirty 64 KB pages over a fixed 64 MB shared-memory window with pipelined launches. By default, kernels compile at `-O0` first for fast cold test startup and recompile with `-O3` in the background once launched `NVGPU_LEAN_ACCEL_TIER` times (default 8).
- **`nvml.c` and `smi.c`:** `libnvidia-ml.so.1` and `nvidia-smi` backed by shared state in `/dev/shm/nvgpu-lean-$UID`.
- **`cupti.c`:** exports NVIDIA's versioned CUPTI symbols (`libcupti.so.12` and `.13`) for callback and activity records so `jax.profiler` and PyTorch's profiler record simulated kernel times and external correlation IDs.
- **`nccl.c` and multi-GPU meshes:** `NVGPU_LEAN_GPU=b200x8` creates up to 16 emulated devices in one process with peer access (`cuDeviceCanAccessPeer`). Kernels that perform system-scope peer polling automatically synchronize into a gang launch (`Device.launchGang`) so mutually waiting ranks make progress together. Emulated `libnccl.so.2` performs deterministic rank-ordered collectives and advances each rank's virtual clock using a link model (`LinkParams`) fitted to NVLink/PCIe bandwidths.

### Validation against physical silicon

On the framework smoke suites (`tools/cudadev/jax_check.py` and `torch_check.py`), the emulated H100 matches a physical GH200 and the emulated A100 matches an A100 SXM4 40 GB bit for bit (11/11 JAX outputs and 12/12 PyTorch outputs) in both functional and `NVGPU_LEAN_ACCEL` modes. A two-layer transformer running three Adam steps (325 launches) on the emulated A100 matches the physical A100 bit for bit on every parameter in 3.4 s with resident host-GPU memory.

## Environment variables

| Variable | Effect |
|---|---|
| `NVGPU_LEAN_GPU` | Target part or mesh (`h100`, `h200`, `a100-80`, `rtxpro6000`, `b200`, `b300`, `h100,h100`, `b200x8`) |
| `NVGPU_LEAN_TIMED` | `1` for all launches, or comma-separated kernel name substrings |
| `NVGPU_LEAN_TSIM` | Path to `tsim` binary to run timed launches in C++ (`NVGPU_LEAN_TSIM_CHECK=1` cross-checks Lean) |
| `NVGPU_LEAN_ACCEL` | Host GPU SM target (`sm_80`, `sm_89`, `sm_90a`) for lifted execution |
| `NVGPU_LEAN_ACCEL_CHECK` | `1` or substrings: compare lifted output byte for byte against Lean |
| `NVGPU_LEAN_ACCEL_PREPARE` | `1`: simulate and precompile lifted cubins into cache on a CPU-only machine |
| `NVGPU_LEAN_RACES` | `1` to enable shared, global, and asynchronous data-race checking |
| `NVGPU_LEAN_FILL` / `NVGPU_LEAN_D2H_LOG` | Whole-program unwritten-output detection across fresh allocations |
| `NVGPU_LEAN_CAPTURE` / `NVGPU_LEAN_CAPTURE_DIR` | Save `.nvcap` files for standalone `lake exe replay` |
| `NVGPU_LEAN_LAUNCH_CACHE` | Content-addressed launch result cache directory |
| `NVGPU_LEAN_SMS` | Simulate only the first `N` SMs while keeping the full memory system |
| `NVGPU_LEAN_TRACE` | `1` logs failing driver calls; `2` logs every driver, graph, and NCCL call |

## Current limits

Features not implemented yet fail loudly with an explicit CUDA error rather than silently approximating:

- cuBLASLt kernels that load TMA descriptors from undocumented constant-bank slots on B200 (TF32) or H100 (BF16) fail naming the missing slot; cuBLASLt FP32/FP64 on H100 and B200 and TF32 on H100 run and match silicon.
- CUDA IPC, external memory/semaphores, mipmap gradient fetches (`TXD`), signed BC4/BC5 texture decoding, seamless cubemap filtering, and concurrent CPU/GPU managed-memory access are not supported.
- Cross-GPU collectives time their own link transfer and do not yet model SM/bandwidth contention from kernels running concurrently alongside NCCL.
