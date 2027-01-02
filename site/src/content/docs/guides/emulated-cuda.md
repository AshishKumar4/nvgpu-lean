---
title: Emulated CUDA & SASS lifting
description: Internals of tools/lift (16-row tcgen05/wgmma strips, 4 KB TMA chunks, helper CTAs, global-window shared memory) and tools/cudadev (drop-in libcuda, NVML, CUPTI, NCCL, and 64 KB dirty-page sync).
---

Two runtime layers sit on top of the Lean specification: `tools/lift` translates target SASS (`sm_90a`, `sm_100a`, `sm_103a`) into portable CUDA C for bit-exact execution on an older host GPU, and `tools/cudadev` implements a drop-in CUDA, NVML, CUPTI, and NCCL driver stack.

## SASS-to-CUDA-C lifting (`tools/lift`)

Running full JAX or PyTorch test suites of Hopper or Blackwell kernels on a CPU simulator is slow, while older host GPUs (such as an L4, A100, or GH200) lack `tcgen05.mma`, TMEM, or `wgmma` silicon units and refuse newer cubins. `tools/lift/lift.py` bridges both by compiling disassembled target SASS into portable CUDA C paired with `tools/lift/rt.cuh`, a direct C++ transcription of `NV.Num`, `NV.Async.Wgmma`, `NV.Async.Tcgen05`, `NV.Async.Tma`, and `NV.Async.MBarrierWord`.

### Why single-thread lifting stalls, and how the work pool fixes it

Three architectural mismatches make naive SASS-to-CUDA translation fail or crawl on older GPUs:

1. **Shared memory and cluster DSMEM capacity:** Hopper and Blackwell CTAs can allocate up to 227 KB of shared memory plus 256 KB of TMEM per CTA and address peer CTAs' shared memory directly (`shared::cluster`). An L4 or A100 cannot fit 227 KB of hardware shared memory alongside lifted register arrays. `rt.cuh` therefore maps every CTA's shared memory (`sharedAll`) and TMEM (`tmemAll`) as contiguous windows in device global memory:
   $$\text{peerSmem}(\text{rank}, \text{off}) = \text{sharedAll} + (\text{peerCta}(\text{rank}) - \text{windowBase}) \cdot \text{sharedBytes} + \text{off}$$
   Because every peer CTA's window is a flat address in global memory, distributed shared memory (`DSMEM`) and 2-CTA Blackwell `tcgen05` cluster operations run on any older NVIDIA GPU without hardware cluster support.
2. **Single-thread async bottlenecks:** on Blackwell, one elected thread issues a `tcgen05.mma` covering 128 output rows, or a TMA bulk copy moving tens of kilobytes through swizzled layouts. Executing all 128 rows inside that one issuing thread takes **32 ms** on an A100.
3. **Convergence and mbarriers:** `rt.cuh` implements 64-bit mbarrier words (`NV.Async.MBarrierWord`) using 64-bit atomic read-modify-writes and handles chunked `BSSY`/`BSYNC` convergence by parking waiting lanes rather than spinning, eliminating SIMT deadlock under host warp scheduling.

To run fast while matching Lean bit for bit, `tools/lift` launches a cooperative **work pool** (`Pool`, `Slot`, lock-free job `ring`) beside the kernel's CTAs:

- **16-row MMA strips:** each `wgmma` (64 rows) or `tcgen05.mma` (128 or 256 rows) splits into independent **16-row output strips**, each computing `Datapath.dot` from the exact integer tensor-core model in `rt.cuh`.
- **4 KB TMA and bulk copy chunks:** each TMA tiled load/store (`TensorMap.tile`) or bulk copy splits into independent **4 KB copy chunks**, applying exact `Swizzle.apply` XOR addressing and out-of-bounds zero fill per piece.
- **Helper CTAs on idle SMs:** both the issuing warp and helper CTAs (`NVGPU_LEAN_ACCEL_HELPERS`) scheduled on SMs left idle by the launch claim strips and chunks from the ring in parallel. Where no helper CTAs are launched (`selfHelp`), idle warps within the same CTA cooperate on copy jobs.
- **Result:** a lifted B200 `tcgen05` GEMM drops from 32 ms (single thread) to **0.12 ms** on an A100 while remaining bit-for-bit equal to the Lean simulator. All 33 example launches across A100, H100, and B200 match bit for bit on physical A100 and GH200 GPUs.

<!-- ILLUSTRATION: Blackwell tcgen05 and Hopper wgmma SASS Lifting onto Older GPUs - Visual showing a 128-row Blackwell tcgen05.mma / TMA instruction decomposed by tools/lift into portable CUDA C 16-row output strips and 4 KB copy chunks executed cooperatively via a work-pool ring by the issuing warp and helper CTAs on idle A100/L4/GH200 SMs, with CTA shared memory and TMEM mapped into flat device global windows. -->

Export and cross-check any launch spec against a local host GPU:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --functional --export out/b200/tcgen05_gemm
sh tools/lift/check.sh out
```

## Emulated CUDA driver (`tools/cudadev`)

`tools/cudadev` links against Lean's `Device` C ABI (`Device/Api.lean`, `Device/Cache.lean`) and exposes the standard shared-library entry points:

- **Address space and fat-binary selection (`cuda.c`, `module.h`):** lays out device `g`'s memory from 16 TiB upward end to end so peer pointers across an emulated mesh resolve unambiguously. From a fat binary (`__cudaRegisterFatBinary` / `cuLibraryLoadData`), `module.h` selects an exact `sm_XYa` cubin match, else the newest compatible `sm_XY` cubin, else JIT-compiles PTX with `ptxas`. For cubins larger than `NVGPU_LEAN_LISTING_WHOLE` (default 4 MB), only ELF headers are parsed upfront and individual kernels disassemble lazily on first launch (`cuobjdump -sass -fun`), avoiding spending 172 s and 4.6 GB parsing NCCL's 108 MB cubin upfront.
- **Streams, graphs, managed memory, textures (`stream.h`, `graph.h`, `managed.h`, `tex.h`):** per-stream worker queues with event ordering; CUDA graphs supporting kernel, copy, set, host, child, allocation, memory-op, and device-updatable conditional nodes plus cross-stream capture; page-tracked managed and `CU_MEMHOSTALLOC_DEVICEMAP` memory; and pitch-linear/mipmapped textures and surfaces including BC1 through BC7 and sRGB tables.
- **Resident host-GPU sync and tiered compilation (`accel.h`, `harness.h`):** keeps device heaps resident on the host GPU between launches, transferring only dirty **64 KB pages** through a fixed **64 MB shared-memory window** with pipelined launches. Cold lifted kernels compile at `-O0` first for fast test startup (guarded by `NVGPU_LEAN_ACCEL_FIRST_SECONDS` and `NVGPU_LEAN_ACCEL_FIRST_KB` memory ceilings against `ptxas -O0` blowups) and recompile with `-O3` in the background once launched `NVGPU_LEAN_ACCEL_TIER` times (default 8).
- **NVML, CUPTI, and NCCL (`nvml.c`, `smi.c`, `cupti.c`, `nccl.c`):** publishes live memory and process state in `/dev/shm/nvgpu-lean-$UID` for `libnvidia-ml.so.1` and `nvidia-smi`; exports NVIDIA's versioned CUPTI symbols (`libcupti.so.12` and `.13`) for `jax.profiler` and PyTorch's profiler; and emulates meshes up to 16 devices (`NVGPU_LEAN_GPU=b200x8`) with automatic gang launches (`Device.launchGang`) for peer-polling system-scope kernels and deterministic rank-ordered `libnccl.so.2` collectives timed via `LinkParams`.

<!-- ILLUSTRATION: Drop-In Emulated CUDA Stack and Resident Host-GPU Sync - Architecture showing unmodified CUDA/JAX/PyTorch calling emulated libcuda.so.1, NVML, CUPTI, and NCCL backed by Device/Api.lean, with resident host-GPU execution syncing dirty 64 KB pages across a 64 MB shared-memory window, -O0 to -O3 background tiered cubin compiles, and gang launches synchronizing peer-polling meshes. -->

### Validation against physical silicon

On the framework smoke suites (`tools/cudadev/jax_check.py` and `torch_check.py`), the emulated H100 matches a physical GH200 and the emulated A100 matches an A100 SXM4 40 GB bit for bit (11/11 JAX outputs and 12/12 PyTorch outputs) in both functional and `NVGPU_LEAN_ACCEL` modes. A two-layer transformer running three Adam steps (325 launches) on the emulated A100 matches the physical A100 bit for bit on every parameter in 3.4 s with resident host-GPU memory (15.2 s through files).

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

## Coverage

- **cuBLASLt:** FP32/FP64 on H100 and B200 and TF32 on H100 run and match silicon. TF32 on B200 and BF16 on H100 load TMA descriptors from undocumented constant-bank slots, and return a CUDA error naming the slot.
- **Unsupported:** CUDA IPC, external memory/semaphores, mipmap gradient fetches (`TXD`), signed BC4/BC5 texture decoding, seamless cubemap filtering, and concurrent CPU/GPU managed-memory access return a CUDA error.
- **Collective timing:** cross-GPU collectives time their link transfer independently of kernels running alongside them.
