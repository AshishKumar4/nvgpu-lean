---
title: Emulated CUDA with JAX & PyTorch
description: Run unmodified CUDA, JAX, and PyTorch programs on emulated Ampere, Hopper, and Blackwell GPUs or multi-GPU meshes via libcuda.so.1, NVML, CUPTI, and NCCL.
---

`tools/cudadev` compiles a drop-in driver stack (`libcuda.so.1`, `libnvidia-ml.so.1`, `nvidia-smi`, `libcupti.so`, and `libnccl.so.2`) backed by `nvgpu-lean`. Standard CUDA runtimes, JAX, and PyTorch load these libraries in place of NVIDIA's driver and see whichever GPU or multi-GPU mesh `NVGPU_LEAN_GPU` requests.

## 1. Quickstart with the prebuilt bundle

On x86-64 Linux (glibc 2.35+), you can skip building Lean and download the relocatable bundle directly:

```sh
curl -fsSL https://github.com/AshishKumar4/nvgpu-lean/releases/download/v0.1.0/nvgpu-lean-bundle.tar.gz | tar xz
. nvgpu-lean/env.sh
NVGPU_LEAN_GPU=b200 nvidia-smi
NVGPU_LEAN_GPU=b200 python -m pytest tests/my_blackwell_test.py
```

Sourcing `env.sh` puts the emulated driver, NVML, CUPTI, NCCL, and pinned CUDA tools on your path and installs `sitecustomize.py` so JAX and PyTorch initialize their CUDA backends automatically.

## 2. Build and smoke-test from source

```sh
sh tools/cudadev/build.sh
sh tools/cudadev/check.sh
```

`build.sh` outputs `.lake/build/cudadev/{libcuda.so.1,libnvidia-ml.so.1,nvidia-smi}`. `check.sh` exercises the driver API, NVML, and runtime-API binaries across `h200`, `a100-80`, and `rtxpro6000`.

To package your own checkout as a relocatable tarball for CI or another machine:

```sh
sh tools/cudadev/bundle.sh nvgpu-lean.tar.gz
```

## 3. Run CUDA, JAX, or a multi-GPU mesh

Point `LD_LIBRARY_PATH` at the built driver directory and set `NVGPU_LEAN_GPU`:

```sh
# Single emulated H100
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 ./my_cuda_program

# JAX smoke test on an emulated H100
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 python tools/cudadev/jax_check.py run out.npz

# Emulated 8-GPU Blackwell B200 mesh (supports up to 16 devices)
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=b200x8 python tools/cudadev/jax_mesh.py
```

From a CPU-only Python process, the bundled `nvgpu_lean` package also provides `on_gpu(fn, "sm_100a")`, which exports a JAX function via `jax.export` and executes compiled SASS on a background emulator process through a host callback.

## 4. Accelerate Blackwell and Hopper runs on a local GPU

If your machine has a cheaper NVIDIA GPU (such as an L4, A100, or GH200), set `NVGPU_LEAN_ACCEL` to your host GPU's SM target. `cudadev` lifts target SASS into portable CUDA C, caches compiled cubins in `NVGPU_LEAN_CACHE`, and keeps device memory resident on the host GPU:

```sh
NVGPU_LEAN_GPU=b200 \
NVGPU_LEAN_ACCEL=sm_89 \
NVGPU_LEAN_LIFT=$PWD/tools/lift \
  python my_blackwell_workload.py
```

Useful combinations:

- `NVGPU_LEAN_ACCEL_CHECK=1` (or comma-separated kernel substrings): simulates each matching launch in Lean from the same memory state and compares global memory byte for byte against the lifted host-GPU run.
- `NVGPU_LEAN_TIMED=1` plus `NVGPU_LEAN_TSIM=$NVGPU_LEAN_HOME/bin/tsim`: times the first launch of each unique kernel geometry through `tsim`, caches the cycle count, and advances the virtual device clock on subsequent accelerated launches.
- `NVGPU_LEAN_RACES=1`: checks shared, global, and asynchronous data races on every launch.
- `NVGPU_LEAN_FILL=0xA5` and `NVGPU_LEAN_D2H_LOG=run.log`: whole-program unwritten-output detection across fresh allocations. Disable framework memory pooling (`XLA_PYTHON_CLIENT_ALLOCATOR=platform` for JAX, `PYTORCH_NO_CUDA_MEMORY_CACHING=1` for PyTorch) so recycled buffers do not mask unwritten bytes.

## 5. Capture one kernel from a large step for offline timing

To isolate a single expensive kernel inside a full JAX or PyTorch training step, capture matching launches into `.nvcap` files (module, launch geometry, and written memory pages) and replay them standalone:

```sh
NVGPU_LEAN_GPU=b300 \
NVGPU_LEAN_CAPTURE=my_gemm \
NVGPU_LEAN_CAPTURE_DIR=./captures \
  python my_step.py

lake exe replay ./captures/0-my_gemm.nvcap --gpu b300
```

See [Emulated CUDA & SASS lifting](/guides/emulated-cuda/) for lifter mechanics, mesh collectives, environment variables, and current limits.
