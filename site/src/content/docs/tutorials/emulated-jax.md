---
title: Emulated CUDA with JAX & PyTorch
description: Build the drop-in libcuda.so.1, NVML, CUPTI, and NCCL driver and run unmodified CUDA, JAX, and PyTorch programs on emulated Hopper and Blackwell GPUs.
---

`tools/cudadev` compiles a shared library set (`libcuda.so.1`, `libnvidia-ml.so.1`, `nvidia-smi`, plus emulated CUPTI and NCCL) backed by `nvgpu-lean`. Standard CUDA runtimes, JAX, and PyTorch load these libraries in place of NVIDIA's driver and see whichever GPU or multi-GPU mesh `NVGPU_LEAN_GPU` requests.

## 1. Build and smoke-test the driver

```sh
sh tools/cudadev/build.sh
sh tools/cudadev/check.sh
```

`build.sh` produces `.lake/build/cudadev/{libcuda.so.1,libnvidia-ml.so.1,nvidia-smi}`. `check.sh` exercises the driver API, NVML, and CUDA runtime programs across `h200`, `a100-80`, and `rtxpro6000`.

## 2. Run a CUDA or JAX program on an emulated GPU

Point `LD_LIBRARY_PATH` at the built directory and pick any supported part:

```sh
# Single emulated H100
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 ./my_cuda_program

# JAX single-GPU smoke test on an emulated H100
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 python tools/cudadev/jax_check.py run out.npz

# Emulated 8-GPU Blackwell B200 mesh (up to 16 devices)
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=b200x8 python tools/cudadev/jax_mesh.py
```

## 3. Package a relocatable bundle

To run on a CI container or cloud machine without Lean or this repository, build a self-contained tarball:

```sh
sh tools/cudadev/bundle.sh nvgpu-lean.tar.gz
tar xzf nvgpu-lean.tar.gz
. nvgpu-lean/env.sh
NVGPU_LEAN_GPU=b200 python -m pytest tests/my_blackwell_test.py
```

Sourcing `env.sh` installs `sitecustomize.py` and configures the emulated NCCL and driver paths so JAX and PyTorch initialize their CUDA backends automatically.

## 4. Accelerate Blackwell or Hopper execution on a local GPU

If your machine has a cheaper NVIDIA GPU (such as an L4, A100, or GH200), set `NVGPU_LEAN_ACCEL` to your host GPU's SM target. `cudadev` lifts target SASS to CUDA C, compiles it once per kernel into `NVGPU_LEAN_CACHE`, and keeps device memory resident on the host GPU:

```sh
NVGPU_LEAN_GPU=b200 \
NVGPU_LEAN_ACCEL=sm_89 \
NVGPU_LEAN_LIFT=$PWD/tools/lift \
  python my_blackwell_workload.py
```

Add `NVGPU_LEAN_ACCEL_CHECK=1` to cross-check every accelerated launch against the Lean simulator byte for byte, or `NVGPU_LEAN_TIMED=1` to record simulated cycle counts on the first launch of each geometry and advance the virtual device clock on subsequent launches.

## 5. Capture individual launches for offline cycle timing

When debugging one expensive kernel inside a large training step, capture only matching kernel names into `.nvcap` files and replay them standalone:

```sh
NVGPU_LEAN_GPU=b300 \
NVGPU_LEAN_CAPTURE=dew_gmm \
NVGPU_LEAN_CAPTURE_DIR=./captures \
  python my_step.py

lake exe replay ./captures/0-dew_gmm.nvcap --gpu b300
```

See [Emulated CUDA & SASS lifting](/guides/emulated-cuda/) for the full list of runtime variables and internals.
