<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AshishKumar4/nvgpu-lean/main/docs/assets/banner-dark.svg">
  <img src="https://raw.githubusercontent.com/AshishKumar4/nvgpu-lean/main/docs/assets/banner-light.svg" alt="nvgpu-lean" width="960">
</picture>

# nvgpu-lean

Executable Lean 4 specification and simulator for Ampere, Hopper, and Blackwell GPUs

[Documentation](https://nvgpu.dewml.dev) · [Tutorials](https://nvgpu.dewml.dev/tutorials/running-kernels/) · [Emulated CUDA](https://nvgpu.dewml.dev/guides/emulated-cuda/) · [Proofs](https://nvgpu.dewml.dev/guides/formal-proofs/) · [Rime](https://rime.dewml.dev) · [Dew](https://dewml.dev)
</div>

`nvgpu-lean` defines NVIDIA PTX 9.4, compiled SASS (`sm_80`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`), bit-accurate floating-point and tensor-core numerics, and the PTX Chapter 8 memory model once in Lean 4, then runs five tools from that specification:

1. **Functional and cycle-level CPU simulator (`lake exe sim`, `tools/tsim`):** runs `.cu`, `.ptx`, and `.cubin` kernels on x86-64 Linux with no GPU or driver, modeling warp schedulers, scoreboards, register banks, L1/shared memory, L2, DRAM, TMA, `wgmma`, `tcgen05`, and thread-block clusters.
2. **Dynamic bug and hazard checker:** flags shared/global/async data races (`--races`), unwritten output bytes (`--unwritten`), fixed-latency writeback hazards, static warpgroup MMA control-code errors (`lake exe sass-ctrl`), and hardware resource lower bounds (`lake exe gap`).
3. **SASS-to-CUDA-C lifter (`tools/lift`):** translates Hopper (`sm_90a`) and Blackwell (`sm_100a`/`sm_103a`) SASS into portable CUDA C so older host GPUs (such as an A100, L4, or GH200) execute newer kernels bit for bit equal to the simulator.
4. **Drop-in emulated CUDA driver (`tools/cudadev`):** builds `libcuda.so.1`, `libnvidia-ml.so.1`, `nvidia-smi`, CUPTI, and NCCL so unmodified CUDA, JAX, and PyTorch programs run against any modeled GPU or multi-GPU mesh up to 16 devices.
5. **Machine-checked proof base (`NV/Formal/`, `Examples/`):** 1,356 Lean 4 theorems audited with zero `sorry` and zero custom axioms, covering DRF-SC, request-machine soundness, non-blocking warp trace refinement (`lake exe trace-check`), Hopper `wgmma` and Blackwell `tcgen05` K-loops, and PTX-to-SASS refinement.

## Contents

- [Quickstart](#quickstart)
- [Supported GPUs](#supported-gpus)
- [Running a kernel on CPU](#running-a-kernel-on-cpu)
- [Fast timing replay with `tsim`](#fast-timing-replay-with-tsim)
- [Lifting Hopper and Blackwell SASS onto older GPUs](#lifting-hopper-and-blackwell-sass-onto-older-gpus)
- [Emulated CUDA for JAX, PyTorch, and CUDA](#emulated-cuda-for-jax-pytorch-and-cuda)
- [Formal verification in Lean 4](#formal-verification-in-lean-4)
- [Calibration and current limits](#calibration-and-current-limits)
- [How it compares to existing tools](#how-it-compares-to-existing-tools)
- [Repository layout](#repository-layout)
- [License and citation](#license-and-citation)
- [Related](#related)

## Quickstart

The prebuilt release runs on x86-64 Linux with glibc 2.35 or newer. It requires no GPU, no NVIDIA driver, and no Lean installation:

```sh
curl -fsSL https://github.com/AshishKumar4/nvgpu-lean/releases/download/v0.1.0/nvgpu-lean-bundle.tar.gz | tar xz
. nvgpu-lean/env.sh
NVGPU_LEAN_GPU=b200 nvidia-smi
NVGPU_LEAN_GPU=b200 ./my_cuda_program
```

`env.sh` puts the emulated `libcuda.so.1`, NVML, CUPTI, NCCL, `nvidia-smi`, and pinned CUDA compiler tools on the library and executable paths. Unmodified CUDA binaries, JAX, and PyTorch see an emulated B200, any other part in [Supported GPUs](#supported-gpus), or a mesh such as `b200x8`.

## Supported GPUs

Every architectural parameter in `NV/Arch/` is a typed `Fact` recording its kind (`documented`, `published`, `measured`, or `inferred`), role, and citation (`docs/sources.md`). `lake exe facts` generates `docs/facts-<key>.md` and `.json` directly from those definitions.

| Key | GPU | Target | SMs | L2 | DRAM BW | Boost clock | ISA and memory features |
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

Instructions whose hardware units a part lacks (such as `wgmma` off `sm_90a`, `tcgen05` off `sm_100a`/`sm_103a`, or TMA before `sm_90`) fault at load or execution rather than silently falling back.

## Running a kernel on CPU

Install NVIDIA's standalone compiler wheels (`ptxas`, `nvcc`, `cuobjdump`, `nvdisasm`; no GPU or driver needed), build `sim`, and run a launch spec:

```sh
tools/cuda/install.sh ~/cuda
export PATH=~/cuda/bin:$PATH
lake build sim
lake exe sim examples/specs/axpy.json --gpu a100-40
```

A launch spec JSON specifies the kernel source (`.cu`, `.ptx`, or `.cubin`), grid/block/cluster geometry, buffers, arguments, and expected output bytes. `sim` prints active, launch, and drain cycles, instruction and memory traffic counters, warp stall breakdowns, and byte-level output diffs.

Run a Blackwell `tcgen05` kernel with dynamic safety checks:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --races --unwritten
```

Compare simulated cycles against hardware resource lower bounds or statically check Hopper warpgroup MMA control codes:

```sh
lake exe gap examples/specs/tcgen05_gemm.json --gpu b200
lake exe sass-ctrl examples/specs/gemm_tma_wgmma.json
```

## Fast timing replay with `tsim`

Lean stays the single source of truth for instruction semantics and hardware parameters, while `tools/tsim` replays the cycle timing model in C++ from a recording of the functional run:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --tsim out/tsim
TSIM_PROFILE=1 tsim out/tsim/*.tsim
```

`tsim` produces cycle, instruction, memory, and stall reports line for line identical to `NV.Core.Engine` (checked on every commit in CI) at roughly 15x faster wall time (for example, 42 s on 8 threads vs 661 s in Lean on a 270k-cycle H100 kernel). `TSIM_PROFILE=1` attributes stalls per SASS instruction in the same style as Nsight Compute, and `tsim --set config.NAME=N` runs parameter what-if sweeps in minutes without editing Lean code.

## Lifting Hopper and Blackwell SASS onto older GPUs

When a host NVIDIA GPU is available (such as an L4, A100, or GH200), `tools/lift` compiles target SASS into portable CUDA C and runs it natively while matching the Lean simulator byte for byte:

```sh
lake exe sim examples/specs/tcgen05_gemm.json --gpu b200 --functional --export out/b200/tcgen05_gemm
sh tools/lift/check.sh out
```

`tools/lift/lift.py` emits exact register, predicate, shared-memory, barrier, TMA, `wgmma`, and `tcgen05` behavior in CUDA C. Large async operations split into 16-row output tiles and 4 KB copy chunks shared across the issuing warp and helper CTAs on idle SMs. A B200 `tcgen05` GEMM runs on an A100 in 0.12 ms (down from 32 ms on a single issuing thread), matching the simulator bit for bit. All 33 example launches across A100, H100, and B200 match bit for bit on A100 and GH200.

## Emulated CUDA for JAX, PyTorch, and CUDA

Build the drop-in driver stack (`libcuda.so.1`, `libnvidia-ml.so.1`, `nvidia-smi`, CUPTI, and NCCL) and run existing programs unchanged:

```sh
sh tools/cudadev/build.sh
sh tools/cudadev/check.sh

# Run a CUDA binary on an emulated H100
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 ./my_cuda_program

# Run JAX on an emulated H100 or 8-GPU B200 mesh
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 python tools/cudadev/jax_check.py run out.npz
LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=b200x8 python tools/cudadev/jax_mesh.py

# Package a relocatable tarball for machines without Lean or this checkout
sh tools/cudadev/bundle.sh nvgpu-lean.tar.gz
```

Common controls (see `tools/cudadev/README.md` for the full list):

- `NVGPU_LEAN_GPU`: target part or mesh (`h100`, `b200`, `b300`, `h100,h100`, `b200x8`, up to 16 devices).
- `NVGPU_LEAN_TIMED=1` (or comma-separated kernel substrings): cycle-level timing; `cuEventElapsedTime` and CUPTI records return simulated GPU time. Add `NVGPU_LEAN_TSIM` to delegate timing replay to `tsim`.
- `NVGPU_LEAN_ACCEL=sm_89`: execute lifted SASS on a local host GPU with resident 64 KB dirty-page sync over a 64 MB shared-memory window and optional `NVGPU_LEAN_ACCEL_CHECK=1` byte-for-byte verification.
- `NVGPU_LEAN_RACES=1`, `NVGPU_LEAN_FILL=0xA5`, `NVGPU_LEAN_D2H_LOG=FILE`: whole-program data-race and unwritten-output checking.
- `NVGPU_LEAN_CAPTURE=NAME`: save individual kernel launches (`.nvcap`) for standalone `lake exe replay`.

On JAX and PyTorch regression suites, the emulated H100 matches a physical GH200 and the emulated A100 matches an A100 SXM4 40 GB bit for bit (11/11 JAX outputs and 12/12 PyTorch outputs in both functional and `NVGPU_LEAN_ACCEL` modes).

## Formal verification in Lean 4

Lean 4 is a dependently typed functional programming language with a small trusted proof kernel that checks proofs mechanically while compiling the same executable code to C. `scripts/check.sh` rejects `sorry`, `admit`, `axiom`, `@[extern]`, `unsafe`, `partial`, and `opaque` across `NV/` and `Examples/`, and `lake exe audit` verifies every theorem rests solely on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

The repository currently checks 1,356 theorems across `NV/` and `Examples/`:

- **PTX ISA 9.4 memory model (`NV/PTX/Memory/`):** all five Chapter 8 axioms (Coherence, Fence-SC, Atomicity, No-Thin-Air, Causality), cross-checked against NVlabs' `mixedproxy` Alloy model (`tools/litmus/crosscheck.py`), plus `drf_sc` and `drf_sc_outcomes`.
- **Simulator soundness (`NV/Memory/Sound.lean`, `NV/Formal/Sim.lean`, `NV/Formal/TraceCheck.lean`):** `Flat.sound` and `Sim.done_outcome` prove the reference request machine only produces PTX-memory-model-consistent outcomes. `Trace.kernel_run` (`lake exe trace-check`) proves that a non-blocking timed warp trace replays to a valid blocking `Run` of `Outcomes`.
- **Bit-accurate numerics (`NV/Num/Theorems.lean`):** exact integer-arithmetic IEEE 754 rounding, round-trip conversion, and sticky-bit theorems with zero host floating point.
- **Tensor-core K-loops (`NV/Formal/WgmmaShare.lean`, `NV/Formal/Tcgen05Share.lean`):** `WgmmaShare.kloop` (Hopper BF16 `wgmma`) and `Tcgen05Share.kloop` (Blackwell `tcgen05.mma` + `tcgen05.commit` / `UTCBAR` release ordering) over 128-byte swizzled TMA shared-memory layouts.
- **Kernel proofs (`Examples/`):** split-KV atomic reduction (`SplitMergeProgram.lean`), TMA mbarrier ring safety (`RingSafety.lean`, `RingProgram.lean`), real warp-specialization barrier bugs rejected vs fixes accepted (`JoinBugs.lean`), and PTX-to-SASS refinement for a `ptxas`-compiled kernel (`ElemAdd.lean`).

Run `sh scripts/check.sh` to build, audit axioms, and run memory and litmus checks. See `docs/formal.md` and `docs/memory-model.md` for theorem statements and assumptions.

## Calibration and current limits

Microbenchmarks under `measurements/<part>/bench/*.cu` isolate individual hardware mechanisms (pipe latency, shared-memory bank throughput, L2/DRAM latency, TMA throughput, `wgmma`, `tcgen05.mma`, fences). `lake exe calibrate` replays 60 calibration cases against silicon results within a 5% default tolerance:

```sh
measurements/run.sh b200 results
lake exe calibrate --results results --strict
```

Calibration cases and held-out production kernels are strictly separated: once a parameter is fitted to a kernel, that kernel is no longer held out (`docs/calibration.md`).

Current limits:

- **Held-out timing error:** roughly 7.8% mean error on held-out production kernels today, with active calibration work toward below 7%.
- **CPU timing speed:** pure Lean timing runs at 3,200 to 6,300 warp instructions/s (40,000 functional) because shared-memory accesses allocate per-byte lists; use `tsim` for fast cycle timing or `NVGPU_LEAN_ACCEL` for fast functional execution on a host GPU.
- **Unmodelled instructions fault loudly:** exotic forms not yet implemented (such as gradient mipmap fetches `TXD`, formatted surface ops, fabric memory, sparse float MMA, and cuBLASLt TMA kernels on B200/H100 BF16 whose constant-bank tensor-map slots are undocumented) fail with a diagnostic rather than guessing.
- **Proof boundary:** `Sim.done_outcome` covers the blocking reference machine (non-blocking warp traces are bridged per run by `lake exe trace-check`); mixed-size accesses are undefined per PTX §8.7.2; Hopper `wgmma.fence` / `wait_group` register rules are checked statically by `lake exe sass-ctrl`.

## How it compares to existing tools

| Tool | Execution model | Cycle timing | Live CUDA/JAX/PyTorch driver | Formal proofs | Target span |
|---|---|---|---|---|---|
| **GPGPU-Sim / Accel-Sim** | Trace-driven C++ (NVBit SASS traces from real silicon) | Yes | No (replays recorded traces) | No | Through Hopper |
| **Barra / GPU Ocelot** | Historical functional PTX / Tesla SASS emulators | No | Legacy `libcudart` hooks | No | Pre-Volta |
| **`0x666c6f/cuda-emulator`** | C++ fiber functional emulator | No | Partial driver/runtime | No | GB10-focused |
| **ZLUDA** | PTX/CUDA runtime translator to AMD ROCm | No (runs on AMD GPU) | Drop-in on AMD GPUs | No | AMD targets |
| **Faial / GPUVerify / GKLEE** | Static or symbolic race checkers | No | No | Race freedom (SMT/protocols) | CUDA/OpenCL source |
| **Nsight Compute** | Hardware performance profiler | Exact silicon counters | Requires target physical GPU | No | Physical GPU in host |
| **`nvgpu-lean`** | Single Lean 4 PTX + SASS spec, `tsim` C++ replay, SASS-to-CUDA lifter | Yes (~7.8% held-out error) | Yes (`libcuda`, NVML, CUPTI, NCCL, up to 16-GPU mesh) | Yes (1,356 Lean 4 theorems, 0 `sorry`) | Ampere, Hopper, Blackwell (`sm_80` to `sm_120a`) |

## Repository layout

| Path | Content |
|---|---|
| `NV/PTX/` | PTX 9.4 parser, type checker, semantics, interpreter, and PTX memory model (`Memory/`) |
| `NV/SASS/` | `cuobjdump`/`nvdisasm` reader, semantics (`sm_80`, `sm_90a`, `sm_100a`, `sm_120a`), and queries |
| `NV/Num/` | Integer-only IEEE 754, MUFU, tensor-core, and MXFP8/NVFP4 arithmetic plus rounding proofs |
| `NV/Machine/`, `NV/Memory/` | Shared ISA effects, memory stores, textures, and operational request machine (`Flat`) |
| `NV/Core/` | Cycle-level timing engine, warp schedulers, scoreboards, L1/L2/DRAM, TMA, `wgmma`, `tcgen05` |
| `NV/Arch/` | 10 GPU parameter sets, every value a sourced `Fact` |
| `NV/Formal/` | `Outcomes`, DRF-SC, `Sim.done_outcome`, `Trace.kernel_run`, `wgmma` and `tcgen05` proofs |
| `Examples/` | Verified kernels (`SplitMergeProgram`, `RingSafety`, `RingProgram`, `JoinBugs`, `ElemAdd`) |
| `Device/`, `tools/cudadev/` | Lean C ABI and drop-in emulated `libcuda.so.1`, NVML, CUPTI, and NCCL drivers |
| `tools/tsim/` | C++ cycle-timing replay engine matching `NV.Core.Engine` line for line |
| `tools/lift/` | SASS-to-CUDA-C lifter and accelerated resident-memory host-GPU harness |
| `measurements/`, `Tools/Calibrate.lean` | Silicon microbenchmarks and 60-case calibration harness |
| `docs/` | Layer specs (`formal.md`, `memory-model.md`, `tsim.md`, `speed.md`), coverage tables, and `facts-*.md` |

## License and citation

`nvgpu-lean` is licensed under the Apache License 2.0 (`LICENSE`); `NOTICE` lists attributions. `tools/cudadev/runtime_tables.h` ports part of ZLUDA under the MIT license (`tools/cudadev/LICENSE-ZLUDA`).

To cite `nvgpu-lean`, use `CITATION.cff`:

```bibtex
@software{singh_nvgpu_lean,
  author  = {Singh, Ashish Kumar},
  title   = {nvgpu-lean: an NVIDIA GPU simulator for Ampere, Hopper, and Blackwell},
  version = {0.1.0},
  year    = {2027},
  url     = {https://github.com/AshishKumar4/nvgpu-lean},
  license = {Apache-2.0}
}
```

## Related

- [Rime](https://rime.dewml.dev) ([AshishKumar4/rime](https://github.com/AshishKumar4/rime)): Rust GPU tensor compiler that validates and times Ampere, Hopper, and Blackwell kernels on `nvgpu-lean` and links its Lean 4 proofs to `NV.PTX` and `NV.SASS`.
- [Dew](https://dewml.dev) ([AshishKumar4/dew](https://github.com/AshishKumar4/dew)): JAX/Flax training library that tests Hopper and Blackwell kernels on `nvgpu-lean`.
