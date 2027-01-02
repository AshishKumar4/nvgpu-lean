---
title: Supported GPUs & repository map
description: Microarchitectural pipeline of nvgpu-lean (SASS decode, warp scoreboards, register banks, Flat request machine, L2/DRAM, and C++ tsim replay), modeled GPUs, and Lake executables.
---

## Execution architecture: from SASS decode to C++ `tsim`

Every mode in `nvgpu-lean` (functional PTX/SASS execution, cycle-level microarchitectural timing, dynamic race checking, C++ `tsim` replay, and formal proofs) executes from one shared ISA semantics (`NV/PTX/` and `NV/SASS/`) that yields typed `Effect` steps (`Effect.reg`, `Effect.mem`, `Effect.sync`, `Effect.collect`, `Effect.async`).

### 1. Decode once (`NV/SASS/Read`, `NV/SASS/Fast`)

When a cubin loads, `Read.kernels` parses `cuobjdump -sass` (or `nvdisasm -hex -c`) alongside `cuobjdump -elf` into `Kernel`:

- **Control words (`Ctrl.ofHi`):** extracted from bits 41..61 of each instruction's high 64-bit word (fixed stall count, yield hint, read/write scoreboard barrier IDs `SB0..SB5`, waited barrier mask, and `.reuse` flags).
- **Module and constant banks (`Elf.moduleData`):** places `.nv.global` / `.nv.global.init`, relocates `.rela.nv.constantN` (`R_CUDA_64`), reserves the 1 KB per-CTA system shared-memory window, and decodes 255 uniform registers (`UR0..UR254`, `URZ = UR255`, supporting `sm_100+` kernels that allocate past `UR63`).
- **Pre-decoded hot forms (`Fast`):** resolves every instruction once at load time into lane-mask loops differential-tested against the specification definitions in `Sem`.

### 2. SM warp schedulers, scoreboards, and non-blocking writebacks (`NV/Core/`)

Each modeled SM holds four sub-partitions (`smsps = 4`), executing warps in lockstep across 32 lanes with per-lane PCs and convergence barriers (`BSSY`/`BSYNC`/`BREAK`/`BMOV`/`WARPSYNC`):

1. **Issue selection:** each sub-partition chooses an eligible warp using the modeled `greedy then least recently issued` policy after checking:
   - the warp's fixed-latency stall countdown;
   - variable-latency scoreboard wait masks (`SB0..SB5`, `DEPBAR`, `WARPGROUP.DEPBAR gsb0`);
   - execution pipe intervals (`Port.take`, e.g., FMA, ALU, LSU, MUFU, GMMA/TCGEN05, TMA issue port);
   - register-file bank conflicts (2 banks per sub-core, one 1024-bit read port per bank, plus a 1-entry × 3-slot register-file reuse cache per bank per Huerta et al. 2025).
2. **Non-blocking writeback hazards:** unlike a blocking functional interpreter, `NV/Core/` holds fixed-latency results (`Effect.reg`) pending until their writeback cycle lands. Because NVIDIA hardware does not hardware-interlock fixed-latency dependencies, an instruction whose control word sets too small a stall count reads the **stale** register value, reproducing real silicon hazards (and flagged explicitly by `--races`).
3. **Trace-checked refinement:** `Launch.recordTrace` logs every issue and writeback landing (`NV.TraceEv`), and `lake exe trace-check` replays every warp against the blocking semantics via `Trace.kernel_run`.

### 3. Operational request machine (`Flat`), SM shared retirement, and L2/DRAM

Memory operations enter the operational request machine (`NV/Memory/Flat.lean`), which enforces three ISA ordering invariants on every lane delivery (refusing any timing schedule that violates PTX §8.10):

1. **Same-thread overlap order:** a thread's accesses to overlapping bytes deliver strictly in issue order.
2. **Release drain:** a `.release` lane delivers only once every earlier in-flight request of its thread has delivered.
3. **Acquire fence:** no later access of a thread delivers while an earlier `.acquire` request of that thread remains in flight; fences and barrier arrivals require a drained issuer queue.

To scale across worker threads (`NVGPU_LEAN_WORKERS`), SMs execute one TPC at a time and retire SM-local shared-memory bank accesses directly on their own SM (`Flat.deliverShared`, proved identical to centralized replay by `NV.Flat.deliverShared_spec`). Global loads/stores, TMA requests, and peer-cluster traffic cross into the L2 quantum (`L2Mem.run`), traversing L2 slices, crossbar/GPC links, and per-channel DRAM queues (with channel-queue admission backpressure and refresh overhead).

### 4. Fast C++ timing replay (`tools/tsim`)

Pure Lean timing executes 3,200 to 6,300 warp instructions/s because per-byte list allocations dominate wall time. `tools/tsim` keeps Lean as the sole owner of ISA semantics and `NV/Arch/` facts while moving the cycle stepper into multi-threaded C++:

- `lake exe sim SPEC --tsim DIR` runs the Lean functional semantics once and writes a `.tsim` recording containing `Memory.Config`, engine `Params`, static per-opcode timing facts, and every warp's issued requests and expanded async ops.
- `tsim` replays the exact SM/L2/DRAM cycle engine across `TSIM_THREADS` worker threads roughly 15x faster (for example, 42 s on 8 threads vs 661 s in Lean on a 270k-cycle H100 kernel), matching `NV.Core.Engine` line for line in CI across A100, H100, B200, and B300 kernels.
- For `mbarrier.try_wait` spin loops whose trip count changes under timing, `tsim` synthesizes spin iterations dynamically until the timed barrier completes and rejoins the recorded control-flow stream.

<!-- ILLUSTRATION: Single Lean 4 Specification Driving Warp Scoreboards, Memory Hierarchy, and C++ tsim Replay - End-to-end architecture diagram from PTX/SASS decode through greedy-then-LRI warp issue, fixed/variable scoreboards, register-file banks and reuse cache, SM shared memory (deliverShared), L2 slices, DRAM channels, and recorded functional traces replayed line-for-line in C++ tsim. -->

## Supported NVIDIA GPUs

Hardware parameters come from `NV/Arch/` and are exported by `lake exe facts` to `docs/facts-<key>.md` and `docs/facts-<key>.json`.

| Key | GPU | Target | SMs | L2 | DRAM BW | Clock | Features |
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

## Lake executables

| Executable | Purpose |
|---|---|
| `lake exe sim` | Compile and run a JSON launch spec functionally or cycle by cycle (`--gpu`, `--races`, `--unwritten`, `--functional`, `--tsim`, `--export`, `--sms`, `--until`, `--clock`, `--unchecked`) |
| `lake exe calibrate` | Replay silicon microbenchmark cases against `NV/Core/` (`--results`, `--gaps`, `--strict`, `--only`) |
| `lake exe replay` | Replay a captured `.nvcap` launch standalone or retime a `.tsim` recording (`--retime PART MHZ`) |
| `lake exe gap` | Compute hardware resource lower bounds (compute, shared memory, L2, DRAM) against simulated cycles |
| `lake exe trace-check` | Replay timed non-blocking SASS warp traces against the blocking Lean semantics (`Trace.kernel_run`) |
| `lake exe sass-ctrl` | Static verification of warpgroup MMA fences, scoreboards, and control codes |
| `lake exe audit` | Verify every theorem in `NV` and `Examples` rests only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`) |
| `lake exe facts` | Regenerate `docs/facts-<key>.md` and `.json` from `NV/Arch/` |
| `lake exe ptx` | Parse and type-check `.ptx` files against PTX ISA 9.4 and target ISA constraints |
| `lake exe litmus` / `litmus-tests` | Run PTX memory-model litmus tests |
| `lake exe ptx-coverage` / `sass-coverage` | Regenerate per-target instruction coverage tables |

## Prior art comparison

| Tool | Execution model | Cycle timing | Live CUDA/JAX/PyTorch driver | Formal guarantees | Target span |
|---|---|---|---|---|---|
| **GPGPU-Sim / Accel-Sim** | Trace-driven C++ replaying NVBit silicon SASS traces | Yes | No | None | Through Hopper |
| **Barra / GPU Ocelot** | Historical functional PTX / Tesla SASS emulators | No | Legacy `libcudart` hooks | None | Pre-Volta |
| **`0x666c6f/cuda-emulator`** | C++ fiber functional emulator | No | Partial | None | GB10-focused |
| **ZLUDA** | PTX/CUDA runtime translator targeting AMD ROCm | No | Drop-in on AMD GPUs | None | AMD targets |
| **Faial / GPUVerify / GKLEE** | Static or symbolic CUDA/OpenCL race verifiers | No | No | Static/symbolic race freedom | Source-level CUDA/OpenCL |
| **Nsight Compute** | Hardware counter profiler | Exact silicon counters | Needs physical target GPU | None | Physical host GPU |
| **`nvgpu-lean`** | Single Lean 4 PTX + SASS spec, `tsim` C++ replay, SASS-to-CUDA lifter | Yes (~7.8% held-out error) | Yes (`libcuda`, NVML, CUPTI, NCCL, up to 16 GPUs) | PTX 9.4 DRF-SC, request-machine soundness, TMA/`wgmma`/`tcgen05` K-loops, trace refinement | Ampere, Hopper, Blackwell (`sm_80` to `sm_120a`) |

## Directory layout

| Path | Content |
|---|---|
| `NV/PTX/` | PTX 9.4 parser, type checker, semantics, interpreter, and PTX memory model (`Memory/`) |
| `NV/SASS/` | `cuobjdump`/`nvdisasm` reader, semantics for `sm_80`, `sm_90a`, `sm_100a`, `sm_120a`, and queries |
| `NV/Num/` | Integer-only IEEE 754, rounding proofs, MUFU, tensor-core, and MXFP8/NVFP4 arithmetic |
| `NV/Machine/`, `NV/Memory/` | Shared ISA effects, memory stores, textures, and operational request machine (`Flat`) |
| `NV/Core/` | Cycle-level microarchitectural timing engine |
| `NV/Arch/` | 10 GPU parameter sets, every value a sourced `Fact` |
| `NV/Formal/` | `Outcomes`, DRF-SC, `Sim.done_outcome`, `Trace.kernel_run`, Hopper and Blackwell tensor-core proofs |
| `Examples/` | Verified kernels (`SplitMergeProgram`, `RingSafety`, `RingProgram`, `JoinBugs`, `ElemAdd`) |
| `Device/`, `tools/cudadev/` | Lean C ABI and drop-in emulated CUDA, NVML, CUPTI, and NCCL driver |
| `tools/tsim/` | C++ cycle-timing replay engine matching `NV.Core.Engine` line for line |
| `tools/lift/` | SASS-to-CUDA-C lifter and accelerated resident-memory host-GPU harness |
| `measurements/`, `Tools/Calibrate.lean` | Silicon microbenchmarks and calibration harness |
| `docs/` | Layer specifications (`formal.md`, `memory-model.md`, `tsim.md`, `speed.md`), coverage tables, and `facts-*.md` |
