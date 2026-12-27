# The emulated CUDA device

A CUDA driver (`libcuda.so.1`), management library (`libnvidia-ml.so.1`) and `nvidia-smi` that
run programs on the simulator instead of a GPU: CUDA programs, the runtime (cudart) and the
libraries and frameworks built on it load them where they would load NVIDIA's, and see the GPUs
`NVGPU_LEAN_GPU` names: one part, or a mesh of them (`b200x8`).

    sh tools/cudadev/build.sh        # builds .lake/build/cudadev/{libcuda.so.1,libnvidia-ml.so.1,nvidia-smi}
    sh tools/cudadev/check.sh        # the driver API, NVML and runtime-API programs on h200, a100-80, rtxpro6000
    LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 ./my_cuda_program
    LD_LIBRARY_PATH=.lake/build/cudadev NVGPU_LEAN_GPU=h100 python tools/cudadev/jax_check.py run out.npz
    sh tools/cudadev/bundle.sh nvgpu-lean.tar.gz   # all of it relocatable, for machines without this repository:
    tar xzf nvgpu-lean.tar.gz && . nvgpu-lean/env.sh && python PROGRAM.py   # or python -m pytest ...

Under a bundle's `env.sh` every Python process's JAX starts its CUDA backend on the emulated GPUs as
on a machine's own (`python/sitecustomize.py`, `emulated_jax.py`: the environment's defaults, the driver's state file
standing for the device node JAX looks for, the emulated NCCL loaded first), so a program or a test
suite runs on them unchanged.

| variable | meaning |
|---|---|
| `NVGPU_LEAN_GPU` | `h200` (default), `h100`, `h100-pcie`, `h100-nvl`, `a100-40`, `a100-80`, `rtxpro6000`, `b200`; several, comma-separated, of one target (`h100,h100`), or a part times a count (`b200x8`, up to 16) |
| `NVGPU_LEAN_TIMED=1` | cycle-level launches (`cuEventElapsedTime` is then simulated time, each launch's gap included: the part's `launch.kernelGapPs` from one kernel's end to the next's, `launch.kernelGapPdlPs` for a launch with programmatic stream serialization); default functional |
| `NVGPU_LEAN_TIMED=NAME[,NAME…]` | cycle-level launches of the kernels whose names hold one of the names alone, every other kernel functional (a held-out cell's own kernels timed among a program's) |
| `NVGPU_LEAN_UNCHECKED=1` | the request machine does not check the SMs' shared-memory requests (`Memory.Config.checked`): the same cycles and values, with less of a long timed launch's serial L2 phase; such a run is not shown a sequence of request-machine steps |
| `NVGPU_LEAN_CAPTURE=NAME[,NAME…]`, `NVGPU_LEAN_CAPTURE_DIR=DIR` | each launch of a kernel whose name holds one of the names written to `DIR/<n>-<kernel>.nvcap` before it runs (the kernel's module, the launch, the device memory's written pages), for `lake exe replay` to time alone on any machine, on a fresh machine (`Tools/Replay.lean`); the launch itself runs functional (accelerated in the accelerated mode) and keeps no time |
| `NVGPU_LEAN_CUDA` | the toolkit whose `cuobjdump` and `ptxas` load modules (default `/usr/local/cuda`) |
| `NVGPU_LEAN_CUOBJDUMP_OLD` | a CUDA 12 `cuobjdump`, which lists cubins in the ELF format before CUDA 13's (some CUDA 13 libraries still ship them); `cuobjdump.sh 12.8 DIR` fetches one |
| `NVGPU_LEAN_CUOBJDUMP_NEW` | a newer `cuobjdump`, for cubins the toolkit's cannot list (a newer nvJitLink's, Mosaic GPU's kernels); `cuobjdump.sh 13.5 DIR` fetches one |
| `NVGPU_LEAN_CACHE` | where loaded modules are kept, by image and target (default `$XDG_CACHE_HOME/nvgpu-lean`) |
| `NVGPU_LEAN_DRIVER_VERSION` | the driver version NVML reports |
| `NVGPU_LEAN_VERBOSE=1` | every external command and error to stderr |
| `NVGPU_LEAN_OPS=1` | each stream operation as its worker starts it (kernel with its parameter block's first words, copy, set, event record and wait, graph), with its stream and device: the order work on several streams really ran in |
| `NVGPU_LEAN_TRACE=1` | every driver call made through `cuGetProcAddress` or the runtime's tables that fails, with its error, to stderr (`2`: every call, the emulated NCCL's calls and collectives, and the module and library loads, graph instantiations and graph launches a program linked against libcuda makes directly, each line tagged `#<order> t<thread> d<device>`, the order one count across the process) |
| `NVGPU_LEAN_CLOCK` | the SM clock in MHz to run the part at (default the part's) |
| `NVGPU_LEAN_WORKERS` | the threads a launch's SMs are dealt to (default 8; functional results do not depend on it but for interleaving) |
| `NVGPU_LEAN_RACES=1` | each launch's race check (shared and global memory, async operations' accesses), its races and, timed, its hazards to stderr |
| `NVGPU_LEAN_FILL=BYTE` | every new device allocation (`cuMemAlloc`, pitched, stream-ordered, a graph's allocation node, memory `cuMemMap` maps) starts as that byte instead of zeros; managed and host-mapped memory is not filled, and a graph's allocation is filled once, when the graph is made |
| `NVGPU_LEAN_D2H_LOG=FILE` | each device-to-host copy's bytes appended to FILE as they land, a record a copy (a line `d2h ADDRESS BYTES`, then the bytes). With `NVGPU_LEAN_FILL`, the unwritten check of a whole program: run it twice, fills 0 and `0xA5`, each with its log; a byte read back 0 in the first and `0xA5` in the second is one no kernel or copy wrote (`lake exe sim --unwritten`'s rule, `NV.Launch.unwritten`). It needs the two runs to copy the same bytes back in the same order, and every buffer a fresh allocation (an allocator that pools memory, as XLA's BFC and Torch's caching allocator do, hands a buffer bytes an earlier kernel wrote: `XLA_PYTHON_CLIENT_ALLOCATOR=platform`, `PYTORCH_NO_CUDA_MEMORY_CACHING=1`) |
| `NVGPU_LEAN_SMS=N` | the part with its first N SMs (its GPCs filled in order), its memory system whole: a persistent kernel's per-SM behaviour, its tiles one after another, at a fraction of a full chip's simulation (`lake exe sim --sms`) |
| `NVGPU_LEAN_ISSUE_TRACE=1` | every instruction a launch issues (cycle, SM, CTA, warp, pc, opcode) to stderr |
| `NVGPU_LEAN_ISSUE_TRACE_SM=SM` | with the trace, that SM's instructions alone (one SM of a full-chip launch, without the rest's text), and its async unit's operations (`async CYCLE new/resp/done AGENT`: each TMA copy, MMA and commit handed over, each response, each finish) |
| `NVGPU_LEAN_LAUNCH_CACHE=DIR` | each launch's result recorded in DIR as it finishes, and a launch already recorded not simulated (`Device/Cache.lean`; not with the trace, spans or race check) |
| `NVGPU_LEAN_LAUNCH_CACHE_READ=DIR:…` | more directories entries are read from (`$ARMADA_RESUME/…` after a recall, an earlier job's artifacts) |
| `NVGPU_LEAN_LAUNCH_CACHE_PARTS=1` | each part of a launch's cache key to stderr (why a launch missed) |
| `NVGPU_LEAN_SPANS=1` | each CTA's span as it finishes (`cta ID sm SM start S end E`) to stderr |
| `NVGPU_LEAN_UNTIL=CYCLE` | each launch stopped at that cycle, a sample of a launch too long to run whole (`sim --until`); later launches read what it wrote; the launch cache off; its report to stderr |
| `NVGPU_LEAN_REPORT=1` | each launch's report to stderr, as `lake exe sim` prints it (cycles, instructions, memory traffic, stalls, the binding resource) |
| `NVGPU_LEAN_PROGRESS=SECONDS` | every that many seconds of a launch, the cycle it has reached and its CTAs done to stderr (`KERNEL: cycle C, D of N CTAs done`) |
| `NVGPU_LEAN_ACCEL` | the host GPU's target (`sm_80`, `sm_90a`, …): launches run on it as the lifter's CUDA (`accel.h`: each kernel compiled once to a cubin and cached, one harness process running every launch), with `NVGPU_LEAN_LIFT` (the `tools/lift` directory), `NVGPU_LEAN_ACCEL_NVCC` and `NVGPU_LEAN_ACCEL_NVCC_FLAGS` (the host's compiler), `NVGPU_LEAN_ACCEL_LIBRARY_PATH` (where the host's libcuda is) |
| `NVGPU_LEAN_ACCEL` with `NVGPU_LEAN_TIMED=1` | the device's clock the simulator's: a kernel's first launch with its grid, block, cluster, dynamic shared memory and parameters (but the device addresses they hold) runs in the simulator, timed, and every later one accelerated, the device's clock advanced by that launch's cycles (a kernel whose time depends on its data is charged its first launch's; past 8 parameter sets at one shape, each further one the first's); `NVGPU_LEAN_VERBOSE` says of each launch whether its cycles are simulated or kept, apart from its host wall time; the times are kept in the cache (`accel/launch-times.txt`, keyed by the model: the simulator's libraries and the part's whole configuration) for later runs |
| `NVGPU_LEAN_ACCEL_OPTIMIZE=1` | with `NVGPU_LEAN_ACCEL`: each lifted kernel compiled with NVVM's and ptxas's optimizers from its first build (`0`: never). Unset, a kernel is compiled at -O0 first (several times faster to compile, for test-sized launches that run briefly) and again optimized in the background once launched `NVGPU_LEAN_ACCEL_TIER` times (default 8), its later launches taking the optimized cubin; the results are the same |
| `NVGPU_LEAN_ACCEL_NVVM_O0=0` | with `NVGPU_LEAN_ACCEL`: a kernel's first build has NVVM optimize (ptxas stays at -O0); by default NVVM is at -O0 there, which a cold Dew cell built 4x faster (optimized PTX makes ptxas -O0 slower) |
| `NVGPU_LEAN_ACCEL_FIRST_SECONDS=N` | with `NVGPU_LEAN_ACCEL`: how long a first build's ptxas -O0 may run before it is stopped and the kernel built optimized instead (300 by default; 0: no limit); ptxas -O0 has held tens of GB for half an hour on a large lifted kernel |
| `NVGPU_LEAN_ACCEL_FIRST_KB=K` | with `NVGPU_LEAN_ACCEL`: the resident memory, in KiB, a first build's assembly (nvcc and its ptxas -O0) may take before it is stopped and the kernel built optimized instead (by default the least of the machine's memory, the cgroup limit on the process's path and `NVGPU_LEAN_MEMORY_BYTES`, shared by the background builds and one more; 0: no limit); with `NVGPU_LEAN_ACCEL_OPTIMIZE=0` a kernel past either cap is left to the simulator |
| `NVGPU_LEAN_MEMORY_BYTES=B` | the memory a scheduler gives the process, in bytes, where its cgroup sets no limit (a fleet task's reservation): bounds `NVGPU_LEAN_ACCEL_FIRST_KB`'s default |
| `NVGPU_LEAN_ACCEL_JOBS=N` | with `NVGPU_LEAN_ACCEL`: at a module's first accelerated launch, its other kernels that name their block size (`.reqntid`/`.maxntid`) are lifted and compiled N at a time in the background, before their own launches (default: a third of the CPUs, at most 8; `0`: each kernel built at its first launch) |
| `NVGPU_LEAN_LISTING_WHOLE` | the largest cubin, in bytes, listed whole when loaded (default 4 MB); a larger one is listed a function at a time |
| `NVGPU_LEAN_ACCEL_NOSIM=1` | with `NVGPU_LEAN_ACCEL` and `NVGPU_LEAN_TIMED=1`: a launch whose shape has no time kept fails instead of running in the simulator |
| `NVGPU_LEAN_ACCEL_PREPARE=1` | with `NVGPU_LEAN_ACCEL`, no GPU needed: every launch runs in the simulator (timed with `NVGPU_LEAN_TIMED=1`), each kernel is lifted and compiled for the target and the harness built, all into the cache, with each shape's time; a later accelerated run with the same cache compiles nothing and simulates none of the shapes it holds. The launches are the simulator's: a kernel that cannot be lifted is noted and left out of the cache, and the program goes on (its accelerated run fails that launch) |
| `NVGPU_LEAN_ACCEL_SIMULATE=a,b` | with `NVGPU_LEAN_ACCEL`: kernels whose names hold any of these substrings run in the simulator, as a kernel the lifter cannot take does |
| `NVGPU_LEAN_ACCEL_TIMEOUT=S` | with `NVGPU_LEAN_ACCEL`: a lifted kernel still running after S seconds (default 300; 0 none) stops its harness and fails its launch, naming it |
| `NVGPU_LEAN_ACCEL_WARN=S` | with `NVGPU_LEAN_ACCEL`: a pipelined lifted run still going after S seconds (default 120; 0 never) named on the harness's serve.log, then every ten minutes |
| `NVGPU_LEAN_STALL_SECONDS=S` | no stream operation finished for S seconds while work waits (default 300; 0 never): what waits, on standard error, once a stall: each running operation and its thread (a graph's node too), each stream's head and queue, the device lock's holder, the gang launches waiting |
| `NVGPU_LEAN_ACCEL_CHECK=1` | every accelerated launch also simulated from the same memory and the results compared; one that differs is reported with its directory, kept with the simulator's result as `final.bin` (`tools/lift/main.cu` compares against it); a comma-separated list of substrings checks only the kernels whose names hold one |
| `NVGPU_LEAN_ACCEL_SPILL=1` | accelerated launches take the device's memory through files each time (`global.bin`, `module.bin`) instead of keeping it on the host's GPU between launches (`harness.h`'s resident memory: a launch sends only the 64 KB pages written since, a read fetches only the pages it covers, through a fixed 64 MB shared-memory window; a device-to-device copy or a set is made on the host's GPU, and a host read or write of at most a page goes straight to it where no byte is newer on the emulator's side; resident launches are pipelined, the harness answering each once its fault word is back, their failures reported by the next synchronize); a comma-separated list of substrings spills only the kernels whose names hold one, the rest resident |
| `NVGPU_LEAN_ACCEL_HELPERS=N` | the harness's helper CTAs beside each launch (`all`: as many as fit); none by default |

## How it works

* `cuda.c` keeps the driver's bookkeeping: each device, its primary context and its device memory
  (device g's first fit from 16 TiB up, the devices' ranges end to end; module data past the part's
  memory), the calling thread's device (its current context's, or for an address the device whose
  window holds it), page-locked host memory, virtual
  memory reservations and pools, errors, and the entry points by name (`cuGetProcAddress`, with
  the older ABIs a runtime of an earlier CUDA asks for).
* `managed.h`: managed memory, device memory the host maps at the same address: the host's
  mapping holds its bytes between device work, a launch takes the pages the host changed and
  gives back the pages it changed (the host must not touch memory a running kernel writes: no
  concurrent managed access); mapped page-locked memory (`CU_MEMHOSTALLOC_DEVICEMAP`) is kept the
  same way, and so is registered host memory (`cuMemHostRegister`), at a device address of its own
  (`cuMemHostGetDevicePointer`'s; `CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM` is 0).
* `tex.h`: CUDA arrays (pitch-linear device memory, which a texture or surface instruction cannot
  tell from the hardware's block-linear layout), mipmapped arrays (their levels one after another in
  one allocation, a layered or cubemap level's layers or faces together) and texture and surface
  objects over arrays, mipmapped arrays, linear and pitched memory (each the device's table entry
  its handle names, `Device.setTextures`, as the simulator's texture unit reads them,
  `NV/Machine/Texture.lean`), and views of arrays and mipmapped arrays in another texel format or of
  some of their layers or mipmap levels; 2D and 3D copies reach arrays. Block-compressed 2D arrays
  (BC1 to BC7) are rows of 4x4 blocks; textures over them decode BC1 to BC5 (unsigned), BC6H and
  BC7 as an A100 and a GH200 do, and so do block-compressed views of a 2D array of two or four
  32-bit words a block (alpha zero for BC4, BC5 and BC6H, as through the GPUs' views); views of a
  cubemap array are refused, as the GPUs refuse them. sRGB textures (8-bit or BC1 to BC3 sRGB) read their colour through the GPU's own
  table, point-sampled; texels past the edge under border addressing read the border colour.
* `module.h`: modules and libraries. An image is a cubin, a fat binary (or cudart's wrapper of
  one, as `__cudaRegisterFatBinary` hands it over), or PTX. The driver's choice from a fat binary:
  the device's architecture's cubin (`sm_XYa` only on that architecture, `sm_XY` on its major with
  an equal or older minor), else the newest PTX not newer than the device, compiled by `ptxas` as
  the driver JITs it. The cubin is listed with `cuobjdump` (`-sass`, `-elf`) and kept in the cache,
  so a library's modules are prepared once per machine. A cubin larger than
  `NVGPU_LEAN_LISTING_WHOLE` bytes (4 MB unless set) has only its ELF listing made and read; its
  functions' numbers (`cuFuncGetAttribute`, occupancy, parameters) come from their ELF attributes,
  and a function is listed (`cuobjdump -sass -fun`) when its kernel is first made for a launch, with
  the device functions it calls. NCCL's 108 MB cubin lists as 1.6 GB of SASS: read whole, a question
  about one of its kernels cost 172 s and 4.6 GB per device. A library (`cuLibraryLoadData`, how cudart
  registers every fat binary of a program and of the libraries it links) is read when one of its
  kernels or variables is first used. The Lean side reads a module once (`SASS.Read.Module`),
  places its `__device__` and `__constant__` data in device memory (so `cuModuleGetGlobal` and
  `cudaMemcpyToSymbol` reach what kernels read), and makes kernels by name.
* `stream.h`: work (launches, copies, sets, host functions, event records and waits, stream-ordered
  frees, memory-value operations, graph launches) is queued per stream; each created stream runs
  its queue in order on its own thread, the legacy default stream in the caller's thread after
  every blocking stream's work. An event wait waits for the recording it saw when enqueued. The
  device runs one piece of work at a time. Copies from host memory the driver does not know
  (pageable) return when done, as the driver's do.
* `graph.h`: graphs (kernel, copy, set, host, empty, child, event, allocation, batch
  memory-operation and conditional nodes, whose handle a kernel sets with the device runtime's
  `cudaGraphSetConditional`; the generic `cuGraphAddNode`), instantiation in an order that respects
  every dependency, updates of an executable graph, and stream capture across streams joined by
  events.
* `tmap.h`: `cuTensorMapEncodeTiled`/`Im2col` write the model's own descriptor
  (`NV.Async.TensorMap.encode`), checked as the driver documents (`TensorMap.invalid?`).
* `runtime_tables.h`: the tables the runtime (cudart) asks the driver for before anything else,
  as ZLUDA defines them (MIT or Apache-2.0; its commit cited in the file), and the entries of them
  CUDA 13's cuBLASLt calls (the current context set and read, a context's identifier).
* `Device/Api.lean` is the Lean side's C ABI: device memory, modules, kernels, launches, tensor
  maps. Kernels run on the one engine, `NV.Core`, functional (`Launch.functional`) or timed. A
  failed launch leaves the device unusable, as a GPU's context would be.
* Device attributes are the parts' Nsight Compute captures (`attributes/*.txt`) or, for parts not
  captured, inferred from them (sources in each file),
  compiled into `parts.h` by `gen.py`, which also writes the entry-point table (`procs.h`): every
  function the shim defines, and a stub naming itself for every other one `cuda.h` declares.
* `nvml.c` serves the public NVML API from what the driver of any process publishes in
  `/dev/shm/nvgpu-lean-$UID` (`state.h`): memory in use, processes, whether a launch is running.
  What an emulated device has no value for (temperature, power, fans, ECC) is not supported.
  `smi.c` is a `nvidia-smi` over the public API: the default panel, `-L`, `-q` and
  `--query-gpu=… --format=csv`.
* `nvml.c` and `smi.c` show every device.
* `jax_check.py` runs JAX programs (matmuls, a softmax, a transformer's loss and gradients) and
  bit-compares two runs' outputs: the emulated device's with a real GPU's. With JAX 0.12.0.1
  (`jax[cuda12]`), all 11 outputs of the emulated H100 equal a GH200's bit for bit, and all 11 of
  the emulated A100 an A100-SXM4-40GB's (2026-11-21; the device-jax row's outputs against
  `jax_check.py run` on each GPU). The emulated device provides the driver only: XLA's GEMMs use NVIDIA's math
  libraries, which `jax[cuda12]` installs as `nvidia-*-cu12` wheels; an environment without them
  (a host with no CUDA toolkit) must install them and put their `lib` directories on
  `LD_LIBRARY_PATH`, or XLA's compile fails.
* `torch_check.py` runs the same kind of programs through PyTorch. Its softmax, reductions and
  layer_norm cases (PyTorch 2.9.1, CUDA 12.9 wheels: sums, max, argmax, variance, logsumexp,
  cumsum, GELU, exp and tanh, a layer norm) on the emulated H100 and A100 equal a GH200's and an
  A100-SXM4-40GB's bit for bit, 12 of 12 outputs each (the device-torch row's outputs against
  `torch_check.py run` on each GPU).
* Accelerated (`NVGPU_LEAN_ACCEL`), on an A100-SXM4-40GB: `jax_check.py` on the emulated H100
  equals a GH200's bit for bit and on the emulated A100 the A100's (11 of 11 each), and
  `torch_check.py`'s softmax, reductions and layer norm on the emulated H100 a GH200's and on the
  emulated A100 the A100's (12 of 12 each). Once its 60 kernels are compiled (136 s, once, cached),
  the transformer case's 60 launches run in 1.3 s (0.2 s on the A100 itself). A two-layer
  transformer's three Adam steps (325 launches) on the emulated A100 equal the A100's bit for bit,
  every parameter: 3.4 s with the memory resident, 15.2 s through files.

## A mesh

`NVGPU_LEAN_GPU=b200x8` gives eight devices in one process, as an HGX board's GPUs are to a
program: each its own memory, contexts, streams and loaded modules, every pair peers
(`cuDeviceCanAccessPeer`), copies between them stream-ordered work through the host. A kernel
runs on its stream's device and reads and writes a peer's memory through the peer's pointers, as
over NVLink (the devices' memories lie end to end in its address space; a peer's bytes are timed
as the device's own, not at the link's latency); the devices run one piece of work at a time
between them. A kernel that may wait on another device (a load or atomic at system scope: a flag a
peer stores to its memory, polled) is the exception: its launches on several devices at once run
as one gang launch (`stream.h`'s `runGang`, `Device.launchGang`), each part with its own CTA
indices and parameters, so kernels that wait on each other progress together. A launch waits, with
no limit, for the same kernel (by name) and shape on every other device with a live context; a peer
that never comes is a deadlock, as on the hardware, and every 10 s the wait names the devices it
waits for (`NVGPU_LEAN_GANG_MS=N`: after N ms the launches that came run as the gang without the others, naming them,
as GPUs would have started them: a rank whose host failed launches nothing, and the rest take the kernel's own
cancellation exit;
`NVGPU_LEAN_GANG=0`: no gangs). A gang runs on the simulator, on
the first device's SMs, L2 and DRAM, and every device in it advances by its time; `test gang`
(`check.sh`, two H100s and an H100 with an H200) checks two kernels that each wait for the other.
Collectives run on the emulated NCCL, `libnccl.so.2` (`nccl.c`, NCCL 2.32.6's ABI): each call is
stream-ordered work that meets the other ranks' calls and is performed through the host, with
reductions in rank order (deterministic, not NVIDIA's ring order). XLA dlopens `libnccl.so.2`; a
program loads ours first (`ctypes.CDLL("libnccl.so.2")` after `import jax`, before the backend
starts), as `mesh_check.py` does. `mesh_check.py` runs JAX on two H100s and eight B200s (the
`mesh` row): per-device programs, pmap, shard_map, and psum, pmax, all_gather, psum_scatter,
ppermute and all_to_all, bit for bit against numpy.

A mesh keeps time: each device's clock is the cycles its kernels ran; a collective starts when its
last rank's device reaches it, takes its time on the part's links (`LinkParams`: NVLink or PCIe
bandwidth from NVIDIA's documents; per collective kind and protocol a latency and a share of that
bandwidth, in the form of NCCL's own tuning model, fitted to native NCCL on two H100 SXMs;
`Device.collectiveNs`), and every rank's device waits until it ends. A two-GPU fit measures no
per-step latency, so a collective on more GPUs takes two GPUs' latency. A collective's time is its
own: kernels running beside it on the GPU, which slow NCCL's, are not modelled. With
`NVGPU_LEAN_VERBOSE` each collective's start and time are printed, and at exit each device's
simulated time (a step's time is the largest).

## From a process with no GPU

The `nvgpu_lean` package (a bundle's `python/`) runs JAX programs on an emulated GPU for a process
that has none. `on_gpu(fn, "sm_100a")` is `fn` with each call traced where it is made (under the caller's
contexts), exported for CUDA (`jax.export`) and run on that target's emulated part through a host
callback, so it composes with `jax.jit` in the CPU's program: a Pallas kernel so runs as `ptxas`
compiled it, on the simulator, where an interpreter would run its Python. Under it, `Emulator` is a
server process holding one part (`Emulator.for_target`, the part `PARTS` names for the target, started
once per process under the bundle's `env.sh`), which compiles each program once and runs it on NumPy
arguments. With `NVGPU_LEAN_LAUNCH_CACHE` in the environment a launch run before simulates nothing.

On a machine with a GPU of its own, `. nvgpu-lean/accel.sh TOOLS` before `env.sh` turns the
accelerated mode on for that GPU: `NVGPU_LEAN_ACCEL` from its compute capability, the host's libcuda
for the harness, and the pinned CUDA compiler tools installed once under `TOOLS`: CUDA 13's, or where
the host's driver is older than CUDA 13 (a 570.x driver is CUDA 12.8, and refuses CUDA 13's cubins as
invalid images) CUDA 12.9's under `TOOLS/cuda12` (`NVGPU_LEAN_ACCEL_CUDA=12` or `13` picks one).

A profiler finds the bundle's own libcupti (`cupti.c`, loaded under the names XLA's CUDA plugins open,
`libcupti.so.13` and `.12`): `jax.profiler` traces and JAX's profile-guided latency estimator see each
launch's kernel, with its call's annotations, timed by the emulated device (its clock's cycles over the
launch at the part's clock; an accelerated launch's under `NVGPU_LEAN_TIMED=1`, else the time the driver
took to run it). It serves CUPTI's callback API for kernel and graph launches and linear copies and sets,
and kernel, copy, set, driver API and external correlation records (PyTorch's profiler ties kernels to
its ops by the last); the hardware counter (profiler) APIs answer that they are not supported. Every function of CUPTI's headers is exported under
NVIDIA's symbol version, so PyTorch, linked against NVIDIA's `libcupti.so.13`, loads against it.

Each commit on `main` publishes its bundle as the release `bundle-<commit>`
(`.github/workflows/bundle.yml`), built on Ubuntu 22.04 (glibc 2.35 or newer).

## Not provided

cuBLASLt's kernels that copy through tensor maps (TMA) on a B200 or with bfloat16 operands on an
H100 (PyTorch's bfloat16 matmuls): a B200 TF32 product's kernel reads shared memory under 128-byte
swizzling with 32-byte atomicity, which is not modelled, and forms its store's map address from
constant bank 0's word 0x110, which the device does not set (on sm_100a ptxas reads a `.const`
variable's address at 0x120 and the parameters' at 0x348; what 0x110 holds is not known); the H100
bfloat16 kernel's map is not where the device reads it either. Such a launch fails, naming why; a
copy through a tensor map of 128 zero bytes fails as not supported. cuBLASLt's float32 and float64
products on an H100 and a B200, and its TF32 products on an H100, run and equal the host's (the
`device-cublaslt` row: `cublaslt_check.c`), and PyTorch's float32 matmul runs (`device-torch`).
IPC, a mipmapped
texture's fetches by gradients (`TXD`), textures over signed BC4 and BC5 arrays (their palettes'
in-between entries are the GPU's own and not yet pinned down), linear filtering of sRGB texels,
seamless cubemap filtering, block-compressed views of other than 2D arrays, views of layered or
mipmapped cubemaps, external memory and semaphores, and kernels dereferencing host memory other than mapped page-locked
memory (`cuMemHostAlloc` with `CU_MEMHOSTALLOC_DEVICEMAP`, `cudaHostAllocMapped`, which kernels
reach at its host address as they do managed memory, and which takes device memory) or registered
memory (at its device pointer): each fails with a CUDA error naming it.
