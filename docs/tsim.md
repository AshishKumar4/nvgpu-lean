# tsim: the engine's timing in C++

`tools/tsim` times a launch as `NV.Core.Engine` does, in C++, from a recording of the launch's functional run.
Lean stays the one source of what instructions do and of every parameter: the recording carries the part's derived
configuration (`Memory.Config`, the engine's `Params`), each instruction's static timing facts, and each warp's
issues with what they asked of the machine (requests' lanes and addresses, synchronizing operations, asynchronous
operations expanded as the async units time them). tsim decides only when things happen.

## Using it

- `lake exe sim SPEC --tsim DIR` records each launch of a spec (`DIR/N.tsim`); `tsim DIR/*.tsim` prints their reports
  as `lake exe sim` prints the timed engine's.
- On the emulated device, `NVGPU_LEAN_TSIM=$NVGPU_LEAN_HOME/bin/tsim` times every timed launch with tsim
  (`NV.Core.TsimRun`): the launch runs functionally and recorded, its machine (caches, L2 tags, clock) goes with
  the recording, and the machine after it and the counters come back. `NVGPU_LEAN_TSIM_CHECK=1` also times it in
  the engine and compares the two reports (`tsim check: identical`); `NVGPU_LEAN_TSIM_KEEP=DIR` keeps the
  recordings. `validation/heldout/run.sh` takes `TSIM=1`, `TSIM_CHECK=1`, `TSIM_KEEP=DIR`.
- `tsim --set config.NAME=N --set params.NAME=N --set timing.OPCODE.FIELD=N ...` times one recording with a
  configuration number or an opcode's timing (`latency`, `interval`, `readRelease`, `lateRead`, `holds`) changed
  (`config.NAME=+N` or `=-N` moves a configuration number from the recording's; `config.NAME=[N,…]` replaces a list,
  `config.OBJ.NAME=N` a number inside an object): a what-if in minutes, against the
  hour of a timed run. A change that holds is then made in the Lean parameters, where it
  belongs.
- `lake exe replay --retime PART MHZ SRC DST` rewrites a recording's configuration and parameters for PART at MHZ
  (`NV.Core.Tsim.retime`, the engine's own derivation): one functional run's recordings, each timed at the clock its
  kernel ran at. The tsim row checks a retimed recording against the engine run at that clock.
- `tsim --clocks FILE` writes each clock read's issue cycle (the value the kernel read: `%clock64`, or the global
  timer's cycle), by CTA, warp and instruction: a microbenchmark that times itself with clock reads (a calibration
  bench recorded from its spec) is measured from a replay, under any `--set`, in minutes.
- Each quantum's per-SM phase, and the decoding of a recording's warps, run on `TSIM_THREADS` threads (default: the
  machine's). The SMs of a quantum touch only their own state there, as the engine's workers do, so the count does
  not change a report. `TSIM_PROFILE=1` prints, to standard error, where a replay's wall time went, each SM's CTAs
  and the last to finish, the DRAM channels' balance, the issue mix, and the 30 instructions whose warps waited
  longest to issue them, with each one's issues and its cycles an issue by stall reason (a reason a cycle, counted at
  the instruction that waited, as ncu samples them; the report's stalls line, the engine's, gives each wait wholly to
  its last reason).
  `TSIM_CODE=LO:HI` (hex byte offsets) lists the instructions there with their control words and register footprints.
- Measured on a Modal 8-CPU container, H100 `short_conv` (270563 cycles): 42 s at 8 threads and 104 s at one, where
  the engine's timed run took 661 s; the same report at both thread counts.

## What is checked

The `tsim` CI row records example launches and compares tsim's report with the timed engine's line for line
(cycles, SMs active, instructions, memory traffic, stalls); every case must match. Identical as of ed1b4c53: axpy,
reduce, barred, welford, mma_sync on H100, A100 and B300; TMA with wgmma (gemm_tma_wgmma) and a cluster's
distributed shared memory (cluster_dsmem) on H100; a fence waiting for bulk copies (fence_copies), tcgen05 MMA
(tcgen05_gemm) and a CTA pair's (tcgen05_pair) on B200. barwg, control, skipbranch, popc_hist, special and min3 on
H100 were identical in earlier runs of the row.

## What it cannot replay

tsim replays the recorded run's control flow. Where a warp's path depends on how other warps' operations interleave
in time, the path the timing takes may not be the recorded one:

- `try_wait` spins: handled. A wait the timing answers otherwise than the recording gets its path made through
  the spin loop (branches on the wait's predicate, sleeps, retries) until it meets the recording's again.
- An atomic whose value steers control flow (the last CTA to finish sums the partials, a work queue): not
  replayable; `reduce_grid` is the example. Such a kernel times the recorded path.
- A warp reading the clock or `%smid` into control flow or addresses: the recorded values.
