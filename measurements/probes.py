"""Probes of a GPU through its driver alone (PTX the driver compiles; no toolkit), each section run unless PROBE_ONLY
names others (comma-separated):
- shfl: a shuffle's latency, one warp's dependent chain of shfl.sync.bfly.
- shfl_tput: shuffles' throughput, one CTA of 1 to 32 warps, eight independent chains a warp.
- drain: a CTA's residency after its last stores (one CTA an SM at a time, dynamic shared memory past half the SM's): its
  start spacing per SM by CTA size and stores of 16 bytes a thread to lines no other CTA writes.
- ctarate: the GPU's CTA dispatch, PROBE_PER_SM CTAs an SM (64), each thread 0 stamping the global timer at its start
  and every warp spinning PROBE_SPINS cycles (0 and 2000): the starts' rate past the first quarter, by CTA size.
- ctagap: a CTA slot's turnover on its SM (a start less the latest end before it), by CTA size and work.
- ldsdep: shared loads' latency under load, one CTA of 1 to 32 warps of dependent LDS.32 or LDS.128 chains.
- loadlat: a global load's latency distribution under a streaming grid's load (PROBE_PER_SM CTAs of 512 threads an SM).
- rowbar: a row-wise kernel's shape (512-thread CTAs, a 16-byte load a thread, a warp reduction, a barrier, a store):
  its CTAs' warps' load spread and the barrier's release past the CTA's start.
- PROBE_FLUSH=MB (bwcurve, bwilp): that much other memory written before each launch, its source out of the L2;
  bwilp also times each launch by events (bytes over its time).
- bwcurve: DRAM's loaded latency against its read rate (512-thread CTAs, 1 to 8 dependent loads a thread, 1 to 4
  resident an SM); bwilp the same with four independent loads a thread.
- bwgap: bwilp (1, 2 and 4 resident, or one load a thread) with each CTA's slot turnover taken apart: thread 0's
  stamps, then a gpu-scope fence (the stamps acknowledged) and a clock read: the fence's wait (the stamps' write
  under the stream's load), the next CTA's start on the SM past it (the exit and the relaunch), and the spread of
  the CTA's warps' last load arrivals. Four resident also with no shared memory at the largest and the smallest
  shared-memory carveout (the L1's size apart from a CTA's shared memory). Each case runs twice, the first warming
  its launch (PROBE_WARM=0 skips it); PROBE_RAW=PATH.csv.gz keeps every CTA's record. One and four resident also with
  the lines a burst assigned to the SMs the other way (inter=1: each warp's 512 bytes the CTAs' side by side).
- bwlat: one CTA an SM's loaded latency taken apart: bwgap's kernel alone (one CTA) and as one wave, one load a thread
  and four, with the L1 a CTA's largest shared memory leaves and with the L1 whole, the L2 flushed by a memset (its
  lines left written) and by a read (clean).
- l2bulk (sm_90 and later): an L2 slice's service to the SMs through the TMA, every CTA streaming 2 MB out of its own
  64 KiB window of an L2-resident buffer (no two CTAs read a line, so the L2's request coalescer merges nothing) in
  16 KiB bulk copies, four in flight, one CTA an SM and two; GB/s by the global timer over all CTAs.
- launchgap: a stream's spacing between one-CTA kernels' starts (global timer) and an empty graph's launch.
- chase: DRAM's latency distribution, one thread chasing a random cycle of PROBE_CHASE_LINES 128-byte lines (2^22, 512 MiB;
  under 2^20 the cycle stays in the L2 and the probe reads its hit latency) (L2-cached
  loads, the cycle far past any L2), each load's cycles the spacing of the clock reads it separates (a refresh blocking
  a bank shows as a tail).
Prints `probe key=value` lines; clock64 cycles, global-timer nanoseconds. PROBE_REPS repeats (5)."""
import ctypes, os, statistics, sys
REPS = int(os.environ.get("PROBE_REPS", "5"))
ONLY = os.environ.get("PROBE_ONLY", "")
want = lambda k: not ONLY or k in ONLY.split(",")

cu = ctypes.CDLL("libcuda.so.1")
def ck(r, what):
    if r != 0:
        s = ctypes.c_char_p(); cu.cuGetErrorString(r, ctypes.byref(s)); sys.exit(f"{what}: {r} {s.value}")

PTX = r"""
.version 8.0
.target sm_80
.address_size 64
.extern .shared .align 16 .b8 pad[];
.visible .entry shfl_lat(.param .u64 out, .param .u32 seed) {
  .reg .b32 %v; .reg .b64 %t0, %t1, %d, %p; .reg .pred %z; .reg .b32 %rt;
  ld.param.u32 %v, [seed];
  mov.u32 %rt, %tid.x;
  add.u32 %v, %v, %rt;
  bar.warp.sync 0xffffffff;
  mov.u64 %t0, %clock64;
""" + "".join("  shfl.sync.bfly.b32 %v, %v, 1, 31, -1;\n" for _ in range(128)) + r"""
  mov.u64 %t1, %clock64;
  setp.ne.u32 %z, %rt, 0;
  @%z bra DONE;
  ld.param.u64 %p, [out];
  sub.u64 %d, %t1, %t0;
  st.global.u64 [%p], %d;
  st.global.u32 [%p+8], %v;
DONE:
  ret;
}
.visible .entry shfl_tput(.param .u64 out, .param .u32 seed) {
  .reg .b32 %v<8>; .reg .b64 %t0, %t1, %d, %p, %off; .reg .pred %z; .reg .b32 %rt, %lane, %w;
  ld.param.u32 %v0, [seed];
  mov.u32 %rt, %tid.x;
  add.u32 %v0, %v0, %rt; add.u32 %v1, %v0, 1; add.u32 %v2, %v0, 2; add.u32 %v3, %v0, 3;
  add.u32 %v4, %v0, 4; add.u32 %v5, %v0, 5; add.u32 %v6, %v0, 6; add.u32 %v7, %v0, 7;
  bar.sync 0;
  mov.u64 %t0, %clock64;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  shfl.sync.bfly.b32 %v0, %v0, 1, 31, -1;
  shfl.sync.bfly.b32 %v1, %v1, 1, 31, -1;
  shfl.sync.bfly.b32 %v2, %v2, 1, 31, -1;
  shfl.sync.bfly.b32 %v3, %v3, 1, 31, -1;
  shfl.sync.bfly.b32 %v4, %v4, 1, 31, -1;
  shfl.sync.bfly.b32 %v5, %v5, 1, 31, -1;
  shfl.sync.bfly.b32 %v6, %v6, 1, 31, -1;
  shfl.sync.bfly.b32 %v7, %v7, 1, 31, -1;
  mov.u64 %t1, %clock64;
  and.b32 %lane, %rt, 31;
  setp.ne.u32 %z, %lane, 0;
  @%z bra TDONE;
  shr.u32 %w, %rt, 5;
  ld.param.u64 %p, [out];
  sub.u64 %d, %t1, %t0;
  mul.wide.u32 %off, %w, 16; add.u64 %p, %p, %off;
  st.global.u64 [%p], %d;
  add.u32 %v0, %v0, %v1; add.u32 %v2, %v2, %v3; add.u32 %v4, %v4, %v5; add.u32 %v6, %v6, %v7;
  add.u32 %v0, %v0, %v2; add.u32 %v4, %v4, %v6; add.u32 %v0, %v0, %v4;
  st.global.u32 [%p+8], %v0;
TDONE:
  ret;
}
.visible .entry ctarate(.param .u64 stamp, .param .u32 spin) {
  .reg .b32 %rt, %rc, %n; .reg .b64 %g, %a, %off, %c0, %c1, %e; .reg .pred %z, %more;
  mov.u32 %rt, %tid.x; mov.u32 %rc, %ctaid.x;
  ld.param.u32 %n, [spin];
  setp.ne.u32 %z, %rt, 0;
  @%z bra SPIN;
  mov.u64 %g, %globaltimer;
  ld.param.u64 %a, [stamp];
  mul.wide.u32 %off, %rc, 8; add.u64 %a, %a, %off;
  st.global.u64 [%a], %g;
SPIN:
  mov.u64 %c0, %clock64;
SL:
  mov.u64 %c1, %clock64;
  sub.u64 %e, %c1, %c0;
  cvt.u64.u32 %off, %n;
  setp.lt.u64 %more, %e, %off;
  @%more bra SL;
  ret;
}
.visible .entry ctagap(.param .u64 stamp, .param .u32 iters) {
  .reg .b32 %rt, %rc, %n, %i, %x, %sm; .reg .b64 %a, %off, %c0, %c1, %v; .reg .pred %z, %more;
  mov.u32 %rt, %tid.x; mov.u32 %rc, %ctaid.x;
  ld.param.u32 %n, [iters];
  mov.u64 %c0, %clock64;
  mov.u32 %x, %rt; mov.u32 %i, 0;
GL:
  setp.lt.u32 %more, %i, %n;
  @!%more bra GE;
  mad.lo.u32 %x, %x, 1664525, 1013904223;
  add.u32 %i, %i, 1;
  bra GL;
GE:
  bar.sync 0;
  setp.ne.u32 %z, %rt, 0;
  @%z bra GDONE;
  mov.u64 %c1, %clock64; mov.u32 %sm, %smid;
  ld.param.u64 %a, [stamp];
  mul.wide.u32 %off, %rc, 32; add.u64 %a, %a, %off;
  st.global.u64 [%a], %c0; st.global.u64 [%a+8], %c1;
  cvt.u64.u32 %v, %sm; st.global.u64 [%a+16], %v;
  cvt.u64.u32 %v, %x; st.global.u64 [%a+24], %v;
GDONE:
  ret;
}
.visible .entry loadlat(.param .u64 buf, .param .u64 out, .param .u32 iters, .param .u64 stride) {
  .reg .b32 %rt, %lane, %k, %n, %acc, %w, %nw; .reg .b64 %a, %s, %o, %off, %c0, %c1, %d, %gt; .reg .pred %z, %more;
  .reg .b32 %x<4>;
  mov.u32 %rt, %tid.x; and.b32 %lane, %rt, 31;
  mov.u32 %w, %ctaid.x; mov.u32 %nw, %ntid.x; shr.u32 %nw, %nw, 5;
  mad.lo.u32 %w, %w, %nw, 0; shr.u32 %k, %rt, 5; add.u32 %w, %w, %k;
  ld.param.u32 %n, [iters]; ld.param.u64 %s, [stride];
  mov.u32 %k, %ctaid.x; mov.u32 %nw, %ntid.x; mad.lo.u32 %k, %k, %nw, %rt;
  mul.wide.u32 %off, %k, 16; ld.param.u64 %a, [buf]; add.u64 %a, %a, %off;
  mul.wide.u32 %off, %w, 8; mul.lo.u64 %off, %off, 64; ld.param.u64 %o, [out]; add.u64 %o, %o, %off;
  mov.u32 %acc, 0; mov.u32 %k, 0;
LL:
  setp.lt.u32 %more, %k, %n;
  @!%more bra LE;
  mov.u64 %c0, %clock64;
  ld.global.v4.u32 {%x0, %x1, %x2, %x3}, [%a];
  add.u32 %acc, %acc, %x0; add.u32 %acc, %acc, %x3;
  mov.u64 %c1, %clock64;
  setp.ne.u32 %z, %lane, 0;
  sub.u64 %d, %c1, %c0;
  @!%z st.global.u64 [%o], %d;
  add.u64 %o, %o, 8; add.u64 %a, %a, %s; add.u32 %k, %k, 1;
  bra LL;
LE:
  setp.eq.u32 %z, %acc, 12345;
  @%z st.global.u32 [%a], %acc;
  ret;
}
.visible .entry ldsdep(.param .u64 out, .param .u32 steps, .param .u32 wide) {
  .shared .align 16 .b32 sm[4096];
  .reg .b32 %rt, %nt, %i, %n, %p, %v, %q, %wd, %lane, %b, %ad, %acc, %x<4>; .reg .b64 %c0, %c1, %d, %o, %off; .reg .pred %z, %more, %isw;
  mov.u32 %rt, %tid.x; mov.u32 %nt, %ntid.x; ld.param.u32 %n, [steps]; ld.param.u32 %wd, [wide];
  mov.u32 %b, sm;
  setp.ne.u32 %isw, %wd, 0;
  mov.u32 %i, %rt;
FILL:
  setp.lt.u32 %more, %i, 4096;
  @!%more bra FDONE;
  add.u32 %v, %i, 128; and.b32 %v, %v, 4095; shl.b32 %v, %v, 2;
  shl.b32 %q, %i, 2; add.u32 %ad, %b, %q; st.shared.u32 [%ad], %v;
  add.u32 %i, %i, %nt;
  bra FILL;
FDONE:
  bar.sync 0;
  and.b32 %lane, %rt, 31;
  shl.b32 %p, %lane, 4;
  @!%isw shl.b32 %p, %lane, 2;
  mov.u32 %i, 0; mov.u32 %acc, 0; mov.u32 %x1, 0; mov.u32 %x2, 0; mov.u32 %x3, 0;
  mov.u64 %c0, %clock64;
DL:
  setp.lt.u32 %more, %i, %n;
  @!%more bra DE;
  add.u32 %ad, %b, %p;
  @%isw ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%ad];
  @!%isw ld.shared.u32 %x0, [%ad];
  mov.u32 %p, %x0; add.u32 %acc, %acc, %x1; xor.b32 %acc, %acc, %x2; add.u32 %acc, %acc, %x3;
  add.u32 %i, %i, 1;
  bra DL;
DE:
  mov.u64 %c1, %clock64;
  setp.ne.u32 %z, %lane, 0;
  @%z bra DDONE;
  shr.u32 %q, %rt, 5;
  ld.param.u64 %o, [out]; mul.wide.u32 %off, %q, 16; add.u64 %o, %o, %off;
  sub.u64 %d, %c1, %c0; st.global.u64 [%o], %d; add.u32 %p, %p, %acc; st.global.u32 [%o+8], %p;
DDONE:
  ret;
}
.visible .entry rowbar(.param .u64 src, .param .u64 dst, .param .u64 out, .param .u32 nostore) {
  .reg .b32 %rt, %rc, %lane, %w, %x<4>, %y, %ns, %sm; .reg .b64 %a, %b, %o, %off, %c0, %c1, %c2, %v; .reg .pred %z, %skip;
  .shared .align 4 .b32 part[16];
  mov.u32 %rt, %tid.x; mov.u32 %rc, %ctaid.x; and.b32 %lane, %rt, 31; shr.u32 %w, %rt, 5;
  mov.u64 %c0, %clock64;
  mul.wide.u32 %off, %rc, 8192; cvt.u64.u32 %a, %rt; shl.b64 %a, %a, 4; add.u64 %off, %off, %a;
  ld.param.u64 %a, [src]; add.u64 %a, %a, %off;
  ld.global.v4.u32 {%x0, %x1, %x2, %x3}, [%a];
  add.u32 %y, %x0, %x1; add.u32 %y, %y, %x2; add.u32 %y, %y, %x3;
  shfl.sync.bfly.b32 %x0, %y, 16, 31, -1; add.u32 %y, %y, %x0;
  shfl.sync.bfly.b32 %x0, %y, 8, 31, -1; add.u32 %y, %y, %x0;
  mov.u64 %c1, %clock64;
  setp.ne.u32 %z, %lane, 0;
  shl.b32 %x3, %w, 2; mov.u32 %x2, part; add.u32 %x3, %x3, %x2;
  @!%z st.shared.u32 [%x3], %y;
  bar.sync 0;
  ld.shared.u32 %x1, [part];
  mov.u64 %c2, %clock64;
  add.u32 %x0, %x0, %x1;
  ld.param.u64 %b, [dst]; add.u64 %b, %b, %off;
  ld.param.u32 %ns, [nostore]; setp.ne.u32 %skip, %ns, 0;
  @!%skip st.global.v4.u32 [%b], {%x0, %x1, %x2, %x3};
  @%z bra RDONE;
  ld.param.u64 %o, [out];
  mad.lo.u32 %x2, %rc, 16, %w; mul.wide.u32 %off, %x2, 32; add.u64 %o, %o, %off;
  st.global.u64 [%o], %c0; st.global.u64 [%o+8], %c1; st.global.u64 [%o+16], %c2;
  mov.u32 %sm, %smid; cvt.u64.u32 %v, %sm; st.global.u64 [%o+24], %v;
RDONE:
  ret;
}
.visible .entry bwcurve(.param .u64 src, .param .u64 out, .param .u32 unroll) {
  .reg .b32 %rt, %rc, %lane, %w, %u, %k, %acc, %x<4>, %sm; .reg .b64 %a, %o, %off, %c0, %c2, %v, %step; .reg .pred %z, %more;
  mov.u32 %rt, %tid.x; mov.u32 %rc, %ctaid.x; and.b32 %lane, %rt, 31; shr.u32 %w, %rt, 5;
  ld.param.u32 %u, [unroll];
  mov.u64 %c0, %clock64;
  mul.wide.u32 %off, %rc, 8192; mul.lo.u64 %off, %off, 1; cvt.u64.u32 %a, %u; mul.lo.u64 %off, %off, %a;
  cvt.u64.u32 %a, %rt; shl.b64 %a, %a, 4; add.u64 %off, %off, %a;
  ld.param.u64 %a, [src]; add.u64 %a, %a, %off;
  mov.u32 %acc, 0; mov.u32 %k, 0;
BL:
  setp.lt.u32 %more, %k, %u;
  @!%more bra BE;
  ld.global.v4.u32 {%x0, %x1, %x2, %x3}, [%a];
  add.u32 %acc, %acc, %x0; add.u32 %acc, %acc, %x3;
  add.u64 %a, %a, 8192; add.u32 %k, %k, 1;
  bra BL;
BE:
  bar.sync 0;
  mov.u64 %c2, %clock64;
  setp.ne.u32 %z, %rt, 0;
  @%z bra BDONE;
  ld.param.u64 %o, [out]; mul.wide.u32 %off, %rc, 32; add.u64 %o, %o, %off;
  st.global.u64 [%o], %c0; st.global.u64 [%o+8], %c2;
  mov.u32 %sm, %smid; cvt.u64.u32 %v, %sm; st.global.u64 [%o+16], %v; cvt.u64.u32 %v, %acc; st.global.u64 [%o+24], %v;
BDONE:
  ret;
}
.visible .entry bwilp(.param .u64 src, .param .u64 out) {
  .reg .b32 %rt, %rc, %acc, %x<16>, %sm; .reg .b64 %a, %o, %off, %c0, %c2, %v; .reg .pred %z;
  mov.u32 %rt, %tid.x; mov.u32 %rc, %ctaid.x;
  mov.u64 %c0, %clock64;
  mul.wide.u32 %off, %rc, 32768; cvt.u64.u32 %a, %rt; shl.b64 %a, %a, 4; add.u64 %off, %off, %a;
  ld.param.u64 %a, [src]; add.u64 %a, %a, %off;
  ld.global.v4.u32 {%x0, %x1, %x2, %x3}, [%a];
  ld.global.v4.u32 {%x4, %x5, %x6, %x7}, [%a+8192];
  ld.global.v4.u32 {%x8, %x9, %x10, %x11}, [%a+16384];
  ld.global.v4.u32 {%x12, %x13, %x14, %x15}, [%a+24576];
  add.u32 %acc, %x0, %x4; add.u32 %acc, %acc, %x8; add.u32 %acc, %acc, %x12; add.u32 %acc, %acc, %x3;
  bar.sync 0;
  mov.u64 %c2, %clock64;
  setp.ne.u32 %z, %rt, 0;
  @%z bra IDONE;
  ld.param.u64 %o, [out]; mul.wide.u32 %off, %rc, 32; add.u64 %o, %o, %off;
  st.global.u64 [%o], %c0; st.global.u64 [%o+8], %c2;
  mov.u32 %sm, %smid; cvt.u64.u32 %v, %sm; st.global.u64 [%o+16], %v; cvt.u64.u32 %v, %acc; st.global.u64 [%o+24], %v;
IDONE:
  ret;
}
.visible .entry bwgap(.param .u64 src, .param .u64 out, .param .u32 loads, .param .u32 inter) {
  .reg .b32 %rt, %rc, %lane, %w, %nl, %acc, %x<16>, %sm, %i, %sa, %pb, %iv, %nc; .reg .b64 %a, %o, %off, %c0, %c1, %c2, %c3, %g0, %v,
  %mn, %mx, %t, %st, %b1, %b2, %b3; .reg .pred %z, %two, %lead, %more, %lo, %hi, %il;
  mov.u32 %rt, %tid.x; mov.u32 %rc, %ctaid.x; and.b32 %lane, %rt, 31; shr.u32 %w, %rt, 5;
  mov.u64 %c0, %clock64; mov.u64 %g0, %globaltimer;
  ld.param.u32 %nl, [loads]; setp.gt.u32 %two, %nl, 1;
  mul.wide.u32 %off, %rc, 32768; cvt.u64.u32 %a, %rt; shl.b64 %a, %a, 4; add.u64 %off, %off, %a; mov.u64 %st, 8192;
  ld.param.u32 %iv, [inter]; setp.ne.u32 %il, %iv, 0; mov.u32 %nc, %nctaid.x;
  @%il mad.lo.u32 %iv, %w, %nc, %rc; @%il mul.wide.u32 %off, %iv, 512; @%il mul.wide.u32 %a, %lane, 16;
  @%il add.u64 %off, %off, %a; @%il mul.wide.u32 %st, %nc, 8192;
  ld.param.u64 %a, [src]; add.u64 %a, %a, %off; add.u64 %b1, %a, %st; add.u64 %b2, %b1, %st; add.u64 %b3, %b2, %st;
  mov.u32 %x4, 0; mov.u32 %x8, 0; mov.u32 %x12, 0;
  ld.global.v4.u32 {%x0, %x1, %x2, %x3}, [%a];
  @%two ld.global.v4.u32 {%x4, %x5, %x6, %x7}, [%b1];
  @%two ld.global.v4.u32 {%x8, %x9, %x10, %x11}, [%b2];
  @%two ld.global.v4.u32 {%x12, %x13, %x14, %x15}, [%b3];
  add.u32 %acc, %x0, %x4; add.u32 %acc, %acc, %x8; add.u32 %acc, %acc, %x12; add.u32 %acc, %acc, %x3;
  mov.u64 %c1, %clock64;
  setp.eq.u32 %lead, %lane, 0;
  mov.u32 %pb, pad; shl.b32 %sa, %w, 3; add.u32 %sa, %sa, %pb;
  @%lead st.shared.u64 [%sa], %c1;
  bar.sync 0;
  mov.u64 %c2, %clock64;
  setp.ne.u32 %z, %rt, 0;
  @%z bra GDONE;
  ld.shared.u64 %mn, [%pb]; mov.u64 %mx, %mn; mov.u32 %i, 1;
GL:
  setp.lt.u32 %more, %i, 16;
  @!%more bra GE;
  shl.b32 %sa, %i, 3; add.u32 %sa, %sa, %pb; ld.shared.u64 %t, [%sa];
  setp.lt.u64 %lo, %t, %mn; @%lo mov.u64 %mn, %t;
  setp.gt.u64 %hi, %t, %mx; @%hi mov.u64 %mx, %t;
  add.u32 %i, %i, 1;
  bra GL;
GE:
  ld.param.u64 %o, [out]; mul.wide.u32 %off, %rc, 64; add.u64 %o, %o, %off;
  mov.u32 %sm, %smid; cvt.u64.u32 %v, %sm;
  st.global.v2.u64 [%o], {%c0, %c2}; st.global.v2.u64 [%o+16], {%v, %mn}; st.global.v2.u64 [%o+32], {%mx, %g0};
  fence.acq_rel.gpu;
  mov.u64 %c3, %clock64;
  cvt.u64.u32 %t, %acc;
  st.global.v2.u64 [%o+48], {%c3, %t};
GDONE:
  ret;
}
.visible .entry gapstamp(.param .u64 out, .param .u32 which) {
  .reg .b32 %rt, %w; .reg .b64 %o, %off, %g; .reg .pred %z;
  mov.u32 %rt, %tid.x; setp.ne.u32 %z, %rt, 0; @%z bra GSD;
  ld.param.u32 %w, [which]; ld.param.u64 %o, [out]; mul.wide.u32 %off, %w, 16; add.u64 %o, %o, %off;
  mov.u64 %g, %globaltimer; st.global.u64 [%o], %g;
  mov.u64 %g, %globaltimer; st.global.u64 [%o+8], %g;
GSD:
  ret;
}
.visible .entry chase(.param .u64 buf, .param .u64 out, .param .u32 steps) {
  .reg .b64 %p, %o, %i, %a, %t, %w; .reg .b32 %k, %n; .reg .pred %q;
  ld.param.u64 %p, [buf]; ld.param.u64 %o, [out]; ld.param.u32 %n, [steps];
  mov.u64 %i, 0; mov.u32 %k, 0;
CL:
  setp.ge.u32 %q, %k, %n;
  @%q bra CE;
  shl.b64 %a, %i, 7; add.u64 %a, %a, %p;
  ld.global.cg.u64 %i, [%a];
  mov.u64 %t, %clock64;
  mul.wide.u32 %w, %k, 8; add.u64 %w, %w, %o;
  st.global.u64 [%w], %t;
  add.u32 %k, %k, 1;
  bra CL;
CE:
  mul.wide.u32 %w, %n, 8; add.u64 %w, %w, %o;
  st.global.u64 [%w], %i;
  ret;
}
.visible .entry drain(.param .u64 stamp, .param .u64 buf, .param .u32 stores) {
  .reg .b32 %rt, %rc, %n, %i, %rs, %one, %rn; .reg .b64 %a, %c, %s, %b, %off; .reg .pred %z, %more;
  mov.u32 %rt, %tid.x; mov.u32 %rc, %ctaid.x; mov.u32 %rn, %ntid.x;
  ld.param.u32 %n, [stores];
  setp.ne.u32 %z, %rt, 0;
  @%z bra STORES;
  mov.u64 %c, %clock64; mov.u32 %rs, %smid;
  ld.param.u64 %s, [stamp];
  mul.wide.u32 %off, %rc, 16; add.u64 %a, %s, %off;
  st.global.u64 [%a], %c;
  cvt.u64.u32 %off, %rs; st.global.u64 [%a+8], %off;
  mov.u32 %one, 1; st.shared.u8 [pad], %one;
STORES:
  ld.param.u64 %b, [buf];
  mov.u32 %i, 0;
LOOP:
  setp.lt.u32 %more, %i, %n;
  @!%more bra END;
  mad.lo.u32 %one, %rc, %n, %i;
  mad.lo.u32 %one, %one, %rn, %rt;
  mul.wide.u32 %off, %one, 16; add.u64 %a, %b, %off;
  st.global.v4.u32 [%a], {%i, %rc, %rt, %n};
  add.u32 %i, %i, 1;
  bra LOOP;
END:
  ret;
}
"""

ck(cu.cuInit(0), "init")
dev = ctypes.c_int(); ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "device")
ctx = ctypes.c_void_p(); ck(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "ctx"); ck(cu.cuCtxSetCurrent(ctx), "set")
def attr(a):
    v = ctypes.c_int(); ck(cu.cuDeviceGetAttribute(ctypes.byref(v), a, dev), f"attr {a}"); return v.value
sms, smem = attr(16), attr(97)
mod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(PTX.encode())), "module")
def fn(n):
    f = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(f), mod, n.encode()), n); return f
def alloc(n):
    p = ctypes.c_uint64(); ck(cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(n)), "alloc"); return p
def launch(f, grid, block, shared, *args):
    vals = [ctypes.c_uint64(a.value) if isinstance(a, ctypes.c_uint64) else ctypes.c_uint32(a) for a in args]
    ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
    ck(cu.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, shared, None, ptrs, None), "launch")
    ck(cu.cuCtxSynchronize(), "sync")
def get(p, n):
    b = (ctypes.c_uint64 * n)(); ck(cu.cuMemcpyDtoH_v2(b, p, ctypes.c_size_t(8 * n)), "copy"); return list(b)

if want('shfl'):
    out = alloc(64); f = fn("shfl_lat")
    lat = []
    for _ in range(max(REPS, 1) + 4):
        launch(f, 1, 32, 0, out, 7); lat.append(get(out, 1)[0] / 128)
    print(f"probe shfl_bfly_latency_cycles={statistics.median(lat):.1f}")

if want('shfl_tput'):
    # Shuffle throughput: one CTA of W warps, each 256 shuffles over 8 independent chains; the slowest warp's cycles over
    # the CTA's shuffles: cycles a warp's shuffle takes the SM.
    f = fn("shfl_tput"); out = alloc(16 * 32)
    for w in (1, 4, 8, 16, 32):
        runs = []
        for _ in range(max(REPS, 1) + 2):
            launch(f, 1, 32 * w, 0, out, 3); runs.append(max(get(out, 2 * w)[0::2]))
        m = statistics.median(runs)
        print(f"probe shfl_tput warps={w} cycles={m:.0f} sm_cycles_per_shfl={m / (256 * w):.3f}")

if want('drain'):
    f = fn("drain"); ck(cu.cuFuncSetAttribute(f, 8, smem), "smem attr")
    per = 48; ctas = sms * per
    stamp = alloc(16 * ctas); maxs = 8; buf = alloc(ctas * maxs * 1024 * 16)
    for threads, stores in ((128, 0), (128, 1), (128, 2), (128, 8), (512, 0), (512, 1), (1024, 0), (1024, 1)):
        runs = []
        for _ in range(REPS):
            ck(cu.cuMemsetD8_v2(buf, 0, ctypes.c_size_t(ctas * maxs * threads * 16)), "memset")
            launch(f, ctas, threads, smem, stamp, buf, stores)
            h = get(stamp, 2 * ctas); by = {}
            for c in range(ctas): by.setdefault(h[2 * c + 1], []).append(h[2 * c])
            gaps = sorted(b - a for v in by.values() for a, b in zip(sorted(v), sorted(v)[1:]))
            runs.append(gaps[len(gaps) // 2])
        print(f"probe exitdrain stores={stores} threads={threads} spacing_cycles={statistics.median(runs):.0f}")

if want('ctarate'):
    # The GPU's CTA dispatch: a grid of many CTAs, several an SM, each thread 0 stamping the global timer at its start;
    # the starts' rate past the first wave (ns a CTA), by CTA size and its life (cycles it spins).
    f = fn("ctarate"); n = sms * int(os.environ.get("PROBE_PER_SM", "64")); stamp = alloc(8 * n)
    for threads in (128, 512, 1024):
        for spin in map(int, os.environ.get("PROBE_SPINS", "0,2000").split(",")):
            runs = []
            for _ in range(max(REPS, 1)):
                launch(f, n, threads, 0, stamp, spin)
                t = sorted(get(stamp, n)); body = t[n // 4: 3 * n // 4]
                runs.append((body[-1] - body[0]) / (len(body) - 1))
            print(f"probe ctarate threads={threads} spin={spin} ctas={n} ns_per_cta={statistics.median(runs):.3f}")

if want('ctagap'):
    # A CTA's slot turnover on its SM: many CTAs an SM, each thread 0 stamping its SM clock at its start and after its
    # CTA's barrier at the end of ITERS dependent multiply-adds a thread; on each SM, a CTA's start less the latest end
    # before it (the gap a freed slot waits for its next CTA), past the first wave.
    f = fn("ctagap"); n = sms * int(os.environ.get("PROBE_PER_SM", "64")); stamp = alloc(32 * n)
    for threads in (128, 512, 1024):
        for iters in map(int, os.environ.get("PROBE_ITERS", "0,500").split(",")):
            launch(f, n, threads, 0, stamp, iters)
            h = get(stamp, 4 * n); by = {}
            for c in range(n): by.setdefault(h[4 * c + 2], []).append((h[4 * c], h[4 * c + 1]))
            gaps, lives = [], []
            for v in by.values():
                v.sort(); ends = []
                for k2, (s0, e0) in enumerate(v):
                    lives.append(e0 - s0)
                    before = [e for e in ends if e <= s0]
                    if k2 >= len(v) // 4 and before: gaps.append(s0 - max(before))
                    ends.append(e0)
            gaps.sort(); lives.sort()
            pc = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else -1
            print(f"probe ctagap threads={threads} iters={iters} life_p50={pc(lives, .5)} gap_p10={pc(gaps, .1)} "
                  f"gap_p50={pc(gaps, .5)} gap_p90={pc(gaps, .9)} n={len(gaps)}")

if want('ldsdep'):
    # Shared memory's latency under load: one CTA of W warps, each a dependent chain of conflict-free shared loads (each
    # lane's next address the value it loaded), LDS.32 and LDS.128; cycles a load of the slowest warp.
    f = fn("ldsdep"); out = alloc(16 * 32); steps = 256
    for wide in (0, 1):
        for w in (1, 4, 8, 16, 32):
            runs = []
            for _ in range(max(REPS, 1)):
                launch(f, 1, 32 * w, 0, out, steps, wide); runs.append(max(get(out, 2 * w)[0::2]))
            print(f"probe ldsdep bytes={16 if wide else 4} warps={w} cycles_per_load={statistics.median(runs) / steps:.2f}")

if want('loadlat'):
    # A global load's latency under a stream's load: PROBE_PER_SM CTAs of 512 threads an SM (16), each thread ITERS
    # 16-byte loads striding the grid's span over 512 MiB, each timed by its warp's clock reads around it and its use;
    # the latencies' percentiles and the stream's bytes a cycle.
    per = int(os.environ.get("PROBE_PER_SM", "16")); threads = 512; n = sms * per; tot = n * threads
    span = tot * 16; iters = max(1, (512 << 20) // span); warps = n * threads // 32
    big = alloc(span * iters); out = alloc(8 * 64 * warps)
    ck(cu.cuMemsetD8_v2(big, 1, ctypes.c_size_t(span * iters)), "memset")
    ck(cu.cuMemsetD8_v2(out, 0, ctypes.c_size_t(8 * 64 * warps)), "memset")
    f = fn("loadlat"); launch(f, n, threads, 0, big, out, min(iters, 64), ctypes.c_uint64(span))
    h = get(out, 64 * warps); lat = sorted(v for wi in range(warps) for v in h[64 * wi: 64 * wi + min(iters, 64)][1:])
    q = lambda x: lat[min(len(lat) - 1, int(x * len(lat)))]
    print(f"probe loadlat ctas={n} iters={min(iters, 64)} p10={q(.1)} p50={q(.5)} p90={q(.9)} p99={q(.99)} "
          f"mean={sum(lat) / len(lat):.0f} n={len(lat)}")

if want('rowbar'):
    # A row-wise kernel's shape (a Rime RMS norm forward's): CTAs of 512 threads, each thread one 16-byte load of its
    # CTA's 8 KiB row, a warp reduction, a CTA barrier and one 16-byte store (none with nostore), PROBE_PER_SM CTAs an
    # SM (24) of 4 resident; each warp's SM clock at its start, its load's use and the barrier's release, and its SM.
    # The spread of a CTA's warps' loads (the last less the first), its life (the barrier's release past its first
    # warp's start), and each SM's period (its CTAs' starts' span over its slots' turns) less the life: the store,
    # the exit and the relaunch.
    per = int(os.environ.get("PROBE_PER_SM", "24")); n = sms * per
    src = alloc(n * 8192); dst = alloc(n * 8192); out = alloc(32 * 16 * n)
    ck(cu.cuMemsetD8_v2(src, 1, ctypes.c_size_t(n * 8192)), "memset")
    f = fn("rowbar"); pc = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
    for nostore in (0, 1):
        launch(f, n, 512, 0, src, dst, out, nostore)
        h = get(out, 4 * 16 * n); spread, life, by = [], [], {}
        for c in range(n):
            w = [h[4 * (16 * c + i): 4 * (16 * c + i) + 4] for i in range(16)]
            s0 = min(x[0] for x in w); s2 = max(x[2] for x in w)
            spread.append(max(x[1] for x in w) - min(x[1] for x in w)); life.append(s2 - s0)
            by.setdefault(w[0][3], []).append(s0)
        periods = sorted((max(v) - min(v)) * 4 / max(1, len(v) - 4) for v in by.values() if len(v) > 8)
        spread.sort(); life.sort()
        print(f"probe rowbar store={1 - nostore} ctas={n} spread_p50={pc(spread, .5)} spread_p90={pc(spread, .9)} "
              f"life_p10={pc(life, .1)} life_p50={pc(life, .5)} life_p90={pc(life, .9)} period_p50={pc(periods, .5):.0f} "
              f"after_life={pc(periods, .5) - pc(life, .5):.0f}")

if want('bwcurve'):
    # DRAM's latency against its load: CTAs of 512 threads, each thread UNROLL independent 16-byte loads (its CTA's
    # UNROLL rows of 8 KiB), a barrier and no store; RESIDENT CTAs an SM at once (dynamic shared memory), 64 CTAs an SM
    # in all. Each SM's period over its CTAs gives the GPU's read rate (bytes a cycle, all SMs); a CTA's life (its
    # barrier's release past its start) the loaded latency at that rate.
    f = fn("bwcurve"); ck(cu.cuFuncSetAttribute(f, 8, smem), "smem attr")
    n = sms * int(os.environ.get("PROBE_PER_SM", "64")); pc = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
    umax = 8; src = alloc(n * 8192 * umax); out = alloc(32 * n)
    ck(cu.cuMemsetD8_v2(src, 1, ctypes.c_size_t(n * 8192 * umax)), "memset")
    flush_mb = int(os.environ.get("PROBE_FLUSH", "0")); flush = alloc(flush_mb << 20) if flush_mb else None
    for resident in (1, 2, 4):
        for unroll in (1, 2, 4, 8):
            if resident * unroll > 16: continue
            if flush: ck(cu.cuMemsetD8_v2(flush, 2, ctypes.c_size_t(flush_mb << 20)), "flush")
            launch(f, n, 512, smem // resident - 1024, src, out, unroll)
            h = get(out, 4 * n); life, by = [], {}
            for c in range(n):
                life.append(h[4 * c + 1] - h[4 * c]); by.setdefault(h[4 * c + 2], []).append((h[4 * c], h[4 * c + 1]))
            rates = []
            for v in by.values():
                if len(v) < 8: continue
                v.sort(); span = max(e for _, e in v) - v[0][0]
                rates.append(len(v) * unroll * 8192 / span)
            life.sort(); rates.sort()
            print(f"probe bwcurve resident={resident} unroll={unroll} bytes_per_cycle={pc(rates, .5) * len(by):.0f} "
                  f"life_p10={pc(life, .1)} life_p50={pc(life, .5)} life_p90={pc(life, .9)}")

if want('bwilp'):
    # bwcurve with four independent 16-byte loads a thread (32 KiB a CTA in flight at once), 1, 2 and 4 CTAs resident.
    f = fn("bwilp"); ck(cu.cuFuncSetAttribute(f, 8, smem), "smem attr")
    n = sms * int(os.environ.get("PROBE_PER_SM", "64")); pc = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
    src = alloc(n * 32768); out = alloc(32 * n)
    ck(cu.cuMemsetD8_v2(src, 1, ctypes.c_size_t(n * 32768)), "memset")
    # PROBE_FLUSH=MB: that much other memory written after each launch's source, so none of the source stays in the L2.
    flush_mb = int(os.environ.get("PROBE_FLUSH", "0")); flush = alloc(flush_mb << 20) if flush_mb else None
    e0, e1 = ctypes.c_void_p(), ctypes.c_void_p()
    ck(cu.cuEventCreate(ctypes.byref(e0), 0), "event"); ck(cu.cuEventCreate(ctypes.byref(e1), 0), "event")
    for resident in (1, 2, 4):
        if flush: ck(cu.cuMemsetD8_v2(flush, 2, ctypes.c_size_t(flush_mb << 20)), "flush")
        ck(cu.cuEventRecord(e0, None), "record")
        launch(f, n, 512, smem // resident - 1024, src, out)
        ck(cu.cuEventRecord(e1, None), "record"); ck(cu.cuEventSynchronize(e1), "sync")
        ms = ctypes.c_float(); ck(cu.cuEventElapsedTime(ctypes.byref(ms), e0, e1), "elapsed")
        print(f"probe bwilp_event resident={resident} bytes={n * 32768} us={ms.value * 1000:.1f} gb_per_s={n * 32768 / (ms.value * 1e6):.1f}")
        h = get(out, 4 * n); life, by = [], {}
        for c in range(n):
            life.append(h[4 * c + 1] - h[4 * c]); by.setdefault(h[4 * c + 2], []).append((h[4 * c], h[4 * c + 1]))
        rates = []
        for v in by.values():
            if len(v) < 8: continue
            v.sort(); rates.append(len(v) * 32768 / (max(e for _, e in v) - v[0][0]))
        life.sort(); rates.sort()
        print(f"probe bwilp resident={resident} bytes_per_cycle={pc(rates, .5) * len(by):.0f} "
              f"life_p10={pc(life, .1)} life_p50={pc(life, .5)} life_p90={pc(life, .9)}")

if want('bwgap'):
    # bwilp's slot turnover taken apart. Each CTA's record: its start, its barrier's release, its SM, its warps' first
    # and last load arrivals, its global-timer start, and the clock past a gpu-scope fence after thread 0's stamps.
    # The fence's wait is the stamps' write under the stream's load; the next start on the SM past it (each end
    # matched to the first start after it not yet matched) the exit and the relaunch.
    import gzip
    f = fn("bwgap"); ck(cu.cuFuncSetAttribute(f, 8, smem), "smem attr")
    n = sms * int(os.environ.get("PROBE_PER_SM", "221")); pc = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else -1
    src = alloc(n * 32768); out = alloc(64 * n)
    ck(cu.cuMemsetD8_v2(src, 1, ctypes.c_size_t(n * 32768)), "memset")
    flush_mb = int(os.environ.get("PROBE_FLUSH", "512")); flush = alloc(flush_mb << 20) if flush_mb else None
    warm = int(os.environ.get("PROBE_WARM", "1")); raw = os.environ.get("PROBE_RAW", "")
    rawf = gzip.open(raw, "wt") if raw else None
    if rawf: rawf.write("resident,loads,resident_out,carveout,inter,cta,c0,c2,c3,sm,wmin,wmax,g0\n")
    e0, e1 = ctypes.c_void_p(), ctypes.c_void_p()
    ck(cu.cuEventCreate(ctypes.byref(e0), 0), "event"); ck(cu.cuEventCreate(ctypes.byref(e1), 0), "event")
    # (resident, loads a thread, the stamps' lines in the L2 before the launch, the carveout's percent: -1 the
    # driver's choice for the CTAs' shared memory, smem // resident; else only the warps' 128 bytes of stamps, at that carveout)
    # inter: each warp's 512 bytes the CTAs' in turn (a load's chunks the launch's CTAs' side by side) rather than
    # each CTA's 32 KB its own: the same lines a burst, another SM to line assignment.
    for resident, loads, held, carve, inter in ((1, 4, 0, -1, 0), (1, 4, 1, -1, 0), (1, 1, 0, -1, 0), (2, 4, 0, -1, 0),
                                                (4, 4, 0, -1, 0), (4, 4, 0, 100, 0), (4, 4, 0, 0, 0), (1, 4, 0, -1, 1),
                                                (4, 4, 0, -1, 1)):
        times = []
        ck(cu.cuFuncSetAttribute(f, 9, carve), "carveout")
        for _ in range(1 + warm):
            if flush: ck(cu.cuMemsetD8_v2(flush, 2, ctypes.c_size_t(flush_mb << 20)), "flush")
            if held: ck(cu.cuMemsetD8_v2(out, 0, ctypes.c_size_t(64 * n)), "stamps")
            ck(cu.cuEventRecord(e0, None), "record")
            launch(f, n, 512, smem // resident - 1024 if carve < 0 else 128, src, out, loads, inter)
            ck(cu.cuEventRecord(e1, None), "record"); ck(cu.cuEventSynchronize(e1), "sync")
            ms = ctypes.c_float(); ck(cu.cuEventElapsedTime(ctypes.byref(ms), e0, e1), "elapsed"); times.append(ms.value * 1000)
        h = get(out, 8 * n); per = loads * 8192
        recs = [h[8 * c: 8 * c + 8] for c in range(n)]
        life = sorted(r[1] - r[0] for r in recs); fence = sorted(r[6] - r[1] for r in recs)
        spread = sorted(r[4] - r[3] for r in recs); first = sorted(r[3] - r[0] for r in recs); last = sorted(r[4] - r[0] for r in recs)
        by = {}
        for r in recs: by.setdefault(r[2], []).append(r)
        rates, gaps = [], []
        for v in by.values():
            if len(v) < 8: continue
            v.sort(key=lambda r: r[0]); rates.append(len(v) * per / (max(r[1] for r in v) - v[0][0]))
            starts = [r[0] for r in v]; j = 0
            for e in sorted(r[6] for r in v):
                while j < len(starts) and starts[j] <= e: j += 1
                if j == len(starts): break
                gaps.append(starts[j] - e); j += 1
        rates.sort(); gaps.sort()
        q = lambda xs: f"{pc(xs, .1)}/{pc(xs, .5)}/{pc(xs, .9)}"
        print(f"probe bwgap resident={resident} loads={loads} resident_out={held} carveout={carve} inter={inter} us={times[-1]:.1f} us_first={times[0]:.1f} "
              f"gb_per_s={n * per / (times[-1] * 1e3):.1f} bytes_per_cycle={pc(rates, .5) * len(by):.0f} life={q(life)} "
              f"fence={q(fence)} gap={q(gaps)} spread={q(spread)} first={q(first)} last={q(last)}")
        if rawf:
            for c, r in enumerate(recs): rawf.write(f"{resident},{loads},{held},{carve},{inter},{c},{r[0]},{r[1]},{r[6]},{r[2]},{r[3]},{r[4]},{r[5]}\n")
    if rawf: rawf.close()

if want('bwlat'):
    # One CTA an SM's loaded latency taken apart (Row 17605: an H100 CTA's 32 KB took 3264 cycles to its last load at
    # one an SM, the model's 1807): bwgap's kernel, its source out of the L2 before each launch, launched alone (one CTA:
    # no other SM's traffic) and as one wave (a CTA on every SM), each with the L1 the driver's carve-out leaves beside
    # a CTA's largest shared memory and with no shared memory at the smallest carve-out (the L1 whole). Per case the
    # CTAs' first and last load arrivals past their start (cycles), over PROBE_REPS launches. The L2 is flushed two
    # ways (PROBE_FLUSH_MODES): `write`, a memset of PROBE_FLUSH MB (the L2 then full of written lines, which the
    # source's fills evict), and `read`, bwcurve reading them (full of clean lines: nothing to write back).
    f = fn("bwgap")
    ck(cu.cuFuncSetAttribute(f, 8, smem), "smem attr")
    src = alloc(sms * 32768); out = alloc(64 * sms)
    ck(cu.cuMemsetD8_v2(src, 1, ctypes.c_size_t(sms * 32768)), "memset")
    flush_mb = int(os.environ.get("PROBE_FLUSH", "512")); flush = alloc(flush_mb << 20) if flush_mb else None
    reader = fn("bwcurve"); rctas = (flush_mb << 20) // 65536; rout = alloc(32 * max(rctas, 1))
    if flush: ck(cu.cuMemsetD8_v2(flush, 2, ctypes.c_size_t(flush_mb << 20)), "flush")
    pc = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else -1
    for mode in os.environ.get("PROBE_FLUSH_MODES", "write,read").split(","):
        for grid in (1, sms):
            for loads in (1, 4):
                for big in (True, False):
                    ck(cu.cuFuncSetAttribute(f, 9, -1 if big else 0), "carveout")
                    firsts, lasts = [], []
                    for _ in range(max(REPS, 1)):
                        if flush and mode == "write": ck(cu.cuMemsetD8_v2(flush, 2, ctypes.c_size_t(flush_mb << 20)), "flush")
                        if flush and mode == "read": launch(reader, rctas, 512, 0, flush, rout, 8)
                        launch(f, grid, 512, smem - 1024 if big else 128, src, out, loads, 0)
                        h = get(out, 8 * grid)
                        for c in range(grid):
                            r = h[8 * c: 8 * c + 8]
                            firsts.append(r[3] - r[0]); lasts.append(r[4] - r[0])
                    firsts.sort(); lasts.sort()
                    print(f"probe bwlat flush={mode} grid={grid} loads={loads} l1={'carveout' if big else 'whole'} "
                          f"first={pc(firsts, .1)}/{pc(firsts, .5)}/{pc(firsts, .9)} last={pc(lasts, .1)}/{pc(lasts, .5)}/{pc(lasts, .9)}")

if want('l2bulk'):
    # An L2 slice's service through the TMA (measurements/b200/bench/l2tma.cu's stream as driver PTX): each CTA's
    # thread 0 streams `chunks` bulk copies of `slot` bytes out of its own window of an L2-resident buffer, `slots` in
    # flight (a ring of mbarriers), the global timer at its first issue and its last arrival.
    BULK = r"""
.version 8.0
.target sm_90
.address_size 64
.extern .shared .align 128 .b8 ring[];
.shared .align 8 .b64 bars[8];
.visible .entry l2bulk(.param .u64 src, .param .u64 window, .param .u32 chunks, .param .u32 slot, .param .u32 slots,
    .param .u32 wmask, .param .u32 sshift, .param .u64 out) {
  .reg .b32 %t, %k, %c, %n, %sl, %ns, %wm, %sh, %bar, %dst, %rb, %bb, %ph, %lim, %x; .reg .b64 %a, %base, %w, %o, %g0, %g1, %st, %off;
  .reg .pred %z, %more, %old, %live, %done;
  mov.u32 %t, %tid.x; setp.ne.u32 %z, %t, 0; @%z bra BD;
  ld.param.u32 %n, [chunks]; ld.param.u32 %sl, [slot]; ld.param.u32 %ns, [slots]; ld.param.u32 %wm, [wmask];
  ld.param.u32 %sh, [sshift]; ld.param.u64 %w, [window]; ld.param.u64 %base, [src];
  mov.u32 %x, %ctaid.x; cvt.u64.u32 %off, %x; mul.lo.u64 %off, %off, %w; add.u64 %base, %base, %off;
  mov.u32 %rb, ring; mov.u32 %bb, bars; mov.u32 %k, 0;
BI:
  setp.lt.u32 %more, %k, %ns; @!%more bra BIE;
  shl.b32 %bar, %k, 3; add.u32 %bar, %bar, %bb; mbarrier.init.shared.b64 [%bar], 1;
  add.u32 %k, %k, 1; bra BI;
BIE:
  fence.mbarrier_init.release.cluster;
  mov.u64 %g0, %globaltimer; add.u32 %lim, %n, %ns; mov.u32 %c, 0;
BL:
  setp.lt.u32 %more, %c, %lim; @!%more bra BE;
  sub.u32 %k, %ns, 1; and.b32 %k, %c, %k; shl.b32 %bar, %k, 3; add.u32 %bar, %bar, %bb;
  setp.ge.u32 %old, %c, %ns; @!%old bra BC;
  sub.u32 %ph, %c, %ns; shr.u32 %ph, %ph, %sh; and.b32 %ph, %ph, 1;
BW:
  mbarrier.try_wait.parity.shared.b64 %done, [%bar], %ph; @!%done bra BW;
BC:
  setp.lt.u32 %live, %c, %n; @!%live bra BN;
  mbarrier.arrive.expect_tx.shared.b64 %st, [%bar], %sl;
  mul.lo.u32 %dst, %k, %sl; add.u32 %dst, %dst, %rb;
  and.b32 %x, %c, %wm; mul.wide.u32 %a, %x, %sl; add.u64 %a, %a, %base;
  cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%dst], [%a], %sl, [%bar];
BN:
  add.u32 %c, %c, 1; bra BL;
BE:
  mov.u64 %g1, %globaltimer;
  ld.param.u64 %o, [out]; mov.u32 %x, %ctaid.x; mul.wide.u32 %off, %x, 16; add.u64 %o, %o, %off;
  st.global.u64 [%o], %g0; st.global.u64 [%o+8], %g1;
BD:
  ret;
}
"""
    bmod = ctypes.c_void_p(); ck(cu.cuModuleLoadData(ctypes.byref(bmod), ctypes.c_char_p(BULK.encode())), "bulk module")
    f = ctypes.c_void_p(); ck(cu.cuModuleGetFunction(ctypes.byref(f), bmod, b"l2bulk"), "l2bulk")
    window, slot, slots, total = 64 << 10, 16 << 10, 4, 2 << 20
    ck(cu.cuFuncSetAttribute(f, 8, slot * slots), "smem attr")
    for per in (1, 2):
        n = sms * per; src = alloc(n * window); out = alloc(16 * n)
        ck(cu.cuMemsetD8_v2(src, 3, ctypes.c_size_t(n * window)), "memset")
        rates = []
        for _ in range(REPS + 1):
            launch(f, n, 32, slot * slots, src, ctypes.c_uint64(window), total // slot, slot, slots, window // slot - 1, 2, out)
            h = get(out, 2 * n); t0, t1 = min(h[0::2]), max(h[1::2])
            rates.append(n * total / max(t1 - t0, 1))
        print(f"probe l2bulk ctas_per_sm={per} window={window} slot={slot} slots={slots} gb_per_s={statistics.median(rates[1:]):.1f} "
              f"per_sm_gb_per_s={statistics.median(rates[1:]) / sms:.1f}")

if want('launchgap'):
    # A stream's gap between kernels: N one-CTA kernels back to back, each stamping the global timer at its start; the
    # median spacing of starts (ns), less a kernel's own run; and an empty graph's launch, cuEventElapsedTime around
    # REPS*10 cuGraphLaunch calls of a graph with no nodes (ns each).
    f = fn("gapstamp"); N = 200; out = alloc(16 * N)
    vals = [ctypes.c_uint64(out.value), ctypes.c_uint32(0)]
    ptrs = (ctypes.c_void_p * 2)(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
    for i in range(N):
        vals[1].value = i
        ck(cu.cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, None, ptrs, None), "launch")
    ck(cu.cuCtxSynchronize(), "sync")
    h = get(out, 2 * N); starts = [h[2 * i] for i in range(N)]
    gaps = sorted(b - a for a, b in zip(starts[10:], starts[11:]))
    print(f"probe launchgap kernels={N} start_spacing_ns_p50={gaps[len(gaps) // 2]} p10={gaps[len(gaps) // 10]} p90={gaps[9 * len(gaps) // 10]}")
    g = ctypes.c_void_p(); ck(cu.cuGraphCreate(ctypes.byref(g), 0), "graph")
    ge = ctypes.c_void_p(); ck(cu.cuGraphInstantiateWithFlags(ctypes.byref(ge), g, ctypes.c_ulonglong(0)), "instantiate")
    e0, e1 = ctypes.c_void_p(), ctypes.c_void_p()
    ck(cu.cuEventCreate(ctypes.byref(e0), 0), "event"); ck(cu.cuEventCreate(ctypes.byref(e1), 0), "event")
    M = 10 * max(REPS, 1)
    for _ in range(3): ck(cu.cuGraphLaunch(ge, None), "graph launch")
    ck(cu.cuEventRecord(e0, None), "record")
    for _ in range(M): ck(cu.cuGraphLaunch(ge, None), "graph launch")
    ck(cu.cuEventRecord(e1, None), "record"); ck(cu.cuEventSynchronize(e1), "sync")
    ms = ctypes.c_float(); ck(cu.cuEventElapsedTime(ctypes.byref(ms), e0, e1), "elapsed")
    print(f"probe launchgap empty_graph_ns={ms.value * 1e6 / M:.0f} graphs={M}")

if want('chase'):
    # DRAM's latency distribution: a random cycle over LINES 128-byte lines (each line's first word the next line's index).
    import random
    LINES, STEPS = int(os.environ.get("PROBE_CHASE_LINES", str(1 << 22))), int(os.environ.get("PROBE_CHASE", "20000"))
    order = list(range(1, LINES)); random.Random(7).shuffle(order); order = [0] + order
    nxt = [0] * LINES
    for a, b in zip(order, order[1:] + order[:1]): nxt[a] = b
    words = (ctypes.c_uint64 * (LINES * 16))()
    for a in range(LINES): words[a * 16] = nxt[a]
    chain = alloc(LINES * 128); ck(cu.cuMemcpyHtoD_v2(chain, words, ctypes.c_size_t(LINES * 128)), "chain")
    del words
    outs = alloc(8 * (STEPS + 1)); f = fn("chase")
    ck(cu.cuMemsetD8_v2(outs, 0, ctypes.c_size_t(8 * (STEPS + 1))), "memset")
    launch(f, 1, 1, 0, chain, outs, 64)  # warm the code
    launch(f, 1, 1, 0, chain, outs, STEPS)
    t = get(outs, STEPS); lat = sorted(b - a for a, b in zip(t[100:], t[101:]))
    q = lambda x: lat[min(len(lat) - 1, int(x * len(lat)))]
    med = q(0.5)
    print(f"probe {'dram' if LINES >= 1 << 20 else 'l2'}_chase lines={LINES} " + " ".join(f"p{int(x * 1000) / 10:g}={q(x)}" for x in (0.1, 0.5, 0.9, 0.95, 0.99, 0.999)) +
          f" max={lat[-1]} over_med_150={sum(v > med + 150 for v in lat) / len(lat):.4f} over_med_300={sum(v > med + 300 for v in lat) / len(lat):.4f} n={len(lat)}")
