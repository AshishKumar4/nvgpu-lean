"""Two probes of a GPU through its driver alone (PTX the driver compiles; no toolkit): a shuffle's latency, one warp's
dependent chain of shfl.sync.bfly; and a CTA's residency after its last stores (one CTA an SM at a time, dynamic shared
memory past half the SM's, its start spacing per SM with S = 0, 1, 2, 8 stores of 16 bytes a thread to lines no other
CTA writes: what the stores add is the warps' drain at EXIT). Prints `probe key=value` lines; clock64 cycles."""
import ctypes, os, statistics, sys
REPS = int(os.environ.get("PROBE_REPS", "5"))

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

out = alloc(64); f = fn("shfl_lat")
lat = []
for _ in range(max(REPS, 1) + 4):
    launch(f, 1, 32, 0, out, 7); lat.append(get(out, 1)[0] / 128)
print(f"probe shfl_bfly_latency_cycles={statistics.median(lat):.1f}")

f = fn("drain"); ck(cu.cuFuncSetAttribute(f, 8, smem), "smem attr")
threads, per = 128, 48; ctas = sms * per
stamp = alloc(16 * ctas); maxs = 8; buf = alloc(ctas * maxs * threads * 16)
for stores in (0, 1, 2, 8):
    runs = []
    for _ in range(REPS):
        ck(cu.cuMemsetD8_v2(buf, 0, ctypes.c_size_t(ctas * maxs * threads * 16)), "memset")
        launch(f, ctas, threads, smem, stamp, buf, stores)
        h = get(stamp, 2 * ctas); by = {}
        for c in range(ctas): by.setdefault(h[2 * c + 1], []).append(h[2 * c])
        gaps = sorted(b - a for v in by.values() for a, b in zip(sorted(v), sorted(v)[1:]))
        runs.append(gaps[len(gaps) // 2])
    print(f"probe exitdrain stores={stores} threads={threads} spacing_cycles={statistics.median(runs):.0f}")
