# The accelerated mode's lifter (tools/lift) against the simulator: every example spec's launches
# exported on the H100, A100 and B200 parts, each lifted from the simulator's own parse and the
# lifted kernel compiled by the pinned nvcc for sm_80 and sm_90a (tools/lift/check.sh --objects).
# The exports, lifted, are kept as an artifact (lift-exports.tgz): on a GPU, `check.sh` over them
# runs each launch there and compares it with the simulator's result byte for byte.
set -eu
# The rule table's C (`lake exe lift-rules`) is the lifter's tools/lift/rules.json, as committed (kept as an
# artifact: copy it in when a rule changes).
lake build sim lift-rules
lake exe lift-rules > /tmp/rules.json
[ -n "${ARMADA_ARTIFACTS:-}" ] && cp /tmp/rules.json "$ARMADA_ARTIFACTS/rules.json"
cmp -s /tmp/rules.json tools/lift/rules.json || { echo "tools/lift/rules.json differs from lake exe lift-rules"; exit 1; }
out=$(mktemp -d)
# The examples each part runs (the examples row's lists), and the special-function sweep.
# Each export bounded (LIFT_CASE_MINUTES, default 10: the whole row, every export, its build and the lifting, ran
# 16 minutes on 8 CPUs), so one that does not end fails the row at once with its name, not at the job's bound (an
# A10 node's own nvcc built a tcgen05_pair whose simulation ran 8700 s, receipt nvgpu-a10-rows-unwritten-c97d842-r1).
export_on() { # gpu spec...
  gpu=$1; shift
  for n in "$@"; do
    timeout "$(( ${LIFT_CASE_MINUTES:-10} * 60 ))" lake exe sim "examples/specs/$n.json" --gpu "$gpu" --functional \
      --export "$out/$gpu/$n" || { echo "lift: exporting $n on the $gpu failed or ran past ${LIFT_CASE_MINUTES:-10} minutes"; exit 1; }
  done
}
# f64divrel: a relocatable module (tests/diff/f64divrel.ptx), its division's slow path a device function called
# by absolute address and returned from to a code address (`CALL.ABS.NOINC target`, `RET.ABS`), as a Mosaic
# attention kernel's eight calls on the B200 (receipt nvgpu-a10-dewb200-attention-r9).
# dmma884, f64ops, min3, v8, v8mask, cvtmm and reduxmm (tests/diff): binary64 MMA (DMMA), the binary64 slow paths'
# MUFU.RSQ64H, sm_100a's VIMNMX3, LDG.E.ENL2.256 and STG.E.ENL2.256 (an XLA select fusion's store), F2F.F64.BF16, FMNMX3 and CREDUX, forms XLA's reference
# kernels in Dew's B200 tests take; sgxt_inval, SGXT[.U32] and SYNCS.CCTL.IV (Triton GEMM candidates XLA autotunes); barred and barwg, the CTA barrier reductions (BAR.RED, B2R.RESULT), barwg's
# barrier and count in one register (Mosaic GPU's warpgroup barrier).
# tc5collect (tests/diff): tcgen05.mma's collector-buffer hints, UTCHMMA's descriptor suffixes (A_KEEP, A_REUSE, .WS's
# B_KEEP, B_REUSE, BUFFERn: A_KEEP a Rime sm_103a chained GEMM's).
# dmma16816: sm_90's binary64 mma.sync of m16n8k{16,8,4} (DMMA.16x8x16: cuBLAS's sm90_xmma_gemm_f64f64 kernels).
# genatom (examples/specs): generic atomics, a warp's lanes to shared and global memory through one pointer.
# vatomf (examples/specs): sm_90's vector float atomics (REDG.E.ADD.F32x4, ATOMG.E.ADD.F32x2), a Rime attention backward's dKV.
# cparrive: cp.async.mbarrier.arrive[.noinc] (ARRIVES.LDGSTSBAR.64.ARVCNT|TRANSCNT), a Rime sm_90a GEMM's producer arrive.
# convbar (examples/specs): warp collectives naming other lanes after lanes broke out of a loop, and on a warp's
# halves apart (lift.py's kernel loop, ordering them as the simulator's warp). bsyncreuse (examples/specs, a listing):
# a convergence barrier met by the whole warp, then waited at again by half of it, which its meeting's clearing lets
# go at once while the other half waits at another barrier (`NV.SASS.Sem`'s BSYNC).
export_on h100 convbar bsyncreuse axpy param_ref reduce reduce_grid gemm_tma_wgmma wgmma_kinds cluster_dsmem tma_multicast special rounding mma_sync control welford intminmax bulk_multicast f64divrel dmma884 f64ops cvtmm reduxmm barred barwg cparrive dmma16816 genatom vatomf
export_on a100-40 axpy reduce reduce_grid special rounding mma_sync control welford f64divrel dmma884 barred genatom
export_on b200 ex2h fhfmah1 i2fpart axpy reduce popc_hist sgxt_inval tcgen05_gemm tcgen05_tf32sw tcgen05_pair tcgen05_pair128 tcgen05_ws tc5collect tcgen05_sp tcgen05_kinds special rounding mma_sync control welford intminmax bulk_multicast tma_gather4 f64divrel dmma884 f64ops min3 v8 v8mask cvtmm reduxmm barred barwg
# ex2h on the B300 (sm_103a's packed MUFU.EX2.F16x2).
export_on b300 ex2h fhfmah1 i2fpart
sh tools/lift/check.sh --objects --arch sm_80,sm_90a "$out"
# The harness itself, on the emulated H100 (tools/cudadev), over a real export (sim --export: axpy, its
# parameter block past its buffers at the end of the image, padded as the engine stages it): its launch
# runs bit for bit against the simulator's result; the same result declared at another base, and the
# result cut short, are refused as other ranges before anything runs.
CUDA="$HOME/cuda" sh tools/cudadev/build.sh > /dev/null
one=$(mktemp -d)
mkdir -p "$one/h100" && cp -r "$out/h100/axpy" "$one/h100/"
# The harness's object and axpy's cubin (no GPU here), the harness linked by the host compiler against
# the emulated device's libcuda and the CUDA runtime's shared library (the toolkit's, or its wheel's).
sh tools/lift/check.sh --objects --arch sm_90a "$one" > "$one/build.txt" 2>&1 ||
  { tail -5 "$one/build.txt"; cat "$one/compile-harness.txt" 2>/dev/null | head -20; exit 1; }
rt=$(ls "$HOME"/cuda/lib64/libcudart.so* "$HOME"/cuda/lib/libcudart.so* "$HOME"/cuda/targets/*/lib/libcudart.so* 2>/dev/null | head -1)
if [ -z "$rt" ]; then
  python3 -m pip install -q --target "$one/rt" "nvidia-cuda-runtime-cu$("$HOME/cuda/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')" > /dev/null 2>&1 ||
    python3 -m pip install -q --target "$one/rt" nvidia-cuda-runtime > /dev/null 2>&1 || true
  rt=$(find "$one/rt" -name 'libcudart.so*' | head -1)
fi
[ -n "$rt" ] || { echo "no CUDA runtime library"; exit 1; }
c++ -o "$one/lift-run" "$one/lift-run.o" "$rt" -L"$(pwd)/.lake/build/cudadev" -l:libcuda.so.1 \
  -Wl,-rpath,"$(dirname "$rt")" -ldl -lpthread -lrt
d=$(ls -d "$one"/h100/axpy/*/ | head -1)
emu() { LD_LIBRARY_PATH="$(pwd)/.lake/build/cudadev" NVGPU_LEAN_GPU=h100 NVGPU_LEAN_CUDA="$HOME/cuda" \
  NVGPU_LEAN_CACHE="$(pwd)/.lake/build/cudadev/cache" "$one/lift-run" "$d/sm_90a.cubin" "$d" 1; }
awk '$1 == "globalBase" || $1 == "globalSize"' "$d/meta.txt"; cat "$d/final.txt"
emu > "$one/exact.txt" 2>&1 || true
grep -q "BIT-EXACT" "$one/exact.txt" || { echo "lift-run on the emulated H100: axpy not bit-exact"; tail -5 "$one/exact.txt"; exit 1; }
refused() { # what
  if emu > "$one/bad.txt" 2>&1; then echo "lift-run accepted $1"; exit 1; fi
  grep -q "not the same range" "$one/bad.txt" || { echo "lift-run on $1:"; tail -5 "$one/bad.txt"; exit 1; }
}
cp "$d/final.txt" "$d/final.good"
awk '$1 == "finalBase" { print $1, $2 + 4096; next } { print }' "$d/final.good" > "$d/final.txt"
refused "the same-length result at another base"
cp "$d/final.good" "$d/final.txt"
head -c -4 "$d/final.bin" > "$d/final.short" && mv "$d/final.short" "$d/final.bin"
refused "a result 4 bytes short"
echo "lift-run: axpy bit-exact on the emulated H100; another base and a short result refused"
# A parameter read through its address in device memory (param_ref: `cvta.param`, then a generic
# load). The emulated device's accelerated mode exports only its allocations, not the parameter
# block the engine stages past them (`Core.paramAddrOf`); the harness reads the block from constant
# bank 0 at meta.txt's paramAddr. So exported (the block cut from the image), the launch is
# bit-exact; without paramAddr the load reads past the image and the launch fails.
mkdir -p "$one/h100" && cp -r "$out/h100/param_ref" "$one/h100/"
sh tools/lift/check.sh --objects --arch sm_90a "$one" > "$one/build2.txt" 2>&1 ||
  { tail -5 "$one/build2.txt"; exit 1; }
d=$(ls -d "$one"/h100/param_ref/*/ | head -1)
pa=$(awk '$1 == "paramAddr" { print $2 }' "$d/meta.txt"); gb=$(awk '$1 == "globalBase" { print $2 }' "$d/meta.txt")
[ -n "$pa" ] && [ "$pa" -gt "$gb" ] || { echo "param_ref: no parameter block past the image's base"; exit 1; }
n=$((pa - gb))
for f in global.bin final.bin; do head -c "$n" "$d/$f" > "$d/$f.cut" && mv "$d/$f.cut" "$d/$f"; done
awk -v n="$n" '$1 == "globalSize" { print $1, n; next } { print }' "$d/meta.txt" > "$d/meta.cut" && mv "$d/meta.cut" "$d/meta.txt"
awk -v n="$n" '$1 == "finalSize" { print $1, n; next } { print }' "$d/final.txt" > "$d/final.cut" && mv "$d/final.cut" "$d/final.txt"
emu > "$one/param.txt" 2>&1 || true
grep -q "BIT-EXACT" "$one/param.txt" ||
  { echo "lift-run on the emulated H100: param_ref, its parameter block cut from the image, not bit-exact"; tail -5 "$one/param.txt"; exit 1; }
grep -v "^paramAddr " "$d/meta.txt" > "$d/meta.cut" && mv "$d/meta.cut" "$d/meta.txt"
if emu > "$one/param-none.txt" 2>&1 && grep -q "BIT-EXACT" "$one/param-none.txt"; then
  echo "lift-run: param_ref bit-exact without the parameter block's address: it does not read the block there"; exit 1
fi
echo "lift-run: param_ref bit-exact with its parameter block cut from the image, read at its address; failed without it"
# Atomics lifted, bit-exact: generic ones (ATOM.E, and sm_80's generic RED.E, through GEN), half a warp's lanes to
# shared memory and half to global through one pointer, on the emulated H100 and A100; and the vector float ones
# (each element an atomic of its own) on the H100.
for c in genatom:h100:sm_90a:ATOM genatom:a100-40:sm_80:ATOM vatomf:h100:sm_90a:F32x4; do
  spec=${c%%:*}; r=${c#*:}; gpu=${r%%:*}; r=${r#*:}; arch=${r%%:*}; want=${r#*:}; ga=$(mktemp -d)
  mkdir -p "$ga/$gpu" && cp -r "$out/$gpu/$spec" "$ga/$gpu/"
  sh tools/lift/check.sh --objects --arch "$arch" "$ga" > "$ga/build.txt" 2>&1 || { tail -5 "$ga/build.txt"; exit 1; }
  d=$(ls -d "$ga/$gpu/$spec"/*/ | head -1)
  grep -q "\"$want\"" "$d/kernel.jsonl" || { echo "$spec on the $gpu: no $want in its listing"; exit 1; }
  LD_LIBRARY_PATH="$(pwd)/.lake/build/cudadev" NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_CUDA="$HOME/cuda" \
    NVGPU_LEAN_CACHE="$(pwd)/.lake/build/cudadev/cache" "$one/lift-run" "$d/$arch.cubin" "$d" 1 > "$ga/run.txt" 2>&1 || true
  grep -q "BIT-EXACT" "$ga/run.txt" || {
    echo "lift-run on the emulated $gpu: $spec not bit-exact"
    # Kept as the row's artifacts (the row's log keeps its last lines): the run, the lifted source, the compiled
    # kernel's listing; here its differing bytes and the compiled atomics, address-space tests and branches.
    "$HOME/cuda/bin/cuobjdump" -sass "$d/$arch.cubin" > "$ga/lifted.sass" 2>&1 || true
    [ -z "${ARMADA_ARTIFACTS:-}" ] || cp "$ga/run.txt" "$d/lifted.cu" "$ga/lifted.sass" "$ARMADA_ARTIFACTS/" 2>/dev/null || true
    grep -E -o '/\*[0-9a-f]{4}\*/ +[^;]*(QSPC|ATOM|RED|CAS|BRA|BSSY|BSYNC|YIELD)[^;]*;' "$ga/lifted.sass" | head -40
    grep 'differs at\|bytes differing' "$ga/run.txt"
    exit 1; }
  echo "lift-run: $spec bit-exact on the emulated $gpu ($(grep -o '"op":"\(ATOM\|RED\)[A-Z]*"' "$d/kernel.jsonl" | sort -u | tr '\n' ' '))"
done
# Divergent kernels whose lanes the kernel's loop orders (lift.py's print_dispatched), lifted as one function and as
# chunk functions (a large kernel's), here a chunk every three instructions outside convergence regions (--chunk 3),
# so control crosses chunks wherever it may: branches and collectives apart (control, convbar, bsyncreuse), calls and returns to
# code addresses (f64divrel), barriers and loops (reduce, welford). Each launch bit-exact on the emulated H100.
for c in control convbar bsyncreuse f64divrel reduce welford control:3 convbar:3 bsyncreuse:3 f64divrel:3 reduce:3 welford:3; do
  n=${c%%:*}; chunk=${c#"$n"}; chunk=${chunk#:}; mode=${chunk:+in chunks}; mode=${mode:-whole}
  mkdir -p "$one/h100" && rm -rf "$one/h100/$n" && cp -r "$out/h100/$n" "$one/h100/"
  for d in "$one"/h100/"$n"/*/; do
    threads=$(awk '$1 == "block" { print $2 * $3 * $4 }' "$d/meta.txt")
    python3 tools/lift/lift.py --threads "$threads" ${chunk:+--chunk "$chunk"} "$d/kernel.jsonl" > "$d/lifted.cu"
    if [ -n "$chunk" ]; then
      grep -q 'lift_chunk1(' "$d/lifted.cu" || { echo "$n: lifted as one function at --chunk $chunk"; exit 1; }
    fi
    # ptxas's optimizers on, where the accelerated mode's first build of a chunked kernel has them off (accel.h): ptxas
    # -O0's own convergence code (barriers set in divergent groups around a chunk's calls) runs on the GPU but not yet on
    # the emulated H100, whose convergence model it deadlocks (f64divrel): an open emulator gap.
    "${NVCC:-nvcc}" -O3 -std=c++17 -ftz=false -prec-div=true -prec-sqrt=true -fmad=false -arch=sm_90a -cubin \
      -I"$one" -I"$d" -o "$d/sm_90a.cubin" "$d/lifted.cu" > "$d/compile.txt" 2>&1 ||
      { echo "$n ($mode): not compiled"; grep -m3 error "$d/compile.txt"; exit 1; }
    t0=$(date +%s)
    LD_LIBRARY_PATH="$(pwd)/.lake/build/cudadev" NVGPU_LEAN_GPU=h100 NVGPU_LEAN_CUDA="$HOME/cuda" \
      NVGPU_LEAN_CACHE="$(pwd)/.lake/build/cudadev/cache" timeout 600 "$one/lift-run" "$d/sm_90a.cubin" "$d" 1 \
      > "$one/chunk.txt" 2>&1 || true
    echo "lift-run: $n ($d) $mode: $(grep -o 'BIT-EXACT' "$one/chunk.txt" || echo 'not bit-exact') in $(( $(date +%s) - t0 )) s"
    if ! grep -q "BIT-EXACT" "$one/chunk.txt"; then
      echo "lift-run on the emulated H100: $n $mode not bit-exact or past 600 s ($d)"; tail -5 "$one/chunk.txt"
      # Where it stopped, in the compiled chunks' listing (a fault names a byte offset), and the kernel's loop.
      # Diagnostics only: none of them ends the row before the other cases run.
      at=$(grep -o ' at [0-9]*: ' "$one/chunk.txt" | head -1 | grep -o '[0-9]*' || true)
      if [ -n "$at" ]; then
        hex=$(printf '%04x' "$at")
        objdump="$(dirname "$(command -v "${NVCC:-nvcc}")")/cuobjdump"
        "$objdump" -sass "$d/sm_90a.cubin" > "$one/chunk.sass" 2>&1 || true
        line=$(grep -n "/\*$hex\*/" "$one/chunk.sass" | head -1 | cut -d: -f1 || true)
        from=$(( ${line:-1} > 80 ? ${line:-1} - 80 : 1 ))
        [ -z "$line" ] || sed -n "$from,$((line + 20))p" "$one/chunk.sass" || true
      fi
      grep -n -A12 'while (true)' "$d/lifted.cu" | head -30
      # The whole listing and source, kept as the row's artifacts, and the convergence barriers' and warp syncs' places.
      grep -n 'BSSY\|BSYNC\|WARPSYNC\|BREAK\|EXIT\|RET\|REDUX' "$one/chunk.sass" 2>/dev/null | head -40
      if [ -n "${ARMADA_ARTIFACTS:-}" ]; then
        for f in chunk.sass chunk.txt; do [ ! -f "$one/$f" ] || cp "$one/$f" "$ARMADA_ARTIFACTS/$n${chunk:+-c$chunk}-$f"; done
        cp "$d/lifted.cu" "$ARMADA_ARTIFACTS/$n${chunk:+-c$chunk}-lifted.cu"
      fi
      # Last, as the row's log keeps its end: what failed (every case run first).
      echo "lift-run on the emulated H100: $n $mode not bit-exact or past 600 s ($d): $(grep -v '^ *differs at' "$one/chunk.txt" | tail -3 | tr '\n' ' ' | cut -c1-400)" >> "$one/chunk-failed.txt"
    fi
  done
done
if [ -s "$one/chunk-failed.txt" ]; then cat "$one/chunk-failed.txt"; exit 1; fi
echo "lift-run: control, convbar, bsyncreuse, f64divrel, reduce and welford whole and in chunks of three instructions bit-exact on the emulated H100"
if [ -n "${ARMADA_ARTIFACTS:-}" ]; then
  find "$out" -name '*.o' -delete
  tar czf "$ARMADA_ARTIFACTS/lift-exports.tgz" -C "$out" .
fi
