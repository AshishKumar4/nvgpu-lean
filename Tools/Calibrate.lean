import NV.SASS.Read
import NV.Core.Engine
import NV.Arch.H200
import NV.Arch.Parts
import NV.Async.TensorMap
import Lean.Data.Json

/-!
`lake exe calibrate`: the calibration check (`docs/calibration.md`). It compiles our microbenchmarks
(`measurements/<part>/bench/*.cu`) with the pinned `nvcc` for each case's part, runs their kernels
through the engine with that part's parameters, computes each benchmark's reported value from the
simulated memory exactly as its host code does, and compares it with the value the benchmark printed
on the GPU, read from a results directory (`--results DIR`, default `measurements`: `DIR/<part>/out/
<file>.txt`, as `measurements/run.sh` writes them, or receipts of earlier runs).

One line per case: the measurement it reproduces, measured and simulated values, the relative
error. A case the engine cannot run yet (an opcode without semantics or timing) is reported as
pending. A case outside its tolerance for a known reason is a known gap (`--gaps FILE`, one JSON
object a line: `out`, `key`, `reason`, optional `ceiling`), reported with the reason, up to its
ceiling (`gapCeiling`). Exit 1 if any other case runs outside its tolerance, if a known gap is now
within it (the entry is stale) or past its ceiling, if a gap names no case, if `--only` selects no
case, or with `--strict` if any case is pending. `--manifest` lists the results files the cases read,
with the bench, target and flags that produce each (`measurements/run.sh`).
-/

open NV NV.SASS NV.Core

/-- A decimal as the benchmarks print it (`4.21`, `1980.0`, `882`). -/
def parseDecimal (s : String) : Option Float :=
  match s.splitOn "." with
  | [i] => i.toNat?.map Float.ofNat
  | [i, f] => do
    let iv ← i.toNat?
    let fv ← f.toNat?
    return Float.ofNat iv + Float.ofNat fv / Float.ofNat (10 ^ f.length)
  | _ => none

/-- The value of `key` on an output line: `key=value`, or the key as a word and the value as the
next (`issue->complete 1216 ns`). -/
def lineValue (line key : String) : Option Float :=
  let ws := line.splitOn " "
  (ws.findSome? fun w =>
    match w.splitOn "=" with
    | [k, v] => if k == key then parseDecimal v else none
    | _ => none) <|>
  ((ws.zip (ws.drop 1)).findSome? fun (w, v) => if w == key then parseDecimal (v.replace "," "") else none)

#guard lineValue "pipes op=imad latency=4.21 warps=16 rate_per_sm=2.645" "rate_per_sm" == some 2.645
#guard lineValue "mem level=shared cycles=28" "cycles" == some 28
#guard lineValue "mem level=shared cycles=28" "latency" == none
#guard lineValue "tmastore op=store grid=1 K=16 S=4096: worst issue->complete 1216 ns, 53.9 GB/s"
  "issue->complete" == some 1216

/-- Where a benchmark's output buffer `r` lives in simulated global memory; a second buffer `g`
(the flags and atomics of `sync.cu`) follows it. -/
def resultBase : UInt64 := 0x10000000
def flagBase : UInt64 := resultBase + 4096

def le (v bytes : Nat) : List UInt8 := (List.range bytes).map fun i => (v >>> (8 * i)).toUInt8

/-- Run `k` on `grid` CTAs of `threads` threads with the arguments `args` (laid out as the ELF
says); return `r[0..words)` as 64-bit words. -/
def launch (p : Params) (k : Kernel) (grid threads : Nat) (args : List Nat) (words : Nat)
    (dynShared := 0) (bytes := 8192) (init : Array (Nat × UInt32) := #[]) (base := resultBase) :
    Except String (Array Nat) := do
  let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
  for ((off, sz), v) in k.params.toList.zip args do
    for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
  -- `init`: words the host wrote before the launch, at byte offsets from `base`.
  let global := init.foldl (fun st (off, w) => st.writeWord off w) (Store.empty base bytes)
  let r ← run p { kernel := k, grid := (grid, 1, 1), block := (threads, 1, 1), params, dynShared, global }
  let ws := r.global.read base (8 * words)
  return Array.ofFn (n := words) fun i =>
    ws[2 * i.val]!.toNat + (ws[2 * i.val + 1]!.toNat <<< 32)

/-- `launch` with the kernel's first parameter a tensor map (`CUtensorMap`, 128 bytes) and the
other arguments after it. -/
def launchMap (p : Params) (k : Kernel) (grid threads : Nat) (map : NV.Async.TensorMap)
    (args : List Nat) (words : Nat) (bytes := 8192) : Except String (Array Nat) := do
  let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
  let some (off0, _) := k.params[0]? | throw "no tensor-map parameter"
  let enc := map.encode
  for j in [0:enc.size] do params := params.set! (off0 + j) enc[j]!
  for ((off, sz), v) in (k.params.toList.drop 1).zip args do
    for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
  let r ← run p { kernel := k, grid := (grid, 1, 1), block := (threads, 1, 1), params,
                  global := Store.empty resultBase bytes }
  let ws := r.global.read resultBase (8 * words)
  return Array.ofFn (n := words) fun i =>
    ws[2 * i.val]!.toNat + (ws[2 * i.val + 1]!.toNat <<< 32)

/-- One measured value and how to reproduce it. -/
structure Case where
  /-- `measurements/h200/out/<file>:<line>`, and the key on that line. -/
  out : String
  key : String
  /-- The bench whose kernels the case runs (`measurements/h200/bench/<bench>.cu`). -/
  bench : String
  run : Params → Array Kernel → Except String Float
  /-- Relative error allowed. -/
  tolerance : Float := 0.05
  /-- The part measured (`NV.Arch.parts`); its kernels are compiled for its target. -/
  part : String := "h200"
  /-- The SM clock the measurement ran at, if not the part's: the part is simulated at it (what a
  cycle is worth against the L2's own clock, `MemParams.l2ClockRefMHz`). -/
  clockMHz : Option Nat := none

/-- The GH200 runs held the SM at 1830 MHz (measurements/gh200/README.md:5). -/
def gh200ClockMHz : Nat := 1830

def kernel (ks : Array Kernel) (name : String) : Except String Kernel :=
  match ks.find? (·.name == name) with
  | some k => .ok k
  | none => .error s!"no kernel {name}"

def benchA (line : Nat) : String := s!"measurements/h200/out/benchA.txt:{line}"

/-- `mem.cu`'s global chase over `bytes`: a pointer chain through every 128-byte line in a
random order (line 0 first), 512 dependent loads per pass, two passes. The host shuffles with
`std::mt19937(7)`; this one with a fixed linear congruential generator, so the order differs but
the chain's structure (each line once, at random) is the same. -/
def chaseStore (bytes : Nat) : Store := Id.run do
  let lines := bytes / 128
  let mut perm := Array.range lines
  let mut x := 7
  for i in [1:lines] do
    let j := lines - i
    x := (x * 6364136223846793005 + 1442695040888963407) % 2 ^ 64
    let k := 1 + (x >>> 33) % j
    perm := perm.swapIfInBounds j k
  let mut g := Store.empty resultBase (bytes + 8192)
  for i in [0:lines] do
    g := g.writeWord (4 * (perm[i]! * 32)) (perm[(i + 1) % lines]! * 32).toUInt32
  return g

/-- `chase_global<cg>` over `bytes` after an L2 flush (a fresh machine): `r[0]` and `r[1]` are
the cold and warm passes' cycles per step. -/
def chase (bytes : Nat) (cg : Bool) (key : String) (line : Nat)
    (file := "measurements/h200/out/benchA.txt") (part := "h200") : Case :=
  { out := s!"{file}:{line}", key, bench := "mem", part
    run := fun p ks => do
      let k ← kernel ks s!"_Z12chase_globalILb{if cg then 1 else 0}EEvPKjPyPj"
      let rAt := resultBase + bytes.toUInt64
      let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
      for ((off, sz), v) in k.params.toList.zip [resultBase.toNat, rAt.toNat, rAt.toNat + 64] do
        for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
      let r ← run p { kernel := k, grid := (1, 1, 1), block := (1, 1, 1), params,
                      global := chaseStore bytes }
      let ws := r.global.read rAt 16
      let i := if key == "cold" then 0 else 1
      return Float.ofNat (ws[2 * i]!.toNat + (ws[2 * i + 1]!.toNat <<< 32)) }

/-- A `benchA.txt` value that is one word of `r` after one launch, as the host prints it. -/
def word (bench : String) (line : Nat) (key kname : String) (grid threads : Nat)
    (args : List Nat) (i : Nat) (file := "benchA.txt") (dynShared := 0) (bytes := 8192)
    (dir := "h200") (part := "h200") : Case :=
  { out := s!"measurements/{dir}/out/{file}:{line}", key, bench, part
    run := fun p ks => do
      let r ← launch p (← kernel ks kname) grid threads args (i + 1) dynShared bytes
      return Float.ofNat r[i]! }

/-- `pipes.cu`: the latency kernel (one warp, one chain of `ops` × 256 dependent operations:
cycles per operation) and the rate kernel at 4, 8 and 16 warps (warp instructions per SM per
cycle, from the first warp's start to the last warp's end; `rateOps` × 256 per warp). The
seed is the kernel's second argument, as bits. -/
def pipes (lat rate : String) (seed : Nat) (latOps rateOps line : Nat)
    (file := "measurements/h200/out/benchA.txt") (part := "h200") (bench := "pipes") : List Case :=
  let latency : Case := {
    out := s!"{file}:{line}", key := "latency", bench, part
    run := fun p ks => do
      let r ← launch p (← kernel ks lat) 1 32 [resultBase.toNat, seed] 2
      return Float.ofNat (r[1]! - r[0]!) / Float.ofNat (latOps * 256) }
  latency :: ([4, 8, 16].zip [line, line + 1, line + 2]).map fun (w, l) =>
    { out := s!"{file}:{l}", key := "rate_per_sm", bench, part
      run := fun p ks => do
        let r ← launch p (← kernel ks rate) 1 (32 * w) [resultBase.toNat, seed] (2 * w)
        let lo := (List.range w).foldl (fun m i => min m r[2 * i]!) r[0]!
        let hi := (List.range w).foldl (fun m i => max m r[2 * i + 1]!) 0
        return Float.ofNat (w * rateOps * 256) / Float.ofNat (hi - lo) }

/-- `pipes.cu`'s `OPBENCH`: `k_OP_X<1>` and `k_OP_X<8>`, 2 and 16 operations per iteration; `ty`
is the seed's type in the mangled name (`f` or `j`). -/
def opbench (stem : String) (ty : String) (seed line : Nat)
    (file := "measurements/h200/out/benchA.txt") (part := "h200") (bench := "pipes") : List Case :=
  let name (chains : Nat) := s!"_Z{stem.length}{stem}ILi{chains}EEvPy{ty}"
  pipes (name 1) (name 8) seed 2 16 line file part bench

/-- `pipes2.cu` on the GH200 (`measurements/gh200/out/pipes2.txt`, three lines an opcode): the
latency and issue rate, as `pipes.cu` measures them, of conversions (F2I, I2FP, FRND, F2F, I2I with
its PRMT), HMNMX2, IDP, BMSK and SGXT. -/
def pipes2Cases : List Case :=
  [("k_OP_F2I", "j", 0x3fc00000), ("k_OP_I2F", "j", 3), ("k_OP_FRND", "f", 0x3fc00000),
   ("k_OP_F2F", "j", 0x3fc00000), ("k_OP_I2I", "j", 300), ("k_OP_HMNMX2", "j", 0x3c003c00),
   ("k_OP_IDP", "j", 0x01020304), ("k_OP_BMSK", "j", 5), ("k_OP_SGXT", "j", 5)].zipIdx.flatMap
    fun ((stem, ty, seed), i) =>
      opbench stem ty seed (2 + 3 * i) "measurements/gh200/out/pipes2.txt" "gh200" "gh200/bench/pipes2"

/-- `pipes3.cu` on the GH200 (`measurements/gh200/out/pipes3.txt`): as `pipes2Cases`, I2F (from
16 bits), HSET2, VIADDMNMX, VIMNMX3, IABS with an add, I2IP and F2I to 8 bits. -/
def pipes3Cases : List Case :=
  [("k_OP_I2F16", "j", 3), ("k_OP_HSET2", "j", 0x3c003c00), ("k_OP_VIADDMNMX", "j", 5),
   ("k_OP_VIMNMX3", "j", 5), ("k_OP_IABS", "j", 5), ("k_OP_I2IP", "j", 5),
   ("k_OP_F2IP", "j", 0x3fc00000)].zipIdx.flatMap fun ((stem, ty, seed), i) =>
    opbench stem ty seed (2 + 3 * i) "measurements/gh200/out/pipes3.txt" "gh200" "gh200/bench/pipes3"

/-- `b200/bench/pairs.cu` on the B200 (`measurements/b200/out/pairs.txt`, three lines an opcode): the
latency and issue rate, as `pipes.cu` measures them, of sm_100a's paired binary32 instructions FFMA2,
FADD2 and FMUL2, their seed a register pair (`y`). -/
def bwPairsCases (part : String) : List Case :=
  [("k_OP_FFMA2", 0x3f8003473f800347), ("k_OP_FADD2", 0x3f8003473f800347),
   ("k_OP_FMUL2", 0x3f8003473f800347)].zipIdx.flatMap fun ((stem, seed), i) =>
    opbench stem "y" seed (1 + 3 * i) s!"measurements/{part}/out/pairs.txt" part "b200/bench/pairs"

/-- One warp's global store rate (`stores.cu`), measured on `part` at `out`'s lines 1–4: one lane
and 32, 8 bytes and 4 per lane, cycles per store. -/
def storeCases (part dir : String) : List Case :=
  [("_Z10store_rateIyLi1EEvPT_iPy", 1, 8192, 1), ("_Z10store_rateIjLi1EEvPT_iPy", 2, 8192, 1),
   ("_Z10store_rateIyLi32EEvPT_iPy", 3, 8192 * 32, 32), ("_Z10store_rateIjLi32EEvPT_iPy", 4, 8192 * 32, 32)].map
    fun (name, line, n, _) =>
      { out := s!"measurements/{dir}/out/stores.txt:{line}", key := "cycles_per_store", bench := "stores",
        part, tolerance := 0.15, clockMHz := if dir == "gh200" then some gh200ClockMHz else none,
        run := fun p ks => do
          let r ← launch p (← kernel ks name) 1 32 [resultBase.toNat + 64, n, resultBase.toNat] 1
            (bytes := 64 + 8 * n)
          return r[0]!.toFloat }

/-- TMA bulk stores and bulk add-reductions from one CTA (`tmastore.cu`, GH200, lines 1–4 and
9–12): K copies of S bytes, issue to completion, nanoseconds (the bench's second launch). -/
def tmaStoreCases : List Case :=
  ([(1, false, 16, 4096), (2, false, 128, 4096), (3, false, 16, 36864), (4, false, 128, 36864),
    (9, true, 16, 4096), (10, true, 128, 4096), (11, true, 16, 36864), (12, true, 128, 36864)]).map
    fun (line, red, k, s) =>
      { out := s!"measurements/gh200/out/tmastore.txt:{line}", key := "issue->complete",
        bench := "tmastore", tolerance := 0.15, clockMHz := some gh200ClockMHz
        run := fun p ks => do
          let name := if red then "_Z7issue_kILb1EEvPcjiPy" else "_Z7issue_kILb0EEvPcjiPy"
          let dst := resultBase.toNat + 4096
          let r ← launch p (← kernel ks name) 1 128 [dst, s, k, resultBase.toNat] 1 (dynShared := s)
            (bytes := 4096 + k * s)
          return r[0]!.toFloat }

/-- The same bulk stores from every SM at once (`tmastore.cu`, GH200, lines 5 and 6: 132 CTAs of
16 or 128 copies of 4 KB, each to its own region): the slowest CTA's issue to completion, which
the L2 slices' write rate (`MemParams.l2SliceWriteBytesPerCycle`) decides through the model's own
path to them, near and far partitions included. -/
def tmaStoreGridCases : List Case :=
  ([(5, 16), (6, 128)]).map fun (line, k) =>
    { out := s!"measurements/gh200/out/tmastore.txt:{line}", key := "issue->complete",
      bench := "tmastore", tolerance := 0.15, clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let dst := resultBase.toNat + 4096
        let r ← launch p (← kernel ks "_Z7issue_kILb0EEvPcjiPy") 132 128 [dst, 4096, k, resultBase.toNat] 132
          (dynShared := 4096) (bytes := 4096 + 132 * k * 4096)
        return (r.foldl max 0).toFloat }

/-- Every SM sweeping an L2-resident 8 MB buffer with `ld.global.cg` loads (`l2bw.cu`, GH200: 4-,
8- and 16-byte loads, 1 and 2 CTAs of 1024 threads per SM), warmed by one sweep on the same
machine as the bench does: the chip's bytes per SM cycle, first CTA start to last CTA end. The
16-byte lines (4, 7) are bound by the L2 slices' read rate (`MemParams.l2SliceBytesPerCycle`), the
narrower ones by each SM's requests in flight. `perMHz`: the clock the bench turned its timer's
nanoseconds into cycles at (the device's reported maximum), when not the one it ran at. -/
def l2bwOn (dir part : String) (sms : Nat) (mhz : Option Nat) (perMHz : Option Nat := none) : List Case :=
  ([(2, 1, 4), (3, 1, 8), (4, 1, 16), (5, 2, 4), (6, 2, 8), (7, 2, 16)]).map fun (line, perSm, size) =>
    { out := s!"measurements/{dir}/out/l2bw.txt:{line}", key := "bytes_per_cycle", bench := "l2bw", part,
      tolerance := 0.15, clockMHz := mhz
      run := fun p ks => do
        let k ← kernel ks (match size with
          | 4 => "_Z5sweepIfEvPKT_miPyPf"
          | 8 => "_Z5sweepIdEvPKT_miPyPf"
          | _ => "_Z5sweepI6float4EvPKT_miPyPf")
        let grid := sms * perSm
        let n := (8 <<< 20) / size
        let buf := resultBase.toNat + 4096 * 4
        let call (reps : Nat) (g : Store) : Except String Launch := do
          let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
          for ((off, sz), v) in k.params.toList.zip [buf, n, reps, resultBase.toNat, buf] do
            for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
          return { kernel := k, grid := (grid, 1, 1), block := (1024, 1, 1), params, global := g }
        let warm ← call 1 (Store.empty resultBase (4096 * 4 + (8 <<< 20)))
        let (m, r1) ← runOn p (Machine.fresh p) warm
        let (_, r2) ← runOn p m (← call 8 r1.global)
        let ws := r2.global.read resultBase (16 * grid)
        let at_ (i : Nat) : Nat := ws[2 * i]!.toNat + (ws[2 * i + 1]!.toNat <<< 32)
        let lo := (List.range grid).foldl (fun a b => min a (at_ (2 * b))) (at_ 0)
        let hi := (List.range grid).foldl (fun a b => max a (at_ (2 * b + 1))) 0
        let cycles := (hi - lo).toFloat * (perMHz.getD p.clockMHz.value).toFloat / 1000
        return (8 * (8 <<< 20) : Nat).toFloat / cycles }

def l2bwCases : List Case := l2bwOn "gh200" "h200" 132 (some gh200ClockMHz)


/-- `sync.cu` on the A100 (`-DNO_SM90`: no mbarrier, try_wait or async-proxy cases), its lines
in `sync-dispatch.txt`: a named barrier's one-way hop, `bar.sync` by CTA size, the per-iteration
costs (kind 1, the async-proxy fence, is absent on sm_80), the flag hop. -/
def a100SyncCases : List Case :=
  let r := resultBase.toNat
  let g := flagBase.toNat
  let a100 (line : Nat) (key kname : String) (grid threads : Nat) (args : List Nat) (i : Nat) :=
    word "sync" line key kname grid threads args i (file := "sync-dispatch.txt")
      (dir := "a100-sxm4-40gb") (part := "a100-40")
  [a100 3 "named_barrier_oneway" "_Z14named_pingpongPy" 1 64 [r] 0] ++
  ([64, 128, 256, 512, 1024].zip [4, 5, 6, 7, 8]).map (fun (n, l) => a100 l "cycles" "_Z8cta_syncPy" 1 n [r] 0) ++
  ((List.range 10).filter (· != 1)).map (fun kind => a100 (9 + kind) "per_iter" "_Z7op_costPyiPi" 1 1 [r, kind, g] kind) ++
  [a100 19 "flag_hop_oneway_ns" "_Z13flag_pingpongPyPi" 2 32 [r, g] 0]

/-- A 2-D tensor map of 32-bit ints, `w` wide and `h` high at `base`, its box 32 x 32. -/
def matrixMap (base w h : Nat) : NV.Async.TensorMap where
  dtype := .s32
  rank := 2
  globalAddress := base.toUInt64
  globalDim := #v[w, h, 1, 1, 1]
  globalStrides := #v[w * 4, 0, 0, 0]
  boxDim := #v[32, 32, 1, 1, 1]
  elementStrides := #v[1, 1, 1, 1, 1]

/-- TMA tensor stores of a 32 x 32 int box from one CTA (`tmatensor.cu`, GH200, lines 1–4 and
9–12: a 1024-int-wide matrix and a 32-int-wide one), K stores then wait_group (all) or
wait_group.read, nanoseconds. -/
def tmaTensorCases : List Case :=
  ([(1, true, 16, false), (2, true, 16, true), (3, true, 128, false), (4, true, 128, true),
    (9, false, 16, false), (10, false, 16, true), (11, false, 128, false), (12, false, 128, true)]).map
    fun (line, wide, k, ro) =>
      { out := s!"measurements/gh200/out/tmatensor.txt:{line}", key := "issue->complete",
        bench := "tmatensor", tolerance := 0.15, clockMHz := some gh200ClockMHz
        run := fun p ks => do
          let w := if wide then 1024 else 32
          let base := resultBase.toNat + 4096
          let map := matrixMap base w ((4 <<< 20) / 4 / w)
          let r ← launchMap p (← kernel ks "_Z8tensor_k14CUtensorMap_stiiiPy") 1 128 map
            [w / 32, k, if ro then 1 else 0, resultBase.toNat] 1 (bytes := 4096 + (4 <<< 20))
          return r[0]!.toFloat }

/-- `word` on a Blackwell part's output `measurements/<part>/out/<file>.txt`. -/
def bwWord (part bench : String) (line : Nat) (key kname : String) (grid threads : Nat) (args : List Nat)
    (i : Nat) (file : String) (dynShared := 0) (bytes := 8192) : Case :=
  word bench line key kname grid threads args i s!"{file}.txt" dynShared bytes part part

/-- `b200/bench/l2tma.cu` on the B200 (`measurements/b200/out/l2tma.txt`): every CTA streaming 2 MB out of
its own 256 KB of an L2-resident buffer through a ring of 16 KB bulk copies, one CTA, 19 (about a GPC), one
an SM and two an SM, at four and eight copies in flight (lines 1-8); then clusters of 16, one (one GPC's
link alone) and seven (lines 9, 10). The L2's TMA bandwidth to the SMs, each SM's and each GPC link's share,
the path a tcgen05 GEMM's operands take. GB/s from the first CTA's start to the last's end (the global
timer); the first pass (warming the windows into the L2) is run as the bench runs it. -/
def bwL2tmaCases (part : String) : List Case :=
  let rows := ([1, 19, 148, 296].zipIdx.flatMap fun (ctas, i) => [4, 8].zipIdx.map fun (slots, j) =>
      (1 + 2 * i + j, ctas, slots, 1)) ++ [(9, 16, 8, 16), (10, 112, 8, 16)]
  rows.map fun (line, ctas, slots, cluster) =>
    { out := s!"measurements/{part}/out/l2tma.txt:{line}", key := "gbps", bench := "b200/bench/l2tma",
      part, tolerance := 0.07
      run := fun p ks => do
        let k ← kernel ks "_Z8l2streamPKcmmjiPy"
        let (window, total, slot) := (262144, 2097152, 16384)
        let src := resultBase.toNat + 8192
        let args := [src, window, total, slot, slots, resultBase.toNat]
        let call (g : Store) : Launch := Id.run do
          let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
          for ((off, sz), v) in k.params.toList.zip args do
            for (b, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + b) byte
          return { kernel := k, grid := (ctas, 1, 1), block := (32, 1, 1), params, global := g,
                   dynShared := slot * slots, cluster := (cluster, 1, 1) }
        let g := Store.empty resultBase (8192 + window * ctas)
        let (m, r1) ← runOn p (Machine.fresh p) (call g)
        let (_, r) ← runOn p m (call r1.global)
        let ws := r.global.read resultBase (16 * ctas)
        let word (i : Nat) : Nat := (ws[2 * i]!.toNat) + (ws[2 * i + 1]!.toNat <<< 32)
        let lo := (List.range ctas).foldl (fun m c => min m (word (2 * c))) (word 0)
        let hi := (List.range ctas).foldl (fun m c => max m (word (2 * c + 1))) 0
        return Float.ofNat (ctas * total) / Float.ofNat (hi - lo) }

/-- `b200/bench/gpcs.cu` on the B200 (`measurements/b200/out/gpcs.txt`): the most clusters of 1 to 16 CTAs,
one an SM, resident at once (`cudaOccupancyMaxActiveClusters`). A cluster runs in one GPC (the engine's
placement), so the model's count is the sum over its GPCs of floor(SMs / size): the layout itself, exactly. -/
def bwGpcsCases (part : String) : List Case :=
  (List.range 16).map fun i =>
    { out := s!"measurements/{part}/out/gpcs.txt:{i + 1}", key := "clusters", bench := "b200/bench/gpcs",
      part, tolerance := 0
      run := fun p _ => .ok (Float.ofNat (p.gpcSMs.value.foldl (fun n g => n + g / (i + 1)) 0)) }

/-- `tma.cu`'s stream on the B200 (`measurements/b200/out/tma.txt:16`): 132 CTAs each streaming its
share through a ring of six 16 KB TMA copies, terabytes a second over the slowest CTA; the model's
CTAs stream 1 MB each (the bench's 2 GB / 132 takes hours), so its ramp weighs more. -/
def bwStreamCase (part : String) : Case :=
  { out := s!"measurements/{part}/out/tma.txt:16", key := "tbps", bench := "tma", part,
    tolerance := 0.1
    run := fun p ks => do
      let (ctas, perCta, slot, slots) := (132, 1048576, 16384, 6)
      let r ← launch p (← kernel ks "_Z6streamPKcmjiPy") ctas 32
        [resultBase.toNat + 4096, perCta, slot, slots, resultBase.toNat] (2 * ctas)
        (dynShared := slot * slots) (bytes := 4096 + ctas * perCta)
      let ns := (Array.range ctas).map fun i => r[2 * i]!
      return (ctas * perCta).toFloat / (ns.foldl max 0).toFloat / 1000 }

/-- `dram.cu` (`measurements/<dir>/out/dram.txt`): every SM full (4 CTAs of 512 threads an SM),
grid-stride `ld.global.cs` reads of a 1 GiB array, `st.global.cs` writes of one, a copy of one into
another and the sum of two into a third (lines 2-5); the host's best of five launches by events, milliseconds (the launch's own overhead in them: a few
microseconds of about 170 to 750). DRAM's sustained rate by mix: the
reads' and writes' turns (`dramTurnaroundPs`) and the rate the channels keep (`dramBytesPerSec`). -/
def dramCases (dir part : String) (sms mhz : Nat) : List Case :=
  let a := resultBase.toNat + 65536
  let c := a + (1 <<< 30)
  let n := (1 <<< 30) / 16
  [("read", 2, "_Z2rdPK5uint4mPS_", [a, n, resultBase.toNat], 1),
   ("write", 3, "_Z2wrP5uint4m", [c, n], 2),
   ("copy", 4, "_Z2cpPK5uint4PS_m", [a, c, n], 2),
   ("add", 5, "_Z3addPK5uint4S1_PS_m", [a, a + (1 <<< 30), a + (2 <<< 30), n], 3)].map fun (key, line, kname, args, arrays) =>
    { out := s!"measurements/{dir}/out/dram.txt:{line}", key, bench := "dram", part, clockMHz := some mhz,
      tolerance := 0.1
      run := fun p ks => do
        let k ← kernel ks kname
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        for ((off, sz), v) in k.params.toList.zip args do
          for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
        let r ← run p { kernel := k, grid := (4 * sms, 1, 1), block := (512, 1, 1), params,
                        global := Store.empty resultBase (65536 + arrays * (1 <<< 30)) }
        return r.counters.cycles.toFloat / mhz.toFloat / 1000 }

/-- `b200/bench/loadlat.cu` on a Blackwell part (`measurements/<part>/out/loadlat.txt`): two CTAs an SM, each one
probe chain of 32 dependent 16-byte loads scattered over 1 GiB while 0, 3 or 7 warps stream scattered 512-byte warp
loads (64 each) over it (lines 1-3): the probe's cycles a load, the median over the CTAs, and the streams' bytes a
cycle over the chip. A DRAM load's latency as the chip's load rises, each run over its own blocks (`base`, W·2^18).
`perMHz`: the clock the bench turned its timer's nanoseconds into cycles at (the device's reported maximum), when
not the one it ran at. -/
def bwLoadlatCases (part : String) (sms : Nat) (dir : String := part) (mhz : Option Nat := none)
    (perMHz : Option Nat := none) : List Case :=
  let grid := 2 * sms
  let buf := resultBase.toNat + 65536
  [(0, 1), (3, 2), (7, 3)].flatMap fun (w, line) =>
    (["probe_cycles"] ++ (if w == 0 then [] else ["bytes_per_cycle"])).map fun key =>
    { out := s!"measurements/{dir}/out/loadlat.txt:{line}", key, bench := "b200/bench/loadlat", part,
      tolerance := 0.1, clockMHz := mhz
      run := fun p ks => do
        -- Each CTA's start word at the most a 64-bit word holds (its atomicMin's), as the host writes it.
        let init := (Array.range grid).flatMap fun i => #[(32 * i + 8, (0xffffffff : UInt32)), (32 * i + 12, 0xffffffff)]
        let r ← launch p (← kernel ks s!"_Z6loadedILi{w}EEvPK5uint4PyPS0_m") grid 256
          [buf, resultBase.toNat, resultBase.toNat + 16384, w <<< 18] (4 * grid) (bytes := 65536 + (1 <<< 30)) (init := init)
        if key == "probe_cycles" then
          let lat := ((Array.range grid).map fun i => r[4 * i]!).qsort (· < ·)
          return Float.ofNat lat[grid / 2]!
        let lo := (List.range grid).foldl (fun a i => min a r[4 * i + 1]!) r[1]!
        let hi := (List.range grid).foldl (fun a i => max a r[4 * i + 2]!) 0
        let bytes := grid * w * 32 * 64 * 16
        return bytes.toFloat / ((hi - lo).toFloat * (perMHz.getD p.clockMHz.value).toFloat / 1000) }

/-- `loadsweep.cu` (`measurements/<dir>/out/loadsweep.txt`): two CTAs an SM; warps 1..W each stream 16 rounds of
eight 512-byte warp loads over 1 GiB, random blocks (pattern 0) or the warp's own 8 KB run a round (pattern 1),
for W 1, 2, 3, 4, 6, 7; a dependent probe besides. The chip's bytes a cycle, a round's median cycles (rounds after
each warp's first), and the probe's median cycles a load. `perMHz` as `bwLoadlatCases`'s. -/
def loadsweepCases (dir part : String) (sms mhz : Nat) (perMHz : Option Nat := none) : List Case :=
  let grid := 2 * sms
  let ws := [1, 2, 3, 4, 6, 7]
  let rounds := 16
  [0, 1].flatMap fun pattern => ws.zipIdx.flatMap fun (w, wi) =>
    ["bytes_per_cycle", "round_p50", "probe_cycles"].map fun key =>
    { out := s!"measurements/{dir}/out/loadsweep.txt:{1 + pattern * ws.length + wi}", key,
      bench := "b200/bench/loadsweep", part, clockMHz := some mhz, tolerance := 0.1
      run := fun p ks => do
        let times := resultBase.toNat
        let probe := times + 8 * grid * 8 * rounds
        let span := probe + 8 * grid
        let words := (span - times) / 8 + 2 + 2 * grid
        let init := (Array.range grid).flatMap fun i =>
          #[(span - times + 8 * (2 + 2 * i), (0xffffffff : UInt32)), (span - times + 8 * (2 + 2 * i) + 4, 0xffffffff)]
        let buf := resultBase.toNat + 8 * words + 65536
        let r ← launch p (← kernel ks "_Z5sweepPK5uint4PyS2_S2_iim") grid 256
          [buf, times, probe, span, w, pattern, 0] words (bytes := 8 * words + 65536 + (1 <<< 30)) (init := init)
        if key == "probe_cycles" then
          let ps := ((Array.range grid).map fun i => r[(probe - times) / 8 + i]!).qsort (· < ·)
          return Float.ofNat ps[grid / 2]!
        if key == "round_p50" then
          let rs := ((Array.range (grid * w)).flatMap fun m => (Array.range (rounds - 1)).map fun j =>
            r[m * rounds + j + 1]!).qsort (· < ·)
          return Float.ofNat rs[rs.size / 2]!
        let sw := (span - times) / 8
        let lo := (List.range grid).foldl (fun a i => min a r[sw + 2 + 2 * i]!) r[sw + 2]!
        let hi := (List.range grid).foldl (fun a i => max a r[sw + 3 + 2 * i]!) 0
        let bytes := grid * w * rounds * 8 * 512
        return bytes.toFloat / ((hi - lo).toFloat * (perMHz.getD p.clockMHz.value).toFloat / 1000) }

/-- `rwsweep.cu` (`measurements/<dir>/out/rwsweep.txt`): two CTAs an SM; warps 1..W each read a 2 KB run of two
1 GiB streams a round (four 512-byte warp loads from each), for 16 rounds, and with writes on store a 2 KB run of a
third, for W 2, 4 and 7 (lines 1-3 without writes, 4-6 with). Over the second half of the rounds: the DRAM bytes a
nanosecond (loads and stores, the global timer), a round's median cycles; and the dependent probe's median cycles a
load. The bench flushes the L2 clean before each run, as the model's fresh one starts. -/
def rwsweepCases (dir part : String) (sms mhz : Nat) : List Case :=
  let grid := 2 * sms
  let ws := [2, 4, 7]
  let rounds := 16
  [0, 1].flatMap fun writes => ws.zipIdx.flatMap fun (w, wi) =>
    ["bytes_per_ns", "round_p50", "probe_cycles"].map fun key =>
    { out := s!"measurements/{dir}/out/rwsweep.txt:{1 + writes * ws.length + wi}", key,
      bench := "b200/bench/rwsweep", part, clockMHz := some mhz, tolerance := 0.1
      run := fun p ks => do
        let times := resultBase.toNat
        let probe := times + 8 * grid * 8 * rounds
        let span := probe + 8 * grid
        let words := (span - times) / 8 + 2 + 2 * grid
        let init := (Array.range grid).flatMap fun i =>
          #[(span - times + 8 * (2 + 2 * i), (0xffffffff : UInt32)), (span - times + 8 * (2 + 2 * i) + 4, 0xffffffff)]
        let a := resultBase.toNat + 8 * words + 65536
        let r ← launch p (← kernel ks "_Z2rwPK5uint4S1_PS_PyS3_S3_iim") grid 256
          [a, a + (1 <<< 30), a + (2 <<< 30), times, probe, span, w, writes, 0] words
          (bytes := 8 * words + 65536 + (3 <<< 30)) (init := init)
        if key == "probe_cycles" then
          let ps := ((Array.range grid).map fun i => r[(probe - times) / 8 + i]!).qsort (· < ·)
          return Float.ofNat ps[grid / 2]!
        if key == "round_p50" then
          let rs := ((Array.range (grid * w)).flatMap fun m => (Array.range (rounds - rounds / 2)).map fun j =>
            r[m * rounds + rounds / 2 + j]!).qsort (· < ·)
          return Float.ofNat rs[rs.size / 2]!
        let sw := (span - times) / 8
        let lo := (List.range grid).foldl (fun a i => min a r[sw + 2 + 2 * i]!) r[sw + 2]!
        let hi := (List.range grid).foldl (fun a i => max a r[sw + 3 + 2 * i]!) 0
        let bytes := grid * w * (rounds - rounds / 2) * 4 * 512 * (if writes == 1 then 3 else 2)
        return bytes.toFloat / (hi - lo).toFloat }

/-- A Blackwell part's runs of the same benches (`measurements/<part>/out/`, one file per bench; the B200's
at an SM clock of 1965 MHz, `mhz`), and of the B200's own `tcgen05.cu` and `tcgen05_pair.cu`, built for the
part's target. -/
def blackwellCases (part : String) (mhz : Option Nat) : List Case :=
  let out (f : String) := s!"measurements/{part}/out/{f}.txt"
  let pf := out "pipes"
  -- sync.cu's five wake_after lines (after trywait_limit), which it gained after the B200's run.
  let wake := if part == "b200" then 0 else 5
  [bwStreamCase part] ++ bwLoadlatCases part 148 ++ loadsweepCases part part 148 (mhz.getD 2032) ++ bwL2tmaCases part ++ bwGpcsCases part ++ l2bwOn part part 148 mhz ++ opbench "k_OP_FFMA" "f" 0x3f800347 1 pf part ++ opbench "k_OP_FADD" "f" 0x3f800347 4 pf part ++
  opbench "k_OP_IMAD" "j" 3 7 pf part ++ opbench "k_OP_IADD" "j" 3 10 pf part ++
  opbench "k_OP_LOP3" "j" 0x12345678 13 pf part ++ opbench "k_OP_SHF" "j" 0x12345678 16 pf part ++
  opbench "k_OP_PRMT" "j" 0x12345678 19 pf part ++ opbench "k_OP_HFMA2" "j" 0x3c003c00 22 pf part ++
  opbench "k_OP_BMUL2" "j" 0x3f803f80 25 pf part ++ opbench "k_OP_BFMA2" "j" 0x3f803f80 28 pf part ++
  opbench "k_OP_EX2" "f" 0x3f000000 31 pf part ++ opbench "k_OP_EX2H" "j" 0x38003800 34 pf part ++
  opbench "k_OP_RCP" "f" 0x3fc00000 37 pf part ++ opbench "k_OP_CVT" "j" 0x3f800000 40 pf part ++
  pipes "_Z5k_mixPyj" "_Z5k_mixPyj" 3 16 16 43 pf part ++
  (pipes "_Z6k_hmmaILi1EEvPy" "_Z6k_hmmaILi4EEvPy" 0 1 4 46 pf part) ++
  [bwWord part "mem" 1 "cycles" "_Z12chase_sharedPy" 2 32 [r] 0 "mem",
   bwWord part "mem" 2 "cycles" "_Z12chase_sharedPy" 2 32 [r] 1 "mem",
   bwWord part "sync" 2 "mbarrier_cta_oneway" "_Z13mbar_pingpongPy" 1 64 [r] 0 "sync",
   bwWord part "sync" 3 "mbarrier_cluster_oneway" "_Z12mbar_clusterPy" 2 32 [r] 0 "sync",
   bwWord part "sync" 4 "named_barrier_oneway" "_Z14named_pingpongPy" 1 64 [r] 0 "sync"] ++
  ([64, 128, 256, 512, 1024].zip [6, 7, 8, 9, 10]).map (fun (n, l) =>
    bwWord part "sync" (l + wake) "cycles" "_Z8cta_syncPy" 1 n [r] 0 "sync") ++
  (List.range 10).map (fun kind =>
    bwWord part "sync" (11 + wake + kind) "per_iter" "_Z7op_costPyiPi" 1 1 [r, kind, g] kind "sync") ++
  [bwWord part "sync" (21 + wake) "flag_hop_oneway_ns" "_Z13flag_pingpongPyPi" 2 32 [r, g] 0 "sync"] ++
  ([(16384, 3), (262144, 5), (4194304, 7)].flatMap fun (bytes, l) =>
    [chase bytes false "cold" l (out "mem") part, chase bytes false "warm" l (out "mem") part,
     chase bytes true "cold" (l + 1) (out "mem") part, chase bytes true "warm" (l + 1) (out "mem") part]) ++
  ([(1024, 1), (4096, 2), (16384, 3), (36864, 4), (65536, 5)].flatMap fun (n, l) =>
    [("cold", 0), ("l2", 1)].map fun (key, i) =>
      bwWord part "tma" l key "_Z8one_copyPKcjPy" 1 32 [r + 4096, n, r] i "tma" n (n + 8192)) ++
  ([1, 2, 4, 8, 16, 32, 64, 128, 256].zipIdx.map fun (kb, i) =>
    bwWord part "icache" (1 + 6 * i) "warm" s!"_Z3runILi{16 * kb}ELi1EEvPfPyffiPK6float4m" 1 64
      [g, r, 0x3f800000, 0x3f7fbe77, 0, g + 64, 0] 1 "icache") ++
  -- tcgen05.cu: one `kind::f16` MMA of M 128, N 64/128/256, issue to its commit's completion
  -- (median of 64), and 64 back to back; the allocator's and tensor memory's moves.
  ([(64, 1), (128, 3), (256, 5)].flatMap fun (n, l) =>
    [bwWord part "b200/bench/tcgen05" l s!"mma_lat_{n}" s!"_Z3mmaILi{n}EEvPm" 1 128 [r] 0 "tcgen05",
     bwWord part "b200/bench/tcgen05" (l + 1) s!"mma_rate_{n}" s!"_Z3mmaILi{n}EEvPm" 1 128 [r] 1 "tcgen05"]) ++
  ([("alloc", 7), ("dealloc", 8), ("ld_lat_x1", 9), ("ld_lat_x8", 10), ("st_lat_x1", 11), ("st_lat_x8", 12),
    ("ld_chain_x1", 13)].zipIdx.map
    fun ((key, l), i) => bwWord part "b200/bench/tcgen05" l key "_Z5movesPmPj" 1 32 [r, g] i "tcgen05") ++
  -- A group of 16 MMAs of M x N x 16, its commit, the wait and a tcgen05.ld 16x256b.x4 (median of
  -- 16), and the rate at that shape: the chain a GDN recurrence runs between products and arithmetic;
  -- its operands interleaved (lines 14-19) and in the 128-byte swizzle (20-25).
  ([(64, 64, 14), (128, 64, 16), (128, 128, 18)].flatMap fun (m, n, l) =>
    [(0, ""), (1, "sw128_")].flatMap fun (sw, tag) =>
      let k := s!"_Z5groupILi{m}ELi{n}ELi{sw}EEvPmPj"
      [bwWord part "b200/bench/tcgen05" (l + 6 * sw) s!"group_lat_{tag}{m}_{n}" k 1 128 [r, g] 0 "tcgen05",
       bwWord part "b200/bench/tcgen05" (l + 6 * sw + 1) s!"group_rate_{tag}{m}_{n}" k 1 128 [r, g] 1 "tcgen05"]) ++
  -- tcmx.cu: the 8-bit MMAs (M 128, N 64/128/256, K 32, E4M3), plain (`kind::f8f6f4`) and block-scaled
  -- (`kind::mxf8f6f4.block_scale`, UE8M0 scales in tensor memory: an MXFP8 GEMM's), issue to commit and 64
  -- back to back.
  ([(0, "f8"), (1, "mx")].flatMap fun (mx, tag) => ([64, 128, 256].zipIdx).flatMap fun (n, i) =>
    let l := 1 + 6 * mx + 2 * i
    [bwWord part "b200/bench/tcmx" l s!"{tag}_lat_{n}" s!"_Z4mma8ILi{n}ELi{mx}EEvPm" 1 128 [r] 0 "tcmx",
     bwWord part "b200/bench/tcmx" (l + 1) s!"{tag}_rate_{n}" s!"_Z4mma8ILi{n}ELi{mx}EEvPm" 1 128 [r] 1 "tcmx"]) ++
  -- The same across a CTA pair (`cta_group::2`, M 256, the 128-byte swizzle), 64 back to back (lines 13-16).
  ([(0, "f8"), (1, "mx")].flatMap fun (mx, tag) => ([128, 256].zipIdx).map fun (n, i) =>
    bwWord part "b200/bench/tcmx" (13 + 2 * mx + i) s!"p{tag}_rate_{n}" s!"_Z5pair8ILi{n}ELi{mx}EEvPm" 2 128 [r] 0 "tcmx") ++
  -- Scale-factor copies (`tcgen05.cp.32x128b.warpx4`) back to back, and groups of three of them then four
  -- block-scaled MMAs, one CTA and a pair (lines 18-21): an MXFP8 GEMM's main-loop step. Then commits back to
  -- back (to three barriers in turn), and the groups each ending in three of them (lines 23-26): its stages'
  -- releases.
  ([("cp_rate", 0, 0, 18), ("pcp_rate", 1, 0, 19), ("mxg_rate", 0, 1, 20), ("pmxg_rate", 1, 1, 21),
    ("cmt_rate", 0, 2, 23), ("pcmt_rate", 1, 2, 24), ("mxc_rate", 0, 3, 25), ("pmxc_rate", 1, 3, 26)].map
    fun (key, pair, kind, l) =>
      bwWord part "b200/bench/tcmx" l key s!"_Z4cpmxILi{pair}ELi{kind}EEvPm" (pair + 1) 128 [r] 0 "tcmx") ++
  -- tcgen05_pair.cu: the same MMA across a CTA pair (`cta_group::2`, M 256), rank 0 issuing; its progress
  -- words (`post`) in the flag page.
  -- Lines 10-15: the same in the 128-byte swizzle (after the three status lines).
  ([(64, 1), (128, 3), (256, 5)].flatMap fun (n, l) => [(0, "", 0), (1, "sw128_", 9)].flatMap fun (sw, tag, off) =>
    let k := s!"_Z4pairILi{n}ELi{sw}EEvPmPVj"
    [bwWord part "b200/bench/tcgen05_pair" (l + off) s!"pair_lat_{tag}{n}" k 2 128 [r, g] 0 "tcgen05_pair",
     bwWord part "b200/bench/tcgen05_pair" (l + off + 1) s!"pair_rate_{tag}{n}" k 2 128 [r, g] 1 "tcgen05_pair"])
where
  r := resultBase.toNat
  g := flagBase.toNat

/-- `icache.cu`'s cold passes on the B200 (`measurements/b200/out/icache.txt`, mode solo), run as
the bench runs them: the kernel once (its module loaded, its code into L2), 132 CTAs of
`run<4096, 7>` (256 KB of other code) displacing the SMs' caches, then the kernel again, whose
first pass is the cold one. `src=hbm`: the bench flushes the L2 before and after the displacement,
so the measured run finds the L2 empty and its code comes from DRAM (a fresh machine would not do:
a module's first launch loads its code through the L2, `MemSys.loadCode`). Cycles of the first pass. -/
def bwIcacheColdCases (part : String) : List Case :=
  ([1, 2, 4, 8, 16, 32, 64, 128, 256].zipIdx).flatMap fun (kb, i) =>
    [("hbm", 1 + 6 * i), ("l2", 2 + 6 * i)].map fun (src, line) =>
      { out := s!"measurements/{part}/out/icache.txt:{line}", key := "cold", bench := "icache", part
        run := fun p ks => do
          let call (k : Kernel) (grid threads : Nat) (args : List Nat) (g : Store) : Launch := Id.run do
            let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
            for ((off, sz), v) in k.params.toList.zip args do
              for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
            return { kernel := k, grid := (grid, 1, 1), block := (threads, 1, 1), params, global := g }
          let k ← kernel ks s!"_Z3runILi{16 * kb}ELi1EEvPfPyffiPK6float4m"
          let d ← kernel ks "_Z3runILi4096ELi7EEvPfPyffiPK6float4m"
          let g := flagBase.toNat
          let args (t : Nat) := [g, t, 0x3f800000, 0x3f7fbe77, 0, g + 64, 0]
          let st := Store.empty resultBase 8192
          let (m, r) ← runOn p (Machine.fresh p) (call k 1 64 (args resultBase.toNat) st)
          let (m, r) ← runOn p m (call d 132 32 (args (resultBase.toNat + 32)) r.global)
          let m := if src == "hbm" then { m with l2 := (Machine.fresh p).l2 } else m
          let (_, r) ← runOn p m (call k 1 64 (args resultBase.toNat) r.global)
          let ws := r.global.read resultBase 16
          return Float.ofNat (ws[0]!.toNat + (ws[1]!.toNat <<< 32)) }

/-- `wgmma.cu` on the GH200 (`measurements/gh200/out/wgmma.txt`, lines 2–19): wgmma SS
m64nNk16 bf16 back to back, 512 commits of four, from one or two warpgroups, alone and beside a
thread streaming TMA bulk copies (mode 1) or LDS.128 (mode 2) into the CTA's shared memory:
cycles per wgmma, the slower warpgroup's. -/
def wgmmaCases : List Case :=
  (([64, 128, 256].zip [0, 1, 2]).flatMap fun (n, ni) => [1, 2].flatMap fun wgs => [0, 1, 2].map fun mode =>
    { out := s!"measurements/gh200/out/wgmma.txt:{2 + 6 * ni + 3 * (wgs - 1) + mode}",
      key := "cycles_per_wgmma", bench := "wgmma", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let src := resultBase.toNat + 4096
        let r ← launch p (← kernel ks s!"_Z4gmmaILi{n}EEvPyiiPK6float4") 1 (wgs * 128 + 32)
          [resultBase.toNat, wgs, mode, src] 2 (dynShared := wgs * (8192 + n * 128) + 16384)
          (bytes := 4096 + 16384)
        return Float.ofNat (max r[0]! (if wgs > 1 then r[1]! else 0)) / Float.ofNat (512 * 4) })

/-- `wgalu.cu` on the GH200 (`measurements/gh200/out/wgalu.txt`, lines 2–16): warpgroup 0 runs
wgmma m64n128k16 bf16 back to back (idle, SS, RS) while warpgroup 1, on the same sub-partitions,
times 65536 instructions a warp of one kind (FFMA, a dependent FMNMX chain, MUFU.EX2, FMUL; or
sleeps): cycles per instruction, the slowest warp's, and cycles per wgmma. -/
def wgaluCases : List Case :=
  (List.range 5).flatMap fun kind => (List.range 3).flatMap fun form =>
    let line := s!"measurements/gh200/out/wgalu.txt:{2 + 3 * kind + form}"
    let go (p : Params) (ks : Array Kernel) : Except String (Array Nat) := do
      launch p (← kernel ks "_Z1kPyiif") 1 256 [resultBase.toNat, kind, form, 0x3f800000] 12
        (dynShared := 8192 + 16384) (bytes := 4096)
    (if kind == 4 then [] else
      [{ out := line, key := "cycles_per_instr", bench := "gh200/bench/wgalu", clockMHz := some gh200ClockMHz
         run := fun p ks => do
           let r ← go p ks
           return Float.ofNat ((List.range 4).foldl (fun m w => max m r[8 + w]!) 0) / 65536.0 }]) ++
    (if form == 0 then [] else
      [{ out := line, key := "wgmma_cycles_each", bench := "gh200/bench/wgalu", clockMHz := some gh200ClockMHz
         run := fun p ks => do
           let r ← go p ks
           return Float.ofNat r[0]! / Float.ofNat (max r[1]! 1) }])

/-- `wgissue.cu` on the GH200 (`measurements/gh200/out/wgissue.txt`, lines 2–11): warpgroup 0
issues wgmma m64n128k16 SS four a commit group (wait_group 1), one (wait_group 0), eight
(wait_group 1), or none, or is absent, while warpgroup 1 times FFMA or MUFU.EX2 on the same
sub-partitions: cycles per instruction, the slowest warp's, and cycles per wgmma (per loop round
without wgmma). -/
def wgissueCases : List Case :=
  ([0, 2].zip [0, 1]).flatMap fun (kind, ki) => (List.range 5).flatMap fun pattern =>
    let line := s!"measurements/gh200/out/wgissue.txt:{2 + 5 * ki + pattern}"
    let go (p : Params) (ks : Array Kernel) : Except String (Array Nat) := do
      launch p (← kernel ks "_Z1kPyiif") 1 256 [resultBase.toNat, kind, pattern, 0x3f800000] 12
        (dynShared := 8192 + 16384) (bytes := 4096)
    { out := line, key := "cycles_per_instr", bench := "gh200/bench/wgissue", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let r ← go p ks
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[8 + w]!) 0) / 65536.0 } ::
    (if pattern == 4 then [] else
      [{ out := line, key := "cycles_per_wgmma_or_round", bench := "gh200/bench/wgissue",
         clockMHz := some gh200ClockMHz
         run := fun p ks => do
           let r ← go p ks
           return Float.ofNat r[0]! / Float.ofNat (max r[1]! 1) }])

/-- `wglds16.cu` on the GH200 (`measurements/gh200/out/wglds16.txt`, lines 2–13; `wglds.cu`'s
kernel at 16 rounds, whose 256 measure within 1-5% of it): warpgroup 0 runs wgmma m64n128k16 (idle,
SS, RS) while warpgroup 1, on the same SM, times shared-memory accesses (LDS.64, a dependent
LDS.32 chain, STS.128, LDS.128): cycles per access, the slowest warp's, and cycles per wgmma. -/
def wgldsCases : List Case :=
  (List.range 4).flatMap fun kind => (List.range 3).flatMap fun form =>
    let line := s!"measurements/gh200/out/wglds16.txt:{2 + 3 * kind + form}"
    let go (p : Params) (ks : Array Kernel) : Except String (Array Nat) := do
      launch p (← kernel ks "_Z1kPyiif") 1 256 [resultBase.toNat, kind, form, 0x3f800000] 12
        (dynShared := 8192 + 16384 + 16384) (bytes := 4096)
    { out := line, key := "cycles_per_access", bench := "gh200/bench/wglds16", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let r ← go p ks
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[8 + w]!) 0) / 4096.0 } ::
    (if form == 0 then [] else
      [{ out := line, key := "wgmma_cycles_each", bench := "gh200/bench/wglds16", clockMHz := some gh200ClockMHz
         run := fun p ks => do
           let r ← go p ks
           return Float.ofNat r[0]! / Float.ofNat (max r[1]! 1) }])

/-- `wglds.cu` on a Modal B300 (`measurements/b300/modal/out/wglds.txt`, line 1; simulated with `wglds16.cu`'s
kernel, as `wgldsCases`): warpgroup 1 alone times LDS.64, eight a round: cycles per access, the slowest warp's. -/
def wgldsB300Cases : List Case :=
  -- The B300 ran kind 0 alone (the later kinds' launch failed there: sm_103a has no wgmma).
  (List.range 1).map fun kind =>
    { out := s!"measurements/b300/modal/out/wglds.txt:{1 + 3 * kind}", key := "cycles_per_access", part := "b300",
      bench := "gh200/bench/wglds16", clockMHz := some 2032
      run := fun p ks => do
        let r ← launch p (← kernel ks "_Z1kPyiif") 1 256 [resultBase.toNat, kind, 0, 0x3f800000] 12
          (dynShared := 8192 + 16384 + 16384) (bytes := 4096)
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[8 + w]!) 0) / 4096.0 }

/-- `wgmio.cu` on the GH200 (`measurements/gh200/out/wgmio.txt`, lines 2–7): warpgroup 1 streams
STS.128 or sleeps (`__nanosleep(1000)` until told to stop) while warpgroup 0 times 4096 dependent
steps of an LDG.CG chain through an L2-resident table, an LDS chain or an FFMA chain (each step
behind a uniform three-way branch): cycles a step, the slowest warp's. -/
def wgmioCasesOn (file part : String) (first mhz : Nat) : List Case :=
  (List.range 3).flatMap fun kind => (List.range 2).map fun stream =>
    { out := s!"measurements/{file}:{first + 2 * kind + stream}", key := "cycles_per_step", part,
      bench := "gh200/bench/wgmio", clockMHz := some mhz
      run := fun p ks => do
        -- The table the host fills: entry i holds (i * 4099 + 17) % 16384.
        let r ← launch p (← kernel ks "_Z1kPyPKjii") 1 256 [resultBase.toNat, resultBase.toNat + 4096, kind, stream] 12
          (dynShared := 4096 + 16384) (bytes := 4096 + 65536)
          (init := (List.range 16384).toArray.map fun i => (4096 + 4 * i, ((i * 4099 + 17) % 16384).toUInt32))
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[w]!) 0) / 4096.0 }

def wgmioCases : List Case := wgmioCasesOn "gh200/out/wgmio.txt" "h200" 2 gh200ClockMHz

/-- `wgmio.cu` on a Modal B300 (`measurements/b300/modal/out/wgmio.txt`, lines 1–6, at 2032 MHz as sampled). -/
def wgmioB300Cases : List Case := wgmioCasesOn "b300/modal/out/wgmio.txt" "b300" 1 2032

/-- `mioq.cu` on a Modal GPU (`measurements/DIR/modal/out/mioq.txt`): N (8 or 32) shared loads or stores of one
kind (LDS.32, LDS.64, LDS.128, STS.32, STS.64) back to back between two clock reads, by one warp alone, one warp on
each of four sub-partitions, and four warps on one sub-partition; the median warp's cycles. The file's line 1 is
its header; then each kind's N of 1, 2, 4, 8, 16, 32, each case in turn. -/
def mioqCasesOn (dir part : String) (mhz : Nat) : List Case :=
  (List.range 5).flatMap fun kind => [(8, 3), (32, 5)].flatMap fun (n, ni) =>
    [(32, 0x1), (128, 0xf), (512, 0x1111)].zipIdx.map fun ((threads, active), ci) =>
    { out := s!"measurements/{dir}/modal/out/mioq.txt:{2 + 18 * kind + 3 * ni + ci}", key := "cycles", part,
      bench := "h200/bench/mioq", clockMHz := some mhz
      run := fun p ks => do
        let r ← launch p (← kernel ks s!"_Z4mioqILi{n}ELi{kind}EEvPyi") 1 threads [resultBase.toNat, active] 32
        let ws := (List.range (threads / 32)).filter (fun w => (active >>> w) % 2 == 1) |>.map (r[2 * ·]!)
        let sorted := ws.toArray.qsort (· < ·)
        return Float.ofNat sorted[sorted.size / 2]! }

/-- `wgbra.cu` on the GH200 (`measurements/gh200/out/wgbra.txt`, lines 2–5): four warps, one a
sub-partition, each time 2048 steps of a 4-FFMA dependent chain: no branch; a taken forward branch
(over 16 FFMAs) every step; every 4th step; a backward loop branch every step. Cycles a step, the
slowest warp's. -/
def wgbraCases : List Case :=
  (List.range 4).map fun kind =>
    { out := s!"measurements/gh200/out/wgbra.txt:{2 + kind}", key := "cycles_per_step",
      bench := "gh200/bench/wgbra", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let r ← launch p (← kernel ks "_Z1kPyijf") 1 128 [resultBase.toNat, kind, 1, 0x3f800000] 12
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[w]!) 0) / 2048.0 }

/-- `wgs2r.cu` on the GH200 (`measurements/gh200/out/wgs2r.txt`, lines 2–4): four warps, one a
sub-partition, each time 2048 steps of a `%smid` read consumed by an add, a dependent LDS chain, or
the chain with a `%smid` read feeding each address. Cycles a step, the slowest warp's. -/
def wgs2rCases : List Case :=
  (List.range 3).map fun kind =>
    { out := s!"measurements/gh200/out/wgs2r.txt:{2 + kind}", key := "cycles_per_step",
      bench := "gh200/bench/wgs2r", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let r ← launch p (← kernel ks "_Z1kPyi") 1 128 [resultBase.toNat, kind] 12
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[w]!) 0) / 2048.0 }

/-- `wgjump.cu` on the GH200 (`measurements/gh200/out/wgjump.txt`, lines 2–12): four warps, one a
sub-partition, each time 2048 steps of a 4-FFMA dependent chain behind an always-taken forward
branch over 1, 2, 4 (predicated), 8, 16, 32 or 64 instructions, or in loops of 4, 16, 64, 256
FFMAs. Cycles a step, the slowest warp's. -/
def wgjumpCases : List Case :=
  (List.range 11).map fun kind =>
    { out := s!"measurements/gh200/out/wgjump.txt:{2 + kind}", key := "cycles_per_step",
      bench := "gh200/bench/wgjump", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let r ← launch p (← kernel ks "_Z1kPyijf") 1 128 [resultBase.toNat, kind, 1, 0x3f800000] 12
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[w]!) 0) / 2048.0 }

/-- `wgjump.cu` on the A100 (`measurements/a100-sxm4-40gb/out/wgjump.txt`, lines 2–12), as on the
GH200 (`wgjumpCases`), the SM at the 1095 MHz the run held. -/
def wgjumpA100Cases : List Case :=
  (List.range 11).map fun kind =>
    { out := s!"measurements/a100-sxm4-40gb/out/wgjump.txt:{2 + kind}", key := "cycles_per_step",
      bench := "a100-sxm4-40gb/bench/wgjump", part := "a100-40", clockMHz := some 1095
      run := fun p ks => do
        let r ← launch p (← kernel ks "_Z1kPyijf") 1 128 [resultBase.toNat, kind, 1, 0x3f800000] 12
        return Float.ofNat ((List.range 4).foldl (fun m w => max m r[w]!) 0) / 2048.0 }

/-- `ldlat.cu` (`measurements/{a100-sxm4-40gb,gh200}/out/ldlat.txt`, lines 2-9): one thread's chain
of loads of one global word, each address from the last load's value, a kernel a kind: weak (L1),
.cg, .cv, .relaxed.gpu, .relaxed.sys, .acquire.gpu, .volatile, and an atomic add of 0. Cycles a
load. -/
def ldlatCases (dirs : List (String × String × Nat)) : List Case :=
  dirs.flatMap fun (dir, part, mhz) =>
    (List.range 8).map fun kind =>
      { out := s!"measurements/{dir}/out/ldlat.txt:{2 + kind}", key := "cycles_per_load",
        bench := s!"{dir}/bench/ldlat", part, clockMHz := some mhz
        run := fun p ks => do
          let base : UInt64 := 0x7f0000000000  -- the launch specs' `NV.Launch.globalBase`
          let r ← launch p (← kernel ks s!"_Z1kILi{kind}EEvPyPKj") 1 1 [base.toNat, base.toNat + 4096] 1 (base := base)
          return Float.ofNat r[0]! }

/-- `order.cu` (`measurements/{a100-sxm4-40gb,gh200}/out/order.txt`, lines 2-11): one thread's chain
of global operations on one address, each waiting on the last through its result register: an
atomic add relaxed, release, acquire, acq_rel, after and before a fence.acq_rel.gpu; a load
relaxed, acquire, before a fence; the fence alone. Cycles an iteration. -/
def orderCases : List Case :=
  [("a100-sxm4-40gb", "a100-40", 1095), ("gh200", "h200", gh200ClockMHz)].flatMap fun (dir, part, mhz) =>
    (List.range 10).map fun kind =>
      { out := s!"measurements/{dir}/out/order.txt:{2 + kind}", key := "cycles_per_iter",
        bench := s!"{dir}/bench/order", part, clockMHz := some mhz
        run := fun p ks => do
          let base : UInt64 := 0x7f0000000000  -- the launch specs' `NV.Launch.globalBase`
          let r ← launch p (← kernel ks "_Z1kPyiPi") 1 1 [base.toNat, kind, base.toNat + 4096] 1 (base := base)
          return Float.ofNat r[0]! }

/-- `brx2.cu` (`measurements/{a100-sxm4-40gb,gh200}/out/brx2.txt`, lines 2-6): one warp's loop of a
4-FFMA chain and a brx.idx over 16 targets at a launch-fixed index, uniform (ULDC, BRXU) or per
thread as far as the compiler knows (LDC c[0x2][R], BRX); the same at the iteration's index; and
the per-thread fixed-index constant load alone. Cycles an iteration, a kernel a kind. -/
def brx2Cases : List Case :=
  [("a100-sxm4-40gb", "a100-40", 1095), ("gh200", "h200", gh200ClockMHz)].flatMap fun (dir, part, mhz) =>
    (List.range 5).map fun kind =>
      { out := s!"measurements/{dir}/out/brx2.txt:{2 + kind}", key := "cycles_per_iter",
        bench := s!"{dir}/bench/brx2", part, clockMHz := some mhz
        run := fun p ks => do
          let base : UInt64 := 0x7f0000000000  -- the launch specs' `NV.Launch.globalBase`
          let r ← launch p (← kernel ks s!"_Z1kILi{kind}EEvPyif") 1 32 [base.toNat, 5, 0x3f800000] 1 (base := base)
          return Float.ofNat r[0]! / 2048.0 }

/-- `uldc.cu` on the A100 (`measurements/a100-sxm4-40gb/out/uldc.txt`, lines 2-7): one warp's loop of
a 4-FFMA dependent chain and, by kind, nothing more; a constant-table load at a fixed index (ptxas
hoists it); at the iteration's index (LDC c[0x3][R]); chained through one 64-byte table (ULDC
c[0x3][UR]); a BRX at a fixed index (ULDC c[0x2][UR], BRXU); the last two together. Cycles an
iteration. -/
def uldcCases : List Case :=
  (List.range 6).map fun kind =>
    { out := s!"measurements/a100-sxm4-40gb/out/uldc.txt:{2 + kind}", key := "cycles_per_iter",
      bench := "a100-sxm4-40gb/bench/uldc", part := "a100-40", clockMHz := some 1095
      run := fun p ks => do
        let base : UInt64 := 0x7f0000000000  -- the launch specs' `NV.Launch.globalBase`
        let r ← launch p (← kernel ks "_Z1kPyiif") 1 32 [base.toNat, kind, 5, 0x3f800000] 1 (base := base)
        return Float.ofNat r[0]! / 2048.0 }

/-- `brx.cu` (`measurements/{a100-sxm4-40gb,gh200}/out/brx.txt`, lines 2–7): one warp's loop of
2048 iterations, a 4-FFMA chain alone, with an indexed constant load in the chain, with a 16-case
switch on the iteration and on a fixed value (branch trees), and with an indirect branch over 16
targets (`brx.idx`, one BRX) on the iteration and on a fixed value. Cycles an iteration. The bench
has a `__constant__` table, module data, so its buffer is where launch specs put theirs, near it. -/
def brxCases : List Case :=
  [("a100-sxm4-40gb", "a100-40", 1095), ("gh200", "h200", gh200ClockMHz)].flatMap fun (dir, part, mhz) =>
    (List.range 6).map fun kind =>
      { out := s!"measurements/{dir}/out/brx.txt:{2 + kind}", key := "cycles_per_iter",
        bench := s!"{dir}/bench/brx", part, clockMHz := some mhz
        run := fun p ks => do
          let base : UInt64 := 0x7f0000000000  -- the launch specs' `NV.Launch.globalBase`
          let r ← launch p (← kernel ks "_Z1kPyiif") 1 32 [base.toNat, kind, 5, 0x3f800000] 1 (base := base)
          return Float.ofNat r[0]! / 2048.0 }

/-- `fair.cu` (`measurements/{a100-sxm4-40gb,gh200}/out/fair.txt`, lines 1, 3, 5, 7, 9 and 11): one
CTA of 1024 threads looping 64 times, then of 32, 128, 256, 512 and 1024 threads looping 512 times,
each warp 192 independent ALU operations (six chains) an iteration. Cycles from the first warp's
start to the last warp's end. -/
def fairCases : List Case :=
  [("a100-sxm4-40gb", "a100-40", 1095), ("gh200", "h200", gh200ClockMHz)].flatMap fun (dir, part, mhz) =>
    [(1, 1024, 64, 1), (3, 32, 512, 7), (5, 128, 512, 7), (7, 256, 512, 7), (9, 512, 512, 7),
     (11, 1024, 512, 7)].map fun (line, threads, iters, seed) =>
      { out := s!"measurements/{dir}/out/fair.txt:{line}", key := "total",
        bench := "h200/bench/fair", part, clockMHz := some mhz
        run := fun p ks => do
          let r ← launch p (← kernel ks "_Z4fairPyij") 1 threads [resultBase.toNat, iters, seed] (threads / 16)
          let starts := (List.range (threads / 32)).map fun w => r[2 * w]!
          let ends := (List.range (threads / 32)).map fun w => r[2 * w + 1]!
          return Float.ofNat (ends.foldl max 0 - starts.foldl min starts[0]!) }

/-- `tlbtma.cu` on the GH200 (`measurements/gh200/out/tlbtma.txt`): one bulk copy of 1, 16 or 64 KB
into shared memory, issue to mbarrier completion, on a fresh machine (the GPU's after an L2 flush)
and again from L2 (the copy run once before on the same machine). Cycles. -/
def tlbtmaCases : List Case :=
  [(1024, 2, 5), (16384, 6, 9), (65536, 10, 13)].flatMap fun (bytes, cold, l2) =>
    [("cold", cold), ("l2", l2)].map fun (mode, line) =>
      { out := s!"measurements/gh200/out/tlbtma.txt:{line}", key := "cycles",
        bench := "gh200/bench/tlbtma", clockMHz := some gh200ClockMHz
        run := fun p ks => do
          let k ← kernel ks "_Z4copyPKcjiPy"
          let src := resultBase.toNat + 8192
          let call (g : Store) : Launch := Id.run do
            let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
            for ((off, sz), v) in k.params.toList.zip [src, bytes, 0, resultBase.toNat] do
              for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
            return { kernel := k, grid := (1, 1, 1), block := (32, 1, 1), params, dynShared := bytes,
                     global := g }
          let (m, r) ← runOn p (Machine.fresh p) (call (Store.empty resultBase (8192 + bytes)))
          let r ← if mode == "l2" then (·.2) <$> runOn p m (call r.global) else pure r
          let ws := r.global.read resultBase 2
          return Float.ofNat (ws[0]!.toNat + (ws[1]!.toNat <<< 32)) }

/-- `mem.cu` on the GH200 (`measurements/gh200/out/mem.txt`): the H200's global chases, cold (after an
L2 flush: DRAM) and warm, at the GH200's clock. -/
def gh200ChaseCases : List Case :=
  [(16384, 4), (262144, 6), (4194304, 8)].flatMap fun (bytes, l) =>
    [(false, l), (true, l + 1)].flatMap fun (cg, line) => ["cold", "warm"].map fun key =>
      { chase bytes cg key line "measurements/gh200/out/mem.txt" "gh200" with clockMHz := some gh200ClockMHz }

/-- `constcold.cu` on the GH200 (`measurements/gh200/out/constcold.txt`): a chain of 32 dependent loads
from a 2 KB parameter block, each from another 64-byte line, at the kernel's start (cold) and again
(warm), by one CTA and by 132 at once; and on the A100. Cycles a load, the median over the CTAs. -/
def constcoldCases : List Case :=
  [("gh200", "gh200", gh200ClockMHz), ("a100-sxm4-40gb", "a100-40", 1095)].flatMap fun (dir, part, mhz) =>
  [(1, 2), (132, 3)].flatMap fun (ctas, line) => ["cold_cycles", "warm_cycles"].map fun key =>
    { out := s!"measurements/{dir}/out/constcold.txt:{line}", key,
      bench := s!"{dir}/bench/constcold", part, clockMHz := some mhz
      run := fun p ks => do
        let k ← kernel ks "_Z5chain1PPy"
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        -- The struct's words: line k's first points at line k + 1.
        for i in [0:32] do
          for (j, byte) in (List.range 4).zip (le (16 * (i + 1)) 4) do params := params.set! (64 * i + j) byte
        for (j, byte) in (List.range 8).zip (le resultBase.toNat 8) do params := params.set! (2048 + j) byte
        let r ← run p { kernel := k, grid := (ctas, 1, 1), block := (32, 1, 1), params,
                        global := Store.empty resultBase 8192 }
        let ws := r.global.read resultBase (ctas * 24)
        let i := if key == "cold_cycles" then 0 else 1
        let cs := ((List.range ctas).map fun b => ws[6 * b + 2 * i]!.toNat + (ws[6 * b + 2 * i + 1]!.toNat <<< 32)).toArray.qsort (· < ·)
        return Float.ofNat cs[ctas / 2]! / 32.0 }

/-- `coldburst.cu` on the GH200 (`measurements/gh200/out/coldburst.txt`): 132 CTAs, one per SM,
each copying `bytes` into shared memory with bulk copies at its start, as FlashAttention-3's
forward begins; issue to completion, the median and the largest over the CTAs. The CTAs share
nothing (own), FA3's way (a 3/7 share their own, the rest one of 16 regions each eight read), or
everything (all). On a fresh machine (the GPU's after an L2 flush) and again from L2. Cycles; the
16 and 56 KB rows (the 128 KB rows' run is long). -/
def coldburstCases : List Case :=
  ([16384, 57344].zipIdx.flatMap fun (bytes, bi) => (List.range 3).flatMap fun share =>
    [0, 1].map fun l2 => (bytes, share, l2, "median_cycles", 2 + (bi * 3 + share) * 2 + l2)).map
    fun (bytes, share, l2, key, line) =>
      { out := s!"measurements/gh200/out/coldburst.txt:{line}", key,
        bench := "gh200/bench/coldburst", part := "gh200", clockMHz := some gh200ClockMHz
        run := fun p ks => do
          let k ← kernel ks "_Z5burstPKcS0_jiPy"
          let own := resultBase.toNat + 8192
          let shared := own + (32 <<< 20)
          let call (g : Store) : Launch := Id.run do
            let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
            for ((off, sz), v) in k.params.toList.zip [own, shared, bytes, share, resultBase.toNat] do
              for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
            return { kernel := k, grid := (132, 1, 1), block := (32, 1, 1), params, dynShared := bytes,
                     global := g }
          let (m, r) ← runOn p (Machine.fresh p) (call (Store.empty resultBase (8192 + (64 <<< 20))))
          let r ← if l2 == 1 then (·.2) <$> runOn p m (call r.global) else pure r
          let ws := r.global.read resultBase (132 * 8)
          let cs := ((List.range 132).map fun i => ws[2 * i]!.toNat + (ws[2 * i + 1]!.toNat <<< 32)).toArray.qsort (· < ·)
          return Float.ofNat (if key == "max_cycles" then cs[131]! else cs[66]!) }

/-- `dramload.cu` on the GH200 (`measurements/gh200/out/dramload.txt`, lines 2-5): 132 CTAs, one an
SM, each bulk-copying 32 KB from DRAM at once (one mbarrier), in chunks of 32768, 8192, 2048 and
512 bytes interleaved across the CTAs; a fresh machine (cold). The median over CTAs of the cycles
from the first copy's issue to the mbarrier's completion (the bench's median: the 67th of 132). -/
def dramloadCases : List Case :=
  [32768, 8192, 2048, 512].zipIdx.map fun (chunk, i) =>
    { out := s!"measurements/gh200/out/dramload.txt:{2 + i}", key := "median_cycles",
      bench := "gh200/bench/dramload", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks "_Z1kPKciPy"
        let base := resultBase.toNat + 4096
        let r ← launch p k 132 32 [base, chunk, resultBase.toNat] 132 (dynShared := 32768)
          (bytes := 4096 + 132 * 32768)
        let sorted := r.qsort (· < ·)
        return sorted[66]!.toFloat }

/-- `dramq.cu` on the GH200 (`measurements/gh200/out/dramq.txt`): 132 CTAs, one an SM, each
bulk-copying 32 KB of its own from DRAM after an L2 flush (a fresh machine): as the kernel's first
global access (cold), after a lone load of another allocation's word (ldfar) or of a word past the
copies in the same allocation (ldnear), and from L2 (the launch run once before); the median and the
largest over the CTAs of the cycles from the copy's issue to its completion. And `tmald2.cu`'s bulk
kernel from DRAM (4 tiles of 32 KB as two 16 KB copies, 1 or 2 stages in flight): each tile's
completion from the CTA's first issue, the median over the CTAs. -/
def dramqCases : List Case :=
  let q (vs : Array Nat) (pq : Float) : Float :=
    let s := vs.qsort (· < ·)
    s[(pq * (s.size - 1).toFloat + 0.5).toUInt64.toNat]!.toFloat
  let src := resultBase.toNat + 16384
  let call (k : Kernel) (args : List Nat) (dyn bytes : Nat) (g : Option Store) : Launch := Id.run do
    let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
    for ((off, sz), v) in k.params.toList.zip args do
      for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
    return { kernel := k, grid := (132, 1, 1), block := (32, 1, 1), params, dynShared := dyn,
             global := g.getD (Store.empty resultBase bytes) }
  let word (ws : Array UInt32) (i : Nat) : Nat := ws[2 * i]!.toNat + (ws[2 * i + 1]!.toNat <<< 32)
  let burst := [("cold", 0, 2), ("ldfar", 1, 5), ("ldnear", 2, 8), ("l2", 0, 11)].flatMap fun (mode, kind, line) =>
    [("p50", 0.5), ("max", 1.0)].map fun (key, pq) =>
    { out := s!"measurements/gh200/out/dramq.txt:{line}", key, bench := "gh200/bench/dramq",
      part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks "_Z5burstPKcPKjiPy"
        let c := call k [src, resultBase.toNat + 8192, kind, resultBase.toNat] 32768 (16384 + (12 <<< 20)) none
        let m := Machine.fresh p
        let m ← if mode == "l2" then pure (← runOn p m c).1 else pure m
        let (_, r) ← runOn p m c
        let ws := r.global.read resultBase (8 * 4 * 132)
        return q ((Array.range 132).map fun i => word ws (4 * i + 2)) pq }
  let tiles := [1, 2].flatMap fun st => (List.range 4).map fun t => (st, t)
  burst ++ tiles.map fun (st, t) =>
    { out := s!"measurements/gh200/out/dramq.txt:{14 + 4 * (st - 1) + t}", key := "p50",
      bench := "gh200/bench/dramq", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks "_Z5tilesiPyPKc"
        let c := call k [st, resultBase.toNat, src] (st * 32768) (16384 + 132 * 4 * 32768) none
        let (_, r) ← runOn p (Machine.fresh p) c
        let ws := r.global.read resultBase (8 * 8 * 132)
        return q ((Array.range 132).map fun i => word ws (8 * i + t)) 0.5 }

/-- `sched.cu` on the GH200 and the A100 (`measurements/{gh200,a100-sxm4-40gb}/out/sched.txt`): two warps of one sub-partition
(warps 0 and 4 of a 256-thread CTA), each 4096 instructions of an FMUL stream over 16 registers (S)
or one dependent FFMA chain (C), alone or together: each warp's end, cycles from the first warp's
start. -/
def schedCases : List Case :=
  [("gh200", "gh200", gh200ClockMHz), ("a100-sxm4-40gb", "a100-40", 1095)].flatMap fun (dir, part, mhz) =>
  [("SS", 0, 0, 2), ("CS", 1, 0, 3), ("SC", 0, 1, 4), ("CC", 1, 1, 5), ("S-", 0, 2, 6), ("C-", 1, 2, 7)].flatMap
    fun (_, k0, k4, line) =>
    (if k4 == 2 then ["w0_end"] else ["w0_end", "w4_end"]).map fun key =>
    { out := s!"measurements/{dir}/out/sched.txt:{line}", key, bench := "gh200/bench/sched",
      part, clockMHz := some mhz
      run := fun p ks => do
        let r ← launch p (← kernel ks "_Z1kiifPyPf") 1 256
          [k0, k4, 0x3f800000, resultBase.toNat, resultBase.toNat + 4096] 16
        let base := if k4 == 2 then r[0]! else min r[0]! r[8]!
        return ((if key == "w0_end" then r[4]! else r[12]!) - base).toFloat }

/-- `fa3pro.cu` on the GH200 (`measurements/gh200/out/fa3pro.txt`): FlashAttention-3's forward prologue
in miniature, 132 CTAs of a producer and two consumer warpgroups; the producer's thread prefetches three
tensor maps, initializes three mbarriers and issues Q, K and V (32 KB each, two 64-column boxes of a
128-column bf16 tensor); the consumers wait for Q. Per CTA the cycles from its start to Q's, K's and V's
arrival, the median over the CTAs (its first TMA issue, 1900 on the GPU against the model's 524, is
past a gap's ceiling); on a fresh machine (the GPU's after an
L2 flush) and with the launch run once before (l2). -/
def fa3proCases : List Case :=
  [("cold", 0), ("l2", 1)].zipIdx.flatMap fun ((_, warm), mi) =>
    [(2, 1), (3, 2), (4, 3)].map fun (w, wi) =>
    { out := s!"measurements/gh200/out/fa3pro.txt:{2 + 4 * mi + wi}", key := "p50",
      bench := "gh200/bench/fa3pro", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let some k := ks.find? (·.name.startsWith "_Z1k") | throw "no kernel k"
        let rows := 132 * 128
        let base (i : Nat) : Nat := resultBase.toNat + 16384 + i * rows * 256
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        for i in [0:3] do
          let map : NV.Async.TensorMap := {
            dtype := .bf16, rank := 2, globalAddress := (base i).toUInt64, globalDim := #v[128, rows, 1, 1, 1],
            globalStrides := #v[256, 0, 0, 0], boxDim := #v[64, 128, 1, 1, 1],
            elementStrides := #v[1, 1, 1, 1, 1], swizzle := .b128 }
          let some (off, _) := k.params[i]? | throw "no tensor-map parameter"
          let enc := map.encode
          for j in [0:enc.size] do params := params.set! (off + j) enc[j]!
        let some (roff, rsz) := k.params[3]? | throw "no result parameter"
        for (j, byte) in (List.range rsz).zip (le resultBase.toNat rsz) do params := params.set! (roff + j) byte
        let call : Launch := { kernel := k, grid := (132, 1, 1), block := (384, 1, 1), params,
                               dynShared := 98304 + 1024, global := Store.empty resultBase (base 3) }
        let m := Machine.fresh p
        let m ← if warm == 1 then pure (← runOn p m call).1 else pure m
        let (_, r) ← runOn p m call
        let ws := r.global.read resultBase (8 * 8 * 132)
        let word (i : Nat) : Nat := ws[2 * i]!.toNat + (ws[2 * i + 1]!.toNat <<< 32)
        let vs := ((Array.range 132).map fun c => word (8 * c + w) - word (8 * c)).qsort (· < ·)
        return vs[66]!.toFloat }

/-- The parameters of `fa3pro*.cu`'s kernels: three tensor maps over 132 x 128 rows of 128 bf16 columns
(64-column, 128-row boxes, 128-byte swizzle), each its own allocation past the results, then the
results' address; and the bytes the allocations end at. -/
def fa3proParams (k : Kernel) (at_ : UInt64 := resultBase) : Except String (ByteArray × Nat) := do
  let rows := 132 * 128
  let base (i : Nat) : Nat := at_.toNat + 16384 + i * rows * 256
  let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
  for i in [0:3] do
    let map : NV.Async.TensorMap := {
      dtype := .bf16, rank := 2, globalAddress := (base i).toUInt64, globalDim := #v[128, rows, 1, 1, 1],
      globalStrides := #v[256, 0, 0, 0], boxDim := #v[64, 128, 1, 1, 1],
      elementStrides := #v[1, 1, 1, 1, 1], swizzle := .b128 }
    let some (off, _) := k.params[i]? | throw "no tensor-map parameter"
    let enc := map.encode
    for j in [0:enc.size] do params := params.set! (off + j) enc[j]!
  let some (roff, rsz) := k.params[3]? | throw "no result parameter"
  for (j, byte) in (List.range rsz).zip (le at_.toNat rsz) do params := params.set! (roff + j) byte
  return (params, base 3 - at_.toNat)

/-- `fa3pro2.cu` on the GH200 (`measurements/gh200/out/fa3pro2.txt`): `fa3pro.cu`'s prologue step by
step, thread 0's clock from its start to after the tensor-map prefetches (none, one or three), a
fence.proxy.async (or none), the mbarriers' initialization (with fence.mbarrier_init, or plain), the
__syncthreads, Q's issue and Q's arrival; the median over 132 CTAs, on a fresh machine. -/
def fa3pro2Cases : List Case :=
  [(3, 1, 1), (0, 1, 1), (1, 1, 1), (3, 0, 1), (3, 1, 0), (0, 0, 0)].zipIdx.flatMap fun ((pf, fence, init), vi) =>
    ["after_pf", "after_fence", "after_init", "after_sync", "after_issue", "q"].zipIdx.map fun (key, j) =>
    { out := s!"measurements/gh200/out/fa3pro2.txt:{2 + vi}", key, bench := "gh200/bench/fa3pro2",
      part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let some k := ks.find? (·.name.startsWith s!"_Z1kILi{pf}ELi{fence}ELi{init}EE") | throw "no kernel"
        let (params, bytes) ← fa3proParams k
        let call : Launch := { kernel := k, grid := (132, 1, 1), block := (384, 1, 1), params,
                               dynShared := 32768 + 1024, global := Store.empty resultBase bytes }
        let (_, r) ← runOn p (Machine.fresh p) call
        let ws := r.global.read resultBase (8 * 8 * 132)
        let word (i : Nat) : Nat := ws[2 * i]!.toNat + (ws[2 * i + 1]!.toNat <<< 32)
        let vs := ((Array.range 132).map fun c => word (8 * c + 1 + j)).qsort (· < ·)
        return vs[66]!.toFloat }

/-- `cbank2.cu` and `cbank3.cu` on the GH200 (`measurements/gh200/out/cbank{2,3}.txt`): a kernel's first
constant lines, thread 0 of each CTA (1 CTA, or 132) using one value after another, each read before
the next clock: cbank2, the parameters' generic address (`c[0x0][0x198]`), three tensor-map
prefetches and a parameter word past the maps (`c[0x0][0x408]`); cbank3 (after spinning 0 or 3000
cycles), `blockDim.x` (`c[0x0][0x0]`), the first parameter word, the parameters' generic address and
a parameter word 256 bytes on (`c[0x0][0x310]`). Cycles of each, the median over the CTAs. -/
-- Not among `cases` yet: the model's constant misses (53 cycles a 64-byte line) are 40-90% off these, past a
-- gap's ceiling.
def cbankCases : List Case :=
  -- Their modules hold `__constant__` data: the launches' buffers go near it.
  let at_ : UInt64 := (NV.SASS.Elf.dataBase - 0x1000_0000).toUInt64
  let stamps (r : Result) (ctas j : Nat) : Float :=
    let ws := r.global.read at_ (8 * 8 * ctas)
    let vs := ((Array.range ctas).map fun c => ws[2 * (8 * c + j)]!.toNat).qsort (· < ·)
    vs[ctas / 2]!.toFloat
  let two := [(1, 2), (132, 3)].flatMap fun (ctas, line) =>
    [("param_base", 0), ("pf1", 1), ("param_word", 4)].map fun (key, j) =>
    { out := s!"measurements/gh200/out/cbank2.txt:{line}", key, bench := "gh200/bench/cbank2",
      part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let some k := ks.find? (·.name.startsWith "_Z1k") | throw "no kernel"
        let (params, bytes) ← fa3proParams k at_
        let call : Launch := { kernel := k, grid := (ctas, 1, 1), block := (32, 1, 1), params,
                               global := Store.empty at_ bytes }
        let (_, r) ← runOn p (Machine.fresh p) call
        return stamps r ctas j }
  let three := [(0, 1, 2), (0, 132, 3), (3000, 1, 4), (3000, 132, 5)].flatMap fun (spin, ctas, line) =>
    [("blockdim", 0), ("param_base", 2), ("param256", 3)].map fun (key, j) =>
    { out := s!"measurements/gh200/out/cbank3.txt:{line}", key, bench := "gh200/bench/cbank3",
      part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let some k := ks.find? (·.name.startsWith s!"_Z1kILi{spin}EE") | throw "no kernel"
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        let some (roff, rsz) := k.params[1]? | throw "no result parameter"
        for (i, byte) in (List.range rsz).zip (le at_.toNat rsz) do params := params.set! (roff + i) byte
        let call : Launch := { kernel := k, grid := (ctas, 1, 1), block := (32, 1, 1), params,
                               global := Store.empty at_ 16384 }
        let (_, r) ← runOn p (Machine.fresh p) call
        return stamps r ctas j }
  two ++ three

/-- `fencestart.cu` on the GH200 (`measurements/gh200/out/fencestart.txt`): thread 0 of 1 CTA or 132
at the kernel's start, after nothing, one global store or one global load it uses, four fences of a
kind back to back: fence.acq_rel.gpu, fence.proxy.async, fence.acq_rel.cta, fence.sc.gpu. The first
fence's cycles and the second's, the median over the CTAs. -/
def fencestartCases : List Case :=
  let rows := [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
  rows.zipIdx.flatMap fun ((kind, pre), ri) => [(1, 0), (132, 1)].flatMap fun (ctas, gi) =>
    (if pre == 0 then [("f1", 1), ("f2", 2)] else [("f1", 1)]).map fun (key, j) =>
    { out := s!"measurements/gh200/out/fencestart.txt:{2 + 2 * ri + gi}", key, bench := "gh200/bench/fencestart",
      part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks s!"_Z1kILi{kind}ELi{pre}EEvPyPj"
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        for (i, v) in [(0, resultBase.toNat), (1, resultBase.toNat + 16384)] do
          let some (off, sz) := k.params[i]? | throw "no parameter"
          for (b, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + b) byte
        let call : Launch := { kernel := k, grid := (ctas, 1, 1), block := (32, 1, 1), params, dynShared := 64,
                               global := Store.empty resultBase (16384 + 4 * 64 * 132) }
        let (_, r) ← runOn p (Machine.fresh p) call
        let ws := r.global.read resultBase (8 * 8 * ctas)
        let vs := ((Array.range ctas).map fun c => ws[2 * (8 * c + j)]!.toNat).qsort (· < ·)
        return vs[ctas / 2]!.toFloat }

/-- `gpcburst.cu` and `gpcburst2.cu` on the GH200 (`measurements/gh200/out/gpcburst{,2}.txt`): one
CTA per SM, those of the SMs a mask names each copying `bytes` of their own from L2 (the launch
run once before) into shared memory with 16 KB bulk copies, issue to completion; the median over
them. The masks over the model's GPCs (`gpcSMs`): one SM; a GPC of 18 SMs, and of 16; 9 SMs of one
GPC and one of each of 7 others; the first 8 SMs of the 16-SM GPC, and every other one of its SMs; every SM. Cycles. -/
def gpcburstCases : List Case :=
  -- Which SMs copy, from the model's GPCs (`gpcSMs`).
  let pick (which : String) (gpcs : List (List Nat)) : List Nat :=
    let g16 := (gpcs.find? (·.length == 16)).getD []
    let g18 := (gpcs.find? (·.length == 18)).getD []
    match which with
    | "one" => [0]
    | "gpc16" => g16
    | "gpc18" => g18
    -- As the GPU's mask fell: 9 SMs of one GPC (SMs 0, 1, 16, 17, 32, 33, 48, 49, 124 share
    -- one) and one SM of each of 7 others.
    | "spread" => g16.take 9 ++ ((gpcs.filter (· != g16)).take 7).filterMap (·.head?)
    | "pairs" => g16.take 8
    | "singles" => (g16.zipIdx.filter (·.2 % 2 == 0)).map (·.1)
    | _ => gpcs.flatten
  let rows : List (String × Nat × Nat × String) :=
    [("gpcburst.txt", 53, 65536, "one"), ("gpcburst.txt", 58, 65536, "gpc16"),
     ("gpcburst.txt", 68, 65536, "gpc18"), ("gpcburst.txt", 70, 65536, "gpc18"),
     ("gpcburst.txt", 59, 65536, "spread"), ("gpcburst.txt", 52, 65536, "all"),
     ("gpcburst2.txt", 3, 65536, "pairs"), ("gpcburst2.txt", 4, 65536, "singles"),
     ("gpcburst2.txt", 12, 131072, "pairs"), ("gpcburst2.txt", 13, 131072, "singles"),
     ("gpcburst2.txt", 15, 131072, "gpc16"), ("gpcburst2.txt", 20, 131072, "all")]
  rows.map fun (file, line, bytes, which) =>
    { out := s!"measurements/gh200/out/{file}:{line}", key := "median_cycles",
      bench := "gh200/bench/gpcburst", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks "_Z5burstPKcjPKhPy"
        let gpcs : List (List Nat) := (p.gpcSMs.value.foldl (fun (acc : List (List Nat) × Nat) n =>
          (acc.1 ++ [List.range' acc.2 n], acc.2 + n)) ([], 0)).1
        let sms := pick which gpcs
        let mask := resultBase.toNat + 4096
        let src := resultBase.toNat + 8192
        -- The mask's bytes, one per SM, as words.
        let g := (List.range 64).foldl (fun g w =>
          g.writeWord (4096 + 4 * w) (((sms.filter (· / 4 == w)).foldl (fun a s => a ||| (1 <<< (8 * (s % 4)))) 0).toUInt32))
          (Store.empty resultBase (8192 + 132 * bytes))
        let call (g : Store) : Launch := Id.run do
          let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
          for ((off, sz), v) in k.params.toList.zip [src, bytes, mask, resultBase.toNat] do
            for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
          return { kernel := k, grid := (132, 1, 1), block := (32, 1, 1), params, dynShared := 200 <<< 10,
                   global := g }
        let (m, r) ← runOn p (Machine.fresh p) (call g)
        let (_, r) ← runOn p m (call r.global)
        let ws := r.global.read resultBase (132 * 16)
        let cs := ((List.range 132).filterMap fun i =>
          let c := ws[4 * i]!.toNat + (ws[4 * i + 1]!.toNat <<< 32)
          if c == 0 then none else some c).toArray.qsort (· < ·)
        return Float.ofNat (cs[cs.size / 2]!) }

/-- `pingpong.cu` on the GH200 (`measurements/gh200/out/pingpong.txt`): FlashAttention-3's consumer
schedule in miniature, two warpgroups taking turns through named barriers, each turn K wgmma
m64n128k16 (SS), then A ALU operations a thread, then K more (RS), 16 iterations; the cycles of
warpgroup 0 from before its first turn to after its last, the second of two launches (warm). -/
def pingpongCases : List Case :=
  ([2, 4, 8].zipIdx).flatMap fun (kk, ki) => ([0, 64, 256].zipIdx).map fun (a, ai) =>
    { out := s!"measurements/gh200/out/pingpong.txt:{2 + 3 * ki + ai}", key := "cycles",
      bench := "gh200/bench/pingpong", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks s!"_Z1kILi{kk}ELi{a}EEvPyi"
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        for ((off, sz), v) in k.params.toList.zip [resultBase.toNat, 16] do
          for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
        let call : Launch := { kernel := k, grid := (1, 1, 1), block := (256, 1, 1), params,
                               dynShared := 8192 + 16384 + 1024, global := Store.empty resultBase 8192 }
        let (m, _) ← runOn p (Machine.fresh p) call
        let (_, r) ← runOn p m call
        let ws := r.global.read resultBase 8
        return Float.ofNat (ws[0]!.toNat + (ws[1]!.toNat <<< 32)) }

/-- `pingpong3.cu` on the GH200 (`measurements/gh200/out/pingpong3.txt`): `pingpong.cu`'s schedule
with A = 0 or 64, as it is (mode 0), without the RS group (1) and without the barriers, each
warpgroup on its own (2); warp 0's cycles, the second of two launches. -/
def pingpong3Cases : List Case :=
  [(2, 0, 0), (2, 0, 1), (2, 0, 2), (4, 0, 0), (4, 0, 1), (4, 0, 2), (2, 64, 0), (2, 64, 2)].zipIdx.map
    fun ((kk, a, mode), i) =>
    { out := s!"measurements/gh200/out/pingpong3.txt:{2 + i}", key := "cycles",
      bench := "gh200/bench/pingpong3", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks s!"_Z1kILi{kk}ELi{a}ELi{mode}EEvPyi"
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        for ((off, sz), v) in k.params.toList.zip [resultBase.toNat, 16] do
          for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
        let call : Launch := { kernel := k, grid := (1, 1, 1), block := (256, 1, 1), params,
                               dynShared := 8192 + 16384 + 1024, global := Store.empty resultBase 8192 }
        let (m, _) ← runOn p (Machine.fresh p) call
        let (_, r) ← runOn p m call
        let ws := r.global.read resultBase 8
        return Float.ofNat (ws[0]!.toNat + (ws[1]!.toNat <<< 32)) }

/-- `pingpong4.cu` on the GH200 (`measurements/gh200/out/pingpong4.txt`): `pingpong3.cu`'s turns
of K SS MMAs alone, handed over by named barriers (the lines of the flag hand-over, mode 3, are not
cases: the GPU's spinning on shared memory is not what they measure). -/
def pingpong4Cases : List Case :=
  [(1, 0, 1), (1, 0, 3), (2, 0, 1), (2, 0, 3), (4, 0, 1), (4, 0, 3)].zipIdx.filterMap
    fun ((kk, a, mode), i) => if mode == 3 then none else some
    { out := s!"measurements/gh200/out/pingpong4.txt:{2 + i}", key := "cycles",
      bench := "gh200/bench/pingpong4", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks s!"_Z1kILi{kk}ELi{a}ELi{mode}EEvPyi"
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        for ((off, sz), v) in k.params.toList.zip [resultBase.toNat, 16] do
          for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
        let call : Launch := { kernel := k, grid := (1, 1, 1), block := (256, 1, 1), params,
                               dynShared := 8192 + 16384 + 1024, global := Store.empty resultBase 8192 }
        let (m, _) ← runOn p (Machine.fresh p) call
        let (_, r) ← runOn p m call
        let ws := r.global.read resultBase 8
        return Float.ofNat (ws[0]!.toNat + (ws[1]!.toNat <<< 32)) }

/-- `tmald2.cu` (4 tiles) on the GH200 (`measurements/gh200/out/tmald2.txt`): FlashAttention-3's
TMA tensor loads, 128-row bf16 tiles of a 128-column tensor as two 64-column boxes (128-byte
swizzle, 32 KB a tile), and the same 32 KB as two 16 KB bulk copies of contiguous rows
(`cp.async.bulk`, no tensor map); 1 or 132 CTAs each loading its own 4 tiles with 1, 2 or 4 stages
in flight; cold (a fresh machine) or warm (the same launch run before). The median over CTAs of
cycles a tile. -/
def tmald2Cases : List Case :=
  ([0, 1].flatMap fun bulk => [1, 132].flatMap fun grid => [1, 2, 4].flatMap fun st =>
    [false, true].map fun warm => (bulk, grid, st, warm)).zipIdx.map
    fun ((bulk, grid, stages, warm), i) =>
    { out := s!"measurements/gh200/out/tmald2.txt:{2 + i}", key := "cycles_per_tile",
      bench := "gh200/bench/tmald2", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks s!"_Z1kILi{bulk}EEv14CUtensorMap_stiiPyPKc"
        let tiles := 4
        let base := resultBase.toNat + 4096
        let rows := 132 * tiles * 128
        let map : NV.Async.TensorMap := {
          dtype := .bf16, rank := 2, globalAddress := base.toUInt64, globalDim := #v[128, rows, 1, 1, 1],
          globalStrides := #v[256, 0, 0, 0], boxDim := #v[64, 128, 1, 1, 1],
          elementStrides := #v[1, 1, 1, 1, 1], swizzle := .b128 }
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        let some (off0, _) := k.params[0]? | throw "no tensor-map parameter"
        let enc := map.encode
        for j in [0:enc.size] do params := params.set! (off0 + j) enc[j]!
        for ((off, sz), v) in (k.params.toList.drop 1).zip [tiles, stages, resultBase.toNat, base] do
          for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
        let call : Launch := { kernel := k, grid := (grid, 1, 1), block := (32, 1, 1), params,
                               dynShared := stages * 32768, global := Store.empty resultBase (4096 + rows * 256) }
        let m := Machine.fresh p
        let m ← if warm then do pure (← runOn p m call).1 else pure m
        let (_, r) ← runOn p m call
        let ws := r.global.read resultBase (8 * grid)
        let per := (List.range grid).map fun c => ws[2 * c]!.toNat + (ws[2 * c + 1]!.toNat <<< 32)
        let sorted := per.toArray.qsort (· < ·)
        let med : Float := if grid % 2 == 1 then sorted[grid / 2]!.toFloat
          else (sorted[grid / 2 - 1]!.toFloat + sorted[grid / 2]!.toFloat) / 2
        return med / tiles.toFloat }

/-- `wgqueue.cu` on the GH200 (`measurements/gh200/out/wgqueue.txt`): warpgroup 0 issues `n`
wgmma m64n128k16 bf16 (SS or RS) back to back, alone or after warpgroup 1 has issued 8 of its
own; cycles from its first issue to its `n`-th's return, and to their completion. The GPU's
launches run warm (the median of 7 after 2); so does the model's, a second launch on the machine
the first left. -/
def wgqueueCases : List Case :=
  ([0, 1].flatMap fun both => [0, 1].flatMap fun rs => ([1, 2, 4, 8, 16].zipIdx).flatMap fun (n, ni) =>
    [("issue_cycles", 0), ("done_cycles", 1)].map fun (key, w) =>
    { out := s!"measurements/gh200/out/wgqueue.txt:{2 + 10 * both + 5 * rs + ni}", key,
      bench := "gh200/bench/wgqueue", part := "gh200", clockMHz := some gh200ClockMHz
      run := fun p ks => do
        let k ← kernel ks s!"_Z1kILi{rs}ELi{n}EEvPyi"
        let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
        for ((off, sz), v) in k.params.toList.zip [resultBase.toNat, both] do
          for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
        let call : Launch := { kernel := k, grid := (1, 1, 1), block := (256, 1, 1), params,
                               dynShared := 8192 + 16384 + 1024, global := Store.empty resultBase 8192 }
        let (m, _) ← runOn p (Machine.fresh p) call
        let (_, r) ← runOn p m call
        let ws := r.global.read resultBase 16
        return Float.ofNat (ws[2 * w]!.toNat + (ws[2 * w + 1]!.toNat <<< 32)) })

/-- `icache2.cu` on the GH200 (`measurements/gh200/out/icache2.txt`, the code-from-L2 rows): a
kernel skips `lead` KB of straight-line code, then one warp runs `kb` KB of it twice. As on the
GPU, the kernel runs once first (its code into L2, through SM 0), then 256 KB of other code
displaces SM 0's caches; the measured run's first pass is cold, its second warm. Cycles a pass.
`header`: the results file's comment lines before the bench's output (`receiptHeaderLines`). -/
def icache2On (dir part : String) (mhz : Nat) (header : Nat) : List Case :=
  let rows : List (Nat × Nat) := [(0, 64), (16, 64), (32, 64), (48, 64), (64, 64), (96, 64),
    (128, 64), (0, 32), (0, 48), (0, 80), (0, 96), (0, 112), (0, 128), (0, 160), (0, 192), (0, 256)]
  rows.zipIdx.flatMap fun ((lead, kb), i) =>
    [("cold", 0), ("warm", 1)].map fun (key, w) =>
      { out := s!"measurements/{dir}/out/icache2.txt:{2 + header + 2 * i}", key,
        bench := "gh200/bench/icache2", part, clockMHz := some mhz
        run := fun p ks => do
          let call (k : Kernel) (args : List Nat) (g : Store) : Launch := Id.run do
            let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
            for ((off, sz), v) in k.params.toList.zip args do
              for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
            return { kernel := k, grid := (1, 1, 1), block := (32, 1, 1), params, global := g }
          let k ← kernel ks s!"_Z3runILi{lead}ELi{kb}EEvPfPyffi"
          let d ← kernel ks "_Z8displaceILi4096ELi7EEvPfff"
          let args := [flagBase.toNat, resultBase.toNat, 0x3f800000, 0x3f7fbe77, 1]
          let g := Store.empty resultBase 8192
          let (m, r) ← runOn p (Machine.fresh p) (call k args g)
          let (m, r) ← runOn p m (call d [flagBase.toNat, 0x3f800000, 0x3f7fbe77] r.global)
          let (_, r) ← runOn p m (call k args r.global)
          let ws := r.global.read resultBase 16
          return Float.ofNat (ws[2 * w]!.toNat + (ws[2 * w + 1]!.toNat <<< 32)) }

def icache2Cases : List Case := icache2On "gh200" "h200" gh200ClockMHz 1

/-- `icache132.cu` on the GH200 (`measurements/gh200/out/icache132.txt`): as `icache2Cases`, one warp
per CTA runs `kb` KB of straight-line code cold and warm, on one CTA and on 132 together; the code
from DRAM (a fresh machine) or from L2 (loaded, then every SM's caches displaced). The median over
the CTAs. -/
def icache132Cases : List Case :=
  [(0, 32), (0, 48), (16, 32)].zipIdx.flatMap fun ((lead, kb), c) =>
    [(1, "hbm", 0), (1, "l2", 1), (132, "hbm", 2), (132, "l2", 3)].flatMap fun (ctas, src, o) =>
      [("cold", 0), ("warm", 1)].map fun (key, w) =>
        { out := s!"measurements/gh200/out/icache132.txt:{2 + 4 * c + o}", key,
          bench := "gh200/bench/icache132", part := "gh200", clockMHz := some gh200ClockMHz
          run := fun p ks => do
            let call (k : Kernel) (grid : Nat) (args : List Nat) (g : Store) : Launch := Id.run do
              let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
              for ((off, sz), v) in k.params.toList.zip args do
                for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
              return { kernel := k, grid := (grid, 1, 1), block := (32, 1, 1), params, global := g }
            let k ← kernel ks s!"_Z3runILi{lead}ELi{kb}EEvPfPyffi"
            let d ← kernel ks "_Z8displaceILi4096ELi7EEvPfff"
            let args := [flagBase.toNat, resultBase.toNat, 0x3f800000, 0x3f7fbe77, 1]
            let g := Store.empty resultBase 8192
            let r ← if src == "hbm" then (·.2) <$> runOn p (Machine.fresh p) (call k ctas args g) else do
              let (m, r) ← runOn p (Machine.fresh p) (call k 1 args g)
              let (m, r) ← runOn p m (call d 132 [flagBase.toNat, 0x3f800000, 0x3f7fbe77] r.global)
              (·.2) <$> runOn p m (call k ctas args r.global)
            let ws := r.global.read resultBase (16 * ctas)
            let cs := ((List.range ctas).map fun b => ws[4 * b + 2 * w]!.toNat + (ws[4 * b + 2 * w + 1]!.toNat <<< 32)).toArray.qsort (· < ·)
            return Float.ofNat cs[ctas / 2]! }

/-- `wgl2lat.cu` on the GH200 (`measurements/gh200/out/wgl2lat.txt`, lines 2 and 4): one thread
chases a dependent `ld.global.cg` chain through every line of a 64 KB or 1 MB table in a random
order (the bench's LCG shuffle), after a warm pass, timing each load; the percentiles of 8192. -/
def wgl2latCases : List Case :=
  ([(2, 64), (4, 1024)]).flatMap fun (line, kb) =>
    let lines := kb * 1024 / 128
    let order : Array Nat := Id.run do
      let mut o := (List.range lines).toArray
      let mut x : UInt32 := 12345
      for k in [0:lines - 1] do
        let i := lines - 1 - k
        x := x * 1664525 + 1013904223
        o := o.swapIfInBounds i (x.toNat % (i + 1))
      return o
    let tableOff := 32768
    let init : Array (Nat × UInt32) := (List.range lines).toArray.map fun i =>
      (tableOff + order[i]! * 128, (order[(i + 1) % lines]! * 32).toUInt32)
    let go (p : Params) (ks : Array Kernel) : Except String (Array Nat) := do
      let r ← launch p (← kernel ks "_Z1kPKjPjii") 1 1
        [resultBase.toNat + tableOff, resultBase.toNat, 8192, lines] 4096
        (bytes := tableOff + kb * 1024) (init := init)
      let lat := (r.flatMap fun w => #[w % 2 ^ 32, w / 2 ^ 32]).qsort (· < ·)
      return lat
    ["p5", "p50", "p95"].map fun key =>
      { out := s!"measurements/gh200/out/wgl2lat.txt:{line}", key, bench := "gh200/bench/wgl2lat",
        clockMHz := some gh200ClockMHz
        run := fun p ks => do
          let lat ← go p ks
          let i := if key == "p5" then 8192 / 20 else if key == "p50" then 8192 / 2 else 19 * 8192 / 20
          return Float.ofNat lat[i]! }

/-- `l2part.cu`'s classification, its host's: the SMs near the L2 partition SM 0 is near, from SM 0's
timed view of every line (`lat0`), each SM's of its own `lines` (`lat`; SM `k`'s `j`-th line is
`j * ids + k`, the kernel's stride over `ids` ids) and the SMs' ids. A view's load is far when it is 60
cycles past the view's 10th percentile (an SM's distance from the L2 shifts all its loads, a far partition
only some). With copies (SM 0 finds under an eighth of the lines far) an SM of its partition finds under a
quarter of its own far; without, it agrees with SM 0's view of them on three quarters or more. -/
def l2partSame (lat0 lat sms : Array Nat) (lines ids : Nat) : Nat :=
  let gap := 60
  let present := sms.filter (· < ids)
  let base (vs : Array Nat) : Nat := (vs.qsort (· < ·))[vs.size / 10]!
  let view (v : Array Nat) (k : Nat) : Array Nat := (Array.range lines).map fun j => v[j * ids + k]!
  let ref := present.flatMap (view lat0)
  let base0 := base ref
  let copies := 8 * (ref.filter (· > base0 + gap)).size < ref.size
  (present.filter fun k =>
    let own := view lat k
    let b := base own
    let far (j : Nat) : Bool := own[j]! > b + gap
    let far0 (j : Nat) : Bool := (view lat0 k)[j]! > base0 + gap
    if copies then 4 * ((List.range lines).filter far).length < lines
    else 4 * ((List.range lines).filter fun j => far j == far0 j).length ≥ 3 * lines).size

/-- `l2part.cu` on the H100 and the A100 (`measurements/{h100,a100-sxm4-40gb}/out/l2part.txt`, the
second output line): the SMs near the L2 partition SM 0 is near. The engine runs the bench's kernel
over the part's SM ids at 32 lines an SM (the bench's 128), in one launch from a cold L2 (the bench's
flush), and classifies as the host does (`l2partSame`). The A100's measured 64 is the engine's by its
first-half-of-the-GPCs rule, though its SM ids interleave the partitions (`Config.nearPartitions`). -/
def l2partCases : List Case :=
  [("h100", "h100"), ("a100-sxm4-40gb", "a100-40")].map fun (dir, part) =>
    { out := s!"measurements/{dir}/out/l2part.txt:2", key := "same", bench := "l2part", part,
      tolerance := 0.02
      run := fun p ks => do
       let k ← kernel ks "l2part_probe"
       let n := p.sms.value
       let lines := 32
       let buf := resultBase.toNat
       let lat0 := buf + 128 * n * lines
       let lat := lat0 + 4 * n * lines
       let ids := lat + 4 * n * lines
       let flag := ids + 4 * n
       let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
       for ((off, sz), v) in k.params.toList.zip [buf, lat0, lat, ids, flag, lines, n] do
         for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
       let r ← run p { kernel := k, grid := (n, 1, 1), block := (32, 1, 1), params,
                       dynShared := p.smemPerCtaMax.value - 1024,
                       global := Store.empty resultBase (flag + 64 - buf) }
       let words (at_ count : Nat) : Array Nat := (r.global.read at_.toUInt64 (4 * count)).map (·.toNat)
       return (l2partSame (words lat0 (n * lines)) (words lat (n * lines)) (words ids n) lines n).toFloat }

/-- `sync.cu` on the GH200 (`measurements/gh200/out/sync.txt`): an unhinted `try_wait` on a
barrier that never completes (line 6), and a waiter's resume after an arrival 0 to 20,000 cycles
late (lines 7–11; past the 1941-cycle limit its next `try_wait` is waiting). -/
def tryWaitCases : List Case :=
  { word "sync" 6 "cycles" "_Z13trywait_limitPy" 1 32 [resultBase.toNat] 0 (file := "sync.txt")
      (dir := "gh200") with clockMHz := some gh200ClockMHz } ::
  ([(7, 0), (8, 500), (9, 2000), (10, 8000), (11, 20000)].map fun (line, d) =>
    { word "sync" line "try_wait" "_Z10wake_afterILi0EEvPyj" 1 64 [resultBase.toNat, d] 0
        (file := "sync.txt") (dir := "gh200") with clockMHz := some gh200ClockMHz })

/-- The RTX PRO 6000 Blackwell Server Edition (`sm_120a`, Google Cloud's G4), each bench run alone
into its own results file (`measurements/rtxpro6000/out/`, `measurements/run.sh rtxpro6000`): the
opcodes of `pipes.cu` (three lines an opcode), `stores.cu`, `ldlat.cu` and `l2bw.cu` over its 188
SMs, at the 2377 MHz the G4 ran them at; and `icache2.cu`'s cold and warm code streams, at the 2280 MHz
of the window that ran them (calibration-6a36c43e0f4d, MS-G4-MAIN-7aa2c47f). Open: every 4-cycle
opcode's dependent chain (ptxas folds the eight chains of the rate kernel into one) runs at 4.45 to
4.65 cycles an instruction on the G4, at 4 to 16 warps, against the model's 4.14 to 4.26; not code
fetch (straight-line code streams at 1.09 to 1.14 cycles an instruction warm, the sub-partition's fetch
rate, `fetchPerKCycle`, which holds the 16-warp rows). `deplat.cu` takes the chain apart: its sources
all the chain's register or two others, and two or four chains interleaved. -/
def deplatCases : List Case :=
  let (a, b) := (0x3f7fbe77, 0x3a83126f)  -- 0.999f, 0.001f
  [("_Z5k_fmaILi0EEvPyfff", [0x3f800347, a, b]), ("_Z5k_fmaILi1EEvPyfff", [0x3f800347, a, b]),
   ("_Z5k_fmaILi2EEvPyfff", [0x3f800347, a, b]), ("_Z5k_fmaILi4EEvPyfff", [0x3f800347, a, b]),
   ("_Z5k_madPyjjj", [3, 5, 7])].zipIdx.map fun ((name, args), i) =>
    { out := s!"measurements/rtxpro6000/out/deplat.txt:{i + 1}", key := "cycles_per_op",
      bench := "rtxpro6000/bench/deplat", part := "rtxpro6000"
      run := fun p ks => do
        let r ← launch p (← kernel ks name) 1 32 (resultBase.toNat :: args) 2
        return Float.ofNat (r[1]! - r[0]!) / 512.0 }

def rtxpro6000Cases : List Case :=
  let f := "measurements/rtxpro6000/out/pipes.txt"
  ([("k_OP_FFMA", "f", 0x3f800347), ("k_OP_FADD", "f", 0x3f800347), ("k_OP_IMAD", "j", 3),
    ("k_OP_IADD", "j", 3), ("k_OP_LOP3", "j", 0x12345678), ("k_OP_SHF", "j", 0x12345678),
    ("k_OP_PRMT", "j", 0x12345678), ("k_OP_HFMA2", "j", 0x3c003c00), ("k_OP_BMUL2", "j", 0x3f803f80),
    ("k_OP_BFMA2", "j", 0x3f803f80), ("k_OP_EX2", "f", 0x3f000000), ("k_OP_EX2H", "j", 0x38003800),
    ("k_OP_RCP", "f", 0x3fc00000), ("k_OP_CVT", "j", 0x3f800000)].zipIdx.flatMap
    fun ((stem, ty, seed), i) => opbench stem ty seed (1 + 3 * i) f "rtxpro6000" "pipes") ++
  storeCases "rtxpro6000" "rtxpro6000" ++
  ldlatCases [("rtxpro6000", "rtxpro6000", 2377)] ++
  l2bwOn "rtxpro6000" "rtxpro6000" 188 (some 2377) (perMHz := some 2430) ++
  icache2On "rtxpro6000" "rtxpro6000" 2280 0 ++ deplatCases

def cases : List Case :=
  -- Loaded DRAM latency on the A100 and the H100 SXM (`loadsweep.cu`, `loadlat.cu`, at their locked 1095 and 1980 MHz).
  -- Their bytes a cycle at the A100's reported maximum, 1410 MHz (`cudaDevAttrClockRate`), the H100's its locked one.
  bwLoadlatCases "a100-40" 108 "a100-sxm4-40gb" (some 1095) (some 1410) ++
  loadsweepCases "a100-sxm4-40gb" "a100-40" 108 1095 (some 1410) ++ rwsweepCases "a100-sxm4-40gb" "a100-40" 108 1095 ++
  bwLoadlatCases "h100" 132 "h100-sxm5" (some 1980) ++ loadsweepCases "h100-sxm5" "h100" 132 1980 ++
  rwsweepCases "h100-sxm5" "h100" 132 1980 ++
  -- The same benches on Modal's GPUs (2026-12-24, clocks unlocked: each part at its boost clock), B300's first.
  rwsweepCases "a100-sxm4-40gb/modal" "a100-40" 108 1410 ++ rwsweepCases "h100-sxm5/modal" "h100" 132 1980 ++
  rwsweepCases "b300/modal" "b300" 148 2032 ++
  wgldsB300Cases ++ wgmioB300Cases ++
  -- A sub-partition's shared-memory path (`mioq.cu`, 2026-12-25, clocks unlocked).
  mioqCasesOn "a100-sxm4-40gb" "a100-40" 1410 ++ mioqCasesOn "h100-sxm5" "h100" 1980 ++ mioqCasesOn "b300" "b300" 2032 ++
  -- DRAM's sustained rate by mix (`dram.cu`), each part at its boost clock (the benches ran unlocked).
  dramCases "b200" "b200" 148 1965 ++ dramCases "h100-sxm5" "h100" 132 1980 ++ dramCases "gh200" "gh200" 132 1980 ++
  dramCases "a100-sxm4-40gb" "a100-40" 108 1410 ++
  rtxpro6000Cases ++ blackwellCases "b200" (some 1965) ++ bwIcacheColdCases "b200" ++ bwPairsCases "b200" ++
  -- The B300's runs of the same benches (`measurements/b300/out/`, `measurements/run.sh b300`), at the
  -- clock its part states.
  blackwellCases "b300" none ++ bwIcacheColdCases "b300" ++ bwPairsCases "b300" ++ a100SyncCases ++ tmaTensorCases ++ wgmmaCases ++ wgaluCases ++ wgissueCases ++ wgqueueCases ++ pingpongCases ++ pingpong3Cases ++ pingpong4Cases ++ tmald2Cases ++ pipes2Cases ++ pipes3Cases ++ wgldsCases ++ wgmioCases ++ wgbraCases ++ wgs2rCases ++ wgjumpCases ++ wgjumpA100Cases ++ brxCases ++ uldcCases ++ brx2Cases ++ orderCases ++ ldlatCases [("a100-sxm4-40gb", "a100-40", 1095), ("gh200", "h200", gh200ClockMHz)] ++ fairCases ++ tlbtmaCases ++ coldburstCases ++ dramloadCases ++ dramqCases ++ schedCases ++ fa3proCases ++ fa3pro2Cases ++ fencestartCases ++ gpcburstCases ++ gh200ChaseCases ++ constcoldCases ++ icache132Cases ++ icache2Cases ++ wgl2latCases ++ l2partCases ++ tryWaitCases ++ storeCases "a100-40" "a100-sxm4-40gb" ++ storeCases "h200" "gh200" ++ tmaStoreCases ++
  tmaStoreGridCases ++ l2bwCases ++
  opbench "k_OP_FFMA" "f" 0x3f800347 36 ++ opbench "k_OP_FADD" "f" 0x3f800347 39 ++
  opbench "k_OP_IMAD" "j" 3 42 ++ opbench "k_OP_IADD" "j" 3 45 ++
  opbench "k_OP_LOP3" "j" 0x12345678 48 ++ opbench "k_OP_SHF" "j" 0x12345678 51 ++
  opbench "k_OP_PRMT" "j" 0x12345678 54 ++ opbench "k_OP_HFMA2" "j" 0x3c003c00 57 ++
  opbench "k_OP_BMUL2" "j" 0x3f803f80 60 ++ opbench "k_OP_BFMA2" "j" 0x3f803f80 63 ++
  opbench "k_OP_EX2" "f" 0x3f000000 66 ++ opbench "k_OP_EX2H" "j" 0x38003800 69 ++
  opbench "k_OP_RCP" "f" 0x3fc00000 72 ++ opbench "k_OP_CVT" "j" 0x3f800000 75 ++
  pipes "_Z5k_mixPyj" "_Z5k_mixPyj" 3 16 16 78 ++
  -- The HMMA rate kernel's measurement is defective (README); its latency stands.
  (pipes "_Z6k_hmmaILi1EEvPy" "_Z6k_hmmaILi4EEvPy" 0 1 4 81).take 1 ++
  [word "mem" 23 "cycles" "_Z12chase_sharedPy" 2 32 [r] 0,
   word "mem" 24 "cycles" "_Z12chase_sharedPy" 2 32 [r] 1,
   word "sync" 3 "mbarrier_cta_oneway" "_Z13mbar_pingpongPy" 1 64 [r] 0,
   word "sync" 4 "mbarrier_cluster_oneway" "_Z12mbar_clusterPy" 2 32 [r] 0,
   word "sync" 5 "named_barrier_oneway" "_Z14named_pingpongPy" 1 64 [r] 0] ++
  ([64, 128, 256, 512, 1024].zip [6, 7, 8, 9, 10]).map (fun (n, l) =>
    word "sync" l "cycles" "_Z8cta_syncPy" 1 n [r] 0) ++
  (List.range 10).map (fun kind =>
    word "sync" (11 + kind) "per_iter" "_Z7op_costPyiPi" 1 1 [r, kind, g] kind) ++
  [word "sync" 21 "flag_hop_oneway_ns" "_Z13flag_pingpongPyPi" 2 32 [r, g] 0] ++
  ([(16384, 25), (262144, 27), (4194304, 29)].flatMap fun (bytes, l) =>
    [chase bytes false "cold" l, chase bytes false "warm" l,
     chase bytes true "cold" (l + 1), chase bytes true "warm" (l + 1)]) ++
  -- tma.cu: one bulk copy of `n` bytes from `src` (after `r`) into shared memory, issue to
  -- mbarrier completion; on a fresh machine (the flush) and again from L2.
  ([(1024, 2), (4096, 3), (16384, 4), (36864, 5), (65536, 6)].flatMap fun (n, l) =>
    [("cold", 0), ("l2", 1)].map fun (key, i) =>
      word "tma" l key "_Z8one_copyPKcjPy" 1 32 [r + 4096, n, r] i "benchB.txt" n (n + 8192)) ++
  -- icache.cu: straight-line code of `kb` KB run twice by one warp; the second pass is warm.
  ([(1, 56), (2, 62), (4, 68), (8, 74), (16, 80), (32, 86), (64, 92), (128, 98), (256, 104)].map
    fun (kb, l) => word "icache" l "warm" s!"_Z3runILi{16 * kb}ELi1EEvPfPyffiPK6float4m" 1 64
      [g, r, 0x3f800000, 0x3f7fbe77, 0, g + 64, 0] 1 "benchB.txt")
where
  r := resultBase.toNat
  g := flagBase.toNat

/-- The cases cite results by the line numbers of the receipts they were written against (each
case's `out`). Those receipts open with this many comment lines (`#`) before the benchmark's output;
results with any other header (`run.sh` writes one line) are read past their own, so a citation
`FILE:N` reads output line `N` minus this. Files not listed have none. -/
def receiptHeaderLines : List (String × Nat) := [
  ("a100-sxm4-40gb/out/brx.txt", 1),
  ("a100-sxm4-40gb/out/brx2.txt", 1),
  ("a100-sxm4-40gb/out/constcold.txt", 1),
  ("a100-sxm4-40gb/out/l2hist.txt", 1),
  ("a100-sxm4-40gb/out/ldlat.txt", 1),
  ("a100-sxm4-40gb/out/order.txt", 1),
  ("a100-sxm4-40gb/out/sched.txt", 1),
  ("a100-sxm4-40gb/out/sync-dispatch.txt", 1),
  ("a100-sxm4-40gb/out/uldc.txt", 1),
  ("a100-sxm4-40gb/out/wgjump.txt", 1),
  ("b200/out/device-attributes.txt", 3),
  ("b200/out/tc5.txt", 2),
  ("gh200/out/brx.txt", 1),
  ("gh200/out/brx2.txt", 1),
  ("gh200/out/cbank.txt", 1),
  ("gh200/out/cbank2.txt", 1),
  ("gh200/out/cbank3.txt", 1),
  ("gh200/out/cbank4.txt", 1),
  ("gh200/out/cbank5.txt", 1),
  ("gh200/out/clockdom.txt", 1),
  ("gh200/out/coldburst.txt", 1),
  ("gh200/out/constcold.txt", 1),
  ("gh200/out/dramload.txt", 1),
  ("gh200/out/dramq.txt", 1),
  ("gh200/out/fa3pro.txt", 1),
  ("gh200/out/fa3pro2.txt", 1),
  ("gh200/out/fa3pro3.txt", 1),
  ("gh200/out/fencestart.txt", 1),
  ("gh200/out/gpcburst.txt", 1),
  ("gh200/out/gpcburst2.txt", 1),
  ("gh200/out/icache132.txt", 1),
  ("gh200/out/icache2.txt", 1),
  ("gh200/out/l2hist.txt", 1),
  ("gh200/out/ldlat.txt", 1),
  ("rtxpro6000/out/ldlat.txt", 1),
  ("gh200/out/mem.txt", 1),
  ("gh200/out/order.txt", 1),
  ("gh200/out/pingpong.txt", 1),
  ("gh200/out/pingpong3.txt", 1),
  ("gh200/out/pingpong4.txt", 1),
  ("gh200/out/pipes2.txt", 1),
  ("gh200/out/pipes3.txt", 1),
  ("gh200/out/sched.txt", 1),
  ("gh200/out/sync.txt", 1),
  ("gh200/out/tlbtma.txt", 1),
  ("gh200/out/tmald2.txt", 1),
  ("gh200/out/wgalu.txt", 1),
  ("gh200/out/wgbra.txt", 1),
  ("gh200/out/wgissue.txt", 1),
  ("gh200/out/wgjump.txt", 1),
  ("gh200/out/wgl2lat.txt", 1),
  ("gh200/out/wglds.txt", 1),
  ("gh200/out/wglds16.txt", 1),
  ("gh200/out/wgmio.txt", 1),
  ("gh200/out/wgmma.txt", 1),
  ("gh200/out/wgqueue.txt", 1),
  ("gh200/out/wgs2r.txt", 1),
  ("h200/out/benchA.txt", 1),
  ("h200/out/benchB.txt", 1),
  ("h200/out/cluster-occupancy.txt", 3),
  ("h200/out/device-attributes.txt", 2),
  ("h200/out/red.txt", 1)]

/-- A results file's metadata, when its first line is `run.sh`'s: `# nvgpu-lean results key=value ...`
(`part`, `gpu`, `sm_clock_mhz`, `mem_clock_mhz`, `driver`, `nvcc`, `flags`, `date`). Receipts with
another first line carry none. -/
def metadata (line : String) : Option (List (String × String)) :=
  if line.startsWith "# nvgpu-lean results " then
    some (((line.drop 21).toString.splitOn " ").filterMap fun w =>
      match w.splitOn "=" with
      | [k, v] => some (k, v)
      | _ => none)
  else none

/-- The file a case's citation names, under the results directory `dir` (`measurements/X` is `dir/X`),
and the output line it cites (`receiptHeaderLines`). -/
def citation (dir : System.FilePath) (c : Case) : Except String (System.FilePath × String × Nat) := do
  let [path, l] := c.out.splitOn ":" | throw s!"bad citation {c.out}"
  let some n := l.toNat? | throw s!"bad citation {c.out}"
  let rel := if path.startsWith "measurements/" then (path.drop 13).toString else path
  let h := (receiptHeaderLines.lookup rel).getD 0
  if n ≤ h then throw s!"{c.out} cites a header line"
  return (dir / rel, rel, n - h)

/-- The measured value a case reproduces, from the results directory `dir`: the cited output line, past
the file's own leading comment lines, and, for a case that sets an SM clock, the clock the file ran at
when that is more than 2% off the case's (not compared: `run.sh`'s clock is a once-a-second sample, so
an unlocked part's short bench may read its idle clock). A file with `run.sh`'s metadata must be from
the case's part; a receipt without metadata is taken as the case's. -/
def measured (dir : System.FilePath) (c : Case) : IO (Option (Float × Option Nat)) := do
  let (path, rel, n) ← IO.ofExcept (citation dir c)
  let lines ← IO.FS.lines path
  let mut clock := none
  if let some md := (lines[0]?).bind metadata then
    let part := (rel.splitOn "/").headD ""
    if md.lookup "part" != some part then
      throw <| .userError s!"{path}: results from part {(md.lookup "part").getD "?"}, cited for {part}"
    if let some want := c.clockMHz then
      match (md.lookup "sm_clock_mhz").bind String.toNat? with
      | some got => if (got.toFloat - want.toFloat).abs > 0.02 * want.toFloat then clock := some got
      | none => throw <| .userError s!"{path}: no sm_clock_mhz in its metadata"
  let output := lines.toList.dropWhile (·.startsWith "#")
  -- A results file from before a bench gained lines lacks them: none.
  let some line := output[n - 1]? | return none
  let some v := lineValue line c.key | throw <| .userError s!"{c.out}: no {c.key}="
  return some (v, clock)

/-- A known gap (`--gaps FILE`, one JSON object a line): a case outside its tolerance for a reason
recorded with it, up to its ceiling. -/
structure Gap where
  out : String
  key : String
  reason : String
  ceiling : Option Float := none
  deriving Lean.FromJson

def readGaps (path : System.FilePath) : IO (List Gap) := do
  let lines := (← IO.FS.lines path).toList.filter (fun l => !(l.all Char.isWhitespace))
  lines.mapM fun l => IO.ofExcept do
    let j ← Lean.Json.parse l
    Lean.fromJson? j

def tool (cmd : String) (args : Array String) : IO String := do
  let out ← IO.Process.output { cmd, args }
  if out.exitCode != 0 then throw (IO.userError s!"{cmd} {args}: {out.stderr}")
  return out.stdout

/-- The flags `compile` gives `nvcc` for a target (`run.sh` builds the benches the same way; before sm_90 they leave their sm_90-only cases out, `NO_SM90`). -/
def nvccFlags (arch : String) : List String :=
  ["-O3", "-std=c++17", s!"-arch={arch}", "-Imeasurements/h200/bench"] ++
    (if arch.startsWith "sm_8" then ["-DNO_SM90"] else [])

/-- A bench's kernels, as the pinned compiler builds them. -/
def compile (dir : System.FilePath) (bench : String) (arch := "sm_90a") : IO (Array Kernel) := do
  let cubin := (dir / s!"{bench.replace "/" "-"}.cubin").toString
  -- A bench named with its directory (`b200/tcgen05`) is that part's own; others are the H200's.
  let src := if (bench.splitOn "/").length > 1 then s!"measurements/{bench}.cu" else s!"measurements/h200/bench/{bench}.cu"
  discard <| tool "nvcc" ((nvccFlags arch).toArray ++ #["-cubin", "-o", cubin, src])
  let sass ← tool "cuobjdump" #["-sass", cubin]
  IO.ofExcept (Read.kernels sass (← tool "cuobjdump" #["-elf", cubin]))

/-- `calibrate --launch-cost PART NCU.csv`: the launch cost (`LaunchParams.gpcLaunchCycles`) from
`launchcost.cu` profiled under Nsight Compute on PART: per launch, the measured
`gpc__cycles_elapsed.max` (the validation metric) minus the cycles the model gives the same launch with no launch cost
(each kernel launched four times on one machine, as the bench does: its first launch cold); the
value is the median over the launches. -/
def launchCost (part csvPath : String) : IO UInt32 := do
  let some p := NV.Arch.parts.lookup part | IO.eprintln s!"no part {part}"; return 2
  let p := { p with launch := { p.launch with gpcLaunchCycles := { p.launch.gpcLaunchCycles with value := 0 } } }
  let dir ← IO.FS.createTempDir
  let ks ← compile dir "launchcost" p.target.value
  -- ncu's CSV: one line per (launch, metric); the launches in order.
  let lines := (← IO.FS.lines csvPath).filter (·.startsWith "\"")
  let cell (l : String) : List String := (l.splitOn "\",\"").map fun c => (c.replace "\"" "")
  let some hdr := lines[0]? | IO.eprintln "empty CSV"; return 1
  let h := cell hdr
  let col (n : String) : Nat := (h.findIdx? (· == n)).getD 0
  let measured := (lines.drop 1).filterMap fun l =>
    let c := cell l
    if c[col "Metric Name"]? == some "gpc__cycles_elapsed.max" then
      (c[col "Kernel Name"]?).bind fun kn => ((c[col "Metric Value"]?.getD "").replace "," "" |> parseDecimal).map (kn, ·)
    else none
  let mut machine := Machine.fresh p
  let mut diffs : Array Float := #[]
  let sms := p.sms.value
  -- The bench's launches, in order: each kernel four times.
  let order := ["_Z5emptyv", "_Z11store_paramPjj", "_Z10wave_emptyv"]
  for ((_, m), i) in measured.zipIdx do
    let some kn := order[i / 4]? | IO.eprintln s!"more launches than the bench makes"; return 1
    let some k := ks.find? (·.name == kn) | IO.eprintln s!"no kernel {kn}"; return 1
    let (grid, threads) := if kn == "_Z10wave_emptyv" then (sms, 128) else (1, 32)
    let mut params := ByteArray.mk (Array.replicate k.paramBytes 0)
    for ((off, sz), v) in k.params.toList.zip [resultBase.toNat, 7] do
      for (j, byte) in (List.range sz).zip (le v sz) do params := params.set! (off + j) byte
    match runOn p machine { kernel := k, grid := (grid, 1, 1), block := (threads, 1, 1), params,
                            global := Store.empty resultBase 8192 } with
    | .error e => IO.eprintln s!"{k.name}: {e}"; return 1
    | .ok (m', r) =>
      machine := m'
      let sim := r.counters.cycles.toFloat
      diffs := diffs.push (m - sim)
      IO.println s!"{k.name}: measured {m}, simulated without launch cost {sim}, difference {m - sim}"
  let sorted := diffs.qsort (· < ·)
  let med := if sorted.isEmpty then 0 else sorted[sorted.size / 2]!
  IO.println s!"{part}: launch cost (median over {diffs.size} launches) {med}"
  return 0

/-- The largest error a known gap may show, unless its entry sets its own: past it the gap has
grown into a regression. -/
def gapCeiling : Float := 0.6

/-- The part a case simulates: the GH200's measurements run on the GH200 part (the H200's but for
what the GH200 measured differently). -/
def partOf (c : Case) : String :=
  if c.part == "h200" && (c.out.splitOn "measurements/gh200/").length > 1 then "gh200" else c.part

def usage : String :=
  "usage: calibrate [--results DIR] [--gaps FILE] [--only S] [--strict]\n" ++
  "       calibrate --manifest\n" ++
  "       calibrate --launch-cost PART NCU.csv"

/-- Whether an `--only` part selects the case: its location contains it, or, for a part ending in `$`, ends
with the rest (`b300/out/mem.txt:1$` is line 1 alone, not 10 too). -/
def selects (c : Case) (t : String) : Bool :=
  if t.endsWith "$" then c.out.endsWith (String.ofList t.toList.dropLast) else (c.out.splitOn t).length > 1

def main (args : List String) : IO UInt32 := do
  if let ["--launch-cost", part, csv] := args then return ← launchCost part csv
  -- `--manifest`: per results file the cases read, the part it is measured on, the bench whose
  -- output it is, and the bench's target and nvcc flags (`run.sh` reads it).
  if args == ["--manifest"] then
    let mut seen : List String := []
    for c in cases do
      let some p := NV.Arch.parts.lookup (partOf c) | throw <| .userError s!"no part {partOf c}"
      let (_, rel, _) ← IO.ofExcept (citation "." c)
      let src := if (c.bench.splitOn "/").length > 1 then s!"measurements/{c.bench}.cu"
        else s!"measurements/h200/bench/{c.bench}.cu"
      let line := s!"{rel} {src} {p.target.value} {" ".intercalate (nvccFlags p.target.value)}"
      unless seen.contains line do
        seen := line :: seen
        IO.println line
    return 0
  let rec opts (a : List String) (dir : String) (gaps only : Option String) (strict : Bool) :
      Option (String × Option String × Option String × Bool) :=
    match a with
    | [] => some (dir, gaps, only, strict)
    | "--results" :: d :: rest => opts rest d gaps only strict
    | "--gaps" :: g :: rest => opts rest dir (some g) only strict
    | "--only" :: s :: rest => opts rest dir gaps (some s) strict
    | "--strict" :: rest => opts rest dir gaps only true
    | _ => none
  -- `--simulate`: print the model's values without comparing them (where the results are not).
  let simulateOnly := args.contains "--simulate"
  let some (dir, gapsFile, only, strict) := opts (args.filter (· != "--simulate")) "measurements" none none false
    | IO.eprintln usage; return 2
  let gaps ← match gapsFile with
    | some g => readGaps g
    | none => pure []
  let all : List Case := cases
  -- `--only S`: the cases one of S's `|`-separated parts selects (`selects`; one family, for iterating).
  let todo : List Case := match only with
    | some s => all.filter fun (c : Case) => (s.splitOn "|").any (selects c)
    | none => all
  -- Every part of `--only` selects some case (a misspelled one would pass, selecting none).
  if let some s := only then
    for t in s.splitOn "|" do
      unless all.any (selects · t) do
        IO.eprintln s!"--only part {t} selects no case"; return 1
  -- Every known gap names a case (a gap whose case was removed or renamed would hide nothing).
  for g in gaps do
    unless all.any (fun c => c.out == g.out && c.key == g.key) do
      IO.eprintln s!"the known gap {g.out} {g.key} names no case"; return 1
  let work ← IO.FS.createTempDir
  let mut benches : List (String × Array Kernel) := []
  let mut failed := false
  let mut pending := 0
  let mut gapsSeen := 0
  let mut outside := 0
  let mut uncompared := 0
  let mut absent := 0
  for c in todo do
    let part := partOf c
    let some p := NV.Arch.parts.lookup part | throw <| .userError s!"no part {part}"
    -- `--simulate`: the model's values alone, read against no results (a machine without them).
    if simulateOnly then
      let p := match c.clockMHz with
        | some m => { p with clockMHz := { p.clockMHz with value := m } }
        | none => p
      let p ← NV.Arch.sweepOverrides p
      let key := s!"{c.bench} {p.target.value}"
      let ks ← match benches.lookup key with
        | some ks => pure ks
        | none =>
          let ks ← compile work c.bench p.target.value
          benches := (key, ks) :: benches
          pure ks
      match c.run p ks with
      | .error e => pending := pending + 1; IO.println s!"{c.out} {c.key}: pending: {e}"
      | .ok sim => IO.println s!"{c.out} {c.key}: simulated {sim}"
      continue
    -- Results from before a bench was added, or gained lines, lack its file or the line: not compared.
    let (path, _, n) ← IO.ofExcept (citation dir c)
    unless ← path.pathExists do
      absent := absent + 1
      IO.println s!"{c.out} {c.key}: not compared: no {path}"
      continue
    let some (m, ranAt) ← measured dir c
      | absent := absent + 1; IO.println s!"{c.out} {c.key}: not compared: {path} has no output line {n}"; continue
    if let some f := ranAt then
      uncompared := uncompared + 1
      IO.println s!"{c.out} {c.key}: not compared: measured at {f} MHz, the case at {c.clockMHz.getD 0}"
      continue
    let p := match c.clockMHz with
      | some m => { p with clockMHz := { p.clockMHz with value := m } }
      | none => p
    let p ← NV.Arch.sweepOverrides p
    let key := s!"{c.bench} {p.target.value}"
    let ks ← match benches.lookup key with
      | some ks => pure ks
      | none =>
        let ks ← compile work c.bench p.target.value
        benches := (key, ks) :: benches
        pure ks
    match c.run p ks with
    | .error e =>
      pending := pending + 1
      IO.println s!"{c.out} {c.key}: measured {m}, pending: {e}"
    | .ok sim =>
      let err := (sim - m).abs / m
      let ok : Bool := err ≤ c.tolerance
      let gap := gaps.find? fun g => g.out == c.out && g.key == c.key
      let overCeiling := match gap with
        | some g => err > g.ceiling.getD gapCeiling
        | none => false
      if ok == gap.isSome || overCeiling then failed := true
      if gap.isSome then gapsSeen := gapsSeen + 1
      if !ok && gap.isNone then outside := outside + 1
      IO.println <| s!"{c.out} {c.key}: measured {m}, simulated {sim}, error {err} " ++
        match ok, gap with
        | true, none => "ok"
        | false, none => "FAIL"
        | false, some g =>
          if overCeiling then s!"FAIL: a known gap past its ceiling: {g.reason}" else s!"known gap: {g.reason}"
        | true, some _ => "FAIL: within tolerance, a stale known gap"
  IO.println <| s!"{todo.length} of {cases.length} cases checked: {pending} pending, {gapsSeen} known gaps, " ++
    s!"{outside} outside tolerance, {uncompared} measured at another clock, {absent} without their results file or line"
  if todo.isEmpty then IO.eprintln "--only selects no case"
  return if failed || todo.isEmpty || uncompared > 0 || absent > 0 || (strict && pending > 0) then 1 else 0
