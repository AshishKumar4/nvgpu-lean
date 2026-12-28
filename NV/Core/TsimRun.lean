import NV.Core.Engine

/-!
# A timed launch through `tools/tsim`

`runOnIO` times a launch in the engine itself; `runTsim` runs it functionally, recording it
(`Launch.tsim`), and has `tools/tsim`, the engine's timing in C++, time the recording: the machine it
starts from goes with the recording, and the machine after it and the counters come back. The global
memory after it is the functional run's, the counters and the machine tsim's; the `tsim` CI row checks
that they are the engine's own.

The machine as bytes (`machineBytes`, `tools/tsim/engine.h`'s `readMachine`), little-endian: per SM its
code levels (capacity, line cycles, lines with their last use), per L2 slice its tags (sets, ways, clock,
per set its ways: line, valid, dirty, used), the clock, the modules loaded.
-/

namespace NV.Core.TsimRun

open NV NV.Core.Tsim

def machineBytes (m : Machine) : ByteArray := Id.run do
  let mut b := u32 ByteArray.empty m.code.size
  for levels in m.code do
    b := u32 b levels.size
    for lv in levels do
      b := u32 (u64 (u64 b lv.capacity) lv.lineCycles) lv.lines.size
      -- In line order, so the same machine is the same bytes.
      for (line, used) in lv.lines.toArray.qsort (·.1 < ·.1) do b := u64 (u64 b line) used
  b := u32 b m.l2.size
  for t in m.l2 do
    b := u64 (u64 (u64 b t.sets) t.ways) t.clock
    for ws in t.set do
      b := u32 b ws.size
      for w in ws do b := u64 (u64 (u64 (u64 b w.line) w.valid) w.dirty) w.used
  b := u64 b m.clock
  b := u32 b m.modules.length
  for md in m.modules do b := u64 b md.toNat
  return b

/-- A reader of little-endian words. -/
structure Rd where
  b : ByteArray
  i : Nat := 0

def Rd.n (r : Rd) (k : Nat) : Except String (Nat × Rd) :=
  if r.i + k > r.b.size then .error "tsim: the machine's bytes end early"
  else .ok ((List.range k).foldr (fun j acc => acc * 256 + r.b[r.i + j]!.toNat) 0, { r with i := r.i + k })

def readMachine (bytes : ByteArray) : Except String Machine := do
  let mut r : Rd := { b := bytes }
  let (nSms, r1) ← r.n 4; r := r1
  let mut code : Array (Array CodeLevel) := #[]
  for _ in [0:nSms] do
    let (nl, r1) ← r.n 4; r := r1
    let mut levels : Array CodeLevel := #[]
    for _ in [0:nl] do
      let (capacity, r1) ← r.n 8; r := r1
      let (lineCycles, r1) ← r.n 8; r := r1
      let (k, r1) ← r.n 4; r := r1
      let mut lines : Std.HashMap Nat Nat := {}
      for _ in [0:k] do
        let (line, r1) ← r.n 8; r := r1
        let (used, r1) ← r.n 8; r := r1
        lines := lines.insert line used
      levels := levels.push { lines, capacity, lineCycles }
    code := code.push levels
  let (nSlices, r1) ← r.n 4; r := r1
  let mut l2 : Array Memory.Tags := #[]
  for _ in [0:nSlices] do
    let (sets, r1) ← r.n 8; r := r1
    let (ways, r1) ← r.n 8; r := r1
    let (clock, r1) ← r.n 8; r := r1
    let mut set : Array (Array Memory.Way) := #[]
    for _ in [0:sets] do
      let (k, r1) ← r.n 4; r := r1
      let mut ws : Array Memory.Way := #[]
      for _ in [0:k] do
        let (line, r1) ← r.n 8; r := r1
        let (valid, r1) ← r.n 8; r := r1
        let (dirty, r1) ← r.n 8; r := r1
        let (used, r1) ← r.n 8; r := r1
        ws := ws.push { line, valid, dirty, used }
      set := set.push ws
    l2 := l2.push (Memory.Tags.ofSets sets ways clock set)
  let (clock, r1) ← r.n 8; r := r1
  let (nm, r1) ← r.n 4; r := r1
  let mut modules : List UInt64 := []
  for _ in [0:nm] do
    let (md, r1) ← r.n 8; r := r1
    modules := modules ++ [md.toUInt64]
  return { code, l2, clock, modules }

/-- The counters tsim prints (`tools/tsim/main.cc`'s `--counters`), as the engine's. -/
def countersOf (j : Lean.Json) : Except String Counters := do
  let n (k : String) : Except String Nat := do (← j.getObjVal? k).getNat?
  let m ← j.getObjVal? "memory"
  let mn (k : String) : Except String Nat := do (← m.getObjVal? k).getNat?
  let stalls ← (← (← j.getObjVal? "stalls").getArr?).mapM (·.getNat?)
  let parts ← (← (← j.getObjVal? "smActiveParts").getArr?).mapM fun x => do
    let a ← x.getArr?
    return (← (a[0]?.getD Lean.Json.null).getNat?, ← (a[1]?.getD Lean.Json.null).getNat?)
  let unq ← (← (← j.getObjVal? "unqualified").getArr?).mapM (·.getStr?)
  let pipes ← (← (← j.getObjVal? "pipeBusyMax").getArr?).mapM (·.getNat?)
  return {
    hazards := ← n "hazards", stalls, cycles := ← n "cycles", startCycles := ← n "startCycles",
    endCycles := ← n "endCycles", instExecuted := ← n "instExecuted", globalLoads := ← n "globalLoads",
    globalStores := ← n "globalStores", sharedLoads := ← n "sharedLoads", sharedStores := ← n "sharedStores",
    ctasPerSM := ← n "ctasPerSM", smActiveMin := ← n "smActiveMin", smActiveAvg := ← n "smActiveAvg",
    smActiveMax := ← n "smActiveMax", smActiveParts := parts, unqualified := unq.toList,
    issueMax := ← n "issueMax", tmaBytes := ← n "tmaBytes", gmmaInsts := ← n "gmmaInsts",
    tensorBusyMax := ← n "tensorBusyMax", pipeBusyMax := pipes,
    memory := {
      globalLdRequests := ← mn "globalLdRequests", globalLdSectors := ← mn "globalLdSectors",
      globalLdHitSectors := ← mn "globalLdHitSectors", globalStRequests := ← mn "globalStRequests",
      globalStSectors := ← mn "globalStSectors", localLdSectors := ← mn "localLdSectors",
      localStSectors := ← mn "localStSectors", globalAtomSectors := ← mn "globalAtomSectors",
      sharedWavefronts := ← mn "sharedWavefronts", sharedBankConflicts := ← mn "sharedBankConflicts",
      l2ReadSectors := ← mn "l2ReadSectors", l2WriteSectors := ← mn "l2WriteSectors",
      l2AtomSectors := ← mn "l2AtomSectors", l2HitSectors := ← mn "l2HitSectors",
      l2MissSectors := ← mn "l2MissSectors", l2FarSectors := ← mn "l2FarSectors",
      l2SliceMaxSectors := ← mn "l2SliceMaxSectors", gpcLinkMaxBytes := ← mn "gpcLinkMaxBytes",
      dramReadBytes := ← mn "dramReadBytes", dramWriteBytes := ← mn "dramWriteBytes",
      dramTurns := ← mn "dramTurns", dsmemBytes := ← mn "dsmemBytes", tensorPortMax := ← mn "tensorPortMax" } }

/-- Run `l` on `machine` functionally, recording it, and time the recording with the tsim binary `bin`: the
machine after it and the launch's result, its counters tsim's. -/
def runTsim (bin : String) (p : Params) (machine : Machine) (l : Launch) : IO (Except String (Machine × Result)) := do
  match ← runOnIO p machine { l with functional := true, tsim := true } with
  | .error e => return .error e
  | .ok (_, r) =>
    let dir ← IO.FS.createTempDir
    -- The recording written once, its machine after it, and dropped before tsim runs: a GEMM's (dew's MXFP8 one on
    -- the B300, 21 GB) held twice more as its copies were made (`++`) ran the host out of memory.
    -- `NVGPU_LEAN_TSIM_KEEP=DIR`: the recording kept there (`KERNEL-N.tsim`), to time again with tsim alone.
    let file ← match ← IO.getEnv "NVGPU_LEAN_TSIM_KEEP" with
      | some keep => do
        IO.FS.createDirAll keep
        let name := l.kernel.name.map fun c => if c.isAlphanum || c == '_' then c else '-'
        let mut n := 0
        while (← (System.FilePath.mk keep / s!"{name}-{n}.tsim").pathExists) do n := n + 1
        pure (System.FilePath.mk keep / s!"{name}-{n}.tsim")
      | none => pure (dir / "launch.tsim")
    IO.FS.withFile file .write fun h => do
      h.write r.tsim
      h.write (machineBytes machine)
    let r := { r with tsim := ByteArray.empty }
    let out ← IO.Process.output { cmd := bin, args := #["--machine-in", "--counters", (dir / "counters.json").toString,
                                                         "--machine-out", (dir / "machine.bin").toString, file.toString] }
    if out.exitCode != 0 then
      IO.FS.removeDirAll dir
      return .error s!"tsim: {out.stderr}"
    let counters ← IO.FS.readFile (dir / "counters.json")
    let after ← IO.FS.readBinFile (dir / "machine.bin")
    IO.FS.removeDirAll dir
    match Lean.Json.parse counters >>= countersOf, readMachine after with
    | .ok c, .ok m => return .ok (m, { r with counters := c, tsim := ByteArray.empty })
    | .error e, _ | _, .error e => return .error e

end NV.Core.TsimRun
