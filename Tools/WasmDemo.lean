import NV.Launch.Report
import NV.Arch.Parts
import NV.Audit.Run

/-!
# The simulator's entry point for the browser

`tools/wasm` compiles this module and what it imports to WebAssembly, for the demo on the site. `demo` answers one
request, JSON in and JSON out. The files a request names lie in the module's file system, which is memory: a launch
spec, the listings its launches name (`<code>.sass`, `<code>.elf`) and the expected outputs, as `lake exe sim` reads
them from a directory. No kernel is compiled and no process is started.

* `{"run": "sim", "spec": PATH, "gpu": KEY, "races", "unwritten", "trace"}`: `lake exe sim PATH --gpu KEY` with those
  checks: each launch's counters and report, its races and hazards, the output buffers, and where they differ from the
  expected ones. `trace` is an SM, whose issues go to standard error (`Launch.trace`). Progress lines go there too.
* `{"run": "ptx", "spec": PATH, "source": TEXT, "schedules": N, "fuel": F}`: the spec's launch of the PTX in `source`,
  on the PTX interpreter: the parser's error or the type checker's, or the race audit's verdict (`NV.Audit.run`), the
  outputs of the round-robin schedule, and those of `N` random ones (`Machine.runRandom`). Without `spec`, the module is
  only read and checked.

* `{"run": "open", "spec": PATH, "gpu": KEY}`: a spec read and its memory laid out, to be run a few launches at a time.
* `{"run": "step", "writes": [{"buffer", "offset", "file"}], "launches": [I, …], "functional", "read": [BUFFER, …]}`: on
  the open spec, files written into buffers, the launches at those indices of the spec run in order, each on the memory
  and machine the one before left, and those buffers' contents.

An answer is an object; one with an `error` is a request that could not be run, the message as the simulator gives it.
-/

namespace NV.WasmDemo

open Lean (Json toJson)
open NV.Core NV.Launch

/-- Bytes in hexadecimal. -/
def hex (b : ByteArray) : String :=
  b.foldl (fun s x => (s.push (Nat.digitChar (x.toNat / 16))).push (Nat.digitChar (x.toNat % 16))) ""

private def flag (j : Json) (key : String) : Bool := (j.getObjValAs? Bool key).toOption.getD false

private def nat (j : Json) (key : String) (default : Nat) : Nat := (j.getObjValAs? Nat key).toOption.getD default

/-- The buffers a spec states outputs for. -/
private def outputs (s : Spec) : List String := (s.expect.map (·.buffer) ++ s.outputs.map (·.1)).toList.eraseDups

private def contents (s : Spec) (m : Memory) (g : Store) (buffers : List String := outputs s) : Except String Json := do
  return Json.mkObj (← buffers.mapM fun b => return (b, toJson (hex (← m.bytes g s b))))

private def partOf (key : String) : Except String Params :=
  (NV.Arch.parts.lookup key).elim (throw s!"no parameter set {key}") pure

/-- A GPU, with the multiply-adds of TF32 inputs an SM's tensor core does in a cycle. -/
private def partJson (key : String) (p : Params) : Json :=
  Json.mkObj [("key", toJson key), ("name", toJson p.name), ("target", toJson p.target.value), ("sms", toJson p.sms.value),
    ("clockMHz", toJson p.clockMHz.value), ("tf32PerCycle", toJson p.tensor.fmaPerCycleTF32.value)]

/-- Counters by name: the cycles, where warps stalled (`Stall`), and the work. -/
def countersJson (c : Counters) : Json :=
  let m := c.memory
  let counts : List (String × Nat) := [
    ("startCycles", c.startCycles), ("cycles", c.cycles), ("endCycles", c.endCycles),
    ("instExecuted", c.instExecuted), ("hazards", c.hazards),
    ("globalLoads", c.globalLoads), ("globalStores", c.globalStores),
    ("sharedLoads", c.sharedLoads), ("sharedStores", c.sharedStores),
    ("tmaBytes", c.tmaBytes), ("gmmaInsts", c.gmmaInsts), ("ctasPerSM", c.ctasPerSM),
    ("smActiveMin", c.smActiveMin), ("smActiveAvg", c.smActiveAvg), ("smActiveMax", c.smActiveMax),
    ("globalLdSectors", m.globalLdSectors), ("globalLdHitSectors", m.globalLdHitSectors),
    ("globalStSectors", m.globalStSectors),
    ("sharedWavefronts", m.sharedWavefronts), ("sharedBankConflicts", m.sharedBankConflicts),
    ("l2HitSectors", m.l2HitSectors), ("l2MissSectors", m.l2MissSectors),
    ("dramReadBytes", m.dramReadBytes), ("dramWriteBytes", m.dramWriteBytes)]
  let stalls := Stall.all.map fun s => (((reprStr s).splitOn ".").getLast!, toJson c.stalls[s.index]!)
  Json.mkObj (counts.map (fun (k, v) => (k, toJson v)) ++
    [("stalls", Json.mkObj stalls), ("tensorMacs", toJson c.tensorMacs), ("unqualified", toJson c.unqualified)])

/-- The cycles each resource's work needs at its rate. -/
def resourcesJson (p : Params) (c : Counters) : Json :=
  let rows : List (String × Nat) := Report.resources p c
  Json.mkObj (rows.map fun (k, v) => (k, toJson v))

private def racerJson (r : Racer) : Json :=
  Json.mkObj [("warp", toJson r.warp), ("lane", toJson r.lane), ("async", toJson r.async)]

private def raceJson (r : RaceRecord) : Json :=
  Json.mkObj [("kind", toJson r.kind), ("shared", toJson r.shared), ("addr", toJson r.addr), ("cycle", toJson r.cycle),
    ("sm", toJson r.sm), ("cta", toJson r.cta), ("first", racerJson r.first), ("second", racerJson r.second)]

/-- A launch spec on the SASS simulator, as `lake exe sim` runs it, its SMs' work in turn on this thread. -/
def sim (j : Json) : ExceptT String IO Json := do
  let path := System.FilePath.mk (← j.getObjValAs? String "spec")
  let key ← j.getObjValAs? String "gpu"
  let p ← partOf key
  let dir := path.parent.getD "."
  let spec ← Spec.parse (← IO.FS.readFile path)
  let traceSm := (j.getObjValAs? Nat "trace").toOption
  let r : Run ← ExceptT.mk <| simulate p spec dir (races := flag j "races") (trace := traceSm.isSome) (traceSm := traceSm)
    (workers := 1) (progressMs := 250)
  let launches := (Array.range r.launches.size).map fun i =>
    let (name, c) : String × Counters := r.launches[i]!
    Json.mkObj [("name", toJson name), ("counters", countersJson c),
      ("resources", resourcesJson p c),
      ("report", toJson (Report.report i name c ++ Report.binding p c)),
      ("printf", toJson ((r.printf[i]?).getD #[])), ("hazards", toJson ((r.hazards[i]?).getD #[])),
      ("races", toJson ((r.races[i]?).getD #[])),
      ("raceRecords", toJson (((r.raceRecords[i]?).getD #[]).map raceJson))]
  let unwrittenBytes ← if flag j "unwritten" then toJson <$> ExceptT.mk (unwritten p dir r (workers := 1))
    else pure Json.null
  return Json.mkObj [
    ("gpu", partJson key p), ("launches", toJson launches), ("buffers", ← contents spec r.memory r.final),
    ("mismatches", toJson (← spec.mismatches r.files r.memory r.final)), ("unwritten", unwrittenBytes)]

/-- A launch spec opened, to be run a few launches at a time: its kernels, and its memory and machine as the runs so far
left them. -/
structure Session where
  part : Params
  spec : Spec
  dir : System.FilePath
  kernels : Array (String × Array SASS.Kernel)
  memory : Memory
  global : Store
  machine : Machine

initialize session : IO.Ref (Option Session) ← IO.mkRef none

/-- Open a launch spec (`Session`). -/
def openSpec (j : Json) : ExceptT String IO Json := do
  let path := System.FilePath.mk (← j.getObjValAs? String "spec")
  let key ← j.getObjValAs? String "gpu"
  let p ← partOf key
  let dir := path.parent.getD "."
  let spec ← Spec.parse (← IO.FS.readFile path)
  let kernels ← ExceptT.mk (readKernels spec dir dir p.target.value)
  let memory ← spec.memory (← readFiles spec dir)
  session.set (some { part := p, spec, dir, kernels, memory, global := memory.global, machine := Machine.fresh p })
  return Json.mkObj [("gpu", partJson key p), ("launches", toJson (spec.launches.map (·.function)))]

/-- Run launches of the open spec. One that fails closes it: its memory is not a launch's result. -/
def step (j : Json) : ExceptT String IO Json := do
  let some s ← session.get | throw "no spec is open"
  session.set none
  let mut global := s.global
  for w in (j.getObjValAs? (Array Json) "writes").toOption.getD #[] do
    let name ← w.getObjValAs? String "buffer"
    let some b := s.spec.buffers.find? (·.name == name) | throw s!"no buffer {name}"
    let some at_ := s.memory.addrs.toList.lookup name | throw s!"no buffer {name}"
    let offset := nat w "offset" 0
    let bytes ← IO.FS.readBinFile (s.dir / (← w.getObjValAs? String "file"))
    if offset + bytes.size > b.bytes then throw s!"{name}: a write at {offset} runs past its end"
    let base := (at_ - global.base).toNat + offset
    for i in [0:bytes.size] do global := global.writeByte (base + i) bytes[i]!
  let mut machine := s.machine
  let mut ran : Array Json := #[]
  for i in (j.getObjValAs? (Array Nat) "launches").toOption.getD #[] do
    let some l := s.spec.launches[i]? | throw s!"the spec has no launch {i}"
    let launch ← l.launch s.memory (← findKernel s.kernels l.code l.function) global
    global := default
    let after : Machine × Result ← ExceptT.mk <|
      runOnIO s.part machine { launch with functional := flag j "functional", workers := 1, progressMs := 250 }
    machine := after.1
    global := after.2.global
    ran := ran.push (Json.mkObj [("name", toJson l.function), ("counters", countersJson after.2.counters),
      ("resources", resourcesJson s.part after.2.counters)])
  let wanted := (j.getObjValAs? (Array String) "read").toOption.getD #[]
  let buffers ← contents s.spec s.memory global wanted.toList
  session.set (some { s with global, machine })
  return Json.mkObj [("launches", toJson ran), ("buffers", buffers)]

/-- A spec's launch of a PTX kernel: as `LaunchStep.launch`, the parameters laid out as the module declares them. -/
private def ptxLaunch (m : PTX.Module PTX.Instr) (prog : PTX.Sem.Prog) (l : LaunchStep) (mem : Memory) :
    Except String PTX.Launch := do
  let values ← (List.range l.params.size).mapM fun ord => do
    let some (_, v) := l.params.find? (·.1 == ord) | throw s!"parameter {ord} is not given"
    return (← encodeValue mem.addrs mem.maps mem.texNames v).toList
  return { entry := l.function, grid := l.grid, block := l.block, cluster := l.cluster.getD (1, 1, 1),
           params := ← PTX.paramBytes m l.function values,
           global := mem.global.cover prog.globalBase prog.globalBytes,
           dynShared := l.dynamicShared, textures := mem.textures.map (·.2) }

/-- A PTX kernel as it is written, on the PTX interpreter: read, type-checked, audited for races and run. -/
def ptx (j : Json) : ExceptT String IO Json := do
  let m ← match PTX.read (← j.getObjValAs? String "source") with
    | .ok m => pure m
    | .error e => return Json.mkObj [("stage", toJson "parse"), ("message", toJson e)]
  let diags := PTX.check m
  unless diags.isEmpty do
    return Json.mkObj [("stage", toJson "check"), ("diags", toJson (diags.map fun d =>
      Json.mkObj [("line", toJson d.line), ("message", toJson d.msg)]))]
  let .ok path := j.getObjValAs? String "spec" | return Json.mkObj [("stage", toJson "checked")]
  let path := System.FilePath.mk path
  let spec ← Spec.parse (← IO.FS.readFile path)
  let some step := spec.launches[0]? | throw "the spec launches nothing"
  let files ← readFiles spec (path.parent.getD ".")
  let mem ← spec.memory files
  -- Module variables after the buffers, on a fresh page.
  let moduleBase := (globalBase.toNat + (layout spec.buffers).2 + 65535) / 65536 * 65536
  let prog ← PTX.Sem.Prog.ofModule m moduleBase.toUInt64
  let launch ← ptxLaunch m prog step mem
  let fuel := nat j "fuel" 1000000
  let verdict := NV.Audit.run prog { launch, tensor := #[], fuel }
  let run (r : Except (String × List String) PTX.Machine) : Except String Json := match r with
    | .ok m => return Json.mkObj [("steps", toJson m.steps), ("mmaOps", toJson m.mmaOps), ("copyOps", toJson m.copyOps),
        ("printf", toJson m.printfText), ("buffers", ← contents spec mem m.global)]
    | .error (e, stuck) => return Json.mkObj [("error", toJson e), ("stuck", toJson stuck)]
  let first ← PTX.Machine.init prog launch
  let schedules ← (List.range (nat j "schedules" 0)).mapM fun seed => run (first.runRandom seed 8 fuel)
  return Json.mkObj [("stage", toJson "ran"),
    ("audit", Json.mkObj [("ok", toJson verdict.ok), ("why", toJson verdict.why), ("steps", toJson verdict.steps)]),
    ("roundRobin", ← run ((first.runWarps fuel).mapError (·, []))), ("schedules", toJson schedules)]

/-- Answer a request (the module's header). -/
@[export nvgpu_demo]
def demo (request : String) : BaseIO String := do
  let answer : ExceptT String IO Json := do
    let j ← Json.parse request
    match ← j.getObjValAs? String "run" with
    | "sim" => sim j
    | "ptx" => ptx j
    | "open" => openSpec j
    | "step" => step j
    | r => throw s!"no run \"{r}\""
  let refused (e : String) : Json := Json.mkObj [("error", toJson e)]
  match ← EIO.toBaseIO answer.run with
  | .ok (.ok a) => return a.compress
  | .ok (.error e) => return (refused e).compress
  | .error e => return (refused (toString e)).compress

end NV.WasmDemo
