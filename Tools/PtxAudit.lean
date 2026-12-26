import NV.Audit.Run
import Device.Audit
import Device.Bound

/-!
# `lake exe ptx-audit`

* `ptx-audit FILE.ptx KERNEL GRID BLOCK CLUSTER BUFFER...`: one launch of a PTX kernel audited
  (`NV.Audit.run`): `GRID`, `BLOCK` and `CLUSTER` as `x` or `x,y,z`; each `BUFFER` a global buffer passed as
  the next pointer parameter, `BYTES` (known contents, zeros) or `BYTES:t` (tensor data). Prints the verdict;
  exit 1 when the audit refuses.
* `ptx-audit DIR`: an emitter's audit records (Rime's `RIME_AUDIT_DUMP`), audited again: per batch, each launch
  its runs name (`Device.Audit`). Prints one JSON line per batch: the file, the batch's kind, the emitter's
  verdict and time, and this audit's verdict and time.
-/

open NV NV.PTX

def dims (s : String) : Option (Nat × Nat × Nat) :=
  match (s.splitOn ",").map String.toNat? with
  | [some x] => some (x, 1, 1)
  | [some x, some y] => some (x, y, 1)
  | [some x, some y, some z] => some (x, y, z)
  | _ => none

def base : UInt64 := 0x100000

/-- The kernel a PTX text defines (its first `.entry`). -/
def entryOf (ptx : String) : String :=
  match ptx.splitOn ".entry " with
  | _ :: rest :: _ => (rest.takeWhile fun c => c.isAlphanum || c == '_' || c == '$').toString
  | _ => ""

open Lean in
def corpus (dir : System.FilePath) : IO UInt32 := do
  let files := ((← dir.readDir).filter (·.path.extension == some "jsonl")).qsort (·.fileName < ·.fileName)
  for f in files do
    let ptx ← IO.FS.readFile (f.path.withExtension "ptx")
    let entry := entryOf ptx
    let mut kind := ""
    let mut launches : Array String := #[]
    for line in (← IO.FS.readFile f.path).splitOn "\n" do
      let .ok j := Json.parse line | continue
      if let .ok k := j.getObjValAs? String "batch" then kind := k; launches := #[]
      if let .ok (.arr rs) := j.getObjVal? "runs" then
        for r in rs do
          if let .ok l := r.getObjVal? "launch" then
            if !l.isNull && !launches.contains l.compress then launches := launches.push l.compress
      if let .ok v := j.getObjVal? "verdict" then
        let t0 ← IO.monoNanosNow
        let mut nv : Json := Json.mkObj [("ok", true)]
        for l in launches do
          let out := NV.Device.Audit.ptxAudit ptx entry l
          let .ok o := Json.parse out | continue
          if (o.getObjValAs? Bool "ok").toOption != some true then nv := o; break
        let t1 ← IO.monoNanosNow
        IO.println (Json.mkObj [("file", f.fileName), ("batch", kind), ("launches", launches.size),
          ("rime", v), ("rime_micros", (j.getObjVal? "micros").toOption.getD Json.null),
          ("nv", nv), ("nv_micros", toJson ((t1 - t0) / 1000))]).compress
        (← IO.getStdout).flush
  return 0

def main (args : List String) : IO UInt32 := do
  if let [d] := args then
    if ← System.FilePath.isDir d then return ← corpus d
  -- `--bound PART FILE.ptx LAUNCH.json`: the launch's capacity bound (`nvgpu_ptx_bound`).
  if let ["--bound", part, file, launch] := args then
    let ptx ← IO.FS.readFile file
    IO.println (NV.Device.Bound.ptxBound ptx (entryOf ptx) (← IO.FS.readFile launch) part)
    return 0
  -- `--op PART OP.json`: an operation's bound (`nvgpu_op_bound`).
  if let ["--op", part, op] := args then
    IO.println (NV.Device.Bound.opBound op part)
    return 0
  -- `--plan PART PLAN.json`: a plan's capacity bound (`nvgpu_plan_bound`).
  if let ["--plan", part, plan] := args then
    IO.println (NV.Device.Bound.planBound (← IO.FS.readFile plan) part)
    return 0
  -- `--plain FILE.ptx LAUNCH.json`: the launch on the interpreter alone, timed (what the audit adds to it).
  if let ["--plain", file, launch] := args then
    let ptx ← IO.FS.readFile file
    let j ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile launch))
    let (prog, inp) ← IO.ofExcept (NV.Device.Audit.input ptx (entryOf ptx) j)
    let t0 ← IO.monoNanosNow
    let r := NV.PTX.interp prog { inp.launch with global := inp.lazy.layAll inp.launch.global }
    let t1 ← IO.monoNanosNow
    IO.println s!"plain: {match r with | .ok _ => "ok" | .error e => e} {(t1 - t0) / 1000000} ms"
    let t2 ← IO.monoNanosNow
    let v := NV.Audit.run prog inp
    let t3 ← IO.monoNanosNow
    IO.println s!"audit: {v.ok} {v.why} {v.steps} steps {(t3 - t2) / 1000000} ms"
    return 0
  let file :: kernel :: grid :: block :: clusterArg :: bufs := args
    | IO.eprintln "usage: ptx-audit FILE.ptx KERNEL GRID BLOCK CLUSTER BUFFER..."; return 2
  let some cluster := dims clusterArg | IO.eprintln s!"cluster {clusterArg}"; return 2
  let some g := dims grid | IO.eprintln s!"grid {grid}"; return 2
  let some b := dims block | IO.eprintln s!"block {block}"; return 2
  let src ← IO.FS.readFile file
  let m ← IO.ofExcept (NV.PTX.read src)
  let prog ← IO.ofExcept (NV.PTX.Sem.Prog.ofModule m)
  -- Buffers one after another from `base`, each 256-byte aligned.
  let mut at_ := base
  let mut addrs : List UInt64 := []
  let mut tensor : Array (UInt64 × UInt64) := #[]
  for spec in bufs do
    let (n, t) := match spec.splitOn ":" with
      | [n, "t"] => (n.toNat?.getD 0, true)
      | [n] => (n.toNat?.getD 0, false)
      | _ => (0, false)
    addrs := addrs ++ [at_]
    if t then tensor := tensor.push (at_, at_ + n.toUInt64)
    at_ := at_ + ((n.toUInt64 + 255) / 256) * 256
  let size := (at_ - base).toNat + 256
  let global := Store.empty base size
  let bytes (a : UInt64) : List UInt8 := (List.range 8).map fun j => ((a.toNat >>> (8 * j)) % 256).toUInt8
  let params ← IO.ofExcept (NV.PTX.paramBytes m kernel (addrs.map bytes))
  let v := NV.Audit.run prog { launch := { entry := kernel, grid := g, block := b, cluster, params, global }, tensor }
  IO.println (if v.ok then s!"pass ({v.steps} steps)" else s!"refused: {v.why} ({v.steps} steps)")
  return if v.ok then 0 else 1
