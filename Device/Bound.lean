import NV.Bounds.Ptx
import NV.Bounds.Specs
import NV.Arch.Parts
import Device.Audit

/-!
# The capacity bound's C ABI

`nvgpu_ptx_bound(ptx, entry, launch, part)`: the cycles below which no run of one launch of a PTX kernel
can finish on `part` (a name in `NV.Arch.parts`), `NV.Bounds.launchBound` over the work the PTX
interpreter counts (`NV.Bounds.launchWork`), the launch as JSON in `nvgpu_ptx_audit`'s form. The answer:

```
{"cycles": n, "binding": id,
 "terms": [{"id", "resource", "unit", "work", "cycles", "scope", "reason",
            "facts": [{"name", "value", "kind", "source", "loc", "measured_on"}]}],
 "work": {"read_bytes", "write_bytes", "dram_candidates", "shared_bytes", "tma_bytes",
          "macs": [[bits, n]]}}
```

or `{"error": why}`. `nvgpu_plan_bound` bounds launches one after another (`NV.Bounds.planCycles`). A term's `id` is its first fact's name (`mem.l2SliceBytesPerCycle`,
`mem.l1BytesPerCycle`, `tma.issueBytesPerSec`, `tensor.fmaPerCycle16`, ...: the `Params` field it rests on), stable across
releases; `cycles` is `Bound.cycles`, the largest term's, which `Bound.cycles_le` bounds every run by.
-/

namespace NV.Device.Bound

open Lean NV NV.Bounds

def factJson (f : FactRef) : Json :=
  Json.mkObj [("name", f.name), ("value", f.value), ("kind", kindName f.kind), ("source", f.source.ref),
    ("loc", f.source.loc), ("measured_on", match f.measuredOn with | some p => Json.str p | none => Json.null)]

def demandWork : Demand → Option Nat
  | .rate _ w => some w
  | .pipe _ _ w => some w
  | _ => none

def termJson (t : NV.Bounds.Term) : Json :=
  Json.mkObj [("id", t.id), ("resource", t.resource), ("unit", t.unit),
    ("work", match demandWork t.demand with | some w => toJson w | none => Json.null),
    ("cycles", t.demand.cycles), ("scope", t.scope), ("reason", t.reason),
    ("facts", Json.arr (t.facts.map factJson).toArray)]

def workJson (w : Work) : Json :=
  Json.mkObj [("read_bytes", w.readBytes), ("write_bytes", w.writeBytes), ("dram_candidates", w.dramCandidates),
    ("shared_bytes", w.sharedBytes), ("tma_bytes", w.tmaBytes),
    ("macs", Json.arr (w.macs.map fun (b, n) => Json.arr #[toJson b, toJson n]).toArray)]

def boundJson (b : NV.Bounds.Bound) (w : Work) : Json :=
  let binding := b.terms.foldl (fun (best : Option NV.Bounds.Term) t =>
    match best with
    | some s => if t.demand.cycles > s.demand.cycles then some t else some s
    | none => some t) none
  Json.mkObj [("cycles", b.cycles), ("binding", match binding with | some t => Json.str t.id | none => Json.null),
    ("terms", Json.arr (b.terms.map termJson).toArray), ("work", workJson w)]

/-- The capacity bound of one launch, as JSON. -/
@[export nvgpu_ptx_bound]
def ptxBound (ptx entry launch part : String) : String :=
  let out : Except String Json := do
    let some (_, p) := NV.Arch.parts.find? (·.1 == part) | throw s!"no part {part}"
    let (prog, inp) ← Json.parse launch >>= NV.Device.Audit.input ptx entry
    let w ← launchWork prog inp.launch (lz := inp.lazy)
    let (gx, gy, gz) := inp.launch.grid
    return boundJson (launchBound p entry w (gx * gy * gz)) w
  (match out with | .ok j => j | .error e => Json.mkObj [("error", e)]).compress

/-- The capacity bound of a plan: launches one after another over shared buffers, as JSON
`{"buffers": [...], "launches": [{"ptx", "entry", "grid", "block", "cluster", "smem_bytes", "params"}]}` (buffers
and parameters as in a launch). The answer: `{"cycles", "dram": term, "launches": [bound]}`, `cycles` the
`NV.Bounds.planCycles` that `planCycles_le` bounds every run of the plan by: each launch at least its own bound,
in turn, and the plan's DRAM term over their sum (the distinct bytes read before any launch wrote them). -/
@[export nvgpu_plan_bound]
def planBound (plan part : String) : String :=
  let out : Except String Json := do
    let some (_, p) := NV.Arch.parts.find? (·.1 == part) | throw s!"no part {part}"
    let j ← Json.parse plan
    let mut pl ← NV.Device.Audit.place (← (← j.getObjVal? "buffers").getArr?)
    let mut ls : Array (String × NV.PTX.Sem.Prog × NV.PTX.Launch) := #[]
    for lj in ← (← j.getObjVal? "launches").getArr? do
      let ptx ← lj.getObjValAs? String "ptx"
      let entry ← lj.getObjValAs? String "entry"
      let (prog, l, pl') ← NV.Device.Audit.launchOf ptx entry lj pl
      pl := pl'
      ls := ls.push (entry, prog, l)
    -- One after another over one global memory: what a launch writes, the next reads.
    let mut global := pl.global
    let mut lz := pl.lazy
    let mut written : Std.HashSet UInt64 := {}
    let mut dram : Std.HashSet UInt64 := {}
    let mut bounds : Array NV.Bounds.Bound := #[]
    let mut out : Array Json := #[]
    for (entry, prog, l) in ls do
      let (c, g, lz') ← launchCount prog { l with global } (lz := lz)
      global := g
      lz := lz'
      dram := c.cand.fold (fun d b => if written.contains b then d else d.insert b) dram
      written := c.written.fold (fun w b => w.insert b) written
      let (gx, gy, gz) := l.grid
      let b := launchBound p entry c.work (gx * gy * gz)
      bounds := bounds.push b
      out := out.push (boundJson b c.work)
    let d := planDram p dram.size
    return Json.mkObj [("cycles", planCycles bounds.toList d), ("dram", termJson d), ("launches", Json.arr out)]
  (match out with | .ok j => j | .error e => Json.mkObj [("error", e)]).compress

/-- The tensor rate fact of an input type's name. -/
def tensorOf (p : NV.Core.Params) (dtype : String) : Except String (String × Fact Nat) :=
  match dtype with
  | "bf16" | "f16" => pure ("fmaPerCycle16", p.tensor.fmaPerCycle16)
  | "tf32" | "f32" => pure ("fmaPerCycleTF32", p.tensor.fmaPerCycleTF32)
  | "e4m3" | "e5m2" | "fp8" | "s8" | "u8" => pure ("fmaPerCycle8", p.tensor.fmaPerCycle8)
  | "e2m1" | "fp4" | "mxfp4" | "nvfp4" =>
    -- At K of 96 where faster: a bound for either shape.
    pure (if p.tensor.fmaPerCycle4K96.value > p.tensor.fmaPerCycle4.value then ("fmaPerCycle4K96", p.tensor.fmaPerCycle4K96)
      else ("fmaPerCycle4", p.tensor.fmaPerCycle4))
  | d => throw s!"no tensor rate fact for {d}"

/-- The bound every program computing an operation must meet (`NV.Bounds.Specs`), the operation as JSON:
`{"op": "gemm", "m", "n", "k", "in_bytes", "out_bytes", "dtype"}`,
`{"op": "attention", "heads", "seq", "dim", "bytes", "causal", "dtype"}` or `{"op": "axpy", "n", "bytes"}`.
The answer as `nvgpu_ptx_bound`'s, without `work`. -/
@[export nvgpu_op_bound]
def opBound (op part : String) : String :=
  let out : Except String Json := do
    let some (_, p) := NV.Arch.parts.find? (·.1 == part) | throw s!"no part {part}"
    let j ← Json.parse op
    let n (k : String) : Except String Nat := j.getObjValAs? Nat k
    let dtype := (j.getObjValAs? String "dtype").toOption.getD "bf16"
    let b ← match ← j.getObjValAs? String "op" with
      | "gemm" => do
        let (tensorField, tensor) ← tensorOf p dtype
        let g : Specs.Gemm := { name := dtype, m := ← n "m", n := ← n "n", k := ← n "k",
                                inBytes := ← n "in_bytes", outBytes := ← n "out_bytes", tensor, tensorField }
        pure (Specs.gemm p g)
      | "attention" => do
        let causal := (j.getObjValAs? Bool "causal").toOption.getD false
        let (tensorField, tensor) ← tensorOf p dtype
        let a : Specs.Attn := { name := dtype, heads := ← n "heads", seq := ← n "seq", dim := ← n "dim",
                                bytes := ← n "bytes", causal, tensor, tensorField }
        pure (Specs.attention p a)
      | "axpy" => do pure (Specs.axpy p (← n "n") (← n "bytes"))
      | o => throw s!"no bound for op {o}"
    let j := boundJson b {}
    return j.setObjVal! "work" Json.null
  (match out with | .ok j => j | .error e => Json.mkObj [("error", e)]).compress

end NV.Device.Bound
