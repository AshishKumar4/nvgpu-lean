import NV.Bounds.Ptx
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

or `{"error": why}`. A term's `id` is its first fact's name (`mem.l2SliceBytesPerCycle`,
`mem.l1BytesPerCycle`, `tma.issueBytesPerSec`, `tensor.fmaPerCycle (16-bit inputs)`, ...), stable across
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
    let w ← launchWork prog inp.launch
    let (gx, gy, gz) := inp.launch.grid
    return boundJson (launchBound p entry w (gx * gy * gz)) w
  (match out with | .ok j => j | .error e => Json.mkObj [("error", e)]).compress

end NV.Device.Bound
