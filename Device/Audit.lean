import NV.Audit.Run
import NV.Async.TensorMap
import Lean.Data.Json

/-!
# The audit's C ABI

`nvgpu_ptx_audit(ptx, entry, launch)`: one launch of a PTX kernel audited (`NV.Audit.run`), the launch as
JSON in the form an emitter's audit records it (Rime's `RIME_AUDIT_DUMP` launch records):

* `grid`, `block`, `cluster`: three numbers each; `smem_bytes`: dynamic shared memory;
* `buffers`: each `{address, bytes, words, ...}`, `words` its contents as 32-bit words when they are known
  (integer operands), `null` when they are tensor data;
* `params`: each `[name, value]`, the value `{"word": n}`, `{"buffer": i, "offset": o}` (buffer `i`'s
  address plus `o`), or `{"tensor_map": {rows, row_bytes, swizzle}}` (a copy's box: `rows` lines of
  `row_bytes` bytes, swizzled within `swizzle` bytes).

Buffers are placed one after another, each at its recorded address's offset within a 4 KB page, so what an
address's alignment decides is as recorded. A tensor map is given a global tensor exactly its box, as tensor
data: every copy moves a whole box (bytes outside the tensor are filled), so what reaches shared memory, and
the bytes its barrier counts, are the box's.

The verdict: `{"ok": true|false, "why": "...", "steps": n}`.
-/

namespace NV.Device.Audit

open Lean NV NV.PTX

def base : UInt64 := 0x10000

def dims (j : Json) : Except String (Nat × Nat × Nat) := do
  let a ← j.getArr?
  let n (i : Nat) : Except String Nat := (a[i]?.getD (Json.num 1)).getNat?
  return (← n 0, ← n 1, ← n 2)

/-- The rank of the kernel's tensor copies (`cp.async.bulk.tensor.<r>d`), 2 when it has none. -/
def copyRank (ptx : String) : Nat :=
  let parts := ptx.splitOn "cp.async.bulk.tensor."
  ((parts.drop 1).findSome? fun p => (p.take 1).toNat?).getD 2

/-- A tensor map whose tensor is its box: `rows` lines of `rowBytes` bytes at `at`, as elements of the widest
type that leaves at most 256 per line. -/
def boxMap (rank : Nat) (at_ : UInt64) (rows rowBytes swizzle : Nat) : Async.TensorMap :=
  let (dtype, eb) : Async.TmDType × Nat :=
    if rowBytes ≤ 256 then (.u8, 1) else if rowBytes ≤ 512 then (.u16, 2) else if rowBytes ≤ 1024 then (.u32, 4) else (.u64, 8)
  let inner := rowBytes / eb
  let stride := (rowBytes + 15) / 16 * 16
  let swz : Async.Swizzle := match swizzle with | 32 => .b32 | 64 => .b64 | 128 => .b128 | _ => .none
  let d (i : Nat) := if i == 0 then inner else if i == 1 then rows else 1
  { dtype, rank, globalAddress := at_, swizzle := swz,
    globalDim := Vector.ofFn fun i => d i.val,
    globalStrides := Vector.ofFn fun i => stride * (List.range (i.val + 1)).foldl (fun a k => a * d (k + 1)) 1,
    boxDim := Vector.ofFn fun i => d i.val,
    elementStrides := Vector.replicate 5 1 }

def le8 (v : UInt64) : List UInt8 := (List.range 8).map fun j => (v >>> (8 * j).toUInt64).toUInt8

def input (ptx entry : String) (j : Json) : Except String (NV.PTX.Sem.Prog × NV.Audit.Input) := do
  let m ← NV.PTX.read ptx
  let prog ← NV.PTX.Sem.Prog.ofModule m
  let grid ← dims (← j.getObjVal? "grid")
  let block ← dims (← j.getObjVal? "block")
  let cluster ← dims (← j.getObjVal? "cluster")
  let dynShared := ((j.getObjValAs? Nat "smem_bytes").toOption).getD 0
  let bufs ← (← j.getObjVal? "buffers").getArr?
  -- Buffers placed one after another, each at its recorded address's offset within a page.
  let mut at_ := base
  let mut addrs : Array UInt64 := #[]
  let mut tensor : Array (UInt64 × UInt64) := #[]
  let mut contents : Array (UInt64 × Array UInt32) := #[]
  for b in bufs do
    let rec_ ← b.getObjValAs? Nat "address"
    let bytes ← b.getObjValAs? Nat "bytes"
    let a := at_ + (rec_ % 4096).toUInt64
    addrs := addrs.push a
    match b.getObjVal? "words" with
    | .ok (.arr ws) => contents := contents.push (a, ← ws.mapM fun w => do pure (← w.getNat?).toUInt32)
    | _ => tensor := tensor.push (a, a + bytes.toUInt64)
    at_ := (a + bytes.toUInt64 + 4095) / 4096 * 4096
  -- Parameters; a tensor map's tensor after the buffers.
  let rank := copyRank ptx
  let mut vals : List (List UInt8) := []
  for p in ← (← j.getObjVal? "params").getArr? do
    let v ← (← p.getArrVal? 1).getObj?
    if let some w := v.get? "word" then
      vals := vals ++ [le8 (← w.getNat?).toUInt64]
    else if let some i := v.get? "buffer" then
      let i ← i.getNat?
      let some a := addrs[i]? | throw s!"parameter names buffer {i} of {addrs.size}"
      let off ← ((v.get? "offset").getD (Json.num 0)).getNat?
      -- The recorded address is the buffer's start (its `first` byte); the parameter its address plus `offset`.
      vals := vals ++ [le8 (a + off.toUInt64)]
    else if let some t := v.get? "tensor_map" then
      let rows ← t.getObjValAs? Nat "rows"
      let rowBytes ← t.getObjValAs? Nat "row_bytes"
      let swizzle ← t.getObjValAs? Nat "swizzle"
      let a := at_
      let tm := boxMap rank a rows rowBytes swizzle
      if let some why := tm.invalid? then throw s!"tensor map {rows}x{rowBytes} B: {why}"
      tensor := tensor.push (a, a + ((rowBytes + 15) / 16 * 16 * rows).toUInt64)
      at_ := (a + ((rowBytes + 15) / 16 * 16 * rows).toUInt64 + 4095) / 4096 * 4096
      vals := vals ++ [(Async.TensorMap.encode tm).toList]
    else throw s!"parameter value {v.toList.map (·.1)}"
  let size := (at_ - base).toNat + 4096
  let global := contents.foldl (fun g (a, ws) => g.write a (4 * ws.size) ws 0) (Store.empty base size)
  let params ← NV.PTX.paramBytes m entry vals
  return (prog, { launch := { entry, grid, block, cluster, params, global, dynShared }, tensor })

/-- Audit one launch; the verdict as JSON. -/
@[export nvgpu_ptx_audit]
def ptxAudit (ptx entry launch : String) : String :=
  let verdict : NV.Audit.Verdict := match Json.parse launch >>= input ptx entry with
    | .error e => { ok := false, why := s!"the launch: {e}" }
    | .ok (prog, inp) => NV.Audit.run prog inp
  (Json.mkObj [("ok", verdict.ok), ("why", verdict.why), ("steps", verdict.steps)]).compress

end NV.Device.Audit
