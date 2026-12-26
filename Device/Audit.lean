import NV.Audit.Run
import NV.Async.TensorMap
import Lean.Data.Json

/-!
# The audit's C ABI

`nvgpu_ptx_audit(ptx, entry, launch)`: one launch of a PTX kernel audited (`NV.Audit.run`), the launch as
JSON in the form an emitter's audit records it (Rime's `RIME_AUDIT_DUMP` launch records):

* `grid`, `block`, `cluster`: three numbers each; `smem_bytes`: dynamic shared memory;
* `buffers`: each `{address, bytes, words, ...}`, `words` its contents as 32-bit words when they are known
  (integer operands), `null` when they are tensor data: an array of the words, or one pattern
  `{count, pattern, ...}` (`wordsOf`);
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
    globalStrides := Vector.ofFn fun i => stride * (List.range i.val).foldl (fun a k => a * d (k + 1)) 1,
    boxDim := Vector.ofFn fun i => d i.val,
    elementStrides := Vector.replicate 5 1 }

def le8 (v : UInt64) : List UInt8 := (List.range 8).map fun j => (v >>> (8 * j).toUInt64).toUInt8

/-- A buffer's known words, made on demand: `count` of them, word `i` the low 32 bits of `get i`, each `stride`
bytes apart (4 or 8: an 8-byte word's high half zero). -/
structure Words where
  count : Nat
  stride : Nat := 4
  get : Nat → UInt32

/-- Global memory as laid out so far: where it ends, the buffers' addresses, the tensor-data ranges, and the known
contents. -/
structure Placed where
  at_ : UInt64 := base
  addrs : Array UInt64 := #[]
  tensor : Array (UInt64 × UInt64) := #[]
  contents : Array (UInt64 × Words) := #[]

/-- The most bytes of known words an audit lays out: its memory holds them, page by page. -/
def wordsBytesMax : Nat := 1 <<< 32

/-- A buffer's known words from its record: `words` an array of them, or `{count, pattern, ...}` making word
`i < count`: `split`, `⌊i · end / max 1 (count - 1)⌋`; `constant`, `value`; `index`, `i`; `reversed`,
`count - 1 - i`; `alternating`, `i % 2`; `word_bytes` (4 by default) their stride. `none`: tensor data (`null`).
Nothing is generated here: the pattern is a function of the index. -/
def wordsOf (b : Json) : Except String (Option Words) := do
  let stride := ((b.getObjValAs? Nat "word_bytes").toOption).getD 4
  unless stride == 4 || stride == 8 do throw s!"words: word_bytes {stride}, neither 4 nor 8"
  match (b.getObjVal? "words").toOption.getD .null with
  | .null => return none
  | .arr ws =>
    let ws ← ws.mapM fun w => do pure (← w.getNat?).toUInt32
    return some { count := ws.size, stride, get := fun i => ws[i]! }
  | j@(.obj _) =>
    let n ← j.getObjValAs? Nat "count"
    let f : Nat → Nat ← match ← j.getObjValAs? String "pattern" with
      | "split" => do let e ← j.getObjValAs? Nat "end"; pure fun i => i * e / max 1 (n - 1)
      | "constant" => do let v ← j.getObjValAs? Nat "value"; pure fun _ => v
      | "index" => pure id
      | "reversed" => pure fun i => n - 1 - i
      | "alternating" => pure (· % 2)
      | p => throw s!"words: pattern {p} unknown"
    return some { count := n, stride, get := fun i => (f i).toUInt32 }
  | _ => throw "words: neither an array, a pattern nor null"

/-- The first `k` words, for checking a record's reading. -/
def Words.take (w : Words) (k : Nat) : Array UInt32 := (Array.range (min k w.count)).map w.get

private def pat (fs : List (String × Json)) : Json := Json.mkObj [("words", Json.mkObj fs)]
#guard ((wordsOf (pat [("count", Json.num 8), ("pattern", Json.str "split"), ("end", Json.num 100)])).toOption.join.map
  (·.take 8)) == some #[0, 14, 28, 42, 57, 71, 85, 100]
#guard ((wordsOf (pat [("count", Json.num 3), ("pattern", Json.str "constant"), ("value", Json.num 7)])).toOption.join.map
  (·.take 3)) == some #[7, 7, 7]
#guard ((wordsOf (pat [("count", Json.num 3), ("pattern", Json.str "reversed")])).toOption.join.map (·.take 3)) ==
  some #[2, 1, 0]
#guard ((wordsOf (pat [("count", Json.num 4), ("pattern", Json.str "alternating")])).toOption.join.map (·.take 4)) ==
  some #[0, 1, 0, 1]
#guard ((wordsOf (pat [("count", Json.num 1), ("pattern", Json.str "split"), ("end", Json.num 9)])).toOption.join.map
  (·.take 1)) == some #[0]
-- A count past 2³² costs nothing to read: its words are made only as asked for.
#guard ((wordsOf (pat [("count", Json.num (1 <<< 40)), ("pattern", Json.str "reversed")])).toOption.join.map
  (·.take 2)) == some #[0xffffffff, 0xfffffffe]
#guard ((wordsOf (Json.mkObj [("words", Json.arr #[Json.num 1, Json.num 2])])).toOption.join.map (·.take 2)) ==
  some #[1, 2]
#guard ((wordsOf (Json.mkObj [("words", .null)])).toOption.join.map (·.count)) == none

/-- Place buffers one after another, each at its recorded address's offset within a page. -/
def place (bufs : Array Json) : Except String Placed := do
  let mut pl : Placed := {}
  for b in bufs do
    let rec_ ← b.getObjValAs? Nat "address"
    let bytes ← b.getObjValAs? Nat "bytes"
    let a := pl.at_ + (rec_ % 4096).toUInt64
    pl := { pl with addrs := pl.addrs.push a }
    match ← wordsOf b with
    | some ws =>
      -- Laid out in the audit's memory, so at most `wordsBytesMax` bytes of them.
      unless ws.count * ws.stride ≤ wordsBytesMax do
        throw s!"words: {ws.count} words of {ws.stride} bytes, past the {wordsBytesMax} bytes an audit lays out"
      pl := { pl with contents := pl.contents.push (a, ws) }
    | none => pl := { pl with tensor := pl.tensor.push (a, a + bytes.toUInt64) }
    pl := { pl with at_ := (a + bytes.toUInt64 + 4095) / 4096 * 4096 }
  return pl

/-- Global memory holding what `pl` placed. -/
def Placed.global (pl : Placed) : Store := Id.run do
  let mut g := Store.empty base ((pl.at_ - base).toNat + 4096)
  for (a, ws) in pl.contents do
    let off := (a - base).toNat
    for i in [0:ws.count] do
      let v := ws.get i
      -- A zero word is the store's own.
      if v != 0 then g := g.writeWord (off + ws.stride * i) v
  return g

/-- A launch of `entry` over the buffers `pl` placed (its global memory left empty), and `pl` with its tensor maps'
tensors placed after. -/
def launchOf (ptx entry : String) (j : Json) (pl : Placed) : Except String (NV.PTX.Sem.Prog × NV.PTX.Launch × Placed) := do
  let m ← NV.PTX.read ptx
  let prog ← NV.PTX.Sem.Prog.ofModule m
  let grid ← dims (← j.getObjVal? "grid")
  let block ← dims (← j.getObjVal? "block")
  let cluster ← dims (← j.getObjVal? "cluster")
  let dynShared := ((j.getObjValAs? Nat "smem_bytes").toOption).getD 0
  let rank := copyRank ptx
  let mut pl := pl
  let mut vals : List (List UInt8) := []
  for p in ← (← j.getObjVal? "params").getArr? do
    let v ← (← p.getArrVal? 1).getObj?
    if let some w := v.get? "word" then
      vals := vals ++ [le8 (← w.getNat?).toUInt64]
    else if let some i := v.get? "buffer" then
      let i ← i.getNat?
      let some a := pl.addrs[i]? | throw s!"parameter names buffer {i} of {pl.addrs.size}"
      let off ← ((v.get? "offset").getD (Json.num 0)).getNat?
      -- The recorded address is the buffer's start (its `first` byte); the parameter its address plus `offset`.
      vals := vals ++ [le8 (a + off.toUInt64)]
    else if let some t := v.get? "tensor_map" then
      let rows ← t.getObjValAs? Nat "rows"
      let rowBytes ← t.getObjValAs? Nat "row_bytes"
      let swizzle ← t.getObjValAs? Nat "swizzle"
      let a := pl.at_
      let tm := boxMap rank a rows rowBytes swizzle
      if let some why := tm.invalid? then throw s!"tensor map {rows}x{rowBytes} B: {why}"
      let size := ((rowBytes + 15) / 16 * 16 * rows).toUInt64
      pl := { pl with tensor := pl.tensor.push (a, a + size), at_ := (a + size + 4095) / 4096 * 4096 }
      vals := vals ++ [(Async.TensorMap.encode tm).toList]
    else throw s!"parameter value {v.toList.map (·.1)}"
  let params ← NV.PTX.paramBytes m entry vals
  return (prog, { entry, grid, block, cluster, params, global := default, dynShared }, pl)

def input (ptx entry : String) (j : Json) : Except String (NV.PTX.Sem.Prog × NV.Audit.Input) := do
  let pl ← place (← (← j.getObjVal? "buffers").getArr?)
  let (prog, l, pl) ← launchOf ptx entry j pl
  return (prog, { launch := { l with global := pl.global }, tensor := pl.tensor })

/-- Audit one launch; the verdict as JSON. -/
@[export nvgpu_ptx_audit]
def ptxAudit (ptx entry launch : String) : String :=
  let verdict : NV.Audit.Verdict := match Json.parse launch >>= input ptx entry with
    | .error e => { ok := false, why := s!"the launch: {e}" }
    | .ok (prog, inp) => NV.Audit.run prog inp
  (Json.mkObj [("ok", verdict.ok), ("why", verdict.why), ("steps", verdict.steps)]).compress

end NV.Device.Audit
