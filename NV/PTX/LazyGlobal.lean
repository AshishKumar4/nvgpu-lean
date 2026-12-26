import NV.PTX.Interp

/-!
# Global memory known by pattern, laid out as it is touched

A launch an emitter records may name integer buffers by pattern: `count` words, word `i` a function of `i`
(a gather map of 2³⁰ indices, say). Laid out whole they would cost their size even where a run reads a few of
them. Here they stay functions until a step touches one of their pages: the step is taken, the global pages its
log names (`Machine.logging`) that pattern memory covers and that are not yet laid out are written, and the step
is taken again from the machine before it, so what it reads, and what it writes after, are the words' (a page is
laid out before any write to it). The page is the store's (`Store.pageSize`).
-/

namespace NV.PTX

/-- Known words: `count` of them, word `i` the low 32 bits of `get i`, each `stride` bytes apart (4 or 8: an
8-byte word's high half zero). -/
structure Words where
  count : Nat
  stride : Nat := 4
  get : Nat → UInt32

/-- Pattern memory: regions of global memory, each words from an address, and the store's pages laid out. -/
structure LazyGlobal where
  regions : Array (UInt64 × Words) := #[]
  laid : Std.HashSet Nat := {}

namespace LazyGlobal

/-- Whether a region covers store page `i` of `g`. -/
def covers (lz : LazyGlobal) (g : Store) (i : Nat) : Bool :=
  lz.regions.any fun (a, w) =>
    let off := (a - g.base).toNat
    w.count > 0 && off / pageSize ≤ i && i ≤ (off + w.stride * w.count - 1) / pageSize

/-- Store page `i` of `g` with the regions' nonzero words over it written (a zero word is the store's own). -/
def layPage (lz : LazyGlobal) (g : Store) (i : Nat) : Store := Id.run do
  let (lo, hi) := (i * pageSize, (i + 1) * pageSize)
  let mut g := g
  for (a, w) in lz.regions do
    let off := (a - g.base).toNat
    let first := if lo ≤ off then 0 else (lo - off + w.stride - 1) / w.stride
    let last := if hi ≤ off then 0 else min w.count ((hi - off + w.stride - 1) / w.stride)
    for k in [first:last] do
      let v := w.get k
      if v != 0 then g := g.writeWord (off + w.stride * k) v
  return g

/-- The global pages a step's log touched that pattern memory covers and are not laid out. -/
def missing (lz : LazyGlobal) (m : Machine) : Array Nat := Id.run do
  let mut out : Array Nat := #[]
  for e in m.log do
    if e.space != 0 || e.addr < m.global.base then continue
    let off := (e.addr - m.global.base).toNat
    for i in [off / pageSize:(off + max e.req.bytes 1 - 1) / pageSize + 1] do
      if !lz.laid.contains i && !out.contains i && lz.covers m.global i then out := out.push i
  return out

/-- Every page the regions cover laid out (for a runner that does not lay them as it goes). -/
def layAll (lz : LazyGlobal) (g : Store) : Store := Id.run do
  let mut pages : Std.HashSet Nat := {}
  for (a, w) in lz.regions do
    if w.count == 0 then continue
    let off := (a - g.base).toNat
    for i in [off / pageSize:(off + w.stride * w.count - 1) / pageSize + 1] do pages := pages.insert i
  return pages.fold lz.layPage g

/-- The first `k` words. -/
def _root_.NV.PTX.Words.take (w : Words) (k : Nat) : Array UInt32 := (Array.range (min k w.count)).map w.get

/-- Thread `k`'s step (`Machine.stepThread`), the pattern pages it touches laid out first. Each retry lays out at
least one page more, so the pages bound the retries; the bound on them only guards a defect. -/
def stepThread (lz : LazyGlobal) (m : Machine) (k : Nat) (group : UInt32 := 0) :
    Except String (Machine × Bool × LazyGlobal) := do
  if lz.regions.isEmpty then
    let (m', b) ← m.stepThread k group
    return (m', b, lz)
  let mut lz := lz
  let mut m := m
  for _ in [0:1000000000] do
    let (m', b) ← m.stepThread k group
    let new := lz.missing m'
    if new.isEmpty then return (m', b, lz)
    m := { m with global := new.foldl lz.layPage m.global }
    lz := { lz with laid := new.foldl (·.insert ·) lz.laid }
  throw "pattern memory: a step kept touching pages not laid out"

end LazyGlobal

end NV.PTX
