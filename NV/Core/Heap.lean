import NV.Pow

/-!
# A binary min-heap

The engine's event queue: values ordered by a key, the least taken first; ties leave in insertion
order (the key includes a sequence number), so runs are deterministic.

The keys and sequence numbers are arrays of their own, beside the values: a comparison reads two
small naturals (unboxed) and touches no value, so sifting moves no reference counts.
-/

namespace NV.Core

structure Heap (α : Type) where
  keys : Array Nat := #[]
  seqs : Array Nat := #[]
  vals : Array α := #[]
  seq : Nat := 0
  deriving Inhabited

namespace Heap

variable {α : Type} [Inhabited α]

/-- Whether entry `i` leaves before entry `j`: the lesser key, on a tie the earlier push. -/
@[inline] private def less (ks ss : Array Nat) (i j : Nat) : Bool :=
  let a := ks[i]!
  let b := ks[j]!
  a < b || (a == b && ss[i]! < ss[j]!)

def size (h : Heap α) : Nat := h.vals.size
def isEmpty (h : Heap α) : Bool := h.vals.isEmpty

/-- The least key, if any. -/
def minKey? (h : Heap α) : Option Nat := h.keys[0]?

def push (h : Heap α) (key : Nat) (v : α) : Heap α := Id.run do
  -- Take the fields first, so `h` dies and the arrays are updated in place.
  let seq := h.seq
  let mut ks := h.keys.push key
  let mut ss := h.seqs.push seq
  let mut vs := h.vals.push v
  let mut i := vs.size - 1
  for _ in [0:vs.size] do
    if i == 0 then break
    let p := (i - 1) / 2
    if less ks ss i p then
      ks := ks.swapIfInBounds i p
      ss := ss.swapIfInBounds i p
      vs := vs.swapIfInBounds i p
      i := p
    else break
  return { keys := ks, seqs := ss, vals := vs, seq := seq + 1 }

/-- The least element; the heap must not be empty (`default` otherwise). -/
def min! (h : Heap α) : α := h.vals[0]!

/-- The least element removed: the last moved to the root and sifted down. Nothing allocated: the
caller reads the element first (`minKey?`, `min!`). -/
def dropMin (h : Heap α) : Heap α := Id.run do
  let seq := h.seq
  let ks := h.keys
  let ss := h.seqs
  let vs := h.vals
  if vs.isEmpty then return { keys := ks, seqs := ss, vals := vs, seq }
  let n := vs.size - 1
  let mut ks := (ks.swapIfInBounds 0 n).pop
  let mut ss := (ss.swapIfInBounds 0 n).pop
  let mut vs := (vs.swapIfInBounds 0 n).pop
  let mut i := 0
  for _ in [0:vs.size] do
    let l := 2 * i + 1
    let r := l + 1
    let mut m := i
    if l < vs.size && less ks ss l m then m := l
    if r < vs.size && less ks ss r m then m := r
    if m == i then break
    ks := ks.swapIfInBounds i m
    ss := ss.swapIfInBounds i m
    vs := vs.swapIfInBounds i m
    i := m
  return { keys := ks, seqs := ss, vals := vs, seq }

end Heap

end NV.Core
