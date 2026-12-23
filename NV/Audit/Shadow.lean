import NV.Audit.Clock
import NV.Audit.Taint

/-!
# Who touched each word

Per byte of global, shared and tensor memory (kept by 4-byte word), the last write's `Stamp` and the reads
since it, one per warp: accesses to different bytes of one word do not conflict. An access races with an earlier conflicting one (a
write with anything, a read with a write) that its warp has not observed (`View.observes`), whatever order
the run took; atomics conflict with nothing but plain accesses.
-/

namespace NV.Audit

/-- What a word saw since its last write. -/
structure Cell where
  write : Option Stamp := none
  /-- The last write was an atomic (atomics do not race with each other). -/
  atomic : Bool := false
  /-- Per warp, its latest read since the last write. -/
  reads : Array Stamp := #[]
  deriving Inhabited

/-- A race: the earlier access, the later one, and the word. -/
structure Race where
  word : Byte
  earlier : Stamp
  earlierWrite : Bool
  later : Stamp
  laterWrite : Bool
  deriving Inhabited, Repr

/-- The words touched so far: per word, its four bytes' cells. -/
abbrev Shadow := Std.HashMap Byte (Array Cell)

namespace Shadow

/-- An access to byte `b` of a word by a warp whose views are `v`, as `s`: a write or a read, atomic or not. The
race it finds, if any, and the byte's record after it. -/
def Cell.access (c : Cell) (wd : Byte) (v : View) (s : Stamp) (write atomic : Bool) : Option Race × Cell :=
  let seen (e : Stamp) := e.warp == s.warp || v.observes e s.async
  -- Against the last write: unless both are atomics.
  let wRace := c.write.bind fun e =>
    if seen e || (atomic && c.atomic) then none
    else some { word := wd, earlier := e, earlierWrite := true, later := s, laterWrite := write : Race }
  -- A write against the reads since.
  let rRace := if !write then none else c.reads.findSome? fun e =>
    if seen e then none else some { word := wd, earlier := e, earlierWrite := false, later := s, laterWrite := true : Race }
  let race := wRace <|> rRace
  let c := if write then { write := some s, atomic, reads := #[] }
    else { c with reads := (c.reads.filter (·.warp != s.warp)).push s }
  (race, c)

/-- An access to the bytes `lo ≤ i < hi` of word `wd` (its address a multiple of 4); the first race it finds. -/
def access (sh : Shadow) (wd : Byte) (lo hi : Nat) (v : View) (s : Stamp) (write atomic : Bool) :
    Option Race × Shadow := Id.run do
  let mut cells := sh.getD wd (Array.replicate 4 {})
  let mut race := none
  for i in [lo:hi] do
    let (r, c) := Shadow.Cell.access cells[i]! wd v s write atomic
    cells := cells.set! i c
    race := race <|> r
  return (race, sh.insert wd cells)

end Shadow
end NV.Audit
