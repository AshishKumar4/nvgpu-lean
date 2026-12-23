import NV.Audit.Clock
import NV.Audit.Taint

/-!
# Who touched each word

Per 4-byte word of shared memory and tensor memory (and of the global bytes a launch writes), the last
write's `Stamp` and the reads since it, one per warp. An access races with an earlier conflicting one (a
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

/-- The words touched so far. -/
abbrev Shadow := Std.HashMap Byte Cell

namespace Shadow

/-- An access to word `wd` by a warp whose views are `v`, as `s`: a write or a read, atomic or not. The race it
finds, if any, and the word's record after it. -/
def access (sh : Shadow) (wd : Byte) (v : View) (s : Stamp) (write atomic : Bool) :
    Option Race × Shadow :=
  let c := sh.getD wd {}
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
  (race, sh.insert wd c)

end Shadow
end NV.Audit
