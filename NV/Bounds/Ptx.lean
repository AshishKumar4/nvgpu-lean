import NV.Bounds.Bound
import NV.Bounds.Machine
import NV.PTX.Interp
import NV.PTX.LazyGlobal

/-!
# A PTX launch's capacity bound

The work one launch of a PTX kernel does, counted on the PTX interpreter (`NV.PTX.Interp`, the one
evaluator) as it runs the launch, and the cycles a part needs for it at its capacities alone
(`NV.Bounds.Machine`): `Bound.cycles_le` makes the bound hold for any run of `T` cycles that moves
the work through those resources (what `NV.Bounds.Machine` states of the engine).

The work is the launch's own, as the program does it: padded tiles' multiply-adds and every byte it
moves count. Per resource:

* `mem.l2SliceBytesPerCycle`: the distinct global bytes the launch reads, plus those it writes. The
  L1s start empty at a launch, so each byte read reaches some SM from an L2 slice at least once,
  and every global store passes its L2 slice (the L1 is write-through for global memory).
* `mem.l1BytesPerCycle`: the shared-memory bytes the threads and the asynchronous agents move.

Per-SM resources count only the SMs the launch's CTAs can occupy (`Resource.onSms`).
* `tma.issueBytesPerSec`: the bytes tensor copies move.
* `tensor.fmaPerCycle16` / `8` / `TF32`: the tensor cores' multiply-adds per input width, at the
  rate of every unit that forms them (`Part.macs`). Inputs narrower than 8 bits have no rate fact
  and give no term.

DRAM is not a term: what a launch reads from DRAM depends on what the L2 holds from the launches
before it. `Work.dramCandidates` (distinct bytes read before the launch writes them) is what a
plan's bound counts once over all its launches (`planBound`).
-/

namespace NV.Bounds

open NV NV.Core NV.PTX NV.PTX.Sem

/-- What a launch did. -/
structure Work where
  /-- Distinct global bytes read, and written. -/
  readBytes : Nat := 0
  writeBytes : Nat := 0
  /-- Distinct global bytes read before the launch wrote them: what may come from DRAM. -/
  dramCandidates : Nat := 0
  sharedBytes : Nat := 0
  tmaBytes : Nat := 0
  /-- Multiply-adds per input element width in bits. -/
  macs : List (Nat × Nat) := []
  deriving Repr, Inhabited

/-- Counting state: the global bytes read and written so far. -/
structure Count where
  work : Work := {}
  /-- `mma.sync` multiply-adds per input width, 32 times over (each lane counts its warp's). -/
  mmaSync : Std.HashMap Nat Nat := {}
  read : Std.HashSet UInt64 := {}
  written : Std.HashSet UInt64 := {}
  /-- The bytes read before the launch wrote them. -/
  cand : Std.HashSet UInt64 := {}

def Count.add (c : Count) (e : Performed) : Count := Id.run do
  let mut c := c
  let r := e.req
  match e.space with
  | 0 =>
    let reads := match r.op with | .ld | .atom .. => true | _ => false
    let writes := match r.op with | .st | .atom .. | .red .. => true | _ => false
    for i in [0:r.bytes] do
      let b := e.addr + i.toUInt64
      if reads && !c.read.contains b then
        let fresh := if c.written.contains b then 0 else 1
        let w := { c.work with readBytes := c.work.readBytes + 1, dramCandidates := c.work.dramCandidates + fresh }
        let cand := if fresh == 1 then c.cand.insert b else c.cand
        c := { c with read := c.read.insert b, work := w, cand }
      if writes && !c.written.contains b then
        let w := { c.work with writeBytes := c.work.writeBytes + 1 }
        c := { c with written := c.written.insert b, work := w }
    if e.tensorCopy then
      let w := { c.work with tmaBytes := c.work.tmaBytes + r.bytes }
      c := { c with work := w }
  | 1 =>
    let w := { c.work with sharedBytes := c.work.sharedBytes + r.bytes }
    c := { c with work := w }
  | _ => pure ()
  return c

/-- Bits of an `mma.sync` input type with a tensor rate fact. -/
def tyBits : Ty → Option Nat
  | .f16 | .bf16 => some 16
  | .tf32 => some 32
  | .e4m3 | .e5m2 | .s8 | .u8 => some 8
  | _ => none

/-- Thread `t`'s guard holds for `pi`. -/
def guardHolds (t : Thread) (pi : PInstr) : Bool :=
  match pi.guard with
  | none => true
  | some (neg, r) => (t.slot r.slot &&& 1 == 1) != neg

/-- Run a launch, counting its work, and its global memory after it; an error if the run fails. -/
def launchCount (prog : Prog) (l : NV.PTX.Launch) (fuel : Nat := 100_000_000) (lz : NV.PTX.LazyGlobal := {}) :
    Except String (Count × Store × NV.PTX.LazyGlobal) := do
  let m ← Machine.init prog l
  let mut m := { m with logging := true }
  let mut lz := lz
  let mut c : Count := {}
  let mut cur := 0
  for _ in [0:fuel] do
    m ← m.release
    let rs := m.runnable
    match rs.find? (· ≥ cur) <|> rs.head? with
    | none =>
      if (List.range m.threads.size).all (m.waits[·]! matches .exited) then
        let all := c.mmaSync.fold (fun acc bits n => acc.insert bits (acc.getD bits 0 + n / 32)) m.macs
        return ({ c with work := { c.work with macs := all.toList } }, m.global, lz)
      throw s!"deadlock: {String.intercalate "; " (m.stuck.take 4)}"
    | some k =>
      let g := m.together k
      let msk := g.foldl (fun a j => a ||| ((1 : UInt32) <<< (m.lane j).toUInt32)) 0
      for j in g do
        -- `mma.sync`: each of the warp's 32 lanes forms a 32nd of its multiply-adds.
        if let some pi := m.threads[j]!.current? m.env then
          if pi.i.op == .mma && guardHolds m.threads[j]! pi then
            if let some (a, b, k') := pi.i.shape? then
              if let some bits := pi.i.types[1]?.bind tyBits then
                c := { c with mmaSync := c.mmaSync.insert bits (c.mmaSync.getD bits 0 + a * b * k') }
        let (m', _, lz') ← lz.stepThread m j msk
        lz := lz'
        c := m'.log.foldl Count.add c
        m := { m' with log := #[] }
      cur := (g.foldl max k) + 1
  throw s!"no completion within {fuel} steps"

/-- A launch's work. -/
def launchWork (prog : Prog) (l : NV.PTX.Launch) (fuel : Nat := 100_000_000) (lz : NV.PTX.LazyGlobal := {}) :
    Except String Work :=
  (launchCount prog l fuel lz).map (·.1.work)

/-- The tensor rate fact for inputs of `bits` bits, if the part has one. -/
def tensorFact (p : Params) (bits : Nat) : Option (String × String × Fact Nat) :=
  match bits with
  | 16 => some ("16-bit inputs", "fmaPerCycle16", p.tensor.fmaPerCycle16)
  | 32 => some ("TF32 inputs", "fmaPerCycleTF32", p.tensor.fmaPerCycleTF32)
  | 8 => some ("8-bit inputs", "fmaPerCycle8", p.tensor.fmaPerCycle8)
  -- At K of 96 where faster: a bound for either shape.
  | 4 => some (if p.tensor.fmaPerCycle4K96.value > p.tensor.fmaPerCycle4.value
      then ("FP4 inputs two to a byte", "fmaPerCycle4K96", p.tensor.fmaPerCycle4K96)
      else ("FP4 inputs two to a byte", "fmaPerCycle4", p.tensor.fmaPerCycle4))
  | _ => none

/-- A per-SM resource limited to the `n` SMs a launch of `n` CTAs can occupy: each CTA runs on one SM, so its
work goes through that SM's copy. -/
def Resource.onSms (r : Resource) (n : Nat) : Resource :=
  { r with capacity := { r.capacity with instances := min r.capacity.instances (max n 1) } }

/-- A term's stable id: its `key`, else its first fact's name. -/
def Term.id (t : Term) : String :=
  if t.key.isEmpty then (t.facts.head?.map (·.name)).getD t.resource else t.key

/-- The bound of one launch with work `w` on part `p`. -/
def launchBound (p : Params) (name : String) (w : Work) (ctas : Nat) : Bound :=
  let scope := "this launch, as the program does it"
  let macTerms := w.macs.filterMap fun (bits, n) => (tensorFact p bits).map fun (nm, field, f) =>
    ((Part.macs p nm f field).onSms ctas).term n scope s!"the launch's tensor-core operations form {n} multiply-adds of {bits}-bit inputs"
  let tmaTerms := if w.tmaBytes == 0 then [] else
    [((Part.tma p).onSms ctas).term w.tmaBytes scope "every byte a tensor copy moves is issued by its SM's TMA unit"]
  { spec := name
    gpu := p.name
    terms := [
      (Part.l2 p).term (w.readBytes + w.writeBytes) scope
        "the L1s start empty at a launch, so each distinct byte read leaves an L2 slice at least once; \
        each distinct byte written passes its L2 slice (the L1 is write-through for global memory)",
      ((Part.l1 p).onSms ctas).term w.sharedBytes scope "every shared-memory byte moved passes its SM's data stage"
    ] ++ tmaTerms ++ macTerms }

/-! ## A plan: launches one after another -/

/-- The DRAM term of a plan whose launches read `bytes` distinct global bytes before any of them wrote them:
the L2 starts empty at the plan, so each such byte comes from DRAM at least once. -/
def planDram (p : Params) (bytes : Nat) : Term :=
  (Part.dram p).term bytes "the plan, its launches one after another, fresh machine"
    "an empty L2 at the plan's start sends each byte's first read, before any launch wrote it, to DRAM"

/-- A plan's bound: its launches run one after another, each at least its own bound, and the plan's DRAM
traffic at least `planDram`. -/
def planCycles (launches : List Bound) (dram : Term) : Nat :=
  max (launches.map Bound.cycles).sum dram.demand.cycles

/-- **No run of the plan beats its bound**: launches that run one after another in `T i` cycles each, each
doing what its terms ask, and doing the plan's DRAM traffic over their sum, take at least `planCycles`. -/
theorem planCycles_le (launches : List Bound) (dram : Term) (T : Nat → Nat)
    (h : ∀ i (hi : i < launches.length), ∀ t ∈ launches[i].terms, t.demand.Met (T i))
    (hd : dram.demand.Met ((List.range launches.length).map T).sum) :
    planCycles launches dram ≤ ((List.range launches.length).map T).sum := by
  refine Nat.max_le.2 ⟨?_, Demand.cycles_le hd⟩
  clear hd
  induction launches generalizing T with
  | nil => simp
  | cons b bs ih =>
    have h0 := Bound.cycles_le b (h 0 (by simp))
    have hs := ih (fun i => T (i + 1)) (fun i hi t ht => h (i + 1) (by simp; omega) t ht)
    rw [List.length_cons, List.range_succ_eq_map, List.map_cons, List.map_cons, List.sum_cons, List.sum_cons,
      List.map_map]
    have e : (T ∘ Nat.succ) = fun i => T (i + 1) := rfl
    rw [e]
    omega

end NV.Bounds
