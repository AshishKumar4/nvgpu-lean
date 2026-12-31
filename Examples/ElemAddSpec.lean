import Examples.ElemAddData
import NV.Formal.DrfRefine
import NV.PTX.Sem.Words

/-!
# Rime's elementwise f32 Add: the launches and what they store

The PTX and the cubin of `tests/formal/elemadd` launched on global memory `g` (`ptxL`, `sassL`),
their programs (`ptxP`, `sassQ`), and the words each stores to `out0` (`wP`, `wQ`) as functions of
the input words (`gword`): what `Examples.ElemAdd` checks the launches against.
-/

namespace NV.Formal.ElemAdd

open NV NV.Formal NV.PTX.Sem

/-- in0, in1, out0 at 0x100000, 0x101000, 0x102000: little-endian `u64`s. -/
def paramBytes : ByteArray :=
  ⟨#[0, 0, 0x10, 0, 0, 0, 0, 0, 0, 0x10, 0x10, 0, 0, 0, 0, 0, 0, 0x20, 0x10, 0, 0, 0, 0, 0]⟩

def ptxL (g : Store) : NV.PTX.Launch :=
  { entry := "rime_loops_c528c870f7518994", grid := (1, 1, 1), block := (256, 1, 1),
    params := paramBytes, global := g }

def sassL (g : Store) : NV.Core.Launch :=
  { kernel, grid := (1, 1, 1), block := (256, 1, 1), params := paramBytes, global := g }

/-- The PTX launch's program. -/
def ptxP (g : Store) : Program NV.PTX.Sem.Thread :=
  match ptxProgram prog (ptxL g) with
  | .ok P => P
  | .error _ => { step := fun _ => .exit, mem := fun _ => 0, agents := [] }

def sassQ (g : Store) : Program SassWarp := sassProgram (sassL g)

/-- out0's 1024 bytes. -/
def WO (l : Loc) : Bool := l.space == .global && decide (0x102000 ≤ l.addr) && decide (l.addr < 0x102400)

def evsP (g : Store) : List Ev := (ptxP g).events (exitRuns ((ptxP g).canonRuns 40))
def evsQ (g : Store) : List Ev := (sassQ g).events (exitRuns ((sassQ g).canonRuns 40))

/-- The word at global address `a`. -/
def gword (g : Store) (a : Nat) : UInt32 :=
  (NV.toWords (initBytes (fun l => storeByte g l.addr) (⟨.global, 0, a⟩, 4))).getD 0 0

/-- What the PTX stores for element `t`: `in0[t] + in1[t]` through its registers. -/
def wP (g : Store) (t : Nat) : UInt32 :=
  (packWords 4 #[mask 32 (extendTo .f32 .b32 (Float.pack 32 [NV.Num.add .f32 .rn false
    (Float.lane 32 0 (mask 32 (extendTo .b32 .b32 (fromWords #[gword g (0x100000 + 4 * t)] 4 0))))
    (Float.lane 32 0 (mask 32 (extendTo .b32 .b32 (fromWords #[gword g (0x101000 + 4 * t)] 4 0))))]))]).getD 0 0

/-- What the SASS stores for element `t`: `FADD R9, R2, R5`, `in1[t] + in0[t]`. -/
def wQ (g : Store) (t : Nat) : UInt32 :=
  (NV.Num.add .f32 .rn false (gword g (0x101000 + 4 * t)).toNat (gword g (0x100000 + 4 * t)).toNat).toUInt32

/-- The store of word `w`'s four bytes, as `Req.storeSlice` lays them. -/
def slice (w : UInt32) : List UInt8 :=
  ({ space := .global, op := .st, bytes := 4, addrs := #[none], data := #[w] } : Req).storeSlice 0 0 4

/-- The write of `w t` to `out0[t]`. -/
def entry (w : Nat → UInt32) (t : Nat) : Loc × Nat × List UInt8 := (⟨.global, 0, 0x102000 + 4 * t⟩, 4, slice (w t))

/-- The writes of a program storing `w t` to `out0[t]`. -/
def spec (w : Nat → UInt32) : List (Loc × Nat × List UInt8) := (List.range 256).map (entry w)

/-- Agent `i` of each launch. -/
def agP (g : Store) (i : Nat) : Agent NV.PTX.Sem.Thread := (ptxP g).agents[i]!
def agQ (g : Store) (i : Nat) : Agent SassWarp := (sassQ g).agents[i]!

/-- Where agent `a`'s stores go: its threads' words of out0. -/
def slotLo {σ : Type} (a : Agent σ) : Nat := 0x102000 + 4 * a.tid
def slotHi {σ : Type} (a : Agent σ) : Nat := 0x102000 + 4 * (a.tid + a.lanes)

end NV.Formal.ElemAdd
