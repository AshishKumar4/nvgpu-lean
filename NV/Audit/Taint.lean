import NV.Audit.DefUse
import NV.PTX.Interp

/-!
# Values tensor data decides

The audit runs a launch on concrete data, but what it certifies must hold for every tensor the kernel
may be given. So beside the interpreter it follows which values tensor data decides ("unknown"): every
byte of a buffer that holds tensor data, and every value computed from one. Control flow, addresses,
barrier words and parities must not be unknown (`NV.Audit.Run` refuses a step that uses one), except
under the rules that make such a use harmless there.

* Registers: per thread, per frame (a call's registers are its own), the slots holding unknown values.
  An instruction that runs writes its destinations unknown exactly when one of its sources is, or it
  loads unknown bytes (`DefUse`). One whose guard is false writes nothing.
* Memory: global bytes start unknown inside the buffers that hold tensor data (`Launch.tensor`) and
  known elsewhere; a store or an atomic writes its bytes known or unknown as its value is, and a copy
  as its source is. Shared and local memory start known (nothing has written them), and likewise follow
  what is written there.

Memory is tracked by byte at `(space, owner, address)`, owner being the CTA for shared memory and the
thread for local memory, as the interpreter's stores are.
-/

namespace NV.Audit

open NV.PTX NV.PTX.Sem

/-- A byte of memory: its space, its owner (CTA, thread, or 0 for global memory) and its address. -/
abbrev Byte := Nat × Nat × UInt64

/-- What the audit knows of unknown values. -/
structure Taint where
  /-- Per thread, per frame: the register slots holding unknown values. -/
  regs : Array (Array (Std.HashSet Nat))
  /-- Global byte ranges `[lo, hi)` holding tensor data at launch. -/
  tensor : Array (UInt64 × UInt64)
  /-- Bytes written since launch: whether each now holds an unknown value. -/
  written : Std.HashMap Byte Bool := {}
  deriving Inhabited

namespace Taint

def init (threads : Nat) (tensor : Array (UInt64 × UInt64)) : Taint :=
  { regs := Array.replicate threads #[{}], tensor }

def spaceId : NV.Space → Nat
  | .global => 0 | .shared => 1 | .sharedCluster => 2 | .«local» => 3 | .tmem => 4 | .const b => 5 + b
  | _ => 100

/-- Whether byte `b` holds an unknown value. -/
def byteUnknown (tt : Taint) (b : Byte) : Bool :=
  match tt.written.get? b with
  | some u => u
  | none => b.1 == 0 && tt.tensor.any fun (lo, hi) => lo ≤ b.2.2 && b.2.2 < hi

/-- Whether any of `bytes` bytes from `addr` in `space` (owned by `owner`) is unknown. -/
def rangeUnknown (tt : Taint) (space owner : Nat) (addr : UInt64) (bytes : Nat) : Bool :=
  (List.range bytes).any fun i => tt.byteUnknown (space, owner, addr + i.toUInt64)

/-- Write `bytes` bytes from `addr` known or unknown. -/
def writeRange (tt : Taint) (space owner : Nat) (addr : UInt64) (bytes : Nat) (unknown : Bool) : Taint :=
  let w := (List.range bytes).foldl (fun w i => w.insert (space, owner, addr + i.toUInt64) unknown) tt.written
  { tt with written := w }

/-- Thread `k`'s unknown slots in its current frame. -/
def frameOf (tt : Taint) (k : Nat) : Std.HashSet Nat := ((tt.regs[k]?).bind (·.back?)).getD {}

/-- Whether register `r` of thread `k` holds an unknown value. -/
def regUnknown (tt : Taint) (k : Nat) (r : RegRef) : Bool := (tt.frameOf k).contains r.slot

/-- Thread `k`'s frames resized to `depth`: a call pushes an empty frame (its parameters are its caller's
arguments, copied by value: a callee's register parameters are known), a return pops. -/
def setDepth (tt : Taint) (k depth : Nat) : Taint :=
  { tt with regs := tt.regs.modify k fun fs =>
      if fs.size < depth then fs ++ Array.replicate (depth - fs.size) {} else fs.extract 0 (max depth 1) }

/-- Register slots `dsts` of thread `k` written unknown or known. -/
def writeRegs (tt : Taint) (k : Nat) (dsts : Array RegRef) (unknown : Bool) : Taint :=
  { tt with regs := tt.regs.modify k fun fs =>
      if fs.isEmpty then fs else
      fs.modify (fs.size - 1) fun s => dsts.foldl (fun s r => if unknown then s.insert r.slot else s.erase r.slot) s }

end Taint
end NV.Audit
