import NV.Formal.Refine
import NV.PTX.Interp
import NV.Core.Engine

/-!
# A kernel launch as a program

`ptxProgram`: a launch of a PTX kernel as a `Program` of its threads (`NV.PTX.Sem.Thread.step`),
from the PTX interpreter's machine (`NV.PTX.Machine.init`). `sassProgram`: a launch of a decoded
cubin's kernel as a `Program` of its warps (`NV.SASS.exec`), set up as the engine places them
(`NV.Core.Engine`: each warp's context, constant bank 0). Memory-model thread `cta · n + i` is
thread `i` of CTA `cta` (`n` threads a CTA) in both: a warp agent's lane `l` is thread
`tid + l`, so the SASS warps can simulate the PTX threads (`Simulates`), and
`sass_refines_ptx` is then the PTX-to-SASS link of a compiler's correctness statement. A compiler
that reorders a thread's accesses breaks the event-for-event simulation; for kernels whose threads
read only what no thread writes, `NV.Formal.refines_of_canonical` (`NV.Formal.DrfRefine`) links the
two through their final memories instead (`Examples.ElemAdd`).
-/

namespace NV.Formal

/-- The place of CTA `cta` (linear, `x` fastest) of a launch of grid `g` in clusters of shape `c`. -/
def launchPlace (g c : Nat × Nat × Nat) (cta : Nat) : NV.PTX.Place :=
  let (gx, gy, _) := g
  let (cx, cy, cz) := c
  let (x, y, z) := (cta % gx, (cta / gx) % gy, cta / (gx * gy))
  ⟨cta, x / cx + gx / cx * (y / cy + gy / cy * (z / cz)), 0⟩

/-- Store `s`'s byte at device address `a` (0 outside it). -/
def storeByte (s : Store) (a : Nat) : UInt8 :=
  if s.base.toNat ≤ a then s.readByte (a - s.base.toNat) else 0

/-- A PTX machine's initial memory: its global, constant and parameter stores; shared and local
memory start at zero. -/
def ptxMem (m : NV.PTX.Machine) : Loc → UInt8 := fun l =>
  match l.space with
  | .global => storeByte m.global l.addr
  | .const _ => m.const.readByte l.addr
  | .param => m.param.readByte l.addr
  | _ => 0

/-- Launch `l` of `prog`'s kernel as a program of its threads. -/
def ptxProgram (prog : NV.PTX.Sem.Prog) (l : NV.PTX.Launch) : Except String (Program NV.PTX.Sem.Thread) := do
  let m ← NV.PTX.Machine.init prog l
  let env : NV.PTX.Sem.Env := { prog, windows := l.windows, textures := l.textures }
  let n := m.ctaThreads
  let wpc := (n + 31) / 32
  return { step := NV.PTX.Sem.Thread.step env, mem := ptxMem m,
           agents := m.threads.toList.zipIdx.map fun (t, k) =>
             { init := t, tid := k, place := launchPlace l.grid l.cluster (k / n),
               warp := k / n * wpc + k % n / 32, lane := k % n % 32 } }

/-- A SASS warp with its environment: a warp agent's state. -/
structure SassWarp where
  env : NV.SASS.Env
  w : NV.SASS.Warp
  deriving Inhabited

/-- Effect `e` of a warp as its agent's, the environment kept. -/
def sassEffect (env : NV.SASS.Env) : Effect NV.SASS.Warp → Effect SassWarp
  | .next s => .next ⟨env, s⟩
  | .reg s wb => .reg ⟨env, s⟩ fun x => ⟨x.env, wb x.w⟩
  | .mem r s wb => .mem (fun x => r x.w) ⟨env, s⟩ fun resp x => ⟨x.env, wb resp x.w⟩
  | .sync op s => .sync op ⟨env, s⟩
  | .async op s wb => .async (fun x => op x.w) ⟨env, s⟩ fun resp x => ⟨x.env, wb resp x.w⟩
  | .collect op mask contrib s wb => .collect op mask contrib ⟨env, s⟩ fun resp x => ⟨x.env, wb resp x.w⟩
  | .exit => .exit
  | .fault msg => .fault msg

/-- One step of a warp of kernel `k`: its lanes at their next instruction run it, by the general
definition of each instruction (`NV.SASS.decodeGeneral`), the reference the engine's compiled hot
forms (`NV.SASS.Fast`) are tested against. -/
def sassStep (k : NV.SASS.Kernel) (x : SassWarp) : Effect SassWarp :=
  match x.w.current with
  | none => if x.w.done then .exit else .fault "a warp with live lanes and no instruction to run"
  | some (pc, m) => sassEffect x.env ((NV.SASS.decodeGeneral k pc).run x.env x.w m)

/-- A launch's initial memory as the SASS sees it: global memory, and constant bank 0. -/
def sassMem (l : NV.Core.Launch) (const0 : Store) : Loc → UInt8 := fun loc =>
  match loc.space with
  | .global => storeByte l.global loc.addr
  | .const 0 => const0.readByte loc.addr
  | _ => 0

/-- Launch `l` of a decoded cubin's kernel as a program of its warps, its parameter block at
device address `paramAddr`. -/
def sassProgram (l : NV.Core.Launch) (paramAddr : UInt64 := 0) : Program SassWarp :=
  let k := l.kernel
  let (bx, by_, bz) := l.block
  let (gx, gy, gz) := l.grid
  let (cx, cy, cz) := l.clusterShape
  let n := bx * by_ * bz
  let wpc := (n + 31) / 32
  let const0 := NV.Core.constBank0 l
  { step := sassStep k, mem := sassMem l const0,
    agents := (List.range (gx * gy * gz)).flatMap fun cta =>
      let ctaid := (cta % gx, (cta / gx) % gy, cta / (gx * gy))
      let rank := ctaid.1 % cx + cx * (ctaid.2.1 % cy + cy * (ctaid.2.2 % cz))
      (List.range wpc).map fun wi =>
        { init := ⟨{ ctx := { ntid := l.block, nctaid := l.grid, ctaid, warp := wi, threads := n,
                              clusterRank := rank, clusterSize := cx * cy * cz,
                              smemSize := k.sharedReserved + k.sharedBytes + l.dynShared },
                     const0, textures := l.textures, paramAddr },
                   NV.SASS.Warp.init (max k.regs k.regFile) (min 32 (n - 32 * wi))⟩,
          tid := cta * n + 32 * wi, lanes := min 32 (n - 32 * wi),
          place := launchPlace l.grid (cx, cy, cz) cta, warp := cta * wpc + wi, lane := 0 } }

/-- **SASS refines PTX** (Row 21536). A cubin's launch whose warps PTX's threads simulate
(`Validated`) has no outcome its PTX source lacks: each final memory agrees on every global byte
with one of the PTX's, and it faults or leaves the model only where the PTX does. -/
def Validated (prog : NV.PTX.Sem.Prog) (l : NV.PTX.Launch) (sl : NV.Core.Launch) (paramAddr : UInt64) : Prop :=
  ∃ P, ptxProgram prog l = .ok P ∧ Simulates P (sassProgram sl paramAddr)

theorem sass_refines_ptx {prog : NV.PTX.Sem.Prog} {l : NV.PTX.Launch} {sl : NV.Core.Launch} {paramAddr : UInt64}
    (hv : Validated prog l sl paramAddr) :
    ∃ P, ptxProgram prog l = .ok P ∧
      (∀ m, Outcomes (sassProgram sl paramAddr) (.done m) →
        ∃ m', Outcomes P (.done m') ∧ ∀ a, m ⟨.global, 0, a⟩ = m' ⟨.global, 0, a⟩) ∧
      (∀ msg, Outcomes (sassProgram sl paramAddr) (.fault msg) → Outcomes P (.fault msg)) ∧
      (∀ msg, Outcomes (sassProgram sl paramAddr) (.unsupported msg) → Outcomes P (.unsupported msg)) :=
  let ⟨P, hp, hs⟩ := hv
  ⟨P, hp, hs.refines⟩

end NV.Formal
