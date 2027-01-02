import Examples.ElemAddSpec
import NV.Formal.KernelRfl
import NV.Num.Comm

/-!
# Rime's elementwise f32 Add: its SASS refines its PTX

Rime's loop-free elementwise kernel (`tests/formal/elemadd`): `out0[i] = in0[i] + in1[i]` for 256 `f32`s, one
a thread, a CTA of 256. The PTX loads `in1` then `in0` and adds them in that order; ptxas loads
`in0` first and computes `FADD R9, R2, R5`, `in1 + in0`, reading the pointers from constant bank 0
rather than parameter space. `refines`: for every content of global memory, the cubin's launch
finishes, every finished outcome of it is one of the PTX's on every global byte, and it neither
faults nor leaves the model (Rime's `RefinesPtxToSass`, every initial memory valid).

The proof is `NV.Formal.refines_of_canonical`: neither program writes what it reads, so each has
one run a thread. The kernel checks (`kernel_rfl`), an agent or 32 threads at a time, that the
traces exit, read and write where they should, and write the bytes `spec` says; `word_eq` shows the
two programs' words equal (the PTX's byte packing undone by `NV.PTX.Sem.Words`, the operand swap by
`NV.Num.add_comm`). The literals the checks unfold are the decoded fixture (`lake exe elemadd-data`).
-/

namespace NV.Formal.ElemAdd

open NV NV.Formal NV.PTX.Sem

/-! ## What the kernel checks

Each check reduces one agent, or a few, so that the kernel's memory stays bounded. -/

kernel_rfl ptx_ok : ∀ g : Store, ptxProgram prog (ptxL g) = .ok (ptxP g)
kernel_rfl ptx_canon : ∀ g : Store, (ptxP g).canonB WO 40 = true
kernel_rfl ptx_plain : ∀ g : Store, plainB WO 4 (evsP g) = true
kernel_rfl ptx_mem : ∀ (g : Store) (a : Nat), (ptxP g).mem ⟨.global, 0, a⟩ = storeByte g a
kernel_rfl ptx_disjoint : ∀ g : Store, (ptxP g).disjointB = true
kernel_rfl ptx_len : ∀ g : Store, (ptxP g).agents.length = 256
kernel_rfl sass_mem : ∀ (g : Store) (a : Nat), (sassQ g).mem ⟨.global, 0, a⟩ = storeByte g a
kernel_rfl sass_disjoint : ∀ g : Store, (sassQ g).disjointB = true
kernel_rfl sass_len : ∀ g : Store, (sassQ g).agents.length = 8
kernel_rfl sass_ok0 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 0) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 0)) &&
    inSlotsB (slotLo (agQ g 0)) (slotHi (agQ g 0)) ((sassQ g).canonEvs 40 (agQ g 0))) = true
kernel_rfl sass_any0 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 0) = true
kernel_rfl sass_wr0 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 0)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 0 + j)]
kernel_rfl sass_ok1 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 1) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 1)) &&
    inSlotsB (slotLo (agQ g 1)) (slotHi (agQ g 1)) ((sassQ g).canonEvs 40 (agQ g 1))) = true
kernel_rfl sass_any1 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 1) = true
kernel_rfl sass_wr1 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 1)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 1 + j)]
kernel_rfl sass_ok2 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 2) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 2)) &&
    inSlotsB (slotLo (agQ g 2)) (slotHi (agQ g 2)) ((sassQ g).canonEvs 40 (agQ g 2))) = true
kernel_rfl sass_any2 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 2) = true
kernel_rfl sass_wr2 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 2)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 2 + j)]
kernel_rfl sass_ok3 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 3) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 3)) &&
    inSlotsB (slotLo (agQ g 3)) (slotHi (agQ g 3)) ((sassQ g).canonEvs 40 (agQ g 3))) = true
kernel_rfl sass_any3 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 3) = true
kernel_rfl sass_wr3 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 3)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 3 + j)]
kernel_rfl sass_ok4 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 4) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 4)) &&
    inSlotsB (slotLo (agQ g 4)) (slotHi (agQ g 4)) ((sassQ g).canonEvs 40 (agQ g 4))) = true
kernel_rfl sass_any4 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 4) = true
kernel_rfl sass_wr4 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 4)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 4 + j)]
kernel_rfl sass_ok5 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 5) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 5)) &&
    inSlotsB (slotLo (agQ g 5)) (slotHi (agQ g 5)) ((sassQ g).canonEvs 40 (agQ g 5))) = true
kernel_rfl sass_any5 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 5) = true
kernel_rfl sass_wr5 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 5)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 5 + j)]
kernel_rfl sass_ok6 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 6) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 6)) &&
    inSlotsB (slotLo (agQ g 6)) (slotHi (agQ g 6)) ((sassQ g).canonEvs 40 (agQ g 6))) = true
kernel_rfl sass_any6 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 6) = true
kernel_rfl sass_wr6 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 6)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 6 + j)]
kernel_rfl sass_ok7 : ∀ g : Store, ((sassQ g).canonAgentB WO 40 (agQ g 7) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g 7)) &&
    inSlotsB (slotLo (agQ g 7)) (slotHi (agQ g 7)) ((sassQ g).canonEvs 40 (agQ g 7))) = true
kernel_rfl sass_any7 : ∀ (g : Store) (bytes : Nat → Nat → Nat → UInt8), (sassQ g).writesAgentB WO 40 bytes (agQ g 7) = true
kernel_rfl sass_wr7 : ∀ g : Store, writes ((sassQ g).canonEvs 40 (agQ g 7)) =
    (List.range 32).flatMap fun j => [entry (wQ g) (32 * 7 + j)]
kernel_rfl ptx_wr0 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 0 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 0 + j)]
kernel_rfl ptx_wr1 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 1 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 1 + j)]
kernel_rfl ptx_wr2 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 2 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 2 + j)]
kernel_rfl ptx_wr3 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 3 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 3 + j)]
kernel_rfl ptx_wr4 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 4 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 4 + j)]
kernel_rfl ptx_wr5 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 5 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 5 + j)]
kernel_rfl ptx_wr6 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 6 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 6 + j)]
kernel_rfl ptx_wr7 : ∀ g : Store, ((List.range 32).flatMap fun j => writes ((ptxP g).canonEvs 40 (agP g (32 * 7 + j)))) =
    (List.range 32).flatMap fun j => [entry (wP g) (32 * 7 + j)]

/-! ## Assembling the per-agent checks -/

theorem forall_getElem! {α : Type} [Inhabited α] {l : List α} {p : α → Prop}
    (h : ∀ i < l.length, p l[i]!) : ∀ a ∈ l, p a := by
  intro a ha
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 ha
  have := h i hi
  rwa [getElem!_pos l i hi] at this

theorem sass_ok (g : Store) : ∀ i < (sassQ g).agents.length,
    ((sassQ g).canonAgentB WO 40 (agQ g i) && plainB WO 4 ((sassQ g).canonEvs 40 (agQ g i)) &&
      inSlotsB (slotLo (agQ g i)) (slotHi (agQ g i)) ((sassQ g).canonEvs 40 (agQ g i))) = true := by
  intro i hi
  rw [sass_len] at hi
  match i, hi with
  | 0, _ => exact sass_ok0 g | 1, _ => exact sass_ok1 g | 2, _ => exact sass_ok2 g
  | 3, _ => exact sass_ok3 g | 4, _ => exact sass_ok4 g | 5, _ => exact sass_ok5 g
  | 6, _ => exact sass_ok6 g | 7, _ => exact sass_ok7 g
  | _ + 8, h => exact absurd h (by omega)

theorem sass_any (g : Store) (bytes : Nat → Nat → Nat → UInt8) : (sassQ g).writesB WO 40 bytes = true := by
  apply all_of_getElem!
  intro i hi
  rw [sass_len] at hi
  match i, hi with
  | 0, _ => exact sass_any0 g bytes | 1, _ => exact sass_any1 g bytes
  | 2, _ => exact sass_any2 g bytes | 3, _ => exact sass_any3 g bytes
  | 4, _ => exact sass_any4 g bytes | 5, _ => exact sass_any5 g bytes
  | 6, _ => exact sass_any6 g bytes | 7, _ => exact sass_any7 g bytes
  | _ + 8, h => exact absurd h (by omega)

theorem sass_canon (g : Store) : (sassQ g).canonB WO 40 = true :=
  all_of_getElem! fun i hi => by
    have := sass_ok g i hi
    simp only [Bool.and_eq_true] at this
    exact this.1.1

theorem sass_plain (g : Store) : Plain WO 4 (evsQ g) := by
  show Plain WO 4 ((sassQ g).events (exitRuns ((sassQ g).canonRuns 40)))
  rw [events_canon]
  refine plain_flatMap slotLo slotHi _ _ (forall_getElem! fun i hi => ?_)
    (slots_pairwise _ 0x102000 4 (sass_disjoint g))
  have := sass_ok g i hi
  simp only [Bool.and_eq_true] at this
  exact ⟨this.1.2, this.2⟩

theorem range_entries (w : Nat → UInt32) :
    ((List.range 8).flatMap fun i => (List.range 32).flatMap fun j => [entry w (32 * i + j)]) = spec w := by
  rw [← flatMap_range_mul (fun t => [entry w t]) 32 8]
  show _ = (List.range 256).map (entry w)
  rw [List.map_eq_flatMap]

theorem sass_writes (g : Store) : writes (evsQ g) = spec (wQ g) := by
  show writes ((sassQ g).events (exitRuns ((sassQ g).canonRuns 40))) = _
  rw [events_canon, writes_flatMap, flatMap_getElem!, sass_len, ← range_entries]
  apply flatMap_congr_range
  intro i hi
  match i, hi with
  | 0, _ => exact sass_wr0 g | 1, _ => exact sass_wr1 g | 2, _ => exact sass_wr2 g
  | 3, _ => exact sass_wr3 g | 4, _ => exact sass_wr4 g | 5, _ => exact sass_wr5 g
  | 6, _ => exact sass_wr6 g | 7, _ => exact sass_wr7 g
  | _ + 8, h => exact absurd h (by omega)

theorem ptx_writes (g : Store) : writes (evsP g) = spec (wP g) := by
  show writes ((ptxP g).events (exitRuns ((ptxP g).canonRuns 40))) = _
  rw [events_canon, writes_flatMap, flatMap_getElem!, ptx_len,
    show (256 : Nat) = 8 * 32 from rfl, flatMap_range_mul, ← range_entries]
  apply flatMap_congr_range
  intro i hi
  match i, hi with
  | 0, _ => exact ptx_wr0 g | 1, _ => exact ptx_wr1 g | 2, _ => exact ptx_wr2 g
  | 3, _ => exact ptx_wr3 g | 4, _ => exact ptx_wr4 g | 5, _ => exact ptx_wr5 g
  | 6, _ => exact ptx_wr6 g | 7, _ => exact ptx_wr7 g
  | _ + 8, h => exact absurd h (by omega)

/-! ## The words -/

theorem word_eq (g : Store) (t : Nat) : wQ g t = wP g t := by
  have hload : ∀ w : UInt32,
      Float.lane 32 0 (mask 32 (extendTo .b32 .b32 (fromWords #[w] 4 0))) = w.toNat := fun w => by
    rw [fromWords_four]; exact lane_b32 w
  have hstore : ∀ n : Nat,
      (packWords 4 #[mask 32 (extendTo .f32 .b32 (Float.pack 32 [n]))]).getD 0 0 = n.toUInt32 := fun n => by
    rw [packWords_four_one]; exact store_f32 n
  rw [wP, hload, hload, hstore, wQ, NV.Num.add_comm (by decide)]

/-! ## Refinement -/

/-- **The cubin refines the PTX**, for every content of global memory: the cubin's launch finishes,
each of its finished memories is one of the PTX's on every global byte, and it neither faults nor
leaves the model (`Rime.RefinesPtxToSass` with every initial memory valid). -/
theorem refines (g : Store) :
    ∃ P, ptxProgram prog (ptxL g) = .ok P ∧
      (∃ m, Outcomes (sassProgram (sassL g)) (.done m)) ∧
      (∀ m, Outcomes (sassProgram (sassL g)) (.done m) →
        ∃ m', Outcomes P (.done m') ∧ ∀ a, m ⟨.global, 0, a⟩ = m' ⟨.global, 0, a⟩) ∧
      (∀ msg, ¬ Outcomes (sassProgram (sassL g)) (.fault msg)) ∧
      (∀ msg, ¬ Outcomes (sassProgram (sassL g)) (.unsupported msg)) :=
  ⟨ptxP g, ptx_ok g, refines_of_canonical (ptxP g) (sassQ g)
    (canonical_of _ (ptx_canon g)) (disjoint_of _ (ptx_disjoint g)) (plain_of (ptx_plain g))
    (canonical_of _ (sass_canon g)) (disjoint_of _ (sass_disjoint g)) (sass_plain g)
    (writesIn_of _ (sass_any g))
    (by
      show writes (evsQ g) = writes (evsP g)
      rw [sass_writes g, ptx_writes g]
      exact congrArg spec (funext (word_eq g)))
    (fun a => by rw [sass_mem, ptx_mem])⟩

end NV.Formal.ElemAdd
