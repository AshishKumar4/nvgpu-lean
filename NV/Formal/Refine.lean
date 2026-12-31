import NV.Formal.Outcomes

/-!
# Refinement between programs

`Simulates P Q`: every way `Q`'s agents can run, `P`'s can run making the same memory events (the
same events of the same memory-model threads at the same program-order positions, in any order),
with no dependency `Q`'s runs lack, joining their collectives as the ISA allows, and ending as
`Q`'s do as far as an outcome sees; and the two start from the same memory and place their
threads alike. Then every outcome of `Q` is one of `P` (`Simulates.outcomes`): a consistent
candidate execution of `Q` is, event for event, one of `P`.

The agents may differ: a warp agent's lane `l` makes the events of memory-model thread `tid + l`,
as a thread agent of that id would (`Program.actEvents`), so a SASS program's warps can simulate
its PTX source's threads. This is the last link of a compiler's correctness proof
(StableHLO → tiled program → PTX → SASS): what remains for a given kernel is `Simulates` itself.
-/

namespace NV.Formal

variable {σ τ : Type}

/-- Runs `runs'` end as runs `runs` do, as far as an outcome sees: all exit if those do, a fault
or an exit from the model if those have it, and a run cut short (`stop`) only beside one that
faulted or left the model when that holds of `runs`. -/
structure EndsAs (runs' runs : List (List Act × End)) : Prop where
  exit : (∀ re ∈ runs, re.2 = .exit) → ∀ re ∈ runs', re.2 = .exit
  fault : ∀ msg, (∃ re ∈ runs, re.2 = .fault msg) → ∃ re ∈ runs', re.2 = .fault msg
  unsupported : ∀ msg, (∃ re ∈ runs, re.2 = .unsupported msg) → ∃ re ∈ runs', re.2 = .unsupported msg
  stop : ((∃ re ∈ runs, re.2 = .stop) → ∃ re ∈ runs, re.2 ≠ .exit ∧ re.2 ≠ .stop) →
    (∃ re ∈ runs', re.2 = .stop) → ∃ re ∈ runs', re.2 ≠ .exit ∧ re.2 ≠ .stop

/-- `P` simulates `Q` (see above). -/
structure Simulates (P : Program σ) (Q : Program τ) : Prop where
  mem : P.mem = Q.mem
  place : P.place = Q.place
  runs : ∀ runs : List (List Act × End), runs.length = Q.agents.length →
    (∀ p ∈ Q.agents.zip runs, Run Q.step p.1.init p.2.1 p.2.2) → Q.CollectsOk runs →
    ∃ runs' : List (List Act × End), runs'.length = P.agents.length ∧
      (∀ p ∈ P.agents.zip runs', Run P.step p.1.init p.2.1 p.2.2) ∧ P.CollectsOk runs' ∧
      (P.events runs').Perm (Q.events runs) ∧
      (∀ d e, P.SemDep runs' d e → Q.SemDep runs d e) ∧ EndsAs runs' runs

/-- Two event lists with the same events of each memory-model thread, in the same order, are
permutations of each other: a warp's events interleave its lanes' act by act, and its lanes'
threads' events are each a thread agent's (`Simulates.runs`'s `Perm`, thread by thread). -/
theorem perm_of_threads {l₁ l₂ : List Ev}
    (h : ∀ t, l₁.filter (·.e.thread == t) = l₂.filter (·.e.thread == t)) : l₁.Perm l₂ := by
  rw [List.perm_iff_count]
  intro a
  have key : ∀ l : List Ev, l.count a = (l.filter (·.e.thread == a.e.thread)).count a := fun l =>
    (List.count_filter (p := fun v : Ev => v.e.thread == a.e.thread) (l := l) (by simp)).symm
  rw [key l₁, key l₂, h]

theorem EndsAs.refl (runs : List (List Act × End)) : EndsAs runs runs :=
  ⟨id, fun _ => id, fun _ => id, id⟩

/-- A program simulates itself. -/
theorem Simulates.refl (P : Program σ) : Simulates P P :=
  ⟨rfl, rfl, fun runs hlen hok hcol => ⟨runs, hlen, hok, hcol, .refl _, fun _ _ => id, .refl runs⟩⟩

/-- **Refinement.** If `P` simulates `Q`, every outcome of `Q` is one of `P`: each final memory
(every byte, so every global byte), each fault and each exit from the model. -/
theorem Simulates.outcomes {P : Program σ} {Q : Program τ} (h : Simulates P Q) {o : Outcome}
    (hq : Outcomes Q o) : Outcomes P o := by
  obtain ⟨c, hv, hc, hy⟩ := hq
  obtain ⟨runs', hlen, hok, hcol, hperm, hdep, hends⟩ := h.runs c.runs c.length c.runs_ok c.collects
  let c' : Candidate P :=
    { runs := runs', length := hlen, runs_ok := hok, evs := c.evs, perm := c.perm.trans hperm.symm,
      rf := c.rf, co := c.co, sc := c.sc, collects := hcol, dep := c.dep,
      dep_ok := fun i j hd => c.dep_ok i j (hdep _ _ hd) }
  have hx : c'.exec = c.exec := by
    unfold Candidate.exec
    rw [h.place, h.mem]
  refine ⟨c', ⟨hv.1, hends.stop hv.2⟩, by rw [hx]; exact hc, ?_⟩
  cases o with
  | done m =>
    refine ⟨hends.exit hy.1, hy.2.1, fun l => ?_⟩
    rcases hy.2.2 l with ⟨i, h₁, h₂, h₃⟩ | ⟨h₁, h₂⟩
    · exact .inl ⟨i, h₁, h₂, h₃⟩
    · exact .inr ⟨h₁, h₂.trans (congrFun h.mem l).symm⟩
  | fault msg => exact hends.fault msg hy
  | unsupported msg =>
    rcases hy with hy | hy
    · exact .inl (hends.unsupported msg hy)
    · exact .inr hy

/-- The same over global memory, as a compiler's correctness statement takes it: each `done`
memory of `Q` agrees on every global byte with a `done` memory of `P`, and `Q` faults or leaves
the model only where `P` does. -/
theorem Simulates.refines {P : Program σ} {Q : Program τ} (h : Simulates P Q) :
    (∀ m, Outcomes Q (.done m) → ∃ m', Outcomes P (.done m') ∧ ∀ a, m ⟨.global, 0, a⟩ = m' ⟨.global, 0, a⟩) ∧
    (∀ msg, Outcomes Q (.fault msg) → Outcomes P (.fault msg)) ∧
    (∀ msg, Outcomes Q (.unsupported msg) → Outcomes P (.unsupported msg)) :=
  ⟨fun m hm => ⟨m, h.outcomes hm, fun _ => rfl⟩, fun _ => h.outcomes, fun _ => h.outcomes⟩

end NV.Formal
