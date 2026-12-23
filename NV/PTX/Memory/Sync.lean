import NV.PTX.Memory.Chain

/-!
# What synchronization objects order

The guarantees a synchronization protocol is proved from, stated over consistent executions of the
memory model (`Execution.consistent`) and derived from its axioms:

* `mbarrier_sync`: an arrive counted into phase `k` of an mbarrier synchronizes with every acquiring
  wait that reads a write by which phase `k` has completed (`phasesThrough`); `mbarrier_causeBase` and
  `mbarrier_async_visible` carry what precedes the arrive (a TMA copy's writes into shared memory,
  through `complete_tx`) to what follows the wait.
* `slot_reuse`: a consumer's reads of a ring slot, a `fence.proxy.async`, an arrive on the slot's
  empty barrier and the producer's wait on it order the reads before the producer's next async-proxy
  write of the slot.
* `bar_causeBase`: a CTA barrier instance orders every participant's events before its arrival before
  every participant's events after its wait (the execution relates the arrivals and waits of one
  instance, `Execution.bar`: per barrier and generation, `NV.Memory.Events`).
* `rmw_chain_val`: on a location whose every write after the first is a read-modify-write writing
  `f` of what it read, the writes hold `f` iterated by their coherence rank: `atom.add`s of 1 read
  distinct consecutive values (`rmw_reads_distinct`).

A barrier's phase is counted, not stored: its word keeps the phase's parity (`par`), and a phase
completes at the write of a read-modify-write that flips the parity it read (`completes`). The
phases a write has seen complete are the completing writes coherence-before it.
-/

namespace NV.PTX.Execution

open Rel

variable {n : Nat} {V : Type} [DecidableEq V] {x : Execution n V}

/-! ## Order through synchronization -/

/-- What precedes `a` in its thread's order precedes, in base causality, what follows `b` in its
thread's order when `a` synchronizes with `b`. -/
theorem causeBase_through_sync {e a b r : Fin n} (he : rtc x.order e a = true) (hs : x.sync a b = true)
    (hr : rtc x.order b r = true) : x.causeBase e r = true :=
  causeBase_order (causeBase_iff.2 (.inr ⟨a, he, tc_of (comp_of (by simp [hs]) (rtc_refl _ _))⟩)) hr

/-- **A barrier instance orders its participants.** An arrival `A` and a wait `W` of one instance
(`x.bar`: `bar.sync`, `bar.arrive` and `barrier.cluster`, §8.9.4) synchronize, so every event before
the arrival in its thread's order precedes, in base causality, every event after the wait in its. -/
theorem bar_causeBase {e A W r : Fin n} (he : rtc x.order e A = true) (hb : x.bar A W = true)
    (hr : rtc x.order W r = true) : x.causeBase e r = true :=
  causeBase_through_sync he (by simp [sync, hb]) hr

/-! ## mbarrier phases -/

/-- Write `w` completes a phase of a barrier whose values carry the parity of their phase (`par`): it
is the write of a read-modify-write that flips the parity it read. -/
def completes (x : Execution n V) (par : V → Bool) (w : Fin n) : Bool :=
  (List.finRange n).any fun r => x.rmw r w && par (x.val r) != par (x.val w)

/-- The phases completed before write `w`: the completing writes coherence-before it. An arrive whose
write has `phasesBefore = k` is counted into phase `k`. -/
def phasesBefore (x : Execution n V) (par : V → Bool) (w : Fin n) : Nat :=
  (List.finRange n).countP fun u => x.co u w && x.completes par u

/-- The phases completed at write `w`: those before it, and its own if it completes one. A wait that
reads `w` sees phases `0, …, phasesThrough w - 1` complete. -/
def phasesThrough (x : Execution n V) (par : V → Bool) (w : Fin n) : Nat :=
  (List.finRange n).countP fun u => (x.co u w || u == w) && x.completes par u

/-- No write coherence-before another has seen more phases complete than the later one had before it. -/
theorem phasesThrough_le (hc : x.consistent = true) (par : V → Bool) {v a : Fin n} (hva : x.co v a = true) :
    x.phasesThrough par v ≤ x.phasesBefore par a := by
  unfold phasesThrough phasesBefore
  refine List.countP_mono_left fun u _ h => ?_
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h ⊢
  refine ⟨?_, h.2⟩
  rcases h.1 with h₁ | rfl
  · exact co_trans hc h₁ hva
  · exact hva

section

variable (hc : x.consistent = true) {o : Fin n} (L : OneLoc x o)
include hc L

/-- **An arrive happens before the waits that see its phase complete.** On an mbarrier initialized by
`o` and written after it only by read-modify-writes (arrives, `complete_tx`, `expect_tx`), a release
write `a` counted into phase `k` synchronizes with an acquiring read `R` (a `try_wait` or `test_wait`
returning true) of any write by which phase `k` has completed. The waiter holding within one phase of
the barrier is what makes its parity name the phase: that is the protocol's to show. -/
theorem mbarrier_sync {par : V → Bool} {k : Nat} {a v R : Fin n}
    (hrmws : ∀ w, x.writes w = true → x.sameLocation w o = true → w ≠ o →
      ∃ r, x.rmw r w = true ∧ x.proxyPreservedCauseBase r w = true ∧ x.sameLocation r o = true)
    (ha : x.writes a = true) (hal : x.sameLocation a o = true) (hao : a ≠ o)
    (hrel : (x.ev a).release = true) (hk : x.phasesBefore par a = k)
    (hrf : x.rf v R = true) (hRl : x.sameLocation R o = true) (hRs : (x.ev R).scope ≠ .thread)
    (hacq : (x.ev R).acquire = true) (hnr : (x.ev R).reduction = false)
    (hdone : k + 1 ≤ x.phasesThrough par v) : x.sync a R = true := by
  obtain ⟨hv, -, hvR⟩ := rf_parts hc hrf
  have hvl : x.sameLocation v o = true := sameLocation_trans hvR hRl
  have hle : a = v ∨ x.co a v = true := by
    by_cases hav : a = v
    · exact .inl hav
    rcases co_total_loc hc L hav ha hv hal hvl with h | h
    · exact .inr h
    · have := phasesThrough_le hc par h
      omega
  exact sync_of_rmws hc L ha hal hao hrel hrf hRl hRs hacq hnr hle fun w haw _ =>
    hrmws w (co_parts hc haw).2.1 (sameLocation_trans (sameLocation_symm (co_parts hc haw).2.2) hal)
      (ne_first hc L haw)

/-- What precedes an arrive counted into phase `k` precedes, in base causality, what follows a wait
that sees phase `k` complete. -/
theorem mbarrier_causeBase {par : V → Bool} {k : Nat} {e a v R r : Fin n}
    (hrmws : ∀ w, x.writes w = true → x.sameLocation w o = true → w ≠ o →
      ∃ r, x.rmw r w = true ∧ x.proxyPreservedCauseBase r w = true ∧ x.sameLocation r o = true)
    (ha : x.writes a = true) (hal : x.sameLocation a o = true) (hao : a ≠ o)
    (hrel : (x.ev a).release = true) (hk : x.phasesBefore par a = k)
    (hrf : x.rf v R = true) (hRl : x.sameLocation R o = true) (hRs : (x.ev R).scope ≠ .thread)
    (hacq : (x.ev R).acquire = true) (hnr : (x.ev R).reduction = false)
    (hdone : k + 1 ≤ x.phasesThrough par v)
    (he : rtc x.order e a = true) (hr : rtc x.order R r = true) : x.causeBase e r = true :=
  causeBase_through_sync he (mbarrier_sync hc L hrmws ha hal hao hrel hk hrf hRl hRs hacq hnr hdone) hr

/-- **A TMA copy's writes are visible after the wait that sees its phase complete.** An async-proxy
write `w` (a copy's write into shared memory), its agent's `fence.proxy.async` `f` after it (the
implicit fence that ends the copy, §9.7.9.25), then its `complete_tx` `a` counted into phase `k` of
the barrier: a generic access `r` to `w`'s address after a wait that sees phase `k` complete is ordered
after `w` in proxy-preserved base causality, so the two do not race and `r` reads `w` or later. -/
theorem mbarrier_async_visible {par : V → Bool} {k : Nat} {w f a v R r : Fin n}
    (hrmws : ∀ w, x.writes w = true → x.sameLocation w o = true → w ≠ o →
      ∃ r, x.rmw r w = true ∧ x.proxyPreservedCauseBase r w = true ∧ x.sameLocation r o = true)
    (hw : x.mems w = true) (hf : (x.ev f).proxyFenced = some (x.ev w).proxy)
    (hfb : x.sameBlock f w = true) (hwf : tc x.order w f = true) (hfa : rtc x.order f a = true)
    (ha : x.writes a = true) (hal : x.sameLocation a o = true) (hao : a ≠ o)
    (hrel : (x.ev a).release = true) (hk : x.phasesBefore par a = k)
    (hrf : x.rf v R = true) (hRl : x.sameLocation R o = true) (hRs : (x.ev R).scope ≠ .thread)
    (hacq : (x.ev R).acquire = true) (hnr : (x.ev R).reduction = false)
    (hdone : k + 1 ≤ x.phasesThrough par v) (hRr : rtc x.order R r = true)
    (hr : x.generic r = true) (hwr : x.sameAlias w r = true) :
    x.proxyPreservedCauseBase w r = true :=
  ppcb_async_completion hw hf hfb hwf
    (mbarrier_causeBase hc L hrmws ha hal hao hrel hk hrf hRl hRs hacq hnr hdone hfa hRr) hr hwr

/-- **A ring slot is reused only after its reads.** A consumer's generic read `r` of a slot, its
`fence.proxy.async` `f` after it, then its arrive `a` on the slot's empty barrier, counted into phase
`k`; the producer's wait `R` that sees phase `k` complete, then its async-proxy write `w` of the slot
(a TMA copy issued after the wait, in `f`'s CTA): `r` is ordered before `w` in proxy-preserved base
causality, so the copy cannot overwrite what the consumer still reads. -/
theorem slot_reuse {par : V → Bool} {k : Nat} {r f a v R w : Fin n}
    (hrmws : ∀ w, x.writes w = true → x.sameLocation w o = true → w ≠ o →
      ∃ r, x.rmw r w = true ∧ x.proxyPreservedCauseBase r w = true ∧ x.sameLocation r o = true)
    (hr : x.generic r = true) (hrf' : x.causeBase r f = true)
    (hf : (x.ev f).proxyFenced = some (x.ev w).proxy) (hfb : x.sameBlock f w = true)
    (hfa : rtc x.order f a = true)
    (ha : x.writes a = true) (hal : x.sameLocation a o = true) (hao : a ≠ o)
    (hrel : (x.ev a).release = true) (hk : x.phasesBefore par a = k)
    (hrf : x.rf v R = true) (hRl : x.sameLocation R o = true) (hRs : (x.ev R).scope ≠ .thread)
    (hacq : (x.ev R).acquire = true) (hnr : (x.ev R).reduction = false)
    (hdone : k + 1 ≤ x.phasesThrough par v) (hRw : rtc x.order R w = true)
    (hw : x.mems w = true) (hrw : x.sameAlias r w = true) :
    x.proxyPreservedCauseBase r w = true :=
  ppcb_async_issue hr hrf' hw hf hfb
    (mbarrier_causeBase hc L hrmws ha hal hao hrel hk hrf hRl hRs hacq hnr hdone hfa hRw) hrw

/-! ## A chain of read-modify-writes -/

omit L in
/-- A write's coherence rank is one more than its coherence predecessor's. -/
theorem rank_succ {p v : Fin n} (hpv : x.co p v = true)
    (hlast : ∀ u', x.co u' v = true → u' = p ∨ x.co u' p = true) : x.rank v = x.rank p + 1 := by
  have hpp : x.co p p = false := co_irrefl hc p
  have iff : ∀ u, x.co u v = true ↔ (x.co u p = true ∨ u = p) := fun u =>
    ⟨fun h => (hlast u h).elim .inr .inl, fun h => h.elim (fun h => co_trans hc h hpv) (fun e => e ▸ hpv)⟩
  have key : ∀ l : List (Fin n), l.Nodup → p ∈ l →
      l.countP (fun u => x.co u v) = l.countP (fun u => x.co u p) + 1 := by
    intro l
    induction l with
    | nil => intro _ h; cases h
    | cons a l ih =>
      intro hnd hp
      obtain ⟨hal, hnd⟩ := List.nodup_cons.1 hnd
      rw [List.countP_cons, List.countP_cons]
      rcases List.mem_cons.1 hp with hpa | hp'
      · rw [← hpa] at hal ⊢
        have hl : l.countP (fun u => x.co u v) = l.countP (fun u => x.co u p) :=
          List.countP_congr fun u hu => by
            have hne : u ≠ p := fun h => hal (h ▸ hu)
            rw [iff u]; simp [hne]
        simp [hl, hpv, hpp]
      · have hne : a ≠ p := fun h => hal (h ▸ hp')
        have hav : x.co a v = x.co a p := Bool.eq_iff_iff.2 ((iff a).trans (by simp [hne]))
        rw [ih hnd hp', hav]; omega
  exact key (List.finRange n) (List.nodup_finRange n) (List.mem_finRange p)

omit hc L in
/-- `f` applied `k` times. -/
def applyN (f : V → V) : Nat → V → V
  | 0, a => a
  | k + 1, a => f (applyN f k a)

/-- **Values along a chain of read-modify-writes.** On a location initialized by `o` with its initial
value, and written after it only by read-modify-writes each writing `f` of what it read: every write
holds `f` applied as many times as there are writes coherence-before it. -/
theorem rmw_chain_val {f : V → V}
    (hinit : x.val o = x.init (x.loc (x.ev o).addr))
    (hrmws : ∀ w, x.writes w = true → x.sameLocation w o = true → w ≠ o →
      ∃ r, x.rmw r w = true ∧ x.proxyPreservedCauseBase r w = true ∧ x.val w = f (x.val r))
    (w : Fin n) (hw : x.writes w = true) (hwl : x.sameLocation w o = true) :
    x.val w = applyN f (x.rank w) (x.val o) := by
  induction w using co_induction hc with
  | h w ih =>
  revert hw hwl
  intro hw hwl
  by_cases hwo : w = o
  · subst hwo
    have : x.rank w = 0 := by
      unfold rank
      rw [List.countP_eq_zero]
      intro u _ hu
      exact ne_first hc L hu rfl
    rw [this]; rfl
  obtain ⟨r, hrmw, hrw, hval⟩ := hrmws w hw hwl hwo
  obtain ⟨p, hpw, hlast⟩ := exists_pred hc L hwl (L.first w hw hwl hwo)
  obtain ⟨hp, -, hpwl⟩ := co_parts hc hpw
  have hpl := sameLocation_trans hpwl hwl
  have hrp : x.val r = x.val p := by
    rcases rmw_src hc L hrmw hrw hwl hpw hlast with h | ⟨rfl, h⟩
    · exact h
    · exact h.trans hinit.symm
  rw [hval, hrp, ih p hpw hp hpl, rank_succ hc hpw hlast, applyN]

/-- Distinct writes of the location have distinct coherence ranks. -/
theorem rank_ne {u v : Fin n} (huv : u ≠ v) (hu : x.writes u = true) (hv : x.writes v = true)
    (hul : x.sameLocation u o = true) (hvl : x.sameLocation v o = true) : x.rank u ≠ x.rank v := by
  rcases co_total_loc hc L huv hu hv hul hvl with h | h
  · exact Nat.ne_of_lt (rank_lt hc h)
  · exact Nat.ne_of_gt (rank_lt hc h)

/-- **Distinct read-modify-writes read distinct values** when `f`'s iterates from the initial value
are distinct (`atom.add` of 1 below the type's wrap): each reads the value its coherence predecessor
wrote, `f` iterated one fewer time than its own rank. -/
theorem rmw_reads_distinct {f : V → V}
    (hinit : x.val o = x.init (x.loc (x.ev o).addr))
    (hrmws : ∀ w, x.writes w = true → x.sameLocation w o = true → w ≠ o →
      ∃ r, x.rmw r w = true ∧ x.proxyPreservedCauseBase r w = true ∧ x.val w = f (x.val r))
    (hinj : ∀ i j, i ≤ n → j ≤ n → applyN f i (x.val o) = applyN f j (x.val o) → i = j)
    {r₁ w₁ r₂ w₂ : Fin n} (h₁ : x.rmw r₁ w₁ = true) (h₂ : x.rmw r₂ w₂ = true) (hne : w₁ ≠ w₂)
    (ho₁ : w₁ ≠ o) (ho₂ : w₂ ≠ o)
    (hp₁ : x.proxyPreservedCauseBase r₁ w₁ = true) (hp₂ : x.proxyPreservedCauseBase r₂ w₂ = true)
    (hl₁ : x.sameLocation w₁ o = true) (hl₂ : x.sameLocation w₂ o = true) :
    x.val r₁ ≠ x.val r₂ := by
  have reads : ∀ {r w : Fin n}, x.rmw r w = true → x.proxyPreservedCauseBase r w = true →
      x.sameLocation w o = true → w ≠ o →
      x.writes w = true ∧ x.rank w ≠ 0 ∧ x.val r = applyN f (x.rank w - 1) (x.val o) := by
    intro r w hrmw hrw hwl hwo
    obtain ⟨-, hw, -, -⟩ := rmw_parts hc hrmw
    obtain ⟨p, hpw, hlast⟩ := exists_pred hc L hwl (L.first w hw hwl hwo)
    obtain ⟨hp, -, hpwl⟩ := co_parts hc hpw
    have hrp : x.val r = x.val p := by
      rcases rmw_src hc L hrmw hrw hwl hpw hlast with h | ⟨rfl, h⟩
      · exact h
      · exact h.trans hinit.symm
    refine ⟨hw, by rw [rank_succ hc hpw hlast]; omega, ?_⟩
    rw [hrp, rmw_chain_val hc L hinit hrmws p hp (sameLocation_trans hpwl hwl), rank_succ hc hpw hlast]
    simp
  obtain ⟨hw₁, hz₁, hv₁⟩ := reads h₁ hp₁ hl₁ ho₁
  obtain ⟨hw₂, hz₂, hv₂⟩ := reads h₂ hp₂ hl₂ ho₂
  intro heq
  have hrk := rank_ne hc L hne hw₁ hw₂ hl₁ hl₂
  have hb₁ : x.rank w₁ ≤ n := Nat.le_trans List.countP_le_length (by simp)
  have hb₂ : x.rank w₂ ≤ n := Nat.le_trans List.countP_le_length (by simp)
  have := hinj _ _ (by omega) (by omega) (hv₁.symm.trans (heq.trans hv₂))
  omega

end

end NV.PTX.Execution
