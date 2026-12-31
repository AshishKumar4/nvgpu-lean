import NV.Formal.RunEvents

/-!
# A run is fixed by what its requests read

An agent's step function is a function: from one state, runs whose requests read the same bytes
make the same acts. `trace` runs a step function with each request's reads given, and
`Run.follows` says every run whose requests read what `trace` gave them makes the trace's acts, cut
short or whole. Reads count on a request's active lanes only (`SameReads`): nothing else of a
request's read bytes reaches its events or its response.

This is the first half of refinement through data-race freedom (Row 21536), where a kernel's SASS
and PTX agree on what each thread writes rather than event for event: a program whose reads all
read memory nothing writes has one run an agent, the trace, whatever the candidate execution.
-/

namespace NV.Formal

variable {σ : Type} {step : σ → Effect σ}

/-- Two read functions of request `r` agree on its active lanes, the only ones it reads. -/
def SameReads (r : Req) (rd rd' : Nat → List UInt8) : Prop := ∀ l, r.active l = true → rd l = rd' l

theorem SameReads.symm {r : Req} {rd rd' : Nat → List UInt8} (h : SameReads r rd rd') :
    SameReads r rd' rd := fun l hl => (h l hl).symm

theorem SameReads.trans {r : Req} {rd rd' rd'' : Nat → List UInt8} (h : SameReads r rd rd')
    (h' : SameReads r rd' rd'') : SameReads r rd rd'' := fun l hl => (h l hl).trans (h' l hl)

theorem resp_congr {r : Req} {rd rd' : Nat → List UInt8} (h : SameReads r rd rd') :
    r.resp rd = r.resp rd' := by
  unfold Req.resp
  split
  · congr 2
    funext l
    split
    · rename_i ha
      rw [h l ha]
    · rfl
  · rfl

theorem unsupported_congr {r : Req} {rd rd' : Nat → List UInt8} (h : SameReads r rd rd') :
    r.unsupported rd = r.unsupported rd' := by
  unfold Req.unsupported
  congr 2
  funext l
  cases ha : r.active l
  · rfl
  · rw [h l ha]

theorem active_of_loc {a : Agent σ} {r : Req} {l : Nat} {loc : Loc} (h : a.loc r l = some loc) :
    r.active l = true := by
  simp only [Agent.loc, Option.map_eq_some_iff] at h
  obtain ⟨_, h, _⟩ := h
  simp [Req.active, h]

/-- Two acts are one request whose reads agree. -/
inductive Act.Agree : Act → Act → Prop
  | mem {r : Req} {rd rd' : Nat → List UInt8} : SameReads r rd rd' → Act.Agree (.mem r rd) (.mem r rd')

/-- Two lists of acts agree act for act. -/
inductive Act.Agrees : List Act → List Act → Prop
  | nil : Act.Agrees [] []
  | cons {x y : Act} {xs ys : List Act} : Act.Agree x y → Act.Agrees xs ys → Act.Agrees (x :: xs) (y :: ys)

theorem actEvents_congr (P : Program σ) (a : Agent σ) (ctr : Nat → Nat) {r : Req}
    {rd rd' : Nat → List UInt8} (h : SameReads r rd rd') :
    P.actEvents a ctr (.mem r rd) = P.actEvents a ctr (.mem r rd') := by
  simp only [Program.actEvents]
  congr 1
  funext l
  split
  · rename_i loc hloc
    rw [h l (active_of_loc hloc)]
  · rfl

/-- **Agreeing acts make the same events.** -/
theorem agentEvents_congr (P : Program σ) (a : Agent σ) {xs ys : List Act}
    (h : Act.Agrees xs ys) : ∀ ctr, P.agentEvents a ctr xs = P.agentEvents a ctr ys := by
  induction h with
  | nil => intro _; rfl
  | cons hxy _ ih =>
    intro ctr
    cases hxy with
    | mem hr =>
      simp only [Program.agentEvents]
      rw [actEvents_congr P a ctr hr]
      exact congrArg (P.actEvents a ctr (.mem _ _) ++ ·) (ih _)

/-- The right side of agreeing acts are requests. -/
theorem agree_mem {xs ys : List Act} (h : Act.Agrees xs ys) :
    ∀ act ∈ ys, ∃ r rd, act = Act.mem r rd := by
  induction h with
  | nil => intro _ h; cases h
  | cons hxy _ ih =>
    intro act hact
    rcases List.mem_cons.1 hact with rfl | hact
    · cases hxy; exact ⟨_, _, rfl⟩
    · exact ih act hact

/-- The acts of the run from `s` whose `k`th request reads `reads k`, if it exits within `n` steps
having made only requests: `none` at a request the library defines no value for, a fault, or any
other effect. -/
def trace (step : σ → Effect σ) (reads : Nat → Req → Nat → List UInt8) :
    Nat → Nat → σ → Option (List Act)
  | 0, _, _ => none
  | n + 1, k, s =>
    match step s with
    | .exit => some []
    | .next s' => trace step reads n k s'
    | .reg s' wb => trace step reads n k (wb s')
    | .mem rf s' wb =>
      if (rf s').unsupported (reads k (rf s')) then none
      else (trace step reads n (k + 1) (wb ((rf s').resp (reads k (rf s'))) s')).map
        (.mem (rf s') (reads k (rf s')) :: ·)
    | _ => none

/-- A trace is a run, its reads being as long as the requests read. -/
theorem run_of_trace {reads : Nat → Req → Nat → List UInt8}
    (hl : ∀ k r l, r.active l = true → (reads k r l).length = r.readLen) :
    ∀ n k s acts, trace step reads n k s = some acts → Run step s acts .exit
  | 0, _, _, _, h => by simp [trace] at h
  | n + 1, k, s, acts, h => by
    cases hs : step s
    case exit =>
      simp only [trace, hs, Option.some.injEq] at h
      subst h
      exact .exit hs
    case next s' =>
      simp only [trace, hs] at h
      exact .next hs (run_of_trace hl n k s' acts h)
    case reg s' wb =>
      simp only [trace, hs] at h
      exact .reg hs (run_of_trace hl n k _ acts h)
    case mem rf s' wb =>
      simp only [trace, hs] at h
      split at h
      · cases h
      · rename_i hu
        cases ht : trace step reads n (k + 1) (wb ((rf s').resp (reads k (rf s'))) s') with
        | none => rw [ht] at h; cases h
        | some rest =>
          rw [ht] at h
          cases h
          exact .mem hs (fun l hl' => hl k _ l hl') (by simpa using hu)
            (run_of_trace hl n (k + 1) _ rest ht)
    all_goals simp [trace, hs] at h

/-- A trace's acts are its requests, each reading what `reads` gives. -/
theorem trace_acts {reads : Nat → Req → Nat → List UInt8} :
    ∀ n k s acts, trace step reads n k s = some acts →
      ∀ act ∈ acts, ∃ j r, act = .mem r (reads j r)
  | 0, _, _, _, h => by simp [trace] at h
  | n + 1, k, s, acts, h => by
    cases hs : step s
    case exit =>
      simp only [trace, hs, Option.some.injEq] at h
      subst h
      intro _ h; cases h
    case next s' =>
      simp only [trace, hs] at h
      exact trace_acts n k s' acts h
    case reg s' wb =>
      simp only [trace, hs] at h
      exact trace_acts n k _ acts h
    case mem rf s' wb =>
      simp only [trace, hs] at h
      split at h
      · cases h
      · cases ht : trace step reads n (k + 1) (wb ((rf s').resp (reads k (rf s'))) s') with
        | none => rw [ht] at h; cases h
        | some rest =>
          rw [ht] at h
          cases h
          intro act hact
          rcases List.mem_cons.1 hact with rfl | hact
          · exact ⟨k, _, rfl⟩
          · exact trace_acts n (k + 1) _ rest ht act hact
    all_goals simp [trace, hs] at h

namespace Run

variable {s : σ} {acts : List Act} {e : End}

theorem of_reg {s' : σ} {wb : σ → σ} (hs : step s = .reg s' wb) (h : Run step s acts e) :
    (acts = [] ∧ e = .stop) ∨ Run step (wb s') acts e := by
  cases h <;> simp_all

/-- `of_mem` for a request built from the state after issue. -/
theorem of_mem' {rf : σ → Req} {s' : σ} {wb : Resp → σ → σ} (hs : step s = .mem rf s' wb)
    (h : Run step s acts e) :
    (acts = [] ∧ e = .stop) ∨
      (∃ read, acts = [.fail (rf s') read] ∧ (rf s').unsupported read = true) ∨
      ∃ read rest, acts = .mem (rf s') read :: rest ∧ (rf s').unsupported read = false ∧
        Run step (wb ((rf s').resp read) s') rest e := by
  cases h with
  | stop => exact .inl ⟨rfl, rfl⟩
  | exit h₁ => rw [hs] at h₁; cases h₁
  | fault h₁ => rw [hs] at h₁; cases h₁
  | next h₁ => rw [hs] at h₁; cases h₁
  | reg h₁ => rw [hs] at h₁; cases h₁
  | mem h₁ _ h₃ h₄ =>
    rw [hs] at h₁; cases h₁
    exact .inr (.inr ⟨_, _, rfl, h₃, h₄⟩)
  | memUnsupported h₁ _ h₃ =>
    rw [hs] at h₁; cases h₁
    exact .inr (.inl ⟨_, rfl, h₃⟩)
  | sync h₁ => rw [hs] at h₁; cases h₁
  | collect h₁ => rw [hs] at h₁; cases h₁
  | collectFail h₁ => rw [hs] at h₁; cases h₁
  | async h₁ => rw [hs] at h₁; cases h₁
  | asyncFail h₁ => rw [hs] at h₁; cases h₁

/-- A run's requests read as many bytes as they read. -/
theorem read_length (h : Run step s acts e) : ∀ {r : Req} {rd : Nat → List UInt8},
    (Act.mem r rd ∈ acts ∨ Act.fail r rd ∈ acts) → ∀ l, r.active l = true → (rd l).length = r.readLen := by
  induction h with
  | exit _ | fault _ | stop => intro _ _ h; simp at h
  | next _ _ ih | reg _ _ ih => intro _ _ h; exact ih h
  | sync _ _ ih => intro _ _ h; exact ih (by simpa using h)
  | mem _ hl _ _ ih =>
    intro _ _ h
    rcases h with h | h
    · rcases List.mem_cons.1 h with h | h
      · cases h; exact hl
      · exact ih (.inl h)
    · exact ih (.inr (by simpa using h))
  | memUnsupported _ hl _ =>
    intro _ _ h
    rcases h with h | h
    · simp at h
    · simp at h; obtain ⟨rfl, rfl⟩ := h; exact hl
  | collect _ _ ih | async _ _ _ ih => intro _ _ h; exact ih (by simpa using h)
  | collectFail _ | asyncFail _ _ => intro _ _ h; simp at h

/-- A run's failed request is one the library defines no value for. -/
theorem fail_unsupported (h : Run step s acts e) : ∀ {r : Req} {rd : Nat → List UInt8},
    Act.fail r rd ∈ acts → r.unsupported rd = true := by
  induction h with
  | exit _ | fault _ | stop => intro _ _ h; simp at h
  | next _ _ ih | reg _ _ ih => intro _ _ h; exact ih h
  | sync _ _ ih | collect _ _ ih | async _ _ _ ih | mem _ _ _ _ ih =>
    intro _ _ h; exact ih (by simpa using h)
  | memUnsupported _ _ hu => intro _ _ h; simp at h; obtain ⟨rfl, rfl⟩ := h; exact hu
  | collectFail _ | asyncFail _ _ => intro _ _ h; simp at h

/-- **A run follows the trace.** A run from `s`, each of whose requests `good` admits reading what
`reads` gives it there, makes the acts of the trace from `s` (whose requests `good` admits), cut
short or whole. -/
theorem follows {reads : Nat → Req → Nat → List UInt8} {good : Req → Prop} (h : Run step s acts e) :
    ∀ n k full, trace step reads n k s = some full →
      (∀ act ∈ full, ∃ r rd, act = .mem r rd ∧ good r) →
      (∀ j r rd, (acts[j]? = some (.mem r rd) ∨ acts[j]? = some (.fail r rd)) → good r →
        SameReads r rd (reads (k + j) r)) →
      ∃ pre post, full = pre ++ post ∧ Act.Agrees pre acts ∧
        (e = .stop ∨ (e = .exit ∧ post = [])) := by
  induction h with
  | exit hs =>
    intro n k full ht _ _
    cases n with
    | zero => simp [trace] at ht
    | succ n =>
      simp only [trace, hs, Option.some.injEq] at ht
      exact ⟨[], [], by rw [← ht]; rfl, .nil, .inr ⟨rfl, rfl⟩⟩
  | fault hs =>
    intro n k full ht _ _
    cases n with
    | zero => simp [trace] at ht
    | succ n => simp [trace, hs] at ht
  | stop => intro _ _ full _ _ _; exact ⟨[], full, rfl, .nil, .inl rfl⟩
  | next hs _ ih =>
    intro n k full ht hg hr
    cases n with
    | zero => simp [trace] at ht
    | succ n =>
      simp only [trace, hs] at ht
      exact ih n k full ht hg hr
  | reg hs _ ih =>
    intro n k full ht hg hr
    cases n with
    | zero => simp [trace] at ht
    | succ n =>
      simp only [trace, hs] at ht
      exact ih n k full ht hg hr
  | @mem s s' rf wb read acts e hs _ _ _ ih =>
    intro n k full ht hg hr
    cases n with
    | zero => simp [trace] at ht
    | succ n =>
      simp only [trace, hs] at ht
      split at ht
      · cases ht
      · cases ht' : trace step reads n (k + 1) (wb ((rf s').resp (reads k (rf s'))) s') with
        | none => rw [ht'] at ht; cases ht
        | some rest =>
          rw [ht'] at ht
          cases ht
          obtain ⟨r, rd, hrd, hgood⟩ := hg _ (List.mem_cons_self ..)
          cases hrd
          have hs₀ : SameReads (rf s') read (reads k (rf s')) := hr 0 _ _ (.inl rfl) hgood
          have hresp : (rf s').resp read = (rf s').resp (reads k (rf s')) := resp_congr hs₀
          obtain ⟨pre, post, hpre, hf, he⟩ := ih n (k + 1) rest (by rw [hresp]; exact ht')
            (fun act h => hg act (List.mem_cons_of_mem _ h))
            (fun j r rd h hgr => by
              have := hr (j + 1) r rd (by simpa using h) hgr
              rwa [show k + (j + 1) = k + 1 + j by omega] at this)
          exact ⟨_ :: pre, post, by rw [hpre]; rfl, .cons (.mem hs₀.symm) hf, he⟩
  | @memUnsupported s s' rf wb read hs _ hu =>
    intro n k full ht hg hr
    cases n with
    | zero => simp [trace] at ht
    | succ n =>
      simp only [trace, hs] at ht
      split at ht
      · cases ht
      · rename_i hne
        cases ht' : trace step reads n (k + 1) (wb ((rf s').resp (reads k (rf s'))) s') with
        | none => rw [ht'] at ht; cases ht
        | some rest =>
          rw [ht'] at ht
          cases ht
          obtain ⟨r, rd, hrd, hgood⟩ := hg _ (List.mem_cons_self ..)
          cases hrd
          have hs₀ : SameReads (rf s') read (reads k (rf s')) := hr 0 _ _ (.inr rfl) hgood
          rw [unsupported_congr hs₀] at hu
          exact absurd hu hne
  | sync hs _ _ =>
    intro n k full ht _ _
    cases n with
    | zero => simp [trace] at ht
    | succ n => simp [trace, hs] at ht
  | collect hs _ _ =>
    intro n k full ht _ _
    cases n with
    | zero => simp [trace] at ht
    | succ n => simp [trace, hs] at ht
  | collectFail hs =>
    intro n k full ht _ _
    cases n with
    | zero => simp [trace] at ht
    | succ n => simp [trace, hs] at ht
  | async hs _ _ _ =>
    intro n k full ht _ _
    cases n with
    | zero => simp [trace] at ht
    | succ n => simp [trace, hs] at ht
  | asyncFail hs _ =>
    intro n k full ht _ _
    cases n with
    | zero => simp [trace] at ht
    | succ n => simp [trace, hs] at ht

end Run

end NV.Formal
