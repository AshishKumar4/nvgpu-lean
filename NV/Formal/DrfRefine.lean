import NV.Formal.Unique
import NV.Formal.Cand
import NV.Formal.Sim

/-!
# Refinement through data-race freedom

A kernel whose threads read only memory no thread writes, and write apart from one another, has
one outcome: each thread's run is the one that reads the initial memory (`Run.follows`), and the
final memory is the initial one with every thread's writes laid on it (`finalMem`). Two programs
of that kind whose writes leave the same global memory refine each other, whatever they do event
by event: a compiled kernel (SASS warps loading in their own order, reading parameters from a
constant bank) against its source (PTX threads loading parameters from parameter space).

* `Canonical W runs`: `runs` are the agents' traces reading the initial memory, their requests
  `Apart` from `W` (reading outside it, their read pieces covering what they read).
* `WritesIn W`: every write of every run of every agent lies in `W`, whatever its reads returned.
* `Candidate.exits`/`Candidate.final`: in every consistent candidate of such a program every run
  is the canonical one, and a finished candidate's memory is `finalMem` of the canonical events.
* `done_of_canonical`: the canonical events, when they are in program order, distinct where they
  write and apart from the writes where they read, are a done outcome leaving `finalMem`.
* `refines_of_canonical`: the composition, the PTX-to-SASS step of a compiler's correctness.
-/

namespace NV.Formal

open NV.PTX (Event)

variable {σ : Type} (P : Program σ)

/-! ## Reading the initial memory -/

/-- What lane `l` of agent `a`'s request `r` reads of memory `init`: the bytes at its location. -/
def Agent.initRead (a : Agent σ) (init : Loc → UInt8) (r : Req) (l : Nat) : List UInt8 :=
  match a.loc r l with
  | some loc => initBytes init (loc, r.readLen)
  | none => []

theorem Agent.initRead_length (a : Agent σ) (init : Loc → UInt8) {r : Req} {l : Nat}
    (h : r.active l = true) : (a.initRead init r l).length = r.readLen := by
  unfold Agent.initRead
  cases hl : a.loc r l with
  | some loc => simp [initBytes]
  | none =>
    simp only [Agent.loc, Option.map_eq_none_iff] at hl
    simp [Req.active, hl] at h

/-- Request `r` of agent `a` reads apart from `W`, and from memory alone: it never leaves the model,
its active lanes are the agent's, its read pieces cover what its lanes read, and they lie outside
`W`. -/
structure Agent.Apart (a : Agent σ) (W : Loc → Prop) (r : Req) : Prop where
  supported : ∀ read, r.unsupported read = false
  lanes : ∀ l, r.active l = true → l < a.lanes
  tiles : ∀ i < r.readLen, ∃ p ∈ r.pieces, p.write = false ∧ p.off ≤ i ∧ i < p.off + p.size
  outside : ∀ l loc, a.loc r l = some loc → ∀ p ∈ r.pieces, p.write = false →
    ¬ W { loc with addr := loc.addr + p.off }

/-- `runs` are the traces of `P`'s agents, one each in order, reading `P`'s initial memory, each
request apart from `W`. -/
structure Program.Canonical (W : Loc → Prop) (runs : List (List Act)) : Prop where
  length : runs.length = P.agents.length
  traced : ∀ p ∈ P.agents.zip runs, ∃ n, trace P.step (fun _ => p.1.initRead P.mem) n 0 p.1.init = some p.2
  apart : ∀ p ∈ P.agents.zip runs, ∀ act ∈ p.2, ∃ r rd, act = .mem r rd ∧ p.1.Apart W r

/-- Every write of every run of `P`'s agents lies in `W`, whatever the run's reads returned. -/
def Program.WritesIn (W : Loc → Prop) : Prop :=
  ∀ a ∈ P.agents, ∀ acts e, Run P.step a.init acts e →
    ∀ v ∈ P.agentEvents a (fun _ => 0) acts ++ P.asyncEvents a (fun _ => 0) {} acts,
      v.e.isWrite = true → W v.loc

/-- The canonical runs as a candidate's runs: every one exits. -/
def exitRuns (runs : List (List Act)) : List (List Act × End) := runs.map (·, End.exit)

/-- The memory `evs` leave on `init`: at each byte, what the first write covering it wrote, or the
initial byte. -/
def finalMem (evs : List Ev) (init : Loc → UInt8) (l : Loc) : UInt8 :=
  match evs.find? (·.covers l) with
  | some v => v.val.getD (l.addr - v.loc.addr) 0
  | none => init l

/-- Writes to one location are one event. -/
def WritesApart (evs : List Ev) : Prop :=
  ∀ v ∈ evs, ∀ w ∈ evs, v.e.isWrite = true → w.e.isWrite = true → v.key = w.key → v = w

/-! ## Lists -/

theorem mem_zip_get {α β : Type} {l₁ : List α} {l₂ : List β} {i : Nat} (h₁ : i < l₁.length)
    (h₂ : i < l₂.length) : (l₁[i], l₂[i]) ∈ l₁.zip l₂ := by
  have h : i < (l₁.zip l₂).length := by rw [List.length_zip]; exact Nat.lt_min.2 ⟨h₁, h₂⟩
  rw [← List.getElem_zip (h := h)]
  exact List.getElem_mem h

theorem flatMap_zip_congr {α β γ : Type} (f : α × β → List γ) :
    ∀ {as : List α} {xs ys : List β}, xs.length = ys.length →
      (∀ i (h₁ : i < as.length) (h₂ : i < xs.length) (h₃ : i < ys.length),
        f (as[i], xs[i]) = f (as[i], ys[i])) →
      (as.zip xs).flatMap f = (as.zip ys).flatMap f
  | [], _, _, _, _ => by simp
  | _ :: _, [], [], _, _ => rfl
  | _ :: _, [], _ :: _, hl, _ => by simp at hl
  | _ :: _, _ :: _, [], hl, _ => by simp at hl
  | a :: as, x :: xs, y :: ys, hl, h => by
    have h0 := h 0 (by simp) (by simp) (by simp)
    simp only [List.getElem_cons_zero] at h0
    simp only [List.zip_cons_cons, List.flatMap_cons]
    rw [h0]
    congr 1
    exact flatMap_zip_congr f (by simpa using hl) fun i h₁ h₂ h₃ =>
      h (i + 1) (by simpa using h₁) (by simpa using h₂) (by simpa using h₃)

/-- Adjacent elements are related. -/
def adjacent {α : Type} (R : α → α → Bool) : List α → Bool
  | a :: b :: l => R a b && adjacent R (b :: l)
  | _ => true

theorem pairwise_of_adjacent {α : Type} {R : α → α → Bool} (htr : ∀ a b c, R a b = true → R b c = true → R a c = true) :
    ∀ l, adjacent R l = true → l.Pairwise (fun a b => R a b = true)
  | [], _ => .nil
  | [_], _ => List.pairwise_singleton _ _
  | a :: b :: l, h => by
    simp only [adjacent, Bool.and_eq_true] at h
    have ih := pairwise_of_adjacent htr (b :: l) h.2
    refine List.Pairwise.cons (fun c hc => ?_) ih
    rcases List.mem_cons.1 hc with rfl | hc
    · exact h.1
    · exact htr _ _ _ h.1 (List.rel_of_pairwise_cons ih hc)

theorem eq_of_pairwise {α β : Type} {f : α → β} {R : β → β → Prop} (hR : ∀ b, ¬ R b b) :
    ∀ {l : List α}, l.Pairwise (fun a b => R (f a) (f b)) → ∀ {v w : α}, v ∈ l → w ∈ l →
      f v = f w → v = w
  | [], _, _, _, hv, _, _ => by cases hv
  | x :: l, h, v, w, hv, hw, he => by
    rw [List.pairwise_cons] at h
    rcases List.mem_cons.1 hv with rfl | hv' <;> rcases List.mem_cons.1 hw with rfl | hw'
    · rfl
    · exact absurd (he ▸ h.1 w hw') (hR _)
    · exact absurd (he ▸ h.1 v hv') (hR _)
    · exact eq_of_pairwise hR h.2 hv' hw' he

/-! ## Events -/

theorem eq_of_aligned {x y s : Nat} (hx : x % s = 0) (hy : y % s = 0) (h₁ : x < y + s)
    (h₂ : y < x + s) : x = y := by
  rcases Nat.le_total x y with hle | hle
  · have hd : (y - x) % s = 0 := Nat.sub_mod_eq_zero_of_mod_eq (hy.trans hx.symm)
    have := Nat.eq_zero_of_dvd_of_lt (Nat.dvd_of_mod_eq_zero hd) (by omega)
    omega
  · have hd : (x - y) % s = 0 := Nat.sub_mod_eq_zero_of_mod_eq (hx.trans hy.symm)
    have := Nat.eq_zero_of_dvd_of_lt (Nat.dvd_of_mod_eq_zero hd) (by omega)
    omega

/-- Memory events all of one size `s`, each at a multiple of `s`, overlap only where equal. -/
theorem uniform_of_aligned {evs : List Ev} (s : Nat)
    (h : ∀ v ∈ evs, v.e.isMem = true → v.size = s ∧ v.loc.addr % s = 0) : Uniform evs := by
  intro a ha b hb ho
  obtain ⟨hma, hmb, hsp, how, h₁, h₂⟩ := overlaps_iff.1 ho
  obtain ⟨hsa, hal⟩ := h a ha hma
  obtain ⟨hsb, hbl⟩ := h b hb hmb
  rw [hsb] at h₁
  rw [hsa] at h₂
  have hx := eq_of_aligned hal hbl h₁ h₂
  have hloc : a.loc = b.loc := by
    show (⟨a.loc.space, a.loc.owner, a.loc.addr⟩ : Loc) = ⟨b.loc.space, b.loc.owner, b.loc.addr⟩
    rw [hsp, how, hx]
  simp only [Ev.key, hloc, hsa, hsb]

theorem isMem_of_isWrite {v : Ev} (h : v.e.isWrite = true) : v.e.isMem = true := by
  simp [Event.isMem, h]

theorem isMem_of_isRead {v : Ev} (h : v.e.isRead = true) : v.e.isMem = true := by
  simp [Event.isMem, h]

theorem key_of_covers {evs : List Ev} (hu : Uniform evs) {v w : Ev} (hv : v ∈ evs) (hw : w ∈ evs)
    {l : Loc} (h₁ : v.covers l = true) (h₂ : w.covers l = true) : v.key = w.key := by
  apply hu v hv w hw
  rw [covers_iff] at h₁ h₂
  rw [overlaps_iff]
  exact ⟨isMem_of_isWrite h₁.1, isMem_of_isWrite h₂.1, h₁.2.1.trans h₂.2.1.symm,
    h₁.2.2.1.trans h₂.2.2.1.symm, by omega, by omega⟩

theorem finalMem_of_covers {evs : List Ev} {init : Loc → UInt8} {l : Loc} {v : Ev} (hv : v ∈ evs)
    (hc : v.covers l = true) (huniq : ∀ w ∈ evs, w.covers l = true → w = v) :
    finalMem evs init l = v.val.getD (l.addr - v.loc.addr) 0 := by
  unfold finalMem
  cases hf : evs.find? (·.covers l) with
  | none => exact absurd hc (List.find?_eq_none.1 hf v hv)
  | some w =>
    have hcw : w.covers l = true := by simpa using List.find?_some hf
    have := huniq w (List.mem_of_find?_eq_some hf) hcw
    subst this
    rfl

theorem finalMem_of_none {evs : List Ev} {init : Loc → UInt8} {l : Loc}
    (h : ∀ w ∈ evs, w.covers l = false) : finalMem evs init l = init l := by
  unfold finalMem
  rw [List.find?_eq_none.2 fun w hw => by simp [h w hw]]

/-- A read piece of a request lies within what the request reads. -/
theorem read_fit (r : Req) {p : Piece} (hp : p ∈ r.pieces) (hw : p.write = false) :
    p.off + p.size ≤ r.readLen := by
  have hrl : r.readLen = r.bytes := by
    simp only [Req.readLen]
    rw [if_pos]
    exact List.any_eq_true.2 ⟨p, hp, by simp [hw]⟩
  rw [hrl]
  cases hop : r.op <;> simp only [Req.pieces, hop] at hp
  case ld | st =>
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
    simp only [List.mem_range] at hj
    show j * r.granule + r.granule ≤ r.bytes
    calc j * r.granule + r.granule = (j + 1) * r.granule := (Nat.succ_mul j r.granule).symm
      _ ≤ (r.bytes / r.granule) * r.granule := Nat.mul_le_mul_right _ hj
      _ ≤ r.bytes := Nat.div_mul_le_self _ _
  all_goals
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> simp_all

theorem extract_initBytes (init : Loc → UInt8) (loc : Loc) {n off size : Nat} (h : off + size ≤ n) :
    (initBytes init (loc, n)).extract off (off + size) =
      initBytes init ({ loc with addr := loc.addr + off }, size) := by
  apply List.ext_getElem
  · simp [initBytes]; omega
  · intro i h₁ h₂
    simp [initBytes, List.extract_eq_drop_take, Nat.add_assoc]

/-- **Reads of a run reading memory `init` read `init`.** -/
theorem read_val_init (a : Agent σ) (init : Loc → UInt8) :
    ∀ (ctr : Nat → Nat) (acts : List Act),
      (∀ act ∈ acts, ∃ r rd, act = .mem r rd ∧ SameReads r rd (a.initRead init r)) →
      ∀ v ∈ P.agentEvents a ctr acts, v.e.isRead = true → v.val = initBytes init v.key
  | _, [], _, v, hv, _ => by simp [Program.agentEvents] at hv
  | ctr, act :: acts, h, v, hv, hr => by
    simp only [Program.agentEvents, List.mem_append] at hv
    rcases hv with hv | hv
    · obtain ⟨r, rd, rfl, hs⟩ := h act (List.mem_cons_self ..)
      simp only [Program.actEvents, List.mem_flatMap, List.mem_range] at hv
      obtain ⟨l, _, hv⟩ := hv
      split at hv
      · rename_i loc hloc
        obtain ⟨⟨p, i⟩, hi, rfl⟩ := List.mem_map.1 hv
        have hp : p ∈ r.pieces := List.fst_mem_of_mem_zipIdx hi
        have hw : p.write = false := by
          cases hpw : p.write
          · rfl
          · simp [Req.event, hpw, Event.isRead] at hr
        simp only [hw, Bool.false_eq_true, ↓reduceIte, Ev.key]
        have hinit : a.initRead init r l = initBytes init (loc, r.readLen) := by
          unfold Agent.initRead; rw [hloc]
        rw [hs l (active_of_loc hloc), hinit]
        exact extract_initBytes init loc (read_fit r hp hw)
      · simp at hv
    · exact read_val_init a init _ acts (fun act h' => h act (List.mem_cons_of_mem _ h')) v hv hr

/-- The events of an act of a run are among the run's. -/
theorem actEvents_sub (a : Agent σ) : ∀ (ctr : Nat → Nat) (acts : List Act) {act : Act}, act ∈ acts →
    ∃ ctr', ∀ v ∈ P.actEvents a ctr' act, v ∈ P.agentEvents a ctr acts
  | _, [], _, h => by cases h
  | ctr, x :: xs, act, h => by
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨ctr, fun v hv => by simp only [Program.agentEvents]; exact List.mem_append_left _ hv⟩
    · obtain ⟨c', hc⟩ := actEvents_sub a _ xs h
      exact ⟨c', fun v hv => by simp only [Program.agentEvents]; exact List.mem_append_right _ (hc v hv)⟩

/-- A request's lane reads what its read pieces read. -/
theorem eq_initBytes {bs : List UInt8} {r : Req} {init : Loc → UInt8} {loc : Loc}
    (hlen : bs.length = r.readLen)
    (ht : ∀ i < r.readLen, ∃ p ∈ r.pieces, p.write = false ∧ p.off ≤ i ∧ i < p.off + p.size)
    (hp : ∀ p ∈ r.pieces, p.write = false →
      bs.extract p.off (p.off + p.size) = initBytes init ({ loc with addr := loc.addr + p.off }, p.size)) :
    bs = initBytes init (loc, r.readLen) := by
  apply List.ext_getElem
  · simp [initBytes, hlen]
  · intro i h₁ _
    obtain ⟨p, hp', hw, hlo, hhi⟩ := ht i (hlen ▸ h₁)
    have hk : i - p.off < p.size := by omega
    have e : bs[i]? = some (init { loc with addr := loc.addr + i }) := by
      simpa [List.extract_eq_drop_take, initBytes, hk, show p.off + (i - p.off) = i by omega,
        show loc.addr + p.off + (i - p.off) = loc.addr + i by omega] using
        congrArg (·[i - p.off]?) (hp p hp' hw)
    simp only [initBytes, List.getElem_map, List.getElem_range]
    simpa [List.getElem?_eq_getElem h₁] using e

theorem asyncEvents_mem (a : Agent σ) {acts : List Act} (h : ∀ act ∈ acts, ∃ r rd, act = Act.mem r rd) :
    P.asyncEvents a (fun _ => 0) {} acts = [] :=
  Program.asyncEvents_plain P a _ _ acts fun act hact => by
    obtain ⟨r, rd, rfl⟩ := h act hact; rfl

/-! ## Candidates of a program reading memory nothing writes -/

section Candidate

variable {P} {W : Loc → Prop}

theorem Candidate.writes_in (c : Candidate P) (hw : P.WritesIn W) {v : Ev} (hv : v ∈ c.evs)
    (hwr : v.e.isWrite = true) : W v.loc := by
  have hv' := c.perm.mem_iff.1 hv
  simp only [Program.events, List.mem_flatMap] at hv'
  obtain ⟨⟨a, acts, e⟩, hp, hv'⟩ := hv'
  exact hw a (List.of_mem_zip hp).1 acts e (c.runs_ok _ hp) v hv' hwr

/-- A read outside `W` reads the initial bytes. -/
theorem Candidate.read_init (c : Candidate P) (hc : c.exec.consistent = true) (hw : P.WritesIn W)
    {i : Fin c.evs.length} (hr : c.evs[i].e.isRead = true) (ho : ¬ W c.evs[i].loc) :
    c.evs[i].val = initBytes P.mem c.evs[i].key := by
  rcases c.source hc hr with ⟨_, hv⟩ | ⟨w, _, _, hww, hk⟩
  · exact hv
  · exfalso
    apply ho
    have hloc : c.evs[w].loc = c.evs[i].loc := congrArg Prod.fst hk
    rw [← hloc]
    exact c.writes_in hw (List.getElem_mem _) hww

/-- A request apart from `W` in a run of a consistent candidate reads the initial memory. -/
theorem Candidate.reads_init (c : Candidate P) (hc : c.exec.consistent = true) (hw : P.WritesIn W)
    {a : Agent σ} {acts : List Act} {e : End} (hp' : (a, acts, e) ∈ P.agents.zip c.runs)
    {r : Req} {read : Nat → List UInt8} (hm : Act.mem r read ∈ acts) (ha : a.Apart W r) :
    SameReads r read (a.initRead P.mem r) := by
  intro l hact
  have hrun := c.runs_ok _ hp'
  obtain ⟨loc, hloc⟩ : ∃ loc, a.loc r l = some loc := by
    simp only [Agent.loc]
    simp only [Req.active, Option.isSome_iff_exists] at hact
    obtain ⟨x, hx⟩ := hact
    exact ⟨_, by rw [hx]; rfl⟩
  have hinit : a.initRead P.mem r l = initBytes P.mem (loc, r.readLen) := by
    unfold Agent.initRead; rw [hloc]
  rw [hinit]
  apply eq_initBytes (Run.read_length hrun (.inl hm) l hact) ha.tiles
  intro p hp hpw
  obtain ⟨ctr, hsub⟩ := actEvents_sub P a (fun _ => 0) acts hm
  obtain ⟨k, hk, hpk⟩ := List.mem_iff_getElem.1 hp
  have hz : (p, k) ∈ r.pieces.zipIdx := List.mem_zipIdx_iff_getElem?.2 (by rw [List.getElem?_eq_getElem hk, hpk])
  obtain ⟨v, hv, hvr, hvk, hvv⟩ : ∃ v ∈ r.laneEvents l (a.tid + l) (ctr (a.tid + l)) loc (read l),
      v.e.isRead = true ∧ v.key = ({ loc with addr := loc.addr + p.off }, p.size) ∧
      v.val = (read l).extract p.off (p.off + p.size) :=
    ⟨_, List.mem_map.2 ⟨(p, k), hz, rfl⟩, by simp [Req.event, hpw, Event.isRead], rfl, by simp [hpw]⟩
  have hva : v ∈ P.actEvents a ctr (.mem r read) := by
    simp only [Program.actEvents, List.mem_flatMap, List.mem_range]
    exact ⟨l, active_lt hact, by rw [hloc]; exact hv⟩
  have hin : v ∈ c.evs := c.perm.mem_iff.2 (by
    simp only [Program.events, List.mem_flatMap]
    exact ⟨(a, acts, e), hp', List.mem_append_left _ (hsub _ hva)⟩)
  obtain ⟨i, hi⟩ := c.index hin
  have hrd : c.evs[i].e.isRead = true := by rw [hi]; exact hvr
  have hout : ¬ W c.evs[i].loc := by
    rw [hi, show v.loc = { loc with addr := loc.addr + p.off } from congrArg Prod.fst hvk]
    exact ha.outside l loc hloc p hp hpw
  have := c.read_init hc hw hrd hout
  rw [hi, hvv, hvk] at this
  exact this

/-- **Every run of a consistent candidate is the canonical one**, and it exits. -/
theorem Candidate.exits (c : Candidate P) (hc : c.exec.consistent = true) (hv : c.Valid)
    (hw : P.WritesIn W) {runs : List (List Act)} (hcan : P.Canonical W runs) :
    ∀ i (h : i < P.agents.length), (c.runs[i]'(c.length ▸ h)).2 = .exit ∧
      Act.Agrees (runs[i]'(hcan.length ▸ h)) (c.runs[i]'(c.length ▸ h)).1 := by
  have each : ∀ i (h : i < P.agents.length), (c.runs[i]'(c.length ▸ h)).2 = .stop ∨
      ((c.runs[i]'(c.length ▸ h)).2 = .exit ∧
        Act.Agrees (runs[i]'(hcan.length ▸ h)) (c.runs[i]'(c.length ▸ h)).1) := by
    intro i h
    have hpc := mem_zip_get h (c.length ▸ h : i < c.runs.length)
    have hpr := mem_zip_get h (hcan.length ▸ h : i < runs.length)
    obtain ⟨n, ht⟩ := hcan.traced _ hpr
    obtain ⟨pre, post, hpre, hf, he⟩ := Run.follows (good := P.agents[i].Apart W) (c.runs_ok _ hpc) n 0 _ ht
      (hcan.apart _ hpr)
      (fun j r rd hj hg => by
        rcases hj with hj | hj
        · exact c.reads_init hc hw hpc (List.mem_of_getElem? hj) hg
        · exact absurd (Run.fail_unsupported (c.runs_ok _ hpc) (List.mem_of_getElem? hj))
            (by simp [hg.supported rd]))
    rcases he with he | ⟨he, rfl⟩
    · exact .inl he
    · refine .inr ⟨he, ?_⟩
      simp only [List.append_nil] at hpre
      rw [hpre]
      exact hf
  have nostop : ∀ i (h : i < P.agents.length), (c.runs[i]'(c.length ▸ h)).2 ≠ .stop := by
    intro i h hs
    obtain ⟨re, hre, hne, hns⟩ := hv.2 ⟨_, List.getElem_mem _, hs⟩
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hre
    rcases each j (c.length ▸ hj) with h' | ⟨h', -⟩
    · exact hns h'
    · exact hne h'
  intro i h
  rcases each i h with h' | h'
  · exact absurd h' (nostop i h)
  · exact h'

theorem Candidate.events_eq (c : Candidate P) (hc : c.exec.consistent = true) (hv : c.Valid)
    (hw : P.WritesIn W) {runs : List (List Act)} (hcan : P.Canonical W runs) :
    P.events c.runs = P.events (exitRuns runs) := by
  have hex := c.exits hc hv hw hcan
  unfold Program.events
  apply flatMap_zip_congr _ (by simp [exitRuns, c.length, hcan.length])
  intro i h₁ h₂ h₃
  obtain ⟨_, hf⟩ := hex i h₁
  have hpr := mem_zip_get h₁ (hcan.length ▸ h₁ : i < runs.length)
  have hmem : ∀ act ∈ runs[i]'(hcan.length ▸ h₁), ∃ r rd, act = Act.mem r rd := fun act hact => by
    obtain ⟨r, rd, rfl, -⟩ := hcan.apart _ hpr act hact; exact ⟨r, rd, rfl⟩
  have he : (exitRuns runs)[i]'h₃ = (runs[i]'(hcan.length ▸ h₁), End.exit) := by simp [exitRuns]
  rw [he]
  show P.agentEvents P.agents[i] (fun _ => 0) (c.runs[i]'h₂).1 ++
      P.asyncEvents P.agents[i] (fun _ => 0) {} (c.runs[i]'h₂).1 =
    P.agentEvents P.agents[i] (fun _ => 0) (runs[i]'(hcan.length ▸ h₁)) ++
      P.asyncEvents P.agents[i] (fun _ => 0) {} (runs[i]'(hcan.length ▸ h₁))
  rw [← agentEvents_congr P _ hf, asyncEvents_mem P _ hmem, asyncEvents_mem P _ (agree_mem hf)]

/-- **A finished candidate leaves the canonical events' final memory.** -/
theorem Candidate.final (c : Candidate P) (hc : c.exec.consistent = true) (hv : c.Valid)
    (hw : P.WritesIn W) {runs : List (List Act)} (hcan : P.Canonical W runs)
    (hwa : WritesApart (P.events (exitRuns runs))) {m : Loc → UInt8} (hy : c.Yields (.done m)) :
    ∀ l, m l = finalMem (P.events (exitRuns runs)) P.mem l := by
  obtain ⟨-, hu, hf⟩ := hy
  have hperm : c.evs.Perm (P.events (exitRuns runs)) := c.events_eq hc hv hw hcan ▸ c.perm
  intro l
  rcases hf l with ⟨i, hcov, -, hm⟩ | ⟨hnone, hm⟩
  · rw [hm]
    symm
    apply finalMem_of_covers (hperm.mem_iff.1 (List.getElem_mem _)) hcov
    intro w hw' hcw
    have hwc := hperm.mem_iff.2 hw'
    exact hwa _ hw' _ (hperm.mem_iff.1 (List.getElem_mem _)) (covers_iff.1 hcw).1 (covers_iff.1 hcov).1
      (key_of_covers hu hwc (List.getElem_mem _) hcw hcov)
  · rw [hm, finalMem_of_none]
    intro w hw'
    obtain ⟨j, hj⟩ := c.index (hperm.mem_iff.2 hw')
    rw [← hj]
    exact hnone j

/-- **Such a program neither faults nor leaves the model.** -/
theorem Candidate.done (c : Candidate P) (hc : c.exec.consistent = true) (hv : c.Valid)
    (hw : P.WritesIn W) {runs : List (List Act)} (hcan : P.Canonical W runs)
    (hu : Uniform (P.events (exitRuns runs))) {o : Outcome} (hy : c.Yields o) : ∃ m, o = .done m := by
  have hex := c.exits hc hv hw hcan
  have hall : ∀ re ∈ c.runs, re.2 = .exit := fun re hre => by
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hre
    exact (hex j (c.length ▸ hj)).1
  cases o with
  | done m => exact ⟨m, rfl⟩
  | fault msg =>
    obtain ⟨re, hre, he⟩ := hy
    rw [hall re hre] at he; cases he
  | unsupported msg =>
    rcases hy with ⟨re, hre, he⟩ | ⟨hnu, -⟩
    · rw [hall re hre] at he; cases he
    · exfalso
      apply hnu
      have hperm : c.evs.Perm (P.events (exitRuns runs)) := c.events_eq hc hv hw hcan ▸ c.perm
      intro a ha b hb
      exact hu a (hperm.mem_iff.1 ha) b (hperm.mem_iff.1 hb)

end Candidate

/-! ## The canonical candidate -/

/-- Each thread's events in program order: a thread's earlier event in the list is earlier in it. -/
def InOrder (v w : Ev) : Prop := v.e.thread = w.e.thread → v.seq < w.seq

theorem laneEvents_thread {r : Req} {lane t k : Nat} {l : Loc} {bs : List UInt8} {v : Ev}
    (h : v ∈ r.laneEvents lane t k l bs) : v.e.thread = t := by
  obtain ⟨⟨p, i⟩, _, rfl⟩ := List.mem_map.1 h
  rfl

theorem laneEvents_inOrder (r : Req) (lane t k : Nat) (l : Loc) (bs : List UInt8) :
    (r.laneEvents lane t k l bs).Pairwise InOrder := by
  unfold Req.laneEvents
  rw [List.pairwise_map]
  exact (zipIdx_lt r.pieces 0).imp fun h _ => by simp only; omega

theorem laneMatch_thread {a : Agent σ} {r : Req} {ctr : Nat → Nat} {rd : Nat → List UInt8} {l : Nat}
    {x : Ev} (hx : x ∈ match a.loc r l with
      | some loc => r.laneEvents l (a.tid + l) (ctr (a.tid + l)) loc (rd l)
      | none => []) : x.e.thread = a.tid + l ∧ r.active l = true := by
  split at hx
  · rename_i loc hloc
    exact ⟨laneEvents_thread hx, active_of_loc hloc⟩
  · cases hx

theorem actEvents_inOrder (a : Agent σ) (ctr : Nat → Nat) (r : Req) (rd : Nat → List UInt8) :
    (P.actEvents a ctr (.mem r rd)).Pairwise InOrder := by
  simp only [Program.actEvents]
  rw [List.pairwise_flatMap]
  refine ⟨fun l _ => ?_, List.pairwise_lt_range.imp fun {l l'} hlt => ?_⟩
  · split
    · exact laneEvents_inOrder ..
    · exact .nil
  · intro x hx y hy ht
    have h₁ := (laneMatch_thread hx).1
    have h₂ := (laneMatch_thread hy).1
    omega

theorem agentEvents_inOrder (a : Agent σ) : ∀ (ctr : Nat → Nat) (acts : List Act),
    (∀ act ∈ acts, ∃ r rd, act = Act.mem r rd) → (P.agentEvents a ctr acts).Pairwise InOrder
  | _, [], _ => .nil
  | ctr, act :: acts, h => by
    obtain ⟨r, rd, rfl⟩ := h act (List.mem_cons_self ..)
    simp only [Program.agentEvents]
    rw [List.pairwise_append]
    refine ⟨actEvents_inOrder P a ctr r rd,
      agentEvents_inOrder a _ acts (fun x hx => h x (List.mem_cons_of_mem _ hx)), ?_⟩
    intro x hx y hy ht
    have h₁ := actEvents_seq P a ctr _ hx
    have h₂ := agentEvents_seq P a _ acts hy
    rw [ht] at h₁
    omega

/-- An agent's events are its lanes' threads'. -/
theorem agentEvents_thread (a : Agent σ) : ∀ (ctr : Nat → Nat) (acts : List Act),
    (∀ act ∈ acts, ∃ r rd, act = Act.mem r rd ∧ ∀ l, r.active l = true → l < a.lanes) →
    ∀ v ∈ P.agentEvents a ctr acts, a.tid ≤ v.e.thread ∧ v.e.thread < a.tid + a.lanes
  | _, [], _, v, hv => by simp [Program.agentEvents] at hv
  | ctr, act :: acts, h, v, hv => by
    simp only [Program.agentEvents, List.mem_append] at hv
    rcases hv with hv | hv
    · obtain ⟨r, rd, rfl, hl⟩ := h act (List.mem_cons_self ..)
      simp only [Program.actEvents, List.mem_flatMap, List.mem_range] at hv
      obtain ⟨l, _, hv⟩ := hv
      obtain ⟨ht, ha⟩ := laneMatch_thread hv
      have := hl l ha
      omega
    · exact agentEvents_thread a _ acts (fun x hx => h x (List.mem_cons_of_mem _ hx)) v hv

theorem pairwise_zip_fst {α β : Type} {R : α → α → Prop} :
    ∀ {l₁ : List α} {l₂ : List β}, l₁.Pairwise R → (l₁.zip l₂).Pairwise (fun x y => R x.1 y.1)
  | [], _, _ => by simp
  | _ :: _, [], _ => by simp
  | a :: l₁, b :: l₂, h => by
    rw [List.pairwise_cons] at h
    simp only [List.zip_cons_cons, List.pairwise_cons]
    exact ⟨fun p hp => h.1 _ (List.of_mem_zip hp).1, pairwise_zip_fst h.2⟩

theorem exitRuns_mem {runs : List (List Act)} {p : Agent σ × List Act × End}
    (hp : p ∈ P.agents.zip (exitRuns runs)) : ∃ q ∈ P.agents.zip runs, p = (q.1, q.2, End.exit) := by
  simp only [exitRuns, List.zip_map_right, List.mem_map] at hp
  obtain ⟨q, hq, rfl⟩ := hp
  exact ⟨q, hq, rfl⟩

/-- **A program's canonical events are in each thread's program order**, its agents' threads apart. -/
theorem events_inOrder (hd : P.Disjoint) {runs : List (List Act)}
    (hr : ∀ p ∈ P.agents.zip runs, ∀ act ∈ p.2,
      ∃ r rd, act = Act.mem r rd ∧ ∀ l, r.active l = true → l < p.1.lanes) :
    (P.events (exitRuns runs)).Pairwise InOrder := by
  have hm : ∀ q ∈ P.agents.zip runs, ∀ act ∈ q.2, ∃ r rd, act = Act.mem r rd := fun q hq act h => by
    obtain ⟨r, rd, rfl, -⟩ := hr q hq act h; exact ⟨r, rd, rfl⟩
  have hev : ∀ q ∈ P.agents.zip runs, ∀ v ∈ (match (q.1, q.2, End.exit) with
      | (a, acts, _) => P.agentEvents a (fun _ => 0) acts ++ P.asyncEvents a (fun _ => 0) {} acts),
      v ∈ P.agentEvents q.1 (fun _ => 0) q.2 := fun q hq v hv => by
    have hv' : v ∈ P.agentEvents q.1 (fun _ => 0) q.2 ++ P.asyncEvents q.1 (fun _ => 0) {} q.2 := hv
    rw [asyncEvents_mem P _ (hm q hq), List.append_nil] at hv'
    exact hv'
  unfold Program.events
  rw [List.pairwise_flatMap]
  refine ⟨fun p hp => ?_, (pairwise_zip_fst hd).imp_of_mem fun {x y} hx hy hxy => ?_⟩
  · obtain ⟨q, hq, rfl⟩ := exitRuns_mem P hp
    show (P.agentEvents q.1 (fun _ => 0) q.2 ++ P.asyncEvents q.1 (fun _ => 0) {} q.2).Pairwise InOrder
    rw [asyncEvents_mem P _ (hm q hq), List.append_nil]
    exact agentEvents_inOrder P q.1 _ q.2 (hm q hq)
  · obtain ⟨q, hq, rfl⟩ := exitRuns_mem P hx
    obtain ⟨q', hq', rfl⟩ := exitRuns_mem P hy
    intro v hv w hw ht
    have tv := agentEvents_thread P q.1 _ q.2 (hr q hq) v (hev q hq v hv)
    have tw := agentEvents_thread P q'.1 _ q'.2 (hr q' hq') w (hev q' hq' w hw)
    exfalso
    simp only at hxy
    omega

/-- What makes the canonical events a done outcome besides their order: each a plain access (no
barrier, read-modify-write or asynchronous issue), all of one aligned size `s`, writing inside `W`
and reading outside it, and no two writing one location. -/
structure Plain (W : Loc → Bool) (s : Nat) (evs : List Ev) : Prop where
  plain : ∀ v ∈ evs, v.rmwRead = false ∧ v.after = [] ∧ v.arrives = false ∧ v.waits = false
  aligned : ∀ v ∈ evs, v.e.isMem = true → v.size = s ∧ v.loc.addr % s = 0
  writes : ∀ v ∈ evs, v.e.isWrite = true → W v.loc = true
  reads : ∀ v ∈ evs, v.e.isRead = true → W v.loc = false
  apart : WritesApart evs

/-- **Plain events read by a canonical run are a done outcome** leaving their final memory. -/
theorem done_of_events {WP : Loc → Prop} {W : Loc → Bool} {s : Nat} {runs : List (List Act)}
    (hcan : P.Canonical WP runs) (hd : P.Disjoint) {evs : List Ev} (hevs : P.events (exitRuns runs) = evs)
    (hpl : Plain W s evs) : Outcomes P (.done (finalMem evs P.mem)) := by
  have hord : evs.Pairwise InOrder := hevs ▸ events_inOrder P hd fun q hq act hact => by
    obtain ⟨r, rd, rfl, ha⟩ := hcan.apart q hq act hact
    exact ⟨r, rd, rfl, ha.lanes⟩
  have hnodup : evs.Nodup := hord.imp fun h he => by
    subst he
    exact absurd (h rfl) (Nat.lt_irrefl _)
  have hruns : ∀ p ∈ P.agents.zip (exitRuns runs), ∃ q ∈ P.agents.zip runs, p = (q.1, q.2, End.exit) :=
    fun p hp => exitRuns_mem P hp
  have hmemq : ∀ q ∈ P.agents.zip runs, ∀ act ∈ q.2, ∃ r rd, act = Act.mem r rd := by
    intro q hq act hact
    obtain ⟨r, rd, rfl, -⟩ := hcan.apart q hq act hact
    exact ⟨r, rd, rfl⟩
  have hreads : ∀ v ∈ evs, v.e.isRead = true → v.val = initBytes P.mem v.key := by
    intro v hv hr
    rw [← hevs] at hv
    simp only [Program.events, List.mem_flatMap] at hv
    obtain ⟨p, hp, hv⟩ := hv
    obtain ⟨q, hq, rfl⟩ := hruns p hp
    obtain ⟨n, ht⟩ := hcan.traced q hq
    rcases List.mem_append.1 hv with hv | hv
    · refine read_val_init P q.1 P.mem _ q.2 (fun act hact => ?_) v hv hr
      obtain ⟨j, r, rfl⟩ := trace_acts n 0 _ _ ht act hact
      exact ⟨r, _, rfl, fun _ _ => rfl⟩
    · rw [asyncEvents_mem P _ (hmemq q hq)] at hv
      cases hv
  have plainAt : ∀ i : Fin evs.length, evs[i].rmwRead = false ∧ evs[i].after = [] ∧
      evs[i].arrives = false ∧ evs[i].waits = false := fun i => hpl.plain _ (List.getElem_mem i.isLt)
  have writeAt : ∀ i : Fin evs.length, evs[i].e.isWrite = true → W evs[i].loc = true :=
    fun i => hpl.writes _ (List.getElem_mem i.isLt)
  have readAt : ∀ i : Fin evs.length, evs[i].e.isRead = true → W evs[i].loc = false :=
    fun i => hpl.reads _ (List.getElem_mem i.isLt)
  have orderAt : ∀ i j : Fin evs.length, i < j → evs[i].e.thread = evs[j].e.thread →
      evs[i].seq < evs[j].seq :=
    fun i j hij => List.pairwise_iff_getElem.1 hord i j i.isLt j.isLt hij
  have hnw : ∀ v ∈ evs, ∀ u ∈ evs, u.e.isRead = true → v.isWriteTo u.key = false := by
    intro v hv u hu hr
    have h₂ := hpl.reads u hu hr
    cases hww : v.e.isWrite
    · simp [Ev.isWriteTo, hww]
    · have h₁ := hpl.writes v hv hww
      cases hk : (v.key == u.key)
      · simp [Ev.isWriteTo, hk]
      · have hl : v.loc = u.loc := congrArg Prod.fst (beq_iff_eq.1 hk)
        rw [hl, h₂] at h₁
        cases h₁
  have hperf : Performed evs P.mem := by
    refine ⟨fun i => (plainAt i).2.1, ?_, ?_, ?_, ?_, ?_⟩
    · intro i j hij ht hs
      rcases Nat.lt_or_gt_of_ne (Fin.val_ne_of_ne hij) with h | h
      · have := orderAt i j h ht
        omega
      · have := orderAt j i h ht.symm
        omega
    · intro i j hij ht hs
      exfalso
      have := orderAt i j hij ht
      omega
    · intro i hi
      rw [(plainAt i).1] at hi
      cases hi
    · intro i j hi
      rw [(plainAt i).2.2.1] at hi
      cases hi
    · intro i hr
      exact .inr ⟨fun w _ => hnw _ (List.getElem_mem _) _ (List.getElem_mem _) hr,
        hreads _ (List.getElem_mem _) hr⟩
  have hco : ∀ i j : Fin evs.length, coOf evs i j = false := by
    intro i j
    cases h : coOf evs i j
    · rfl
    · exfalso
      simp only [coOf, NV.Rel.get_ofFn, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
      obtain ⟨⟨⟨hwi, hwj⟩, hk⟩, hlt⟩ := h
      have he : evs[i] = evs[j] :=
        hpl.apart _ (List.getElem_mem i.isLt) _ (List.getElem_mem j.isLt) hwi hwj hk
      simp only [Fin.getElem_fin] at he
      have := (List.Nodup.getElem_inj hnodup).1 he
      exact absurd (Fin.ext this) (Fin.ne_of_lt hlt)
  refine ⟨{ runs := exitRuns runs
            length := by simp [exitRuns, hcan.length]
            runs_ok := ?_
            evs := evs
            perm := by rw [hevs]
            rf := rfOf evs, co := coOf evs, sc := scOf evs
            collects := ?_
            dep := readPo evs, dep_ok := fun _ _ hd => semDep_readPo P hd }, ⟨?_, ?_⟩, ?_, ?_⟩
  · intro p hp
    obtain ⟨q, hq, rfl⟩ := hruns p hp
    obtain ⟨n, ht⟩ := hcan.traced q hq
    exact run_of_trace (fun _ r l hl => q.1.initRead_length P.mem hl) n 0 _ _ ht
  · apply Program.collectsOk_nil
    simp only [Program.joined, List.flatMap_eq_nil_iff, List.filterMap_eq_nil_iff]
    intro x hx act hact
    obtain ⟨q, hq, rfl⟩ := hruns x hx
    obtain ⟨r, rd, rfl⟩ := hmemq q hq act hact
    rfl
  · intro v hv hk
    have := hpl.plain v hv
    simp [Ev.barKey, this.2.2.1, this.2.2.2] at hk
  · intro ⟨re, hre, hs⟩
    simp only [exitRuns, List.mem_map] at hre
    obtain ⟨_, _, rfl⟩ := hre
    cases hs
  · refine consistent_readPo hperf (fun i j ht hs => ?_) P.place
    rcases Nat.lt_trichotomy i.val j.val with hij | hij | hij
    · exact hij
    · have : i = j := Fin.ext hij
      subst this
      exact absurd hs (Nat.lt_irrefl _)
    · have := orderAt j i hij ht.symm
      omega
  · refine ⟨fun re hre => ?_, uniform_of_aligned s hpl.aligned, fun l => ?_⟩
    · simp only [exitRuns, List.mem_map] at hre
      obtain ⟨_, _, rfl⟩ := hre
      rfl
    · cases hf : evs.find? (·.covers l) with
      | some v =>
        obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 (List.mem_of_find?_eq_some hf)
        have hcv : evs[i].covers l = true := by simpa using List.find?_some hf
        refine .inl ⟨⟨i, hi⟩, hcv, fun j => hco _ j, ?_⟩
        simp [finalMem, hf]
      | none =>
        refine .inr ⟨fun i => ?_, by simp [finalMem, hf]⟩
        have := List.find?_eq_none.1 hf _ (List.getElem_mem i.isLt)
        simpa using this

theorem done_of_canonical {WP : Loc → Prop} {W : Loc → Bool} {s : Nat} {runs : List (List Act)}
    (hcan : P.Canonical WP runs) (hd : P.Disjoint) (hpl : Plain W s (P.events (exitRuns runs))) :
    Outcomes P (.done (finalMem (P.events (exitRuns runs)) P.mem)) :=
  done_of_events P hcan hd rfl hpl

/-! ## Final memories from writes -/

/-- The writes of `evs`: each one's location, size and bytes. -/
def writes (evs : List Ev) : List (Loc × Nat × List UInt8) :=
  (evs.filter (·.e.isWrite)).map fun v => (v.loc, v.size, v.val)

/-- Write `w` covers byte `l`. -/
def coversAt (w : Loc × Nat × List UInt8) (l : Loc) : Bool :=
  w.1.space == l.space && w.1.owner == l.owner && decide (w.1.addr ≤ l.addr) &&
    decide (l.addr < w.1.addr + w.2.1)

/-- What writes `ws` leave on `init`: `finalMem` of the events they are. -/
def finalOf (ws : List (Loc × Nat × List UInt8)) (init : Loc → UInt8) (l : Loc) : UInt8 :=
  match ws.find? (coversAt · l) with
  | some w => w.2.2.getD (l.addr - w.1.addr) 0
  | none => init l

theorem finalMem_eq (init : Loc → UInt8) (l : Loc) :
    ∀ evs : List Ev, finalMem evs init l = finalOf (writes evs) init l
  | [] => rfl
  | v :: evs => by
    have ih := finalMem_eq init l evs
    unfold finalMem finalOf writes at *
    cases hw : v.e.isWrite
    · have hc : v.covers l = false := by simp [Ev.covers, hw]
      simp only [List.find?_cons, hc, List.filter_cons, hw, Bool.false_eq_true, ↓reduceIte]
      exact ih
    · cases hc : v.covers l
      · have hc' : coversAt (v.loc, v.size, v.val) l = false := by
          simpa [Ev.covers, coversAt, hw, Bool.and_assoc] using hc
        simp only [List.find?_cons, hc, List.filter_cons, hw, ↓reduceIte, List.map_cons, hc']
        exact ih
      · have hc' : coversAt (v.loc, v.size, v.val) l = true := by
          simpa [Ev.covers, coversAt, hw, Bool.and_assoc] using hc
        simp only [List.find?_cons, hc, List.filter_cons, hw, ↓reduceIte, List.map_cons, hc']

/-- Events with the same writes leave the same final memory where the initial ones agree. -/
theorem finalMem_congr {E₁ E₂ : List Ev} {init₁ init₂ : Loc → UInt8} (hw : writes E₁ = writes E₂)
    {l : Loc} (hi : init₁ l = init₂ l) : finalMem E₁ init₁ l = finalMem E₂ init₂ l := by
  rw [finalMem_eq, finalMem_eq, hw]
  unfold finalOf
  cases (writes E₂).find? (coversAt · l) with
  | none => exact hi
  | some w => rfl

/-! ## Checks a kernel evaluates

Boolean forms of the hypotheses, for the kernel to evaluate on a launch's concrete programs
(`kernel_rfl`), each with the hypothesis it gives. -/

/-- `r` loads or stores: it never leaves the model. -/
def reqPlain (r : Req) : Bool := match r.op with | .ld | .st => true | _ => false

theorem unsupported_of_plain {r : Req} (h : reqPlain r = true) (read : Nat → List UInt8) :
    r.unsupported read = false := by
  unfold Req.unsupported
  unfold reqPlain at h
  cases hop : r.op <;> simp_all [MemOp.writes]

/-- `r`'s read pieces cover what its lanes read. -/
def tilesB (r : Req) : Bool :=
  (List.range r.readLen).all fun i =>
    r.pieces.any fun p => !p.write && decide (p.off ≤ i) && decide (i < p.off + p.size)

theorem tiles_of {r : Req} (h : tilesB r = true) :
    ∀ i < r.readLen, ∃ p ∈ r.pieces, p.write = false ∧ p.off ≤ i ∧ i < p.off + p.size := by
  intro i hi
  simp only [tilesB, List.all_eq_true, List.mem_range] at h
  obtain ⟨p, hp, hq⟩ := List.any_eq_true.1 (h i hi)
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hq
  exact ⟨p, hp, hq.1.1, hq.1.2, hq.2⟩

/-- Agent `a`'s request `r` reads outside `W`. -/
def outsideB (a : Agent σ) (W : Loc → Bool) (r : Req) : Bool :=
  (List.range r.addrs.size).all fun l => match a.loc r l with
    | some loc => r.pieces.all fun p => p.write || !W { loc with addr := loc.addr + p.off }
    | none => true

theorem outside_of {a : Agent σ} {W : Loc → Bool} {r : Req} (h : outsideB a W r = true) :
    ∀ l loc, a.loc r l = some loc → ∀ p ∈ r.pieces, p.write = false →
      ¬ W { loc with addr := loc.addr + p.off } = true := by
  intro l loc hl p hp hw
  simp only [outsideB, List.all_eq_true, List.mem_range] at h
  have h₁ := h l (active_lt (active_of_loc hl))
  simp only [hl] at h₁
  have h₂ := List.all_eq_true.1 h₁ p hp
  simp only [hw, Bool.false_or, Bool.not_eq_true'] at h₂
  simp [h₂]

/-- Agent `a`'s request `r` has no active lane beyond the agent's. -/
def lanesB (a : Agent σ) (r : Req) : Bool :=
  (List.range r.addrs.size).all fun l => !r.active l || decide (l < a.lanes)

theorem lanes_of {a : Agent σ} {r : Req} (h : lanesB a r = true) :
    ∀ l, r.active l = true → l < a.lanes := by
  intro l hl
  have := List.all_eq_true.1 h l (List.mem_range.2 (active_lt hl))
  simpa [hl] using this

def apartB (a : Agent σ) (W : Loc → Bool) (r : Req) : Bool :=
  reqPlain r && lanesB a r && tilesB r && outsideB a W r

theorem apart_of {a : Agent σ} {W : Loc → Bool} {r : Req} (h : apartB a W r = true) :
    a.Apart (fun l => W l = true) r := by
  simp only [apartB, Bool.and_eq_true] at h
  exact ⟨unsupported_of_plain h.1.1.1, lanes_of h.1.1.2, tiles_of h.1.2, outside_of h.2⟩

/-- The agents' threads in order and apart. -/
def Program.disjointB : Bool := adjacent (fun a b : Agent σ => decide (a.tid + a.lanes ≤ b.tid)) P.agents

theorem disjoint_of (h : P.disjointB = true) : P.Disjoint := by
  have hp := pairwise_of_adjacent (R := fun a b : Agent σ => decide (a.tid + a.lanes ≤ b.tid))
    (fun a b c h₁ h₂ => by simp only [decide_eq_true_eq] at *; omega) _ h
  exact hp.imp fun h => .inl (by simpa using h)

/-- Each agent's trace reading the initial memory: its acts, or none. -/
def Program.canonRun (n : Nat) (a : Agent σ) : List Act :=
  (trace P.step (fun _ => a.initRead P.mem) n 0 a.init).getD []

def Program.canonRuns (n : Nat) : List (List Act) := P.agents.map (P.canonRun n)

/-- Agent `a`'s trace reading the initial memory exits within `n` steps, its requests apart from
`W`. -/
def Program.canonAgentB (W : Loc → Bool) (n : Nat) (a : Agent σ) : Bool :=
  match trace P.step (fun _ => a.initRead P.mem) n 0 a.init with
  | some acts => acts.all fun act => match act with
    | .mem r _ => apartB a W r
    | _ => false
  | none => false

/-- Every agent's trace reading the initial memory exits within `n` steps, its requests apart from
`W`. -/
def Program.canonB (W : Loc → Bool) (n : Nat) : Bool := P.agents.all (P.canonAgentB W n)

theorem mem_zip_map {α β : Type} {l : List α} {f : α → β} {p : α × β} (h : p ∈ l.zip (l.map f)) :
    p.1 ∈ l ∧ p.2 = f p.1 := by
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 h
  constructor <;> simp [List.getElem_zip]

theorem canonical_of {W : Loc → Bool} {n : Nat} (h : P.canonB W n = true) :
    P.Canonical (fun l => W l = true) (P.canonRuns n) where
  length := by simp [Program.canonRuns]
  traced := by
    intro p hp
    obtain ⟨ha, he⟩ := mem_zip_map hp
    have hc := List.all_eq_true.1 h p.1 ha
    refine ⟨n, ?_⟩
    rw [he]
    simp only [Program.canonRun]
    cases ht : trace P.step (fun _ => p.1.initRead P.mem) n 0 p.1.init with
    | none => simp only [Program.canonAgentB, ht] at hc; cases hc
    | some acts => rfl
  apart := by
    intro p hp act hact
    obtain ⟨ha, he⟩ := mem_zip_map hp
    have hc := List.all_eq_true.1 h p.1 ha
    rw [he] at hact
    simp only [Program.canonRun] at hact
    cases ht : trace P.step (fun _ => p.1.initRead P.mem) n 0 p.1.init with
    | none => simp only [Program.canonAgentB, ht] at hc; cases hc
    | some acts =>
      simp only [Program.canonAgentB, ht, Option.getD_some] at hc hact
      obtain ⟨j, r, rfl⟩ := trace_acts n 0 _ _ ht act hact
      exact ⟨r, _, rfl, apart_of (List.all_eq_true.1 hc _ hact)⟩

/-- Reads returning `bytes k l i` as byte `i` of lane `l` of the `k`th request: as many as the request
reads, whatever they are. -/
def bytesReads (bytes : Nat → Nat → Nat → UInt8) : Nat → Req → Nat → List UInt8 :=
  fun k r l => (List.range r.readLen).map (bytes k l)

/-- Every agent's trace exits within `n` steps whatever bytes its reads return, writing only inside
`W`. -/
def Program.writesAgentB (W : Loc → Bool) (n : Nat) (bytes : Nat → Nat → Nat → UInt8) (a : Agent σ) :
    Bool :=
  match trace P.step (bytesReads bytes) n 0 a.init with
  | some acts => (P.agentEvents a (fun _ => 0) acts).all fun v => !v.e.isWrite || W v.loc
  | none => false

def Program.writesB (W : Loc → Bool) (n : Nat) (bytes : Nat → Nat → Nat → UInt8) : Bool :=
  P.agents.all (P.writesAgentB W n bytes)

theorem eq_range_getD {bs : List UInt8} {n : Nat} (h : bs.length = n) :
    bs = (List.range n).map fun i => bs.getD i 0 := by
  apply List.ext_getElem
  · simp [h]
  · intro i h₁ h₂
    simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h₁]

theorem writesIn_of {W : Loc → Bool} {n : Nat} (h : ∀ bytes, P.writesB W n bytes = true) :
    P.WritesIn (fun l => W l = true) := by
  intro a ha acts e hrun v hv hwr
  let readsOf : Nat → Nat → List UInt8 := fun j => match acts[j]? with
    | some (.mem _ rd) => rd
    | some (.fail _ rd) => rd
    | _ => fun _ => []
  have hc := List.all_eq_true.1 (h fun j l i => (readsOf j l).getD i 0) a ha
  cases ht : trace P.step (bytesReads fun j l i => (readsOf j l).getD i 0) n 0 a.init with
  | none => simp only [Program.writesAgentB, ht] at hc; cases hc
  | some full =>
    simp only [Program.writesAgentB, ht] at hc
    obtain ⟨pre, post, rfl, hag, -⟩ := Run.follows (good := fun _ => True) hrun n 0 _ ht
      (fun act hact => by
        obtain ⟨j, r, rfl⟩ := trace_acts n 0 _ _ ht act hact
        exact ⟨r, _, rfl, trivial⟩)
      (fun j r rd hj _ l hl => by
        have hlen := Run.read_length hrun (by
          rcases hj with hj | hj
          · exact .inl (List.mem_of_getElem? hj)
          · exact .inr (List.mem_of_getElem? hj)) l hl
        have hrd : readsOf j = rd := by
          simp only [readsOf]
          rcases hj with hj | hj <;> rw [hj]
        simp only [Nat.zero_add, bytesReads, hrd]
        exact eq_range_getD hlen)
    rw [List.mem_append, asyncEvents_mem P a (agree_mem hag), ← agentEvents_congr P a hag] at hv
    rcases hv with hv | hv
    · rw [agentEvents_app P a] at hc
      have := List.all_eq_true.1 hc v (List.mem_append_left _ hv)
      simpa [hwr] using this
    · cases hv

/-- Memory events of one size `s`, each at a multiple of `s`. -/
def alignedB (s : Nat) (evs : List Ev) : Bool :=
  evs.all fun v => !v.e.isMem || (v.size == s && v.loc.addr % s == 0)

theorem uniform_of_alignedB {s : Nat} {evs : List Ev} (h : alignedB s evs = true) : Uniform evs :=
  uniform_of_aligned s fun v hv hm => by
    have := List.all_eq_true.1 h v hv
    simpa [hm] using this

/-- The writes in order of address. -/
def apartB' (evs : List Ev) : Bool :=
  adjacent (fun v w => decide (v.loc.addr < w.loc.addr)) (evs.filter (·.e.isWrite))

theorem writesApart_of {evs : List Ev} (h : apartB' evs = true) : WritesApart evs := by
  unfold apartB' at h
  have hp := pairwise_of_adjacent (R := fun v w : Ev => decide (v.loc.addr < w.loc.addr))
    (fun a b c h₁ h₂ => by simp only [decide_eq_true_eq] at *; omega) _ h
  intro v hv w hw hvw hww hk
  have hloc : v.loc.addr = w.loc.addr := by
    rw [show v.loc = w.loc from congrArg Prod.fst hk]
  exact eq_of_pairwise (f := fun v : Ev => v.loc.addr) (R := (· < ·)) (fun b => Nat.lt_irrefl b)
    (hp.imp fun h => by simpa using h) (List.mem_filter.2 ⟨hv, hvw⟩) (List.mem_filter.2 ⟨hw, hww⟩) hloc

/-- `Plain`, evaluated. -/
def eventsB (W : Loc → Bool) (s : Nat) (evs : List Ev) : Bool :=
  evs.all (fun v => !v.rmwRead && v.after.isEmpty && !v.arrives && !v.waits) &&
  alignedB s evs &&
  evs.all (fun v => !v.e.isWrite || W v.loc) &&
  evs.all (fun v => !v.e.isRead || !W v.loc)

def plainB (W : Loc → Bool) (s : Nat) (evs : List Ev) : Bool := eventsB W s evs && apartB' evs

theorem plain_of {W : Loc → Bool} {s : Nat} {evs : List Ev} (h : plainB W s evs = true) :
    Plain W s evs := by
  simp only [plainB, eventsB, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩ := h
  refine ⟨fun v hv => ?_, fun v hv hm => ?_, fun v hv hw => ?_, fun v hv hr => ?_,
    writesApart_of h₅⟩
  · have := List.all_eq_true.1 h₁ v hv
    simpa [Bool.and_eq_true, and_assoc] using this
  · have := List.all_eq_true.1 h₂ v hv
    simpa [hm] using this
  · have := List.all_eq_true.1 h₃ v hv
    simpa [hw] using this
  · have := List.all_eq_true.1 h₄ v hv
    simpa [hr] using this

/-! ## Checking a program agent by agent

A kernel checks one agent at a time (its memory grows with what it reduces); these assemble the
program-wide checks from per-agent ones. -/

theorem all_of_getElem! {α : Type} [Inhabited α] {l : List α} {f : α → Bool}
    (h : ∀ i < l.length, f l[i]! = true) : l.all f = true := by
  apply List.all_eq_true.2
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hx
  have := h i hi
  rwa [getElem!_pos l i hi] at this

/-- Agent `a`'s canonical events. -/
def Program.canonEvs (n : Nat) (a : Agent σ) : List Ev :=
  P.agentEvents a (fun _ => 0) (P.canonRun n a) ++ P.asyncEvents a (fun _ => 0) {} (P.canonRun n a)

theorem events_canon (n : Nat) :
    P.events (exitRuns (P.canonRuns n)) = P.agents.flatMap (P.canonEvs n) := by
  unfold Program.events exitRuns Program.canonRuns
  rw [List.map_map]
  generalize P.agents = l
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.flatMap_cons, ih]
    rfl

theorem writes_flatMap {α : Type} (f : α → List Ev) :
    ∀ l : List α, writes (l.flatMap f) = l.flatMap fun a => writes (f a)
  | [] => rfl
  | a :: l => by
    have ih := writes_flatMap f l
    simp only [writes, List.flatMap_cons, List.filter_append, List.map_append] at ih ⊢
    rw [ih]

theorem writesApart_append {A B : List Ev} (ha : WritesApart A) (hb : WritesApart B)
    (hab : ∀ v ∈ A, ∀ w ∈ B, v.e.isWrite = true → w.e.isWrite = true → v.loc.addr ≠ w.loc.addr) :
    WritesApart (A ++ B) := by
  intro v hv w hw hvw hww hk
  have haddr : v.loc.addr = w.loc.addr := by rw [show v.loc = w.loc from congrArg Prod.fst hk]
  rcases List.mem_append.1 hv with hv | hv <;> rcases List.mem_append.1 hw with hw | hw
  · exact ha v hv w hw hvw hww hk
  · exact absurd haddr (hab v hv w hw hvw hww)
  · exact absurd haddr.symm (hab w hw v hv hww hvw)
  · exact hb v hv w hw hvw hww hk

/-- Writes apart within each part, each part's writes in its own address range, the ranges in
order. -/
theorem writesApart_flatMap {α : Type} (lo hi : α → Nat) (f : α → List Ev) :
    ∀ l : List α, (∀ a ∈ l, WritesApart (f a)) →
      (∀ a ∈ l, ∀ v ∈ f a, v.e.isWrite = true → lo a ≤ v.loc.addr ∧ v.loc.addr < hi a) →
      l.Pairwise (fun a b => hi a ≤ lo b) → WritesApart (l.flatMap f)
  | [], _, _, _ => by intro v hv; simp at hv
  | a :: l, ha, hr, hsep => by
    rw [List.flatMap_cons]
    rw [List.pairwise_cons] at hsep
    refine writesApart_append (ha a (List.mem_cons_self ..))
      (writesApart_flatMap lo hi f l (fun b hb => ha b (List.mem_cons_of_mem _ hb))
        (fun b hb => hr b (List.mem_cons_of_mem _ hb)) hsep.2) ?_
    intro v hv w hw hvw hww
    obtain ⟨b, hb, hw⟩ := List.mem_flatMap.1 hw
    have h₁ := hr a (List.mem_cons_self ..) v hv hvw
    have h₂ := hr b (List.mem_cons_of_mem _ hb) w hw hww
    have := hsep.1 b hb
    omega

/-- The writes of `evs` lie in `[lo, hi)`. -/
def inSlotsB (lo hi : Nat) (evs : List Ev) : Bool :=
  evs.all fun v => !v.e.isWrite || (decide (lo ≤ v.loc.addr) && decide (v.loc.addr < hi))

theorem inSlots_of {lo hi : Nat} {evs : List Ev} (h : inSlotsB lo hi evs = true) {v : Ev}
    (hv : v ∈ evs) (hw : v.e.isWrite = true) : lo ≤ v.loc.addr ∧ v.loc.addr < hi := by
  have := List.all_eq_true.1 h v hv
  simpa [hw] using this

/-- **`Plain` part by part**: each part plain, its writes in its own range, the ranges in order. -/
theorem plain_flatMap {α : Type} {W : Loc → Bool} {s : Nat} (lo hi : α → Nat) (f : α → List Ev)
    (l : List α) (h : ∀ a ∈ l, plainB W s (f a) = true ∧ inSlotsB (lo a) (hi a) (f a) = true)
    (hsep : l.Pairwise (fun a b => hi a ≤ lo b)) : Plain W s (l.flatMap f) := by
  have hp : ∀ a ∈ l, Plain W s (f a) := fun a ha => plain_of (h a ha).1
  refine ⟨fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_,
    writesApart_flatMap lo hi f l (fun a ha => (hp a ha).apart)
      (fun a ha v hv hw => inSlots_of (h a ha).2 hv hw) hsep⟩ <;>
    obtain ⟨a, ha, hv⟩ := List.mem_flatMap.1 hv
  · exact (hp a ha).plain v hv
  · exact (hp a ha).aligned v hv
  · exact (hp a ha).writes v hv
  · exact (hp a ha).reads v hv

/-- The agents' threads in order: each agent's `size`-byte slots from `base` before the next's. -/
theorem slots_pairwise (base size : Nat) (h : P.disjointB = true) :
    P.agents.Pairwise fun a b => base + size * (a.tid + a.lanes) ≤ base + size * b.tid := by
  have hp := pairwise_of_adjacent (R := fun a b : Agent σ => decide (a.tid + a.lanes ≤ b.tid))
    (fun a b c h₁ h₂ => by simp only [decide_eq_true_eq] at *; omega) _ h
  exact hp.imp fun h => Nat.add_le_add_left (Nat.mul_le_mul_left _ (by simpa using h)) _

theorem flatMap_congr_range {α : Type} {f g : Nat → List α} :
    ∀ {n : Nat}, (∀ i < n, f i = g i) → (List.range n).flatMap f = (List.range n).flatMap g
  | 0, _ => rfl
  | n + 1, h => by
    rw [List.range_succ, List.flatMap_append, List.flatMap_append,
      flatMap_congr_range (fun i hi => h i (by omega))]
    simp [h n (by omega)]

/-- A range split into `m` blocks of `n`. -/
theorem flatMap_range_mul {α : Type} (e : Nat → List α) (n : Nat) :
    ∀ m : Nat, (List.range (m * n)).flatMap e =
      (List.range m).flatMap fun i => (List.range n).flatMap fun j => e (n * i + j)
  | 0 => by simp
  | m + 1 => by
    rw [Nat.succ_mul, List.range_add, List.flatMap_append, flatMap_range_mul e n m, List.range_succ,
      List.flatMap_append, List.flatMap_map]
    simp [Nat.mul_comm n m]

theorem flatMap_getElem! {α β : Type} [Inhabited α] (l : List α) (f : α → List β) :
    l.flatMap f = (List.range l.length).flatMap fun i => f l[i]! := by
  conv => lhs; rw [show l = (List.range l.length).map (fun i => l[i]!) from by
    apply List.ext_getElem
    · simp
    · intro i h₁ h₂
      simp [List.getElem?_eq_getElem h₁]]
  rw [List.flatMap_map]

/-! ## Refinement -/

/-- **Refinement through data-race freedom.** `Q` (a compiled kernel) and `P` (its source) each read
only memory none of their runs writes, write each location once, and have their canonical events in
each thread's program order. When their canonical events write the same bytes and their initial
memories agree on global memory, `Q` has a finished outcome, every finished outcome of `Q` is one of
`P`'s on every global byte, and `Q` neither faults nor leaves the model. -/
theorem refines_of_canonical {τ : Type} (Q : Program τ) {WP WQ : Loc → Prop} {WBP WBQ : Loc → Bool}
    {s s' : Nat} {runsP runsQ : List (List Act)}
    (hP : P.Canonical WP runsP) (hdP : P.Disjoint) (hplP : Plain WBP s (P.events (exitRuns runsP)))
    (hQ : Q.Canonical WQ runsQ) (hdQ : Q.Disjoint) (hplQ : Plain WBQ s' (Q.events (exitRuns runsQ)))
    (hw : Q.WritesIn WQ)
    (hwr : writes (Q.events (exitRuns runsQ)) = writes (P.events (exitRuns runsP)))
    (hmem : ∀ a, Q.mem ⟨.global, 0, a⟩ = P.mem ⟨.global, 0, a⟩) :
    (∃ m, Outcomes Q (.done m)) ∧
    (∀ m, Outcomes Q (.done m) →
      ∃ m', Outcomes P (.done m') ∧ ∀ a, m ⟨.global, 0, a⟩ = m' ⟨.global, 0, a⟩) ∧
    (∀ msg, ¬ Outcomes Q (.fault msg)) ∧ (∀ msg, ¬ Outcomes Q (.unsupported msg)) := by
  have hu := uniform_of_aligned s' hplQ.aligned
  refine ⟨⟨_, done_of_canonical Q hQ hdQ hplQ⟩,
    fun m ⟨c, hv, hc, hy⟩ => ⟨_, done_of_canonical P hP hdP hplP, fun a => ?_⟩,
    fun msg ⟨c, hv, hc, hy⟩ => ?_, fun msg ⟨c, hv, hc, hy⟩ => ?_⟩
  · rw [c.final hc hv hw hQ hplQ.apart hy]
    exact finalMem_congr hwr (hmem a)
  · obtain ⟨_, h⟩ := c.done hc hv hw hQ hu hy; cases h
  · obtain ⟨_, h⟩ := c.done hc hv hw hQ hu hy; cases h

end NV.Formal
