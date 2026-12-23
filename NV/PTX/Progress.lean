import NV.PTX.Interp

/-!
# Deadlock

The interpreter's machine steps by releasing the barriers and collectives whose participants have all
arrived, then stepping one runnable thread, or by completing a held-back asynchronous operation
(`Machine.Next`). A machine is deadlocked when threads remain live and none of it can make progress:
every live thread waits at a barrier or collective the release leaves held, or spins at a poll that
cannot succeed, and no held-back operation can complete. A spin is a loop that keeps stepping, so which
spins cannot succeed is a parameter (`poll`); `Machine.pollFails` is the mbarrier's: a `try_wait` or
`test_wait` (or the branch of its loop) whose barrier has not completed the phase polled for. A
protocol's own spins (an `ld.acquire` turn) are its to name.

With every live thread so blocked, nothing a thread steps writes memory other threads read or
releases a barrier, so the machine stays deadlocked whatever the schedule: `DeadlockFree` asks that no
reachable machine be.
-/

namespace NV.PTX
namespace Machine

/-- One step of the machine: the release of what has all its participants, then one runnable
thread's instruction (as `run` and `runWarps` take them, in any order); or a held-back asynchronous
operation completing (`runRandom`'s deferred operations). -/
inductive Next : Machine → Machine → Prop
  | thread {m m₀ m' : Machine} {k : Nat} {group : UInt32} {vis : Bool} :
      m.release = .ok m₀ → k ∈ m₀.runnable → m₀.stepThread k group = .ok (m', vis) → Next m m'
  | complete {m m' : Machine} {i : Nat} :
      i < m.pending.size → m.completable i = true → m.complete i = .ok m' → Next m m'

/-- The machines reachable from `m` in any number of steps. -/
inductive Reaches : Machine → Machine → Prop
  | refl (m : Machine) : Reaches m m
  | step {m m' m'' : Machine} : Next m m' → Reaches m' m'' → Reaches m m''

theorem Reaches.trans {a b c : Machine} (h₁ : Reaches a b) (h₂ : Reaches b c) : Reaches a c := by
  induction h₁ with
  | refl => exact h₂
  | step hn _ ih => exact .step hn (ih h₂)

/-- Thread `k` cannot make progress in `m`: after the release, it waits at a barrier or collective,
or spins at a poll `poll` says cannot succeed. A release that faults leaves no thread blocked (the
run stops on the fault, which is no deadlock). -/
def Blocked (poll : Machine → Nat → Prop) (m : Machine) (k : Nat) : Prop :=
  match m.release with
  | .ok m₀ => (¬ m₀.waits[k]! matches .run) ∨ poll m₀ k
  | .error _ => False

/-- **`m` is deadlocked**: a thread is live, every live thread is blocked (`Blocked`), and no
held-back operation can complete. -/
def Deadlocked (poll : Machine → Nat → Prop) (m : Machine) : Prop :=
  (∃ k, k < m.threads.size ∧ m.live k = true) ∧
    (∀ k, k < m.threads.size → m.live k = true → Blocked poll m k) ∧
    ∀ i, i < m.pending.size → m.completable i = false

/-- **No machine reachable from `m` is deadlocked.** -/
def DeadlockFree (poll : Machine → Nat → Prop) (m : Machine) : Prop :=
  ∀ m', Reaches m m' → ¬ Deadlocked poll m'

/-- The mbarrier's spins: polls that cannot succeed now (`pollFails`). -/
abbrev mbarrierPoll : Machine → Nat → Prop := fun m k => m.pollFails k = true

/-- A machine with no runnable thread after the release and live threads left, and nothing held back
that can complete, is deadlocked whatever counts as a spin: the interpreter's own "deadlock" stop
(`run`, `runWarps`, `explore`). -/
theorem deadlocked_of_none_runnable {poll : Machine → Nat → Prop} {m m₀ : Machine}
    (hr : m.release = .ok m₀) (hnone : m₀.runnable = []) (hlive : ∃ k, k < m.threads.size ∧ m.live k = true)
    (hsize : m₀.threads.size = m.threads.size) (hpend : ∀ i, i < m.pending.size → m.completable i = false) :
    Deadlocked poll m := by
  refine ⟨hlive, fun k hk _ => ?_, hpend⟩
  simp only [Blocked, hr]
  left
  intro hrun
  have hmem : k ∈ m₀.runnable := by
    simp only [runnable, List.mem_filter, List.mem_range]
    refine ⟨hsize ▸ hk, ?_⟩
    revert hrun
    generalize m₀.waits[k]! = w
    cases w <;> simp
  rw [hnone] at hmem
  cases hmem

/-- A deadlock is no fault of the schedule: whichever spin rule a protocol takes, a deadlocked
machine reachable from `m` refutes `DeadlockFree`. -/
theorem not_deadlockFree {poll : Machine → Nat → Prop} {m m' : Machine} (h : Reaches m m')
    (hd : Deadlocked poll m') : ¬ DeadlockFree poll m := fun hf => hf m' h hd

end Machine
end NV.PTX
