---
title: Proving a GPU kernel in Lean 4
description: Prove concurrency, memory-model, and tensor-core guarantees directly against the Lean 4 PTX and SASS semantics that run the simulator.
---

Finite tests only observe the thread schedules and grid sizes a test harness executes. Because `nvgpu-lean` defines PTX 9.4 and SASS semantics directly in Lean 4, a theorem quantified over `Outcomes P o` proves a property across *every* thread interleaving, proxy reordering, and parameter value allowed by the PTX memory model.

## 1. Run the verification gate

Build `NV` and `Examples`, reject escape hatches (`sorry`, `admit`, `axiom`, `@[extern]`, `unsafe`, `partial`, `opaque`), audit every proof against Lean's standard three axioms (`propext`, `Classical.choice`, `Quot.sound`), and run memory and litmus checks:

```sh
sh scripts/check.sh
```

`lake exe audit` inspects every theorem under `NV` and `Examples` and fails if any proof depends on a custom axiom or `sorry`.

## 2. How program proofs connect to the simulator

Observable behaviors of a GPU program are defined by `Outcomes P o` in `NV/Formal/Outcomes.lean`:

1. Each thread or asynchronous unit steps through the PTX/SASS semantics against arbitrary bytes returned by memory reads (`Run`).
2. Candidate executions are constrained by all five PTX ISA 9.4 Chapter 8 axioms in `NV/PTX/Memory/` (Coherence, Fence-SC, Atomicity, No-Thin-Air, Causality), including release/acquire scopes, `fence.proxy.async`, barriers, and mbarriers.
3. `Sim.done_outcome` (`NV/Formal/Sim.lean`, Level 1) proves that any completed run of the blocking reference request machine produces an execution in `Outcomes P`.
4. `Trace.kernel_run` (`NV/Formal/TraceCheck.lean`, Level 2 per-trace validator run by `lake exe trace-check`) proves that a recorded non-blocking timed engine trace of a SASS warp refines a blocking `Run` of `Outcomes`.

## 3. Concrete kernel theorems in `Examples/`

### Split-KV atomic merge (`Examples/SplitMergeProgram.lean`, Level 1)

`K` splits each accumulate their partial with `red.relaxed.gpu.add.u32` into a workspace and increment an `atom.acq_rel.gpu.add.u32` counter; the final split reads the sum and stores it to `out`. `merge_correct` proves that for *any* $0 < K < 2^{32}$ and any partial values, no execution faults or exits `.unsupported`, and every completed outcome writes the exact modulo-$2^{32}$ sum:

```lean
theorem merge_correct {K : Nat} (hK : 0 < K) (hK' : K < 2 ^ 32)
    (L : Layout) (part : Nat → UInt32)
    {o : Outcome} (h : Outcomes (program K L part) o) :
    ∃ m, o = .done m ∧ ∀ i < 4,
      m { outLoc L with addr := L.out.toNat + i } =
        (wordBytes (total K part)).getD i 0
```

### TMA producer/consumer rings (`Examples/AsyncCopy.lean`, `Examples/RingSafety.lean`, `Examples/RingProgram.lean`, Level 1)

- `AsyncCopy.copy_correct`: proves a TMA bulk copy (`mbarrier.init`, `arrive.expect_tx`, `cp.async.bulk`, `try_wait.parity`, generic load/store) completes cleanly with exact output bytes across every allowed execution.
- `RingSafety.ring_safe`: proves a multi-stage producer/consumer ring over full and empty mbarriers never over-arrives, never polls a stale parity, and never overwrites an unread stage for arbitrary valid slot, producer, and consumer counts.
- `RingProgram.ring_correct`: proves end-to-end word preservation through a ring using `NV.Formal.Pipeline` (`Full.raw`, `Empty.war`), including the requirement for `fence.proxy.async` before slot reuse.

### Warp-specialization barrier bugs (`Examples/Warps.lean`, `Examples/JoinBugs.lean`, Level 2)

`Examples/JoinBugs.lean` models three real synchronization bugs encountered in warp-specialized kernels (mismatched `bar.sync` participant counts, a warm-up warp aliasing a helper warp on an mbarrier, and a start join sharing a barrier ID with an end join). The theorems prove the buggy protocols are rejected while the shipped fixes complete under every interleaving.

### Concrete PTX-to-SASS refinement (`Examples/ElemAdd.lean`, Level 2)

`Examples/ElemAdd.lean` (`refines`) proves for every initial global memory `g : Store` that one real `ptxas`-compiled `sm_90a` SASS kernel (`sassProgram`) refines its source PTX program (`ptxProgram`): it always makes progress, never faults or exits `.unsupported`, and every final global memory matches a valid PTX outcome byte for byte.

## 4. Hopper and Blackwell tensor-core K-loops (Level 2)

`NV/Formal/` proves matrix-multiply K-loops over 128-byte swizzled TMA shared-memory layouts:

- **`NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`):** proves a K-loop of Hopper BF16 `wgmma` instructions reading 128-byte swizzled TMA boxes leaves the exact tensor-core product block across each lane's 32-bit accumulator words (`pack_get`, `accIn_pack`, `finish_chain`). Register-level `wgmma.fence` / `wait_group` rules are checked statically by `lake exe sass-ctrl`.
- **`NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`):** proves Blackwell `tcgen05.mma` (`.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulators) over swizzled TMA boxes, plus `utcbar_arrive` and `commit_written` showing `tcgen05.commit` (`UTCBAR`) acts as the release arrive-on ordering MMA reads before TMA refills a ring slot.

Read [Memory model and kernel proofs](/guides/formal-proofs/) for the full Level 1 / Level 2 / Level 3 breakdown and explicit assumptions.
