---
title: Proving a GPU kernel in Lean 4
description: Write and check machine-verified proofs over PTX and SASS kernels against the PTX ISA 9.4 memory model using the same Lean 4 semantics that run the simulator.
---

Lean 4 is a dependently typed functional programming language with a small proof kernel: proofs are checked mechanically at compile time while the same executable code compiles to C. In `nvgpu-lean`, PTX 9.4 and SASS semantics are written once in Lean 4, so theorems about a kernel talk about the exact transition functions the simulator runs.

## 1. Run the verification gate

Build `NV` and `Examples`, reject escape hatches (`sorry`, `admit`, `axiom`, `@[extern]`, `unsafe`, `partial`, `opaque`), audit axioms across all 1,356 theorems, and run memory and litmus checks:

```sh
sh scripts/check.sh
```

`lake exe audit` inspects every theorem under `NV` and `Examples` and fails if any proof uses an axiom outside Lean's standard three (`propext`, `Classical.choice`, `Quot.sound`).

## 2. How program proofs connect to the simulator

Observable behaviors of a GPU program are defined by `Outcomes P o` in `NV/Formal/Outcomes.lean`:

1. Each thread or asynchronous unit steps through the PTX/SASS semantics against arbitrary bytes returned by memory reads (`Run`).
2. Candidate executions are filtered by the five PTX ISA 9.4 Chapter 8 axioms in `NV/PTX/Memory/` (Coherence, Fence-SC, Atomicity, No-Thin-Air, Causality), including release/acquire scopes, proxy fences, barriers, and mbarriers.
3. `Sim.done_outcome` (`NV/Formal/Sim.lean`) proves that any completed run of the blocking reference request machine produces an execution in `Outcomes P`.
4. `Trace.kernel_run` (`NV/Formal/TraceCheck.lean`, run by `lake exe trace-check`) proves that a non-blocking timed engine trace of a SASS warp refines a blocking `Run` of `Outcomes`.

A theorem quantified over `Outcomes P o` holds across every thread interleaving and memory ordering allowed by the PTX memory model, rather than only the schedules observed in a test run.

## 3. Concrete kernel theorems in `Examples/`

### Split-KV atomic merge (`Examples/SplitMergeProgram.lean`)

`K` splits each accumulate their partial with `red.relaxed.gpu.add.u32` into a workspace and increment an `atom.acq_rel.gpu.add.u32` counter; the final split reads the sum and stores it to `out`. `merge_correct` proves that for any `0 < K < 2^32` and any partial values, no execution faults or hits `.unsupported`, and every completed outcome writes the exact modulo-`2^32` sum:

```lean
theorem merge_correct {K : Nat} (hK : 0 < K) (hK' : K < 2 ^ 32)
    (L : Layout) (part : Nat → UInt32)
    {o : Outcome} (h : Outcomes (program K L part) o) :
    ∃ m, o = .done m ∧ ∀ i < 4,
      m { outLoc L with addr := L.out.toNat + i } =
        (wordBytes (total K part)).getD i 0
```

### TMA producer/consumer rings (`Examples/RingSafety.lean`, `Examples/RingProgram.lean`, `Examples/AsyncCopy.lean`)

- `Examples/AsyncCopy.lean` (`copy_correct`): proves a single TMA-style bulk copy (`mbarrier.init`, `arrive.expect_tx`, `cp.async.bulk`, `try_wait.parity`, generic load/store) completes cleanly with exact output bytes across every execution.
- `Examples/RingSafety.lean` (`ring_safe`): proves a multi-stage producer/consumer ring over full and empty mbarriers never over-arrives, never polls a stale parity, and never overwrites an unread stage for any valid slot, producer, and consumer counts.
- `Examples/RingProgram.lean` (`ring_correct`): proves end-to-end word preservation through a ring using the reusable `NV.Formal.Pipeline` theory (`Full.raw`, `Empty.war`), including the requirement for `fence.proxy.async` before slot reuse.

### Warp-specialization barrier bugs (`Examples/Warps.lean`, `Examples/JoinBugs.lean`)

`Examples/JoinBugs.lean` models three real synchronization bugs encountered during kernel development (mismatched `bar.sync` participant counts, a warm-up warp aliasing a helper warp on an mbarrier, and a start join sharing a barrier ID with an end join). The theorems prove the buggy protocols are rejected while the shipped fixes complete under every interleaving.

### PTX-to-SASS refinement (`Examples/ElemAdd.lean`)

`Examples/ElemAdd.lean` (`refines`) proves that for every initial global memory `g : Store`, the real `ptxas`-compiled `sm_90a` SASS kernel (`sassProgram`) refines its source PTX program (`ptxProgram`): it always makes progress, never faults or exits `.unsupported`, and every final global memory matches a valid PTX outcome byte for byte.

## 4. Hopper and Blackwell tensor-core K-loop theorems

`NV/Formal/` proves full matrix-multiply K-loops over 128-byte swizzled TMA shared-memory layouts:

- **`NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`):** proves a K-loop of Hopper BF16 `wgmma` instructions reading 128-byte swizzled TMA boxes leaves the exact tensor-core product block across each lane's 32-bit accumulator words (`pack_get`, `accIn_pack`, `finish_chain`).
- **`NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`):** proves Blackwell `tcgen05.mma` (`.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulators) over swizzled TMA boxes, plus `utcbar_arrive` and `commit_written` showing `tcgen05.commit` (`UTCBAR`) acts as the release arrive-on ordering MMA reads before TMA refills a ring slot.

Read [Memory model and kernel proofs](/guides/formal-proofs/) for the full theorem stack, comparison with static verifiers, and explicit proof limits.
