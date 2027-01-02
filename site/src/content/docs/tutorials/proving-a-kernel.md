---
title: Proving a GPU kernel in Lean 4
description: "Step-by-step walkthrough of nvgpu-lean's kernel proofs: 64-bit mbarrier ring phase-toggle induction, arbitrary-K split-KV atomic merge, concrete ptxas PTX-to-SASS refinement, and wgmma/tcgen05 K-loops."
---

Finite tests only observe the thread schedules and grid sizes a test harness happens to execute. Because `nvgpu-lean` defines PTX 9.4 and SASS semantics directly in Lean 4, a theorem quantified over `Outcomes P o` proves a property across *every* thread interleaving, memory-proxy reordering, and parameter size allowed by PTX ISA Chapter 8.

## 1. Run the verification gate

Build `NV` and `Examples`, reject escape hatches (`sorry`, `admit`, `axiom`, `@[extern]`, `unsafe`, `partial`, `opaque`), audit every theorem against Lean's standard three axioms (`propext`, `Classical.choice`, `Quot.sound`), and run memory and litmus checks:

```sh
sh scripts/check.sh
```

## 2. How program proofs connect to the simulator

Observable behaviors of a GPU program are defined by `Outcomes P o` in `NV/Formal/Outcomes.lean`:

1. Each thread or asynchronous unit steps through the PTX/SASS semantics against arbitrary bytes returned by memory reads (`Run`).
2. Candidate executions are filtered by all five PTX ISA 9.4 Chapter 8 axioms in `NV/PTX/Memory/` (Coherence, Fence-SC, Atomicity, No-Thin-Air, Causality), including release/acquire scopes, `fence.proxy.async`, barriers, and mbarriers.
3. `Sim.done_outcome` (`NV/Formal/Sim.lean`, Level 1) proves that any completed synchronous run of the blocking reference request machine produces an execution in `Outcomes P`.
4. `Trace.kernel_run` (`NV/Formal/TraceCheck.lean`, Level 2 per-trace validator run by `lake exe trace-check`) proves that a recorded non-blocking timed engine trace of a SASS warp refines a blocking `Run` of `Outcomes`.

## 3. Arbitrary-stage TMA producer/consumer rings (Level 1)

High-throughput Hopper and Blackwell kernels overlap TMA loads with tensor-core math over a circular ring of $S$ shared-memory slots, each guarded by a **full** mbarrier and an **empty** mbarrier. Every mbarrier is an 8-byte shared word (`NV.Async.MBarrierWord`):

| Bits | Width | Field | Behavior |
|---|---|---|---|
| `0..19` | 20 bits | `pending` | Remaining thread arrivals in the current phase |
| `20..39` | 20 bits | `expected` | Reload count copied into `pending` on phase flip |
| `40..60` | 21 bits | `tx_count` | Signed two's-complement bytes still in flight from `expect_tx` minus `complete_tx` |
| `63` | 1 bit | `parity` | Phase parity bit; flips when `pending == 0` and `tx_count == 0` |

Finite tests at $S = 2$ stages or 4 iterations easily miss parity-wrap races or lag-by-$(S-1)$ overwrite bugs. `Examples/RingSafety.lean` (`ring_safe`) proves safety across **arbitrary** slot counts $S$, producer counts, consumer counts, byte counts, and total stages (`Config.Valid`) via an explicit progress invariant:

- Define `rounds S p w` as the number of stages among the first $p$ that map to slot $w \in [0, S)$.
- At every reachable state, producer $i$ has issued `rounds S (issued i) w` rounds into slot $w$, and consumer $c$ has released `rounds S (stage c) w` rounds.
- The **full** mbarrier's completed phase equals the completed producer rounds on slot $w$; every producer is in that round or at most one ahead; its `pending` field equals the number of producers not yet ahead; and its `tx_count` equals the bytes still in flight from producers ahead.
- The **empty** mbarrier satisfies the symmetric invariant over consumer releases, and producer progress stays bounded within $S$ stages of the slowest consumer.

From that invariant, `ring_safe` rules out every ISA undefined-behavior fault: no mbarrier is ever over-arrived, no waiter ever polls a stale parity, no consumer reads a slot before all TMA bytes land, and no producer overwrites an unread slot. `Examples/RingProgram.lean` (`ring_correct`, built on `NV.Formal.Pipeline`'s `Full.raw` and `Empty.war`) then proves every word `q` of input `X` lands intact at word `q` of output `O`, explicitly requiring `fence.proxy.async` between the consumer's generic load and the producer's next async refill.

<!-- ILLUSTRATION: Arbitrary-Stage TMA Producer/Consumer Ring Phase-Toggle Invariant - Circular S-slot shared-memory ring showing full and empty 64-bit mbarrier words (bits 0..19 pending, 20..39 expected, 40..60 tx-count, bit 63 parity) and the rounds(S, p, w) progress invariant preventing overwrite across arbitrary stages, producers, and consumers with fence.proxy.async. -->

## 4. Split-KV atomic merge and concrete PTX-to-SASS refinement

### Split-KV atomic merge (`Examples/SplitMergeProgram.lean`, Level 1)

In split-KV decode attention, $K$ CTAs each compute a partial value `part j`, accumulate into a shared workspace word via `red.relaxed.gpu.add.u32`, and increment an atomic completion counter via `atom.acq_rel.gpu.add.u32`. Only the CTA whose `atom` returns `K - 1` loads the workspace and stores the final sum to `out`.

Why this proof is subtle: the workspace accumulations are `.relaxed` (not `.release`), so ordering does not come from direct workspace synchronization. Instead, `merge_correct` uses the total coherence order `co` on the `atom.acq_rel` counter:

1. Because every split performs an atomic RMW on the counter (`rmw_atomic_of_adjacent`), the $K$ counter increments form a single unbroken chain of values $0 \to 1 \to \dots \to K - 1 \to K$.
2. Every earlier split's relaxed workspace reduction precedes its counter increment in `po`; the chain of `atom.acq_rel` RMWs forms a `releaseSequence` + `observation⁺` + `acquireSequence` synchronization path into the unique final split that reads $K - 1$.
3. By `causality`, the final split's workspace load must observe the final element of the $K$-write coherence chain on the workspace, whose value is $\sum_{j=0}^{K-1} \text{part}(j) \bmod 2^{32}$.

The Lean theorem quantifies over *all* $0 < K < 2^{32}$ and *all* partial inputs:

```lean
theorem merge_correct {K : Nat} (hK : 0 < K) (hK' : K < 2 ^ 32)
    (L : Layout) (part : Nat → UInt32)
    {o : Outcome} (h : Outcomes (program K L part) o) :
    ∃ m, o = .done m ∧ ∀ i < 4,
      m { outLoc L with addr := L.out.toNat + i } =
        (wordBytes (total K part)).getD i 0
```

### Concrete PTX-to-SASS refinement (`Examples/ElemAdd.lean`, Level 2)

`Examples/ElemAdd.lean` (`refines`) proves for every initial global memory `g : Store` that one real `ptxas`-compiled `sm_90a` SASS binary (`sassProgram`, decoded directly from `tests/formal/elemadd` and checked for zero drift by `lake exe elemadd-data`) refines its source PTX program (`ptxProgram`):

- **Progress:** `∃ m, Outcomes (sassProgram (sassL g)) (.done m)`.
- **Safety:** `¬ Outcomes ... (.fault msg)` and `¬ Outcomes ... (.unsupported msg)`.
- **Bit-exact global memory refinement:** every completed SASS outcome matches a valid PTX outcome at every global address `a`, established by proving both programs are disjoint, plain, canonical, and compute identical `NV.Num` FP32 sums (`word_eq g`).

<!-- ILLUSTRATION: Split-KV Atomic Merge Exactness and ElemAdd PTX-to-SASS Refinement - Two-panel proof visual: left shows K splits performing red.relaxed.gpu.add.u32 and atom.acq_rel.gpu.add.u32 forming a total counter coherence chain that pulls all K writes into the final split for arbitrary K >= 1; right shows ptxas-compiled sm_90a SASS refining source PTX Outcomes byte for byte for every initial global memory store. -->

### Warp-specialization barrier bugs (`Examples/Warps.lean`, `Examples/JoinBugs.lean`, Level 2)

`Examples/JoinBugs.lean` encodes three real warp-specialization synchronization bugs encountered during kernel development and proves each buggy protocol fails while its fix completes under every interleaving:

1. **Mismatched join counts (`mismatched_join_rejected`):** two producer/consumer groups name different thread counts (`NT + 32` vs `NT + 64`) on barrier 2, triggering PTX §9.7.15.1 undefined behavior.
2. **Warm-up warp aliasing the helper (`dry_alias_rejected`):** a rotated warp index collides with the helper warp and double-arrives on a 1-arrival mbarrier before compute warps observe the phase flip (§9.7.15.16.5.1).
3. **Start join reusing the end join's barrier ID:** compute warps reaching the end barrier early satisfy instance 0 with `2 * NT` arrivals, stranding the helper warp in instance 1 forever.

## 5. Hopper and Blackwell tensor-core K-loops (Level 2)

`NV/Formal/` proves matrix-multiply K-loops over 128-byte swizzled TMA shared-memory layouts:

- **`NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`):** proves a K-loop of Hopper BF16 `wgmma` instructions reading 128-byte swizzled TMA boxes leaves the exact tensor-core product block across each lane $l \in [0, 32)$ and 32-bit accumulator word $v$ at matrix coordinate:
  $$\text{row}(l, v) = \lfloor l / 4 \rfloor + 8 \bigl(\lfloor v / 2 \rfloor \bmod 2\bigr), \qquad \text{col}(l, v) = 2(l \bmod 4) + (v \bmod 2) + 8 \lfloor v / 4 \rfloor$$
  (`pack_get`, `accIn_pack`, `finish_chain`). Register-level `wgmma.fence` / `wait_group` rules are checked statically by `lake exe sass-ctrl`.
- **`NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`):** proves Blackwell `tcgen05.mma` (`.cta_group::1`, `kind::f16`, $M = 128$, F32 TMEM accumulators at lane $\lfloor e / N \rfloor$, column $dc + (e \bmod N)$) across swizzled TMA boxes, plus `utcbar_arrive` and `commit_written` proving `tcgen05.commit` (`UTCBAR`) acts as the release arrive-on ordering MMA reads before TMA refills a shared-memory ring slot.

Read [Memory model and kernel proofs](/guides/formal-proofs/) for the full PTX Chapter 8 relation stack and assumptions.
