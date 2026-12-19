---
title: Proving a GPU kernel in Lean 4
description: Verify kernel outputs and synchronization protocols against every execution permitted by the PTX memory model with zero sorry and zero extra axioms.
---

Because `nvgpu-lean` is written directly in Lean 4 with no `sorry`, `axiom`, `partial`, or `unsafe` definitions in the library, the same semantics that execute kernels also support machine-checked proofs over all legal thread interleavings.

## 1. Check the proof suite

Run the repository verification script to build `NV` and `Examples` and audit every declaration for `sorry` and custom axioms:

```sh
sh scripts/check.sh
```

## 2. How kernel proofs work

Every program's legal observable behaviors are defined by `Outcomes P o` in `NV/Formal/`:

1. Each thread or async unit steps through PTX/SASS instructions against arbitrary values returned for memory reads (`Run`).
2. Candidate executions are constrained by the PTX memory model (`NV/PTX/Memory/`), including release/acquire scopes, fences, mbarriers, and DRF-SC.
3. `Sim.done_outcome` proves that the request machine used by the simulator only ever produces memory-model-consistent executions.

A theorem about a kernel therefore holds for **every** valid hardware interleaving, not only the schedules observed during testing.

## 3. Reading the example proofs in `Examples/`

Start with these four files in the repository:

- `Examples/SplitMergeProgram.lean`: proves a split-KV merge kernel (each split writes its partial sum and increments an atomic counter; the final split reduces all partials) always writes the exact sum of all partials for any number of splits under every PTX memory-model execution.
- `Examples/RingSafety.lean`: proves a TMA producer/consumer ring synchronized with full and empty mbarriers never faults or overwrites unread stages.
- `Examples/Warps.lean` and `Examples/JoinBugs.lean`: prove named-barrier synchronization protocols and show real barrier races failing verification.
- `Examples/ShflSwap.lean`: proves warp-shuffle data exchange across lanes.

## 4. Tensor-core K-loop theorems

Beyond synchronization primitives, `NV/Formal/` proves full matrix-multiply K-loops directly over TMA 128-byte swizzled shared-memory layouts:

- `NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`): proves a K-loop of BF16 Hopper `wgmma` instructions reading TMA boxes leaves the exact tensor-core product block across accumulator words (`pack_get`, `accIn_pack`, `finish_chain`).
- `NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`): proves Blackwell `tcgen05.mma` (`.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulator) at parity with `WgmmaShare`, plus `utcbar_arrive` and `commit_written` proving `tcgen05.commit` orders MMA reads before TMA refills a ring slot.

Read [Formal proofs & memory model](/guides/formal-proofs/) for the full theorem index and explicit assumptions.
