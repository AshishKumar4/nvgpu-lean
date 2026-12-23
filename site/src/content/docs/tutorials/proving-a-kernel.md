---
title: Proving a GPU kernel in Lean 4
description: Check kernel outputs and synchronization protocols against executions allowed by the PTX memory model.
---

Because `nvgpu-lean` defines its PTX and SASS semantics in Lean 4, you can prove properties of a kernel directly against the same semantics that run it.

## 1. Run the check script

Build `NV` and `Examples` and run the library checks:

```sh
sh scripts/check.sh
```

## 2. How kernel proofs work

Observable program behaviors are defined by `Outcomes P o` in `NV/Formal/`:

1. Each thread or async unit steps through PTX/SASS instructions against arbitrary values returned for memory reads (`Run`).
2. Candidate executions are constrained by the PTX memory model (`NV/PTX/Memory/`), including release/acquire scopes, fences, mbarriers, and DRF-SC.
3. `Sim.done_outcome` proves that the reference request machine used by the simulator only produces memory-model-consistent executions.

A theorem about a kernel therefore holds for every valid hardware interleaving, not only the schedules seen in a test run.

## 3. Example proofs in `Examples/`

Start with these four files in the repository:

- `Examples/SplitMergeProgram.lean`: a split-KV merge kernel (each split writes its partial sum and increments an atomic counter; the final split reduces all partials) writes the exact sum of all partials for any split count.
- `Examples/RingSafety.lean`: a TMA producer/consumer ring synchronized with full and empty mbarriers never faults or overwrites unread stages.
- `Examples/Warps.lean` and `Examples/JoinBugs.lean`: named-barrier synchronization protocols, showing broken barrier patterns failing verification.
- `Examples/ShflSwap.lean`: warp-shuffle data exchange across lanes.

## 4. Tensor-core K-loop theorems

`NV/Formal/` also proves full matrix-multiply K-loops over TMA 128-byte swizzled shared-memory layouts:

- `NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`): Hopper BF16 `wgmma` reading TMA boxes leaves the expected tensor-core product block across accumulator words (`pack_get`, `accIn_pack`, `finish_chain`).
- `NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`): Blackwell `tcgen05.mma` (`.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulator) plus `utcbar_arrive` and `commit_written` showing `tcgen05.commit` orders MMA reads before TMA refills a ring slot.

Read [Memory model and kernel proofs](/guides/formal-proofs/) for the theorem index and explicit assumptions.
