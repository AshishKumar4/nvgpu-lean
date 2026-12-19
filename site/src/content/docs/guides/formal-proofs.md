---
title: Formal proofs & memory model
description: PTX memory model (DRF-SC), request-machine soundness, Hopper wgmma and Blackwell tcgen05 proofs, and explicit verification limits.
---

`nvgpu-lean` contains 191 Lean 4 files and 1,219 theorems and lemmas with zero `sorry`, zero extra `axiom`, zero `partial`, and zero `unsafe` in the library.

## Memory model and simulator soundness

`NV/PTX/Memory/` formalizes the PTX ISA Chapter 8 memory model:

- **`Outcomes P o`:** defines all observable outcomes of a program where each thread and asynchronous agent steps against arbitrary read values (`Run`) subject to consistency axioms.
- **DRF-SC (`NV/Formal/`):** proves that data-race-free programs under the PTX memory model behave sequentially consistently.
- **Request-machine soundness (`Sim.done_outcome`):** proves that the reference request machine used by the simulator only produces outcomes allowed by the PTX memory model.
- **Shared-memory retirement (`NV.Flat.deliverShared_spec`):** proves that retiring SM-local shared-memory lanes directly on the SM produces the same state and responses as replaying them on a centralized shared-memory copy.

## Tensor-core K-loop proofs

- **`NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`):** proves that a K-loop of BF16 Hopper `wgmma` instructions consuming 128-byte swizzled TMA shared-memory boxes leaves the exact chain of tensor-core matrix products in each lane's 32-bit accumulator words (`pack_get`, `accIn_pack`, `finish_chain`).
- **`NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`):** proves Blackwell `tcgen05.mma` (`.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulators) at parity with `WgmmaShare.kloop`, and proves `utcbar_arrive` and `commit_written` so `tcgen05.commit` (`UTCBAR`) acts as the release arrival ordering MMA reads before TMA refills a shared-memory ring slot.

## Explicit assumptions and limits

Every formal model states what lies outside its proof boundary (`docs/formal.md`):

- Accesses to a given memory location must be uniform in size and alignment (mixed-size races are undefined in PTX §8.7.2).
- The timed engine's non-blocking warp pipelines are outside `Sim.done_outcome`, which covers the blocking reference machine.
- The reference machine's soundness theorems cover synchronous runs (`SimInv.plain`); `Outcomes` models asynchronous operations directly.
- Register-level warpgroup MMA rules (`wgmma.fence` before modifying accumulators and `wait_group` before reading them) are treated as assumptions on verified programs and checked statically by `lake exe sass-ctrl`.
- Warp collectives (`shfl`, `vote`, `bar.warp.sync`, `bar.red`) are modeled in `Outcomes` (`Program.CollectsOk`), while collective memory-ordering edges are conservatively omitted so proved outcomes form a sound superset.
