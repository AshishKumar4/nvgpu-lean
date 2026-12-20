---
title: Memory model and kernel proofs
description: PTX memory model (DRF-SC), request-machine soundness, Hopper wgmma and Blackwell tcgen05 proofs, and explicit limits.
---

Because `nvgpu-lean` is written in Lean 4, the same PTX and SASS semantics used for simulation can also be used to prove kernel properties over every execution allowed by the PTX memory model. `sh scripts/check.sh` checks the library and example proofs.

## Memory model and simulator soundness

`NV/PTX/Memory/` models the PTX ISA Chapter 8 memory model:

- **`Outcomes P o`:** defines observable outcomes of a program where threads and async units step against memory reads (`Run`) subject to consistency axioms.
- **DRF-SC (`NV/Formal/`):** proves that data-race-free programs behave sequentially consistently under the PTX memory model.
- **Request-machine soundness (`Sim.done_outcome`):** proves that the simulator's reference request machine only produces executions allowed by the PTX memory model.
- **Shared-memory retirement (`NV.Flat.deliverShared_spec`):** proves that retiring SM-local shared-memory lanes directly on the SM matches replaying them on a centralized shared-memory copy.

## Tensor-core K-loop proofs

- **`NV/Formal/WgmmaShare.lean` (`WgmmaShare.kloop`):** proves that a K-loop of BF16 Hopper `wgmma` instructions reading 128-byte swizzled TMA shared-memory boxes leaves the expected tensor-core matrix products in each lane's 32-bit accumulator words (`pack_get`, `accIn_pack`, `finish_chain`).
- **`NV/Formal/Tcgen05Share.lean` (`Tcgen05Share.kloop`):** proves Blackwell `tcgen05.mma` (`.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulators) alongside `utcbar_arrive` and `commit_written` so `tcgen05.commit` (`UTCBAR`) orders MMA reads before TMA refills a shared-memory ring slot.

## Explicit assumptions and limits

Every formal model states what sits outside its proof boundary (`docs/formal.md`):

- Accesses to a given memory location must be uniform in size and alignment (mixed-size races are undefined in PTX §8.7.2).
- The timed engine's non-blocking warp pipelines are outside `Sim.done_outcome`, which covers the blocking reference machine.
- The reference machine's soundness theorems cover synchronous runs (`SimInv.plain`); `Outcomes` models asynchronous operations directly.
- Register-level warpgroup MMA rules (`wgmma.fence` before modifying accumulators and `wait_group` before reading them) are checked statically by `lake exe sass-ctrl`.
- Warp collectives (`shfl`, `vote`, `bar.warp.sync`, `bar.red`) are modeled in `Outcomes` (`Program.CollectsOk`), while collective memory-ordering edges are conservatively omitted so proved outcomes form a sound superset.
