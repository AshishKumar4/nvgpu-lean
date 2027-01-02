---
title: Memory model and kernel proofs
description: "Lean 4 proof architecture: PTX ISA 9.4 memory model (DRF-SC), simulator soundness, trace refinement, bit-accurate numerics, Hopper/Blackwell tensor-core proofs, and explicit limits."
---

`nvgpu-lean` defines PTX 9.4, SASS, floating-point arithmetic, and the PTX Chapter 8 memory model in Lean 4 so that simulation and machine-checked proofs operate on the exact same definitions.

## Proof audit and trusted base

Running `sh scripts/check.sh` enforces two mechanical gates across `NV/` and `Examples/`:

1. **No escape hatches:** rejects `sorry`, `admit`, `axiom`, `@[extern]`, `implemented_by`, `unsafe`, `partial`, and `opaque` in library and proof files.
2. **Axiom audit (`lake exe audit`):** verifies every theorem rests solely on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

The repository currently audits **1,356 theorems** across `NV/` and `Examples/` (374 in `NV/Formal`, 411 in `Examples`, 166 in `NV/Memory`, 138 in `NV/PTX`, 47 in `NV/Num`, 43 in `NV/SASS`, 10 in `NV/Core`, 9 in `NV/Arch`, plus supporting modules), with **0 `sorry`** and **0 custom axioms**.

## PTX ISA 9.4 memory model (`NV/PTX/Memory/`)

`NV/PTX/Memory/` formalizes PTX ISA Chapter 8 over `ld`, `st`, `atom`, `red` (`.weak`, `.relaxed`, `.acquire`, `.release`, `.acq_rel`), scopes (`.cta`, `.cluster`, `.gpu`, `.sys`), fences (`fence.acq_rel`, `fence.sc`, `fence.proxy.*`), CTA/cluster barriers, mbarriers, and asynchronous operations (`cp.async.bulk`, TMA, `wgmma`, `tcgen05`).

`Execution.consistent` checks well-formedness (`poWF`, `rfWF`, `coWF`, `scWF`, `rmwWF`, `barWF`) together with all five §8.10 axioms: Coherence, Fence-SC, Atomicity, No-Thin-Air (over semantic dependencies through each thread's step function), and Causality.

`tools/litmus/crosscheck.py` cross-checks the Lean model against Lustig, Cooksey, and Giroux's NVlabs `mixedproxy` Alloy artifact (`ptx.als`). Where the two disagree, `nvgpu-lean` follows PTX ISA 9.4 in four documented places (`docs/memory-model.md`):

1. Fences carry the generic proxy so fence-based release/acquire message passing synchronizes per §8.8 and §8.10.6.
2. Reduction reads (`red`) do not start acquire patterns (§8.11.1).
3. Fence-SC constrains fences ordered by base causality order (§8.10.2) rather than an address-filtered relation.
4. Barriers (`bar.sync`, `bar.arrive`, `barrier.cluster`) are modeled explicitly with counted instances (§8.9.4).

## Proof stack from memory model to SASS

| Layer | Theorems | What is proved |
|---|---|---|
| **DRF-SC** | `drf_sc`, `drf_sc_outcomes` (`NV/PTX/Memory/DRF.lean`, `NV/Formal/DRF.lean`) | Every consistent execution whose conflicting accesses are ordered by proxy-preserved causality is sequentially consistent (`IsSC`). |
| **Operational request machine** | `Flat.sound`, `Sim.done_outcome`, `Sim.fault_outcome` (`NV/Memory/Sound.lean`, `NV/Formal/Sim.lean`) | Every completed run of the blocking reference request machine produces an execution in `Outcomes P` consistent with PTX §8.10. |
| **Shared-memory fast path** | `NV.Flat.deliverShared_spec` | Retiring SM-local shared-memory lanes directly on the SM equals replaying them against a centralized shared-memory copy. |
| **Non-blocking SASS refinement** | `RunNB.blocking`, `Trace.check_run`, `Trace.kernel_run` (`NV/Formal/NonBlocking.lean`, `NV/Formal/TraceCheck.lean`) | Every timed non-blocking SASS warp trace that passes `lake exe trace-check` refines a blocking `Run` of `Outcomes` with identical acts and results. |
| **Bit-accurate numerics** | `shift_rn_nearest`, `round_pack`, `Format.round_rn_nearest`, `cvt_round_trip` (`NV/Num/Theorems.lean`) | Exact integer-arithmetic rounding and round-trip guarantees across IEEE formats with zero host floating point. |
| **Tensor-core K-loops** | `WgmmaShare.kloop`, `Tcgen05Share.kloop`, `utcbar_arrive`, `commit_written` (`NV/Formal/`) | Hopper BF16 `wgmma` and Blackwell `tcgen05.mma` K-loops over 128-byte swizzled TMA boxes produce exact hardware-datapath matrix products and order MMA reads before TMA slot reuse via `UTCBAR`. |
| **PTX-to-SASS refinement** | `Examples/ElemAdd.lean` (`refines`) | For every global memory state, a real `ptxas`-compiled `sm_90a` SASS kernel makes progress, never faults, and refines its source PTX program byte for byte. |

## Relation to other GPU verifiers

- **GPUVerify, Faial, and GKLEE** are static or concolic race checkers over CUDA/OpenCL source using SMT solvers or memory access protocols. They scale automatically to checking data-race freedom across many kernels, but they do not execute compiled SASS, model cycle-level microarchitecture, or prove functional outputs of tensor-core K-loops against IEEE/hardware numerics.
- **SF Tensor's PTX formalization (Nov 2026)** takes a similar Lean 4 per-thread oracle approach. `nvgpu-lean` retains both Fence-SC and No-Thin-Air, models bit-exact `NV.Num` floating-point and tensor-core bit patterns rather than real numbers, adds the sound operational request machine (`Flat.sound`, `Sim.done_outcome`) and `drf_sc`, and covers compiled SASS alongside PTX (`docs/formal.md`).

## Explicit assumptions and limits

Every formal claim states what lies outside its proof boundary (`docs/formal.md`):

- **Uniform access granularity:** accesses to a given location must share size and alignment (`Uniform`); mixed-size races are undefined in PTX §8.7.2.
- **Reference vs timed engine:** `Sim.done_outcome` proves soundness for the blocking synchronous reference machine (`SimInv.plain`). Non-blocking warp pipelines in the timed engine are checked per trace via `lake exe trace-check` (`Trace.kernel_run`), not globally for all possible programs; asynchronous operations are modeled directly in `Outcomes`.
- **Register-level `wgmma` rules:** `wgmma.fence` before mutating accumulators and `wait_group` before reading them are checked statically on compiled SASS by `lake exe sass-ctrl`, not encoded in `WgmmaShare`.
- **Warp collectives:** `shfl`, `vote`, `bar.warp.sync`, and `bar.red` are modeled in `Outcomes` (`Program.CollectsOk`), while collective memory-ordering edges are conservatively omitted so proved outcomes form a sound superset.
- **Non-blocking async dependencies:** No-Thin-Air tracks semantic dependencies through each thread's step function, not across asynchronous agents or across lanes of a warp agent.
