---
title: Memory model and kernel proofs
description: "What nvgpu-lean proves in Lean 4, separated by evidence level: PTX 9.4 DRF-SC, request-machine soundness, Hopper wgmma and Blackwell tcgen05 K-loops, concrete PTX-to-SASS refinement, and empirical checks."
---

`nvgpu-lean` defines PTX 9.4, compiled SASS, integer-only floating-point arithmetic, and the PTX Chapter 8 memory model in Lean 4 so simulation and machine-checked proofs operate on the exact same transition functions.

## Mechanical proof gate

Running `sh scripts/check.sh` enforces two gates across `NV/` and `Examples/`:

1. **No escape hatches:** rejects `sorry`, `admit`, `axiom`, `@[extern]`, `implemented_by`, `unsafe`, `partial`, and `opaque` in library and proof files.
2. **Axiom audit (`lake exe audit`):** verifies every theorem in `NV` and `Examples` rests solely on Lean's standard three axioms (`propext`, `Classical.choice`, `Quot.sound`).

## Level 1: Proved on executable semantics

These guarantees are proved directly on the Lean 4 transition functions and memory model that execute kernels, across *all* legal thread interleavings and unbounded parameters that finite testing cannot exhaust.

### PTX ISA 9.4 memory model and DRF-SC (`NV/PTX/Memory/`, `NV/Formal/DRF.lean`)

`NV/PTX/Memory/` formalizes PTX ISA Chapter 8 over `ld`, `st`, `atom`, `red` (`.weak`, `.relaxed`, `.acquire`, `.release`, `.acq_rel`), scopes (`.cta`, `.cluster`, `.gpu`, `.sys`), fences (`fence.acq_rel`, `fence.sc`, `fence.proxy.*`), CTA/cluster barriers, mbarriers, and asynchronous operations (`cp.async.bulk`, TMA, `wgmma`, `tcgen05`). `Execution.consistent` checks well-formedness (`poWF`, `rfWF`, `coWF`, `scWF`, `rmwWF`, `barWF`) together with all five §8.10 axioms: Coherence, Fence-SC, Atomicity, No-Thin-Air (over semantic dependencies through each thread's step function), and Causality.

- **`drf_sc` and `drf_sc_outcomes`:** prove that any execution whose conflicting accesses are ordered by proxy-preserved causality (`ppcb_async_completion`, `ppcb_async_issue`, release/acquire chains, fences, and mbarriers) behaves sequentially consistently (`IsSC`), and `rmw_atomic_of_adjacent` rules out intervening writes inside race-free RMWs.
- **Differences from NVlabs `mixedproxy` (`ptx.als`):** `tools/litmus/crosscheck.py` cross-checks the Lean model against Lustig, Cooksey, and Giroux's Alloy model. Where the two disagree, `nvgpu-lean` follows PTX ISA 9.4 in four documented places (`docs/memory-model.md`): fences carry the generic proxy (§8.8, §8.10.6), reduction reads (`red`) do not start acquire patterns (§8.11.1), Fence-SC constrains fences ordered by base causality order (§8.10.2), and barriers are modeled explicitly with counted instances (§8.9.4).

### Operational request-machine soundness (`NV/Memory/Sound.lean`, `NV/Formal/Sim.lean`)

- **`Flat.sound` and `Sim.done_outcome`:** prove every completed synchronous run of the blocking reference request machine (`SimInv.plain`) leaves a final memory permitted by `Outcomes P` under PTX §8.10.
- **`NV.Flat.deliverShared_spec`:** proves retiring SM-local shared-memory lanes directly on the SM yields identical results to replaying them on a centralized shared-memory copy.

### Bit-accurate integer-only numerics (`NV/Num/Theorems.lean`)

Every floating-point and tensor-core operation in `NV/Num/` executes in exact integer arithmetic followed by a single rounding step, with zero host floating point. `shift_rn_nearest`, `round_pack`, `Format.round_rn_nearest`, and `cvt_round_trip` prove nearest-even rounding optimality and lossless format round-trips for every bit encoding.

### Unbounded concurrency protocols (`Examples/`)

- **Split-KV atomic merge (`Examples/SplitMergeProgram.lean`, `merge_correct`):** proves that for *any* split count $0 < K < 2^{32}$ and any partial words, every allowed PTX execution terminates cleanly and writes the exact modulo-$2^{32}$ sum of all partials.
- **TMA producer/consumer rings (`Examples/AsyncCopy.lean`, `Examples/RingSafety.lean`, `Examples/RingProgram.lean`):** `ring_safe` and `ring_correct` prove that for any valid slot count, producer count, consumer count, and stage count, a full/empty mbarrier ring with `fence.proxy.async` never over-arrives, never polls a stale parity, never overwrites an unread stage, and preserves every transferred word.

## Level 2: Proved on K-loop contracts, per-trace validation, or concrete kernels

These theorems are also checked by Lean 4 with zero `sorry`, but carry explicit scope boundaries rather than covering arbitrary compiled programs globally:

- **Hopper `wgmma` and Blackwell `tcgen05` K-loops (`NV/Formal/WgmmaShare.lean`, `NV/Formal/Tcgen05Share.lean`):** `WgmmaShare.kloop` (Hopper BF16 `wgmma`) and `Tcgen05Share.kloop` (Blackwell `.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulators) prove that K-loops reading 128-byte swizzled TMA shared-memory boxes produce the exact tensor-core product block across accumulator words or TMEM columns, and `utcbar_arrive` / `commit_written` prove `tcgen05.commit` (`UTCBAR`) acts as the release arrive-on ordering MMA reads before TMA refills a slot. Register-level `wgmma.fence` / `wait_group` rules sit outside `WgmmaShare` (checked statically by `lake exe sass-ctrl`), and composing a full GEMM tile theorem directly with `ring_correct` remains open.
- **Concrete `ptxas`-compiled PTX-to-SASS refinement (`Examples/ElemAdd.lean`, `refines`):** proves for every initial global memory `g : Store` that one real `ptxas`-compiled `sm_90a` SASS kernel makes progress, never faults or exits `.unsupported`, and matches its source PTX outcome byte for byte. This proves refinement for that compiled binary, not for `ptxas` in general.
- **Per-run non-blocking warp trace refinement (`NV/Formal/NonBlocking.lean`, `NV/Formal/TraceCheck.lean`):** `RunNB.blocking` and `Trace.kernel_run` (`lake exe trace-check`) prove that any recorded non-blocking timed warp trace that replays cleanly corresponds to a valid blocking `Run` of `Outcomes` with identical acts and results. This validates individual timed traces rather than proving all timed engine runs globally.
- **Warp-specialization barrier models (`Examples/Warps.lean`, `Examples/JoinBugs.lean`):** prove three real barrier-count and helper-warp aliasing bugs fail verification while their shipped fixes complete under every interleaving in a straight-line role model.

## Level 3: Empirical verification (not formally proved)

Properties outside the formal proof boundary rely on executable checking and differential testing against silicon:

- **Dynamic bug checks:** `--races` (shared, global, and async proxy races plus timed writeback hazards) and `--unwritten` (dual-fill unwritten output byte detection).
- **Static SASS checks:** `lake exe sass-ctrl` for Hopper warpgroup MMA fences, scoreboards, and control-code spacing.
- **Differential and oracle suites:** `lake exe sass-diff` (PTX interpreter vs compiled SASS), `lake exe ptx-oracle` (ROCetta scalar ALU C semantics), `num-data` (Khattak & Mikaitis tensor-core outputs and PTX Math MUFU), and `tools/litmus/crosscheck.py` (Alloy `mixedproxy` regression suite).
- **Lifter and silicon parity:** 33/33 bit-exact lifted example launches on A100/GH200, 11/11 JAX and 12/12 PyTorch bit-exact outputs vs physical GH200/A100, line-for-line `tsim` C++ parity with `NV.Core.Engine`, and silicon timing calibration (~7.8% held-out cycle error).

## Relation to other GPU verifiers

- **GPUVerify, Faial, and GKLEE** are static or concolic race checkers over CUDA/OpenCL source using SMT solvers or memory access protocols. They automate data-race checking over many source kernels, whereas `nvgpu-lean` executes compiled SASS, models cycle-level microarchitecture, and proves functional tensor-core and memory-model outputs against bit-exact numerics.
- **SF Tensor's PTX formalization (Nov 2026)** takes a similar Lean 4 per-thread oracle approach. `nvgpu-lean` keeps both Fence-SC and No-Thin-Air, models bit-exact `NV.Num` bit patterns rather than real numbers, adds the sound operational request machine (`Flat.sound`, `Sim.done_outcome`) and `drf_sc`, and covers compiled SASS alongside PTX (`docs/formal.md`).

## Explicit assumptions and limits

- **Uniform access granularity:** accesses to one location must share size and alignment (`Uniform`); mixed-size races are undefined in PTX §8.7.2.
- **Reference vs timed engine:** `Sim.done_outcome` proves soundness for the blocking synchronous reference machine (`SimInv.plain`); asynchronous ops are modeled directly in `Outcomes`, and non-blocking timed warps are checked per trace by `lake exe trace-check`.
- **Warp collectives:** `shfl`, `vote`, `bar.warp.sync`, and `bar.red` are modeled in `Outcomes` (`Program.CollectsOk`), while collective memory-ordering edges are conservatively omitted so proved outcomes form a sound superset.
- **No-Thin-Air scope:** tracks semantic dependencies through each thread's step function, not across asynchronous agents or across lanes of a warp agent.
