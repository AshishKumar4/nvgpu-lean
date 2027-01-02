---
title: Memory model and kernel proofs
description: "Formal PTX ISA 9.4 memory model (proxies, scopes, happens-before, DRF-SC), operational request-machine soundness (Flat.sound), tensor-core K-loops, and exact evidence levels in nvgpu-lean."
---

Writing a GPU simulator in C++ and a separate memory-model spec in a theorem prover guarantees drift: the proof checks a simplified model while the simulator runs different semantics. `nvgpu-lean` defines PTX 9.4, compiled SASS (`sm_80` through `sm_120a`), integer-only floating-point arithmetic, and the PTX Chapter 8 memory model once in Lean 4. Functional execution, dynamic `--races` checking, and machine-checked proofs all run over the exact same transition functions.

## Mechanical proof gate

Running `sh scripts/check.sh` enforces two gates across `NV/` and `Examples/`:

1. **No escape hatches:** rejects `sorry`, `admit`, `axiom`, `@[extern]`, `implemented_by`, `unsafe`, `partial`, and `opaque` in library and proof files.
2. **Axiom audit (`lake exe audit`):** verifies every theorem in `NV` and `Examples` rests solely on Lean's standard three axioms (`propext`, `Classical.choice`, `Quot.sound`).

## PTX ISA 9.4 Chapter 8 memory model (`NV/PTX/Memory/Model.lean`)

On Ampere, Hopper, and Blackwell GPUs, program order alone does not order memory accesses across threads, or even across different hardware units inside the same thread block. Two hardware rules govern every synchronization protocol:

1. **Disjoint memory proxies:** regular loads and stores (`ld`, `st`, `atom`, `red`) use the **generic proxy**. Bulk copies and TMA (`cp.async.bulk`), warpgroup matrix multiplies (`wgmma`), and Blackwell tensor-core ops (`tcgen05.mma`) read and write shared memory through the **async proxy** (while Blackwell accumulators reside in **TMEM**). Synchronization in one proxy does not establish ordering with another unless an explicit proxy fence bridges them.
2. **Hierarchical scopes:** a strong operation (`.relaxed`, `.acquire`, `.release`, `.acq_rel`, or a fence) only interacts with threads inside its scope (`.cta`, `.cluster`, `.gpu`, `.sys`). Two operations $a$ and $b$ are **morally strong** (`strongR a b`) only when $a$'s scope contains $b$'s thread, $b$'s scope contains $a$'s thread, and both execute in the **same proxy**:

$$\text{strongR}(a, b) \iff \text{inScope}(a, b) \land \text{inScope}(b, a) \land \text{proxy}(a) = \text{proxy}(b)$$

Weak operations (`.weak`) have thread scope, so they are strong only within their own thread.

### Exact relation stack from `order` to `cause`

Given a candidate execution `x : Execution n V` with program order `po`, async issue order `issue`, reads-from `rf`, coherence `co`, Fence-SC `sc`, read-modify-write pairs `rmw`, and counted barrier instances `bar`, `NV/PTX/Memory/Model.lean` builds the PTX §8.9 to §8.10 relations step by step:

| Relation | Definition in `NV/PTX/Memory/Model.lean` | Meaning |
|---|---|---|
| `order` | $\text{po} \cup \text{issue}$ | Intra-thread program order plus issue-to-async-agent order (§8.9.1.1) |
| `com` | $\text{rf} \cup \text{co}^+ \cup \text{fr}$ | Communication order (reads-from, coherence, from-reads) |
| `releaseSequence` | $\text{strong}(\text{relW} ; \text{poLoc}^? ; W) \cup \text{strong}(\text{relFence} ; \text{order}^+ ; W)$ | Release write or release fence followed by same-address/later writes |
| `observation` | $\text{strong}(\text{rf}) \cup \text{rmw}$ | Strong reads-from edges and atomic RMW pairs |
| `acquireSequence` | $\text{strong}(R_{\neg\text{red}} ; \text{poLoc}^? ; \text{acqR}) \cup \text{strong}(R_{\neg\text{red}} ; \text{order}^+ ; \text{acqFence})$ | Non-reduction read reaching an acquire read or acquire fence (§8.11.1) |
| `sync` | $\text{strong}(\text{relSeq} ; \text{obs}^+ ; \text{acqSeq}) \cup \text{bar}$ | Release-acquire synchronization chains and counted CTA/cluster barriers |
| `causeBase` | $\text{order}^+ \cup (\text{order}^* ; (\text{sc} \cup \text{sync})^+ ; \text{order}^*)$ | Base causality order across threads (§8.9.5) |
| `proxyFenceOps` | $\{(f, e) \mid \text{proxyFenced}(f) = \text{some}(\text{proxy}(e)) \land \text{sameBlock}(f, e)\}$ | Links a CTA-scoped `fence.proxy.<p>` to same-CTA events of proxy `<p>` |
| `proxyPreservedCauseBase` | Same-address union of `gen;cb;gen`, `cb ∩ sameBlock ∩ sameProxy`, `srcF;cb;gen`, `gen;cb;dstF`, `srcF;cb;dstF` (+ 4 alias-fence branches) | Base causality preserved across proxies via explicit proxy fences |
| `cause` | $\text{obs}^? ; \text{proxyPreservedCauseBase}$ | Full causality order (§8.9.5) |

An execution satisfies `Execution.consistent` when `wellFormed` (`poWF`, `rfWF`, `coWF`, `scWF`, `rmwWF`, `barWF`) holds alongside all five §8.10 axioms:

- **Coherence (§8.10.1):** `poLoc` and `com` agree per location.
- **Fence-SC (§8.10.2):** `sc` is consistent with `causeBase` on `fence.sc` events.
- **Atomicity (§8.10.3):** $(\text{strong}(\text{fr}) ; \text{strong}(\text{co})) \cap \text{rmw} = \emptyset$ (no morally strong write intervenes between an atomic RMW's read and write).
- **No-Thin-Air (§8.10.4):** $\text{rf} \cup \text{dep}$ is acyclic (where `dep` contains semantic dependencies through each thread's step function).
- **Causality (§8.10.6):** $\text{com}^? ; \text{cause}$ is irreflexive.

### Concrete walkthrough: why omitting `fence.proxy.async` creates `WAR_proxy`

Suppose a TMA producer and a warp consumer share a shared-memory buffer `S`:

1. Producer issues `cp.async.bulk` writing `S` (async proxy). TMA completion carries an implicit `fence.proxy.async` (`srcF`) followed by `complete_tx` (release on `full_mbar`).
2. Consumer polls `mbarrier.try_wait` (acquire on `full_mbar`), reads `S` with generic `ld.shared` ($r_{\text{gen}}$), and signals `mbarrier.arrive` (release on `empty_mbar`).
3. Producer polls `empty_mbar` (acquire) and immediately issues the next `cp.async.bulk` writing `S` ($w_{\text{async}}$) **without** a `fence.proxy.async` in between.

Follow the relations on $(r_{\text{gen}}, w_{\text{async}})$:

- `sync` connects consumer's `mbarrier.arrive` to producer's `try_wait`, so `causeBase(r_gen, w_async)` holds.
- However, $r_{\text{gen}}$ is in the generic proxy and $w_{\text{async}}$ is in the async proxy (`sameProxy` is false).
- Checking the five branches of `proxyPreservedCauseBase`: `gen;cb;gen` fails (destination is async), `sameProxy` fails, `srcF;cb;gen` fails, and `gen;cb;dstF` fails because no `fence.proxy.async` stands in `causeBase` before $w_{\text{async}}$.
- Therefore `proxyPreservedCauseBase(r_gen, w_async)` is **false**: the consumer's read and producer's overwrite are a **model-level data race** (`WAR_proxy`), and the memory model permits $r_{\text{gen}}$ to read the next stage's overwritten bytes!
- Inserting `fence.proxy.async.shared::cta` after the producer's `empty_mbar` wait creates a `dstF` edge `(fence, w_async)` in `proxyFenceOps`. Now `gen;cb;dstF` holds (`ppcb_async_issue`), closing the race.

On Blackwell, `tcgen05.commit` (`UTCBAR`) bridges the symmetric direction: `Tcgen05Share.utcbar_arrive` and `commit_written` prove that `UTCBAR` acts as a release arrive-on ordering async MMA shared-memory reads before `Empty.war` permits TMA to refill the ring slot.

<!-- ILLUSTRATION: PTX Chapter 8 Memory Model, Proxies, Scopes, and DRF-SC - Diagram of generic, async (TMA/wgmma), and TMEM proxies across cta/cluster/gpu scopes showing how missing fence.proxy.async breaks proxyPreservedCauseBase (WAR_proxy race) while release/acquire mbarrier + proxy fence establishes gen;cb;dstF causality and sequentially consistent outcomes via Flat.sound. -->

### Where `NV/PTX/Memory/` differs from NVlabs `mixedproxy` (`ptx.als`)

`tools/litmus/crosscheck.py` cross-checks every nvlitmus test of Lustig, Cooksey, and Giroux's Alloy model (`NVlabs/mixedproxy`) against Lean. Four documented places follow PTX ISA 9.4 where `ptx.als` diverges (`docs/memory-model.md`):

1. **Fences carry the generic proxy:** in `ptx.als` fences carry no proxy, so `strongR` never relates a fence and §8.10.6's own `fence.sys` message-passing example fails to synchronize.
2. **Reduction reads (`red`) start no acquire pattern (§8.11.1):** enforced explicitly by `!(x.ev e).reduction` in `acquireSequence`.
3. **Fence-SC uses `causeBase` (§8.10.2):** `ptx.als` filters `cause` by address, making Fence-SC vacuous between fences; Lean checks `causeBase` directly.
4. **Counted barriers (§8.9.4):** CTA and cluster barrier arrivals and waits are modeled as separate events matched instance by instance ($k$-th arrival synchronizes with $k$-th wait).

## Level 1: Proved on executable semantics

These theorems are proved directly on the Lean 4 transition functions and memory model that execute kernels, across all legal thread interleavings and unbounded parameters.

### DRF-SC (`NV/PTX/Memory/DRF.lean`, `NV/Formal/DRF.lean`)

- **`drf_sc` and `drf_sc_outcomes`:** prove that if every pair of conflicting accesses to the same address (at least one a write) is ordered by `proxyPreservedCauseBase`, then the execution is sequentially consistent (`IsSC`: `order ∪ com` acyclic, coherence total per location, and `IsSC.reads_latest` yields a sequential interleaving where every read returns the most recent write).
- **`rmw_atomic_of_adjacent`:** proves no write intervenes between an RMW's read and write in a race-free execution.

### Operational request-machine soundness (`NV/Memory/Sound.lean`, `NV/Formal/Sim.lean`)

The simulator does not enumerate axiomatic candidate graphs; it steps threads against one operational `Flat` memory holding per-issuer in-flight queues (`NV/Memory/Flat.lean`). Three local delivery rules guard every lane delivery:

1. Overlapping accesses from the same thread deliver strictly in issue order.
2. A `.release` access delivers only after every earlier request of its thread has delivered.
3. No access of a thread delivers while an earlier `.acquire` request of that thread remains in flight; fences and barrier arrivals require a drained issuer queue.

- **`Flat.sound` (`Mem.sound`) and `Sim.done_outcome`:** prove via `Performed.consistent` and `Timed.consistent` that every accepted delivery trace induces a total perform order satisfying all five PTX §8.10 axioms, so every completed run of the blocking reference machine (`SimInv.plain`) produces a legal `Outcomes P` final memory.
- **`NV.Flat.deliverShared_spec`:** proves that retiring SM-local shared-memory accesses directly on each SM's own store yields identical results to replaying them on a centralized shared-memory copy inside the request machine.

### Bit-accurate integer-only numerics (`NV/Num/Theorems.lean`)

Every floating-point and tensor-core operation in `NV/Num/` computes in exact integer arithmetic followed by one rounding step, with zero host floating point. `shift_rn_nearest`, `shift_rn_tie`, `shift_sticky`, `round_pack`, `Format.round_rn_nearest`, and `cvt_round_trip` prove nearest-even rounding optimality and lossless format round-trips for every bit encoding.

### Unbounded concurrency protocols (`Examples/`)

- **Split-KV atomic merge (`Examples/SplitMergeProgram.lean`, `merge_correct`):** proves that for *any* split count $0 < K < 2^{32}$ and any partial words, every allowed PTX execution terminates cleanly and writes the exact modulo-$2^{32}$ sum of all partials.
- **TMA producer/consumer rings (`Examples/AsyncCopy.lean`, `Examples/RingSafety.lean`, `Examples/RingProgram.lean`):** `ring_safe` and `ring_correct` prove for any valid slot count, producer count, consumer count, and stage count that a full/empty mbarrier ring with `fence.proxy.async` never over-arrives, never polls a stale parity, never overwrites an unread stage, and delivers every transferred word intact.

## Level 2: Proved on K-loop contracts, per-trace validation, or concrete kernels

Checked by Lean 4 with zero `sorry`, each over the exact scope it states:

- **Hopper `wgmma` and Blackwell `tcgen05` K-loops (`NV/Formal/WgmmaShare.lean`, `NV/Formal/Tcgen05Share.lean`):** `WgmmaShare.kloop` (Hopper BF16 `wgmma`) and `Tcgen05Share.kloop` (Blackwell `.cta_group::1`, `kind::f16`, M=128, F32 tensor-memory accumulators) prove that K-loops reading 128-byte swizzled TMA shared-memory boxes leave the exact tensor-core product block across each lane's accumulator words or TMEM columns, and `utcbar_arrive` / `commit_written` prove `tcgen05.commit` (`UTCBAR`) orders MMA reads before TMA refills a ring slot. Register-level `wgmma.fence` / `wait_group` rules are checked statically by `lake exe sass-ctrl`.
- **Concrete `ptxas`-compiled PTX-to-SASS refinement (`Examples/ElemAdd.lean`, `refines`):** proves for every initial global memory `g : Store` that one real `ptxas`-compiled `sm_90a` SASS kernel makes progress, never faults or exits `.unsupported`, and matches its source PTX outcome byte for byte.
- **Per-run non-blocking warp trace refinement (`NV/Formal/NonBlocking.lean`, `NV/Formal/TraceCheck.lean`):** `RunNB.blocking` and `Trace.kernel_run` (`lake exe trace-check`) prove that any recorded non-blocking timed warp trace whose issues stay clear of pending write sets (`Op.readsWithin`, `Op.wbLocal`, `Op.confined`) refines a valid blocking `Run` of `Outcomes` with identical acts and results.
- **Warp-specialization barrier models (`Examples/Warps.lean`, `Examples/JoinBugs.lean`):** prove three real barrier-count and helper-warp aliasing bugs fail verification while their shipped fixes complete under every interleaving.

## Level 3: Empirical verification

Executable checks and differential tests against silicon:

- **Dynamic bug checks:** `--races` (shared, global, and async proxy races plus timed writeback hazards) and `--unwritten` (dual-fill `0x00`/`0xA5` unwritten output byte detection).
- **Static SASS checks:** `lake exe sass-ctrl` for Hopper warpgroup MMA fences, scoreboards, and control-code spacing.
- **Differential and oracle suites:** `lake exe sass-diff` (PTX interpreter vs compiled SASS), `lake exe ptx-oracle` (ROCetta scalar ALU C semantics), `num-data` (Khattak & Mikaitis tensor-core outputs and PTX Math MUFU), and `tools/litmus/crosscheck.py` (Alloy `mixedproxy` regression suite).
- **Lifter and silicon parity:** 33/33 bit-exact lifted example launches on A100/GH200, 11/11 JAX and 12/12 PyTorch bit-exact outputs vs physical GH200/A100, line-for-line `tsim` C++ parity with `NV.Core.Engine`, and silicon timing calibration (~7.8% held-out cycle error).

## Relation to other GPU verifiers

- **GPUVerify, Faial, and GKLEE** are static or concolic race checkers over CUDA/OpenCL source using SMT solvers or memory access protocols. They automate data-race checking over many source kernels, whereas `nvgpu-lean` executes compiled SASS, models cycle-level microarchitecture, and proves functional tensor-core and memory-model outputs against bit-exact numerics.
- **SF Tensor's PTX formalization (Nov 2026)** takes a similar Lean 4 per-thread oracle approach. `nvgpu-lean` keeps both Fence-SC and No-Thin-Air, models bit-exact `NV.Num` bit patterns rather than real numbers, adds the sound operational request machine (`Flat.sound`, `Sim.done_outcome`) and `drf_sc`, and covers compiled SASS alongside PTX (`docs/formal.md`).

## Assumptions

- **Uniform access granularity:** accesses to one location must share size and alignment (`Uniform`); mixed-size races are undefined in PTX §8.7.2.
- **Reference vs timed engine:** `Sim.done_outcome` proves soundness for the blocking synchronous reference machine (`SimInv.plain`); asynchronous ops are modeled directly in `Outcomes`, and non-blocking timed warps are checked per trace by `lake exe trace-check`.
- **Warp collectives:** `shfl`, `vote`, `bar.warp.sync`, and `bar.red` are modeled in `Outcomes` (`Program.CollectsOk`), while collective memory-ordering edges are conservatively omitted so proved outcomes form a sound superset.
- **No-Thin-Air scope:** tracks semantic dependencies through each thread's step function, not across asynchronous agents or across lanes of a warp agent.
