import NV.Async.Tcgen05
import NV.SASS.Async
import NV.Formal.WgmmaShare
import NV.Formal.Pipeline

/-!
# What a `tcgen05.mma` computes on, where its result goes, and the ring that feeds it

Blackwell's MMA at parity with `WgmmaShare`'s warpgroup MMA. A plain MMA (`Plain`: `.cta_group::1`,
`kind::f16`, M 128, K 16, bf16 operands K-major in shared memory, D in F32 at lane 0) is `Inst.op`:
`op_spec` gives its loads (A's and B's chunks at their descriptor addresses, D's chunks in tensor memory
when it accumulates), its stores (D's chunks) and its result (Blackwell's datapath on the elements its
shared loads returned, onto D's prior words or zero). `result_smem`: when those loads returned a shared
memory `M`'s chunks, it multiplies the 16-bit elements `M` holds at the descriptors' addresses;
`result_tile`: with both operands TMA's boxes under the 128-byte swizzle, it multiplies the global
tiles. `stores_place` puts word `e` of the result at lane `e / N`, column `dc + e % N`; `acc_chain`
reads the previous MMA's words back as the next one's D; `kloop` composes them: a K loop of MMAs on TMA
tiles leaves D the chain of products of the global tiles. The ring: `utcbar_arrive` shows
`tcgen05.commit` (`UTCBAR`) is the empty barrier's arrive that `Pipeline.Empty` asks for (a release
arrive-on of one arrival and no bytes, after the warp's earlier `tcgen05` operations), and
`commit_written` its write, so `Pipeline.Empty.war` orders a round's MMAs' reads of a slot before TMA's
refill of it, as `Pipeline.Full.raw` orders TMA's copies before the MMAs that wait on the full barrier.
-/

namespace NV.Formal.Tcgen05Share

open NV NV.Num NV.Async NV.Async.Wgmma NV.Async.Tcgen05 NV.Formal.WgmmaData NV.Formal.TileLayout
open NV.Formal.WgmmaShare

/-- The instruction descriptor of a dense bf16 MMA into F32, M 128 by `N`, both operands K-major. -/
def bf16Desc (N : Nat) : IDesc where
  sparse := false
  saturate := false
  dtype := 1
  atype := 1
  btype := 1
  negA := false
  negB := false
  transA := false
  transB := false
  n := N
  m := 128
  maxShift := 0

/-- A `kind::f16` MMA of one CTA (`.cta_group::1`, M 128, K 16), bf16 operands K-major in shared memory
(A at `dA`, B at the instruction's), D in F32 at lane 0, column `dc`, `N` columns. -/
structure Plain (x : Inst) (dA : Desc) (N dc : Nat) : Prop where
  kind : x.kind = .f16
  idesc : x.idesc = bf16Desc N
  a : x.a = .smem dA
  pair : x.pair = none
  ws : x.ws = false
  zeroMask : x.zeroMask = 0
  scales : x.scales = none
  spMeta : x.spMeta = none
  d : x.d = dc
  lane0 : dc < 2 ^ 16
  n16 : N % 16 = 0
  nlo : 16 ≤ N
  nhi : N ≤ 256
  cols : dc + N ≤ columns
  /-- Neither operand in the 128-byte swizzle of 32-byte atoms (the model's MN-major TF32 layout). -/
  swA : dA.swizzle ≠ .b128Atom32
  swB : x.b.swizzle ≠ .b128Atom32

/-- A K-major bf16 operand's element `k` of row (column) `mn`, at its descriptor's address. -/
def at16 (d : Desc) (mn k : Nat) : Nat := d.addrOf .bf16 true mn k

/-- D's 16-byte chunks, row by row: chunk `q` of row `r` at lane `r`, columns `dc + 4q` to `dc + 4q + 3`. -/
def dChunks (dc N : Nat) : Array Nat :=
  (Array.range 128).flatMap fun r => (Array.range (N / 4)).map fun q => byteAt r (dc + 4 * q)

/-- The shared chunks an MMA reads: A's then B's elements' chunks, each once (`chunks`). -/
def sChunks (dA dB : Desc) (N : Nat) : Array Nat := chunks (blocks (at16 dA) 128 16 ++ blocks (at16 dB) N 16)

/-- The MMA's arithmetic: Blackwell's `kind::f16` datapath into F32 on A's rows and B's columns
(16 elements each, as 16-bit patterns) and D's prior words `c`, D's words row-major. -/
def product (A : Nat → Nat → Nat) (B : Nat → Nat → Nat) (N : Nat) (c : Array Nat) : Array UInt32 :=
  (Blackwell.f16f32.value.tile InType.bf16.format InType.bf16.format Format.f32
    ((Array.range 128).map fun r => (Array.range 16).map (A r))
    ((Array.range N).map fun j => (Array.range 16).map (B j)) c).map UInt32.ofNat

/-- Rows read through the blocks of their addresses are rows read at the addresses. -/
theorem map_blocks (g : Nat → Nat) (f : Nat → Nat → Nat) (n K : Nat) :
    (Array.range n).map (fun r => (Array.range K).map fun k => g (blocks f n K)[r * K + k]!) =
      (Array.range n).map fun r => (Array.range K).map fun k => g (f r k) := by
  refine Array.map_congr_left fun r hr => Array.map_congr_left fun k hk => ?_
  simp only [Array.mem_range] at hr hk
  rw [blocks_get f hr hk]

theorem laneOf_lt {a : Nat} (h : a < 2 ^ 16) : laneOf a = 0 := by
  simp [laneOf, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt h]

theorem colOf_lt {a : Nat} (h : a < 2 ^ 16) : colOf a = a := by simp [colOf, Nat.mod_eq_of_lt h]

/-- **The operation of a plain MMA**: it loads the shared chunks holding A's and B's elements at
their descriptors' addresses (and, accumulating, D's chunks in tensor memory), stores D's words to
D's chunks, and its result is the datapath's product of the elements its shared loads returned, onto D's
prior words (accumulating) or zero. -/
theorem op_spec {x : Inst} {dA : Desc} {N dc : Nat} (h : Plain x dA N dc) (addr : Nat → UInt64) :
    ∃ t, x.op addr = .ok t ∧
      t.loads = loadReqs (sChunks dA x.b N) addr ++
        (tmemReqs .ld #[] ++ (tmemReqs .ld (if x.accumulate then dChunks dc N else #[]) ++
          (tmemReqs .ld #[] ++ tmemReqs .ld #[]))) ∧
      (∀ d, t.stores d = tmemReqs .st (dChunks dc N) d) ∧
      t.macs = 128 * N * 16 ∧ t.dKey = dc ∧
      ∀ data, t.result data = product
        (fun r k => elem (image (sChunks dA x.b N) data) 16 (at16 dA r k))
        (fun j k => elem (image (sChunks dA x.b N) data) 16 (at16 x.b j k)) N
        ((Array.range (128 * N)).map fun e =>
          if x.accumulate then (data[4 * (sChunks dA x.b N).size + e]?.getD 0).toNat else 0) := by
  obtain ⟨hk, hi, ha, hp, hw, hz, hs, hm, hd, hl, h1, h2, h3, h4, h5, h6⟩ := h
  have hN : (N % 8 = 0 ∧ 8 ≤ N) ∧ N ≤ 256 := ⟨⟨by omega, by omega⟩, h3⟩
  simp only [Inst.op, bf16Desc, hk, hi, ha, hp, hw, hz, hs, hm, hd, Kind.scaled, Kind.packed, inType, accOf,
    Tcgen05.model, laneOf_lt hl, colOf_lt hl, hN]
  simp [InType.width, InType.bits, InType.k, InType.negate, rowLane, h5, h6, hN, h4]
  refine ⟨_, rfl, rfl, fun _ => rfl, rfl, rfl, fun data => ?_⟩
  show Array.map _ (Blackwell.f16f32.value.tile _ _ _
    ((Array.range 128).map fun r => (Array.range 16).map fun k =>
      elem (image (sChunks dA x.b N) data) 16 (blocks (at16 dA) 128 16)[r * 16 + k]!)
    ((Array.range N).map fun j => (Array.range 16).map fun k =>
      elem (image (sChunks dA x.b N) data) 16 (blocks (at16 x.b) N 16)[j * 16 + k]!) _) = _
  rw [map_blocks, map_blocks]
  rfl

/-! ## What it computes on: shared memory, and TMA's tiles -/

/-- **What a plain MMA computes** when its shared loads returned the chunks of shared memory `M`
(`data`: four words a chunk, in the loads' order) and its operands' elements sit at even addresses: the
datapath's product of the 16-bit elements `M` holds at A's and B's descriptor addresses, onto `c`. -/
theorem result_smem {x : Inst} {dA : Desc} {N dc : Nat} (h : Plain x dA N dc) {addr : Nat → UInt64} {t : MmaT}
    (ht : x.op addr = .ok t) {M : Nat → UInt8} {data : Resp}
    (hdata : ∀ i (hi : i < (sChunks dA x.b N).size),
      data.extract (4 * i) (4 * i + 4) = chunkWords M (sChunks dA x.b N)[i])
    (hevA : ∀ r < 128, ∀ k < 16, at16 dA r k % 2 = 0) (hevB : ∀ j < N, ∀ k < 16, at16 x.b j k % 2 = 0) :
    t.result data = product (fun r k => half M (at16 dA r k)) (fun j k => half M (at16 x.b j k)) N
      ((Array.range (128 * N)).map fun e =>
        if x.accumulate then (data[4 * (sChunks dA x.b N).size + e]?.getD 0).toNat else 0) := by
  obtain ⟨t', ht', -, -, -, -, hres⟩ := op_spec h addr
  rw [ht'] at ht
  cases ht
  rw [hres data]
  have hnd := (chunks_spec (blocks (at16 dA) 128 16 ++ blocks (at16 x.b) N 16)).1
  have hin := (chunks_spec (blocks (at16 dA) 128 16 ++ blocks (at16 x.b) N 16)).2
  simp only [product]
  congr 2
  · refine Array.map_congr_left fun r hr => Array.map_congr_left fun k hk => ?_
    simp only [Array.mem_range] at hr hk
    exact elem16 hnd hdata (hin _ (Array.mem_append.2 (.inl (blocks_mem _ hr hk)))) (hevA r hr k hk)
  · refine Array.map_congr_left fun j hj => Array.map_congr_left fun k hk => ?_
    simp only [Array.mem_range] at hj hk
    exact elem16 hnd hdata (hin _ (Array.mem_append.2 (.inr (blocks_mem _ hj hk)))) (hevB j hj k hk)

/-- The element `(mn, k)` of a K-major bf16 operand under the 128-byte swizzle, its eight-row groups
1024 bytes apart, from `smem`: where TMA put chunk `k / 8` of row `mn` of a box of 128-byte rows. -/
theorem at16_tile {d : Desc} (hs : d.swizzle = .b128) (hb : d.baseOffset = 0) (hsbo : d.sbo = 1024)
    {smem : Nat} (hst : d.start = smem) (h16 : smem % 16 = 0) {m : TensorMap} (hsw : m.swizzle = .b128)
    (c0 c1 : Int) (mn k : Nat) : at16 d mn k = tileAddr m c0 c1 smem mn k := by
  have := (operand_chunk (m := m) (c0 := c0) (c1 := c1) (mn := mn) (k := k) hsw hs hb hsbo hst h16).1
  exact Except.ok.inj this

/-- Where a plain MMA's A and B are TMA's boxes: K-major under the 128-byte swizzle, eight-row groups
1024 bytes apart, from `smA` and `smB`, of the tensors `mA` at `(a0, a1)` and `mB` at `(b0, b1)`. -/
structure Tiles (x : Inst) (dA : Desc) (smA smB : Nat) (mA mB : TensorMap) : Prop where
  swA : dA.swizzle = .b128
  boA : dA.baseOffset = 0
  sboA : dA.sbo = 1024
  stA : dA.start = smA
  alA : smA % 16 = 0
  swB : x.b.swizzle = .b128
  boB : x.b.baseOffset = 0
  sboB : x.b.sbo = 1024
  stB : x.b.start = smB
  alB : smB % 16 = 0
  mapA : mA.swizzle = .b128
  mapB : mB.swizzle = .b128

/-- Row `mn`'s element `k` of the box at `(c0, c1)` of `m`, read from global memory `G`. -/
def gelem (G : Nat → UInt8) (m : TensorMap) (c0 c1 : Int) (mn k : Nat) : Nat :=
  half G (gaddr m c0 c1 mn (k / 8) + 2 * (k % 8))

/-- **A plain MMA on TMA's tiles multiplies the global tiles**: with A and B the boxes TMA placed
(`Tiles`) and shared memory holding each chunk of them as global memory `G` holds it, its result is the
datapath's product of the global elements, onto `c`. -/
theorem result_tile {x : Inst} {dA : Desc} {N dc : Nat} (h : Plain x dA N dc) {addr : Nat → UInt64}
    {t : MmaT} (ht : x.op addr = .ok t) {smA smB : Nat} {mA mB : TensorMap} (hT : Tiles x dA smA smB mA mB)
    {a0 a1 b0 b1 : Int} {M G : Nat → UInt8} {data : Resp}
    (hdata : ∀ i (hi : i < (sChunks dA x.b N).size),
      data.extract (4 * i) (4 * i + 4) = chunkWords M (sChunks dA x.b N)[i])
    (hTA : ∀ row q j, j < 16 → M ((chunk mA a0 a1 smA row q).smem + j) = G (gaddr mA a0 a1 row q + j))
    (hTB : ∀ row q j, j < 16 → M ((chunk mB b0 b1 smB row q).smem + j) = G (gaddr mB b0 b1 row q + j)) :
    t.result data = product (gelem G mA a0 a1) (gelem G mB b0 b1) N
      ((Array.range (128 * N)).map fun e =>
        if x.accumulate then (data[4 * (sChunks dA x.b N).size + e]?.getD 0).toNat else 0) := by
  have eA := at16_tile hT.swA hT.boA hT.sboA hT.stA hT.alA hT.mapA a0 a1
  have eB := at16_tile hT.swB hT.boB hT.sboB hT.stB hT.alB hT.mapB b0 b1
  rw [result_smem h ht hdata (fun r _ k _ => by rw [eA]; exact tileAddr_even hT.mapA hT.alA _ _ _ _)
    (fun j _ k _ => by rw [eB]; exact tileAddr_even hT.mapB hT.alB _ _ _ _)]
  have hM : ∀ (m : TensorMap) (c0 c1 : Int) (sm row k : Nat),
      (∀ row q j, j < 16 → M ((chunk m c0 c1 sm row q).smem + j) = G (gaddr m c0 c1 row q + j)) →
      half M (tileAddr m c0 c1 sm row k) = gelem G m c0 c1 row k := by
    intro m c0 c1 sm row k hT
    simp only [half, tileAddr, gelem]
    rw [hT row (k / 8) (2 * (k % 8)) (by omega), Nat.add_assoc, hT row (k / 8) (2 * (k % 8) + 1) (by omega),
      ← Nat.add_assoc]
  simp only [product]
  congr 2
  · refine Array.map_congr_left fun r _ => Array.map_congr_left fun k _ => ?_
    rw [eA, hM mA a0 a1 smA r k hTA]
  · refine Array.map_congr_left fun j _ => Array.map_congr_left fun k _ => ?_
    rw [eB, hM mB b0 b1 smB j k hTB]

/-! ## Tensor memory: where D's words go, and the next MMA's D -/

/-- Chunk `j` of D (`dChunks`): row `j / (N / 4)`'s chunk `j % (N / 4)`. -/
theorem dChunks_get {dc N : Nat} (hN : N % 4 = 0) {j : Nat} (hj : j < 128 * (N / 4)) :
    (dChunks dc N)[j]! = byteAt (j / (N / 4)) (dc + 4 * (j % (N / 4))) := by
  have hq : 0 < N / 4 := by
    rcases Nat.eq_zero_or_pos (N / 4) with h | h
    · rw [h] at hj; omega
    · exact h
  have := blocks_get (fun r q => byteAt r (dc + 4 * q)) (n := 128) (K := N / 4)
    (i := j / (N / 4)) (k := j % (N / 4)) ((Nat.div_lt_iff_lt_mul hq).2 (by omega))
    (Nat.mod_lt _ hq)
  rw [Nat.mul_comm, Nat.div_add_mod] at this
  exact this

theorem dChunks_size (dc N : Nat) : (dChunks dc N).size = 128 * (N / 4) := blocks_size _ _ _

/-- Word `w` of the chunk at `byteAt r (dc + 4q)` is column `dc + 4q + w` of lane `r`. -/
theorem byteAt_word (r c w : Nat) : byteAt r c + 4 * w = byteAt r (c + w) := by
  simp only [byteAt]; omega

/-- **Where a plain MMA's result goes**: its stores' requests, 32 chunks each, address D's chunk `j` at
slot `j % 32` of request `j / 32` with D's words `4j` to `4j + 3` there: word `e` of the result (row
`e / N`, column `e % N`) is the word at column `dc + e % N` of lane `e / N`. -/
theorem stores_place {dc N : Nat} (D : Array UInt32) (hD : D.size = 128 * N) {j : Nat}
    (hj : j < 128 * (N / 4)) :
    let rq := (tmemReqs .st (dChunks dc N) D)[j / 32]!
    rq.addrs[j % 32]! = some ((dChunks dc N)[j]!).toUInt64 ∧
      ∀ w < 4, rq.data[4 * (j % 32) + w]! = D[4 * j + w]! := by
  intro rq
  have hsz := dChunks_size dc N
  have hi : j / 32 < (128 * (N / 4) + 31) / 32 := by omega
  have hrq : rq = { asyncReq .tmem .st 16 (((dChunks dc N).extract (32 * (j / 32)) (32 * (j / 32) + 32)).map
      fun a => some a.toUInt64) with
      data := D.extract (128 * (j / 32)) (128 * (j / 32) + 4 * ((dChunks dc N).extract (32 * (j / 32))
        (32 * (j / 32) + 32)).size) } := by
    simp only [rq, tmemReqs, hsz]
    rw [getElem!_pos _ _ (by simpa using hi)]
    simp
  have hpart : j % 32 < ((dChunks dc N).extract (32 * (j / 32)) (32 * (j / 32) + 32)).size := by
    simp only [Array.size_extract, hsz]; omega
  have hadd : rq.addrs = ((dChunks dc N).extract (32 * (j / 32)) (32 * (j / 32) + 32)).map
      fun a => some a.toUInt64 := by rw [hrq]; rfl
  have hdat : rq.data = D.extract (128 * (j / 32)) (128 * (j / 32) + 4 * ((dChunks dc N).extract (32 * (j / 32))
      (32 * (j / 32) + 32)).size) := by rw [hrq]
  have hjs : j < (dChunks dc N).size := by rw [hsz]; exact hj
  clear_value rq
  clear hrq
  generalize dChunks dc N = dC at *
  refine ⟨?_, fun w hw => ?_⟩
  · rw [hadd, getElem!_pos ((dC.extract (32 * (j / 32)) (32 * (j / 32) + 32)).map
      fun a => some a.toUInt64) (j % 32) (by rw [Array.size_map]; exact hpart), Array.getElem_map,
      Array.getElem_extract, getElem!_pos dC j hjs]
    simp only [show 32 * (j / 32) + j % 32 = j by omega]
  · have hps : (dC.extract (32 * (j / 32)) (32 * (j / 32) + 32)).size =
        Min.min (32 * (j / 32) + 32) (128 * (N / 4)) - 32 * (j / 32) := by simp [hsz]
    have hin : 4 * (j % 32) + w < (D.extract (128 * (j / 32)) (128 * (j / 32) + 4 *
        (dC.extract (32 * (j / 32)) (32 * (j / 32) + 32)).size)).size := by
      simp only [Array.size_extract, hps, hD]; omega
    rw [hdat, getElem!_pos _ (4 * (j % 32) + w) hin, Array.getElem_extract,
      getElem!_pos D (4 * j + w) (by rw [hD]; omega)]
    simp only [show 128 * (j / 32) + (4 * (j % 32) + w) = 4 * j + w by omega]

/-- **The next MMA's D is the previous one's result**: where its loads of D's chunks (after its shared
chunks: `op_spec`) returned the words the previous MMA stored there, the accumulator it adds onto is that
result, word for word. -/
theorem acc_chain {x : Inst} {dA : Desc} {N : Nat} (hacc : x.accumulate = true) {data : Resp}
    {prev : Array UInt32} (hD : ∀ e < 128 * N, data[4 * (sChunks dA x.b N).size + e]? = some prev[e]!) :
    ((Array.range (128 * N)).map fun e =>
        if x.accumulate then (data[4 * (sChunks dA x.b N).size + e]?.getD 0).toNat else 0) =
      (Array.range (128 * N)).map fun e => prev[e]!.toNat := by
  refine Array.map_congr_left fun e he => ?_
  simp only [Array.mem_range] at he
  simp [hacc, hD e he]

/-! ## A K loop of MMAs onto one D -/

/-- One step of a K loop: a plain MMA (`Plain`), its operation, its shared loads' data and D's words
its loads of tensor memory returned, on TMA's boxes placed from the global tensors, shared memory holding
`M` when it reads. -/
structure Step where
  x : Inst
  t : MmaT
  dA : Desc
  data : Resp
  smA : Nat
  smB : Nat
  mA : TensorMap
  mB : TensorMap
  a0 : Int
  a1 : Int
  b0 : Int
  b1 : Int
  M : Nat → UInt8

/-- What `result_tile` asks of a step of `N` columns at D's column `dc`, with global memory `G`. -/
structure Step.Valid (st : Step) (N dc : Nat) (addr : Nat → UInt64) (G : Nat → UInt8) : Prop where
  plain : Plain st.x st.dA N dc
  op : st.x.op addr = .ok st.t
  tiles : Tiles st.x st.dA st.smA st.smB st.mA st.mB
  data : ∀ i (hi : i < (sChunks st.dA st.x.b N).size),
    st.data.extract (4 * i) (4 * i + 4) = chunkWords st.M (sChunks st.dA st.x.b N)[i]
  tileA : ∀ row q j, j < 16 → st.M ((chunk st.mA st.a0 st.a1 st.smA row q).smem + j) =
    G (gaddr st.mA st.a0 st.a1 row q + j)
  tileB : ∀ row q j, j < 16 → st.M ((chunk st.mB st.b0 st.b1 st.smB row q).smem + j) =
    G (gaddr st.mB st.b0 st.b1 row q + j)

/-- D's words a step's loads of tensor memory returned: `D`. -/
def Step.ReadsD (st : Step) (N : Nat) (D : Array UInt32) : Prop :=
  st.x.accumulate = true ∧ ∀ e < 128 * N, st.data[4 * (sChunks st.dA st.x.b N).size + e]? = some D[e]!

/-- **A K loop of MMAs on TMA's tiles accumulates their products in D**: the first step overwrites D,
each later one accumulates and reads back (`ReadsD`) what the one before it stored; D after the steps is
the datapath's chain of products of the global tiles, each onto the previous one's words. -/
theorem kloop {N dc : Nat} {addr : Nat → UInt64} {G : Nat → UInt8} :
    ∀ (steps : List Step) (D : Array UInt32),
      (∀ st ∈ steps, st.Valid N dc addr G) →
      (∀ (i : Nat) (hi : i < steps.length), (steps[i]'hi).ReadsD N
        (steps.take i |>.foldl (fun _ st => st.t.result st.data) D)) →
      steps.foldl (fun _ st => st.t.result st.data) D =
        steps.foldl (fun d st => product (gelem G st.mA st.a0 st.a1) (gelem G st.mB st.b0 st.b1) N
          ((Array.range (128 * N)).map fun e => d[e]!.toNat)) D
  | [], _, _, _ => rfl
  | st :: steps, D, hv, hread => by
    rw [List.foldl_cons, List.foldl_cons]
    have v := hv st (List.mem_cons_self ..)
    have hr := hread 0 (by simp)
    simp only [List.take_zero, List.foldl_nil, List.getElem_cons_zero] at hr
    have hstep : st.t.result st.data = product (gelem G st.mA st.a0 st.a1) (gelem G st.mB st.b0 st.b1) N
        ((Array.range (128 * N)).map fun e => D[e]!.toNat) := by
      rw [result_tile v.plain v.op v.tiles v.data v.tileA v.tileB, acc_chain hr.1 hr.2]
    rw [hstep]
    exact kloop steps _ (fun s hs => hv s (List.mem_cons_of_mem _ hs))
      (fun i hi => by
        have := hread (i + 1) (by simp; omega)
        simpa [List.take_succ_cons, hstep] using this)

/-! ## The ring: the MMAs release a stage with `tcgen05.commit`

A K loop's stages are a ring of shared-memory slots (`NV.Formal.Pipeline`): TMA fills a slot and completes
its full barrier; the MMA warp waits on it, issues the slot's MMAs, and releases the slot with
`tcgen05.commit` (`UTCBAR [URa], URZ`) on its empty barrier, once those MMAs have read it. The commit is
the empty barrier's arrive (`Pipeline.Empty`, whose `war` then orders the MMAs' reads of a round before
the producer's refill): one arrive-on without a byte count, a release, after the warp's earlier
`tcgen05` operations. -/

/-- **`tcgen05.commit` is an empty barrier's arrive**: a plain `UTCBAR [URa], URZ` is an asynchronous
operation of the warp's `tcgen05` group, started once the group's earlier operations completed, whose one
request is a release `mbarrier` arrive-on of one arrival and no bytes (`MBarOp.arrive 1 0 false`, as
`Pipeline.Empty` asks of each arrive). -/
theorem utcbar_arrive (env : NV.SASS.Env) (w : NV.SASS.View) (i : NV.SASS.Instr) (hm : i.mods = #[])
    {r : Nat} {off : Int} (h0 : i.operands[0]?.bind NV.SASS.AsyncSem.urMem = some (r, off))
    (h1 : i.operands[1]? = some (.reg NV.SASS.Reg.URZ)) :
    ∃ c, NV.SASS.utcbar env w i = .ok (.copy c) ∧ c.group = some .tcgen05 ∧ c.afterGroup = true ∧
      c.moves = #[] ∧ ∃ q, c.signals = #[q] ∧ q.op = .mbar (.arrive 1 0 false) ∧ q.sem = .release ∧
        q.bytes = 8 := by
  simp only [NV.SASS.utcbar, hm, h0, h1, NV.SASS.Instr.hasMod]
  simp
  exact ⟨_, rfl, rfl, rfl, rfl, _, rfl, rfl, rfl, rfl⟩

/-- **The commit's write is the empty barrier's next word**: where the arrive-on is defined on the word
the barrier's bytes `bs` spell, the commit's request writes the new word's bytes (`Pipeline.written_mbar`):
`Pipeline.Empty.e_v`'s step. -/
theorem commit_written {q : Req} (hq : q.op = .mbar (.arrive 1 0 false)) {bs : List UInt8} {w : UInt64}
    (h : MBarrierWord.apply (.arrive 1 0 false) (Pipeline.mword bs) = .ok w) (lane : Nat) (p : Piece) :
    q.written lane p bs = some (Pipeline.bytes64 w) :=
  Pipeline.written_mbar hq h lane p

end NV.Formal.Tcgen05Share
