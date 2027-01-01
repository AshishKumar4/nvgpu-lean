import NV.Core.Params
import NV.Core.Memory.Rate
import NV.Core.Memory.Map
import NV.Memory.Flat

/-!
# The memory system's configuration

What both halves of the memory system (`NV.Core.Memory.Sm`, the SMs' side; `NV.Core.Memory.L2`,
the crossbar, L2 and DRAM) share: who issued a request, what it delivers, the timing derived from
a part's `Params`, and the counters.
-/

namespace NV.Core

open NV

/-- Who issued a request: the engine's identifiers, echoed back in the delivery. -/
structure Origin where
  sm : Nat
  smsp : Nat
  /-- The CTA's index on its SM. -/
  cta : Nat
  /-- The warp's slot on its SM. -/
  slot : Nat
  deriving Repr, Inhabited, BEq, Hashable

/-- A request reaching its issuer: the response words (`Resp`; empty for stores, reductions and
fences) at cycle `at_`. Every request delivers: a store's delivery is its acknowledgement. -/
structure Delivery where
  id : Nat
  origin : Origin
  at_ : Nat
  resp : Resp
  fence : Bool
  deriving Inhabited

namespace Memory

/-- The memory system's timing, derived from a part's `Params` by `Config.ofParams`. -/
structure Config where
  /-- Whether the SMs check their CTAs' threads for data races (`RaceCheck`). -/
  races : Bool := false
  /-- Whether the request machine (`NV.Memory.Flat`) checks the SMs' shared-memory requests: each one's
  issue and lanes' performs replayed in the L2's phase B (`Rm.replay`), each lane checked against
  its issuer's earlier requests and retired. Nothing the machine delivers depends on them (an SM
  performs its own shared memory), so a run without them takes the same cycles and reads the same
  values, but is not shown a sequence of request-machine steps (`Mem.sound`). -/
  checked : Bool := true
  smsps : Nat
  /-- Per SM, the L2 partition it reaches without crossing the partition link. -/
  nearPartition : Array Nat
  sectorBytes : Nat
  lineBytes : Nat
  banks : Nat
  bankBytes : Nat
  mioDepth : Nat
  lsuInterval : Nat
  addressInterval : Nat
  storeRegCycles : Nat
  /-- A sub-partition's shared-memory data path for loads and for stores, bytes per thousand cycles (0: none). -/
  subLoadBytes : Nat := 0
  subStoreBytes : Nat := 0
  /-- Cycles per data-port wavefront. -/
  wavefrontCycles : Nat
  l1Sets : Nat
  l1Ways : Nat
  /-- Lines the L1 can have misses outstanding for at once (its MSHRs). -/
  l1Mshrs : Nat := 512
  /-- Sectors the L1 tag stage looks up per cycle. -/
  l1TagSectors : Nat := 4
  storeInvalidates : Bool
  /-- Issue to the tag stage (or to the data port, for shared memory). -/
  front : Nat
  /-- Tag stage or L1 fill to registers. -/
  backL1 : Nat
  /-- Data port to registers, shared memory. -/
  backShared : Nat
  /-- Crossbar request leg and response leg, to the near (0) and the far (1) partition. -/
  out : Array Nat
  back : Array Nat
  dramExtra : Nat
  /-- Code lines an SM has reading from DRAM at once (`FrontEndParams.codeDramReads`; 0: no
  limit). -/
  codeDramReads : Nat := 0
  slices : Nat
  partitions : Nat
  /-- Reads of a line homed in the far partition leave a copy in the reader's partition, which
  serves later reads there; writes go to the home slice. -/
  farCopies : Bool
  l2Sets : Nat
  l2Ways : Nat
  channels : Nat
  slice : Rate
  xbar : Rate
  /-- Per SM, its GPC; and the GPC's link from the L2, which its SMs share. -/
  gpcOf : Array Nat := #[]
  /-- The GPCs and the TPCs (SM pairs) whose links `L2Res` lays out: counted once, from `gpcOf`. -/
  gpcs : Nat := 0
  tpcs : Nat := 0
  gpcLink : Rate := { units := 0 }
  /-- The link from the L2 the two SMs of a TPC (SMs `2k` and `2k + 1`) share. -/
  tpcLink : Rate := { units := 0 }
  /-- Write bytes a slice takes for every `sliceRead` it returns (`slice`'s rate). -/
  sliceRead : Nat
  sliceWrite : Nat
  xbarWrite : Rate
  /-- Reduction operands' bytes out of the SM for every `xbarWriteBytes` of stores' data
  (`xbarWrite`'s rate). -/
  xbarWriteBytes : Nat
  xbarRed : Nat
  far : Rate
  channel : Rate
  /-- Bytes of a channel's time a turn between reading and writing costs (`dramTurnaroundPs`). -/
  turnBytes : Nat := 0
  /-- A DRAM channel's banks (`MemoryParams.dramBanks`, 0: none) and the cycles a read holds one. -/
  dramBanks : Nat := 0
  bankCycles : Nat := 0
  /-- A bank's refresh interval and the cycles its refresh holds it (`MemParams.dramRefreshIntervalPs`,
  `dramRefreshBankPs`); 0: none. -/
  refreshInterval : Nat := 0
  refreshCycles : Nat := 0
  /-- Lines a DRAM channel takes in a row before the next channel's, as a shift (`MemParams.dramInterleaveLines`). -/
  chanShift : Nat := 2
  /-- A DRAM channel's reads waiting (`MemParams.dramQueue`; 0: no bound). -/
  dramQueue : Nat := 0
  /-- Atomic operations per slice. -/
  atom : Rate
  /-- Cycles an atomic spends in the atomic unit beyond a hit (`MemParams.l2AtomicCycles`). -/
  atomCycles : Nat := 0
  dsmem : Rate
  dsmemOut : Nat
  dsmemBack : Nat
  /-- A CTA pair's tensor-core traffic with its peer, each way (`TensorParams.pairRoundTrip`); 0 takes
  the network's (`dsmemOut`, `dsmemBack`). A launch without clusters of two sets them to 0, and one without
  clusters the network's too (`forLaunch`), so its quanta (`lookahead`) are the paths it uses. -/
  pairOut : Nat := 0
  pairBack : Nat := 0
  smemAtomInterval : Nat
  /-- A 16-byte-a-lane shared load's extra data-stage cycles and answer latency (`MemParams.smemWideLoadCycles`,
  `smemWideLoadLatency`). -/
  wideLoadCycles : Nat := 0
  wideLoadLatency : Nat := 0
  /-- `tcgen05.ld`/`st` to their data (`TensorParams.tmemLatency`). -/
  tmemLatency : Nat := 0
  /-- A warpgroup MMA's operand reads take the data stage at this many per mille of a cycle a
  wavefront; 0, the tensor core's own port (`TensorParams.wgmmaOperandDataPermille`). -/
  wgmmaOperandData : Nat := 0
  /-- An unfinished `try_wait`'s hold (`SyncParams.tryWaitLimit`). -/
  tryWaitLimit : Nat := 0
  /-- A held `try_wait`'s wake (`SyncParams.tryWaitWake`). -/
  tryWaitWake : Nat := 0
  deriving Repr, Inhabited

/-- The shared-memory carve-out the driver picks for `demand` bytes of shared memory per SM: the
smallest supported size that holds it. -/
def carveout (sizesKB : List Nat) (demand : Nat) : Nat :=
  match (sizesKB.map (· * 1024)).filter (· ≥ demand) with
  | [] => (sizesKB.map (· * 1024)).foldl max 0
  | c :: cs => cs.foldl min c

/-- Per SM, its L2 partition. SMs are numbered GPC by GPC, and the first half of the GPCs reach
partition 0 directly (inferred; a100-whitepaper p. 35). On the A100 the count holds (l2part.txt: 64 of
108 SMs near SM 0's partition, the rule's 64) but not the order: its SM ids interleave the two. -/
def nearPartitions (gpcSMs : List Nat) (partitions : Nat) : Array Nat := Id.run do
  let g := max gpcSMs.length 1
  let mut out := #[]
  let mut i := 0
  for n in gpcSMs do
    for _ in [0:n] do out := out.push (i * partitions / g)
    i := i + 1
  return out

/-- Timing for `p`, with `smemDemand` bytes of shared memory per SM fixing the L1's share of the
combined array. -/
def Config.ofParams (p : Params) (smemDemand : Nat) : Config :=
  let m := p.mem
  let s := m.smemLatency.value
  let h := m.l1HitLatency.value
  -- The L2 and crossbar keep their own clock (`l2ClockRefMHz`): at another SM clock their rates
  -- move the same bytes per second, and the time-fixed share of an L2 hit's latency
  -- (`l2LatencyFixedPermille`) takes the cycles that time is.
  let clock := p.clockMHz.value
  let ref := if m.l2ClockRefMHz.value == 0 then clock else m.l2ClockRefMHz.value
  let fixed := min m.l2LatencyFixedPermille.value 1000
  let lref := if m.l2LatencyRefMHz.value == 0 then clock else m.l2LatencyRefMHz.value
  let atClock (lat : Nat) : Nat :=
    (lat * (1000 - fixed) * lref + lat * fixed * clock + 500 * lref) / (1000 * max lref 1)
  -- DRAM's part of a miss is time: measured at `dramLatencyRefMHz`, the cycles it is at this clock.
  let dramExtra := m.dramLatency.value - (m.l2NearHitLatency.value + m.l2FarHitLatency.value) / 2
  let dramRef := m.dramLatencyRefMHz.value
  let dramExtra := if dramRef == 0 then dramExtra else (dramExtra * clock + dramRef / 2) / dramRef
  let near := atClock m.l2NearHitLatency.value
  let far := atClock m.l2FarHitLatency.value
  let front := s / 2
  let line := m.lineBytes.value
  let l1Bytes := m.l1SmemBytes.value - carveout m.smemCarveoutsKB.value smemDemand
  let slices := max m.l2Slices.value 1
  let channels := max m.dramChannels.value 1
  let dsExtra := m.dsmemLatency.value - s
  { smsps := p.smsps.value
    nearPartition := nearPartitions p.gpcSMs.value m.l2Partitions.value
    sectorBytes := m.sectorBytes.value
    lineBytes := line
    banks := m.smemBanks.value
    bankBytes := m.smemBankBytes.value
    mioDepth := m.mioQueueDepth.value
    lsuInterval := m.lsuInterval.value
    addressInterval := m.addressInterval.value
    storeRegCycles := m.storeRegCycles.value
    subLoadBytes := m.subLoadBytesPerKCycle.value
    subStoreBytes := m.subStoreBytesPerKCycle.value
    wavefrontCycles := max 1 ((m.smemBanks.value * m.smemBankBytes.value + m.l1BytesPerCycle.value - 1)
      / max m.l1BytesPerCycle.value 1)
    l1Sets := l1Bytes / line / max m.l1Ways.value 1
    l1Ways := m.l1Ways.value
    l1Mshrs := m.l1Mshrs.value
    l1TagSectors := m.l1TagSectorsPerCycle.value
    storeInvalidates := m.l1StoreInvalidates.value
    front
    backL1 := h - front
    backShared := s - front
    out := #[(near - h) / 2, (far - h) / 2]
    back := #[near - h - (near - h) / 2, far - h - (far - h) / 2]
    dramExtra
    codeDramReads := p.frontEnd.codeDramReads.value
    slices
    partitions := max m.l2Partitions.value 1
    farCopies := m.l2FarCopiesNear.value
    l2Sets := m.l2Bytes.value / slices / line / max m.l2Ways.value 1
    l2Ways := m.l2Ways.value
    channels
    slice := Rate.atClock m.l2SliceBytesPerCycle.value ref clock
    sliceRead := m.l2SliceBytesPerCycle.value
    sliceWrite := m.l2SliceWriteBytesPerCycle.value
    xbar := Rate.atClock m.xbarBytesPerCycle.value ref clock
    gpcOf := (p.gpcSMs.value.zipIdx.flatMap fun (n, g) => List.replicate n g).toArray
    gpcs := p.gpcSMs.value.length
    tpcs := (p.gpcSMs.value.sum + 1) / 2
    gpcLink := Rate.atClock m.gpcLinkBytesPerCycle.value ref clock
    tpcLink := Rate.atClock m.tpcLinkBytesPerCycle.value ref clock
    xbarWrite := Rate.atClock m.xbarWriteBytesPerCycle.value ref clock
    xbarWriteBytes := m.xbarWriteBytesPerCycle.value
    xbarRed := m.xbarRedBytesPerCycle.value
    far := Rate.atClock m.l2FarBytesPerCycle.value ref clock
    -- Refresh takes its share of every channel's time (`dramRefreshPermille`).
    channel := Rate.perSecond (m.dramBytesPerSec.value * (1000 - min m.dramRefreshPermille.value 999) / 1000)
      (p.clockMHz.value * channels)
    turnBytes := m.dramTurnaroundPs.value * (m.dramBytesPerSec.value / channels) / 1000000000000
    dramBanks := m.dramBanks.value
    bankCycles := m.dramBankPs.value * p.clockMHz.value / 1000000
    refreshInterval := m.dramRefreshIntervalPs.value * p.clockMHz.value / 1000000
    refreshCycles := m.dramRefreshBankPs.value * p.clockMHz.value / 1000000
    chanShift := Nat.log2 (max m.dramInterleaveLines.value 1)
    dramQueue := m.dramQueue.value
    atom := Rate.perSecond (m.l2RedF32BytesPerSec.value / 4) (p.clockMHz.value * slices)
    atomCycles := m.l2AtomicCycles.value
    dsmem := { units := m.dsmemBytesPerCycle.value }
    dsmemOut := dsExtra / 2
    dsmemBack := dsExtra - dsExtra / 2
    pairOut := p.tensor.pairRoundTrip.value / 2
    pairBack := p.tensor.pairRoundTrip.value - p.tensor.pairRoundTrip.value / 2
    smemAtomInterval := m.smemAtomicInterval.value
    wideLoadCycles := m.smemWideLoadCycles.value
    wideLoadLatency := m.smemWideLoadLatency.value
    tmemLatency := p.tensor.tmemLatency.value
    wgmmaOperandData := p.tensor.wgmmaOperandDataPermille.value
    tryWaitLimit := p.sync.tryWaitLimit.value
    tryWaitWake := p.sync.tryWaitWake.value }

/-- A launch's timing: `ofParams` with its shared-memory demand, a CTA pair's own path (`pairOut`, `pairBack`) only
where its clusters are pairs, and the SM-to-SM network (`dsmemOut`, `dsmemBack`) only where it has clusters: a
launch of single-CTA clusters sends nothing over it (its `shared::cluster` accesses are its CTA's own, which its SM
serves, `SmMem.clusterParts`), so its quanta (`lookahead`) are the L2's. The engine's and a recording's
(`NV.Core.Tsim.retime`) one derivation. -/
def Config.forLaunch (p : Params) (smemDemand clusterCtas : Nat) : Config :=
  let c := Config.ofParams p smemDemand
  let c := if clusterCtas == 2 then c else { c with pairOut := 0, pairBack := 0 }
  if clusterCtas > 1 then c else { c with dsmemOut := 0, dsmemBack := 0 }

/-- The slice in partition `q` that holds copies of far lines: lines spread over the partition's
slices as over all slices. -/
def copySlice (c : Config) (line q : Nat) : Nat :=
  let per := max 1 (c.slices / c.partitions)
  q * per + spread line per

/-- The memory system's counters, named after the Nsight Compute metrics they correspond to. -/
structure Counters where
  /-- `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` -/
  globalLdRequests : Nat := 0
  /-- `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` -/
  globalLdSectors : Nat := 0
  /-- `l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum` -/
  globalLdHitSectors : Nat := 0
  /-- `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum` -/
  globalStRequests : Nat := 0
  /-- `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` -/
  globalStSectors : Nat := 0
  /-- `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`, `…_op_st.sum` -/
  localLdSectors : Nat := 0
  localStSectors : Nat := 0
  /-- `l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum` plus `…_op_red.sum` -/
  globalAtomSectors : Nat := 0
  /-- `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` -/
  sharedWavefronts : Nat := 0
  /-- `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` -/
  sharedBankConflicts : Nat := 0
  /-- `lts__t_sectors_op_read.sum` -/
  l2ReadSectors : Nat := 0
  /-- `lts__t_sectors_op_write.sum` -/
  l2WriteSectors : Nat := 0
  /-- `lts__t_sectors_op_atom.sum` plus `lts__t_sectors_op_red.sum` -/
  l2AtomSectors : Nat := 0
  /-- `lts__t_sectors_lookup_hit.sum` -/
  l2HitSectors : Nat := 0
  /-- `lts__t_sectors_lookup_miss.sum` -/
  l2MissSectors : Nat := 0
  /-- Sectors of requests that crossed the link between the L2 partitions (`lts__t_sectors_srcunit_ltcfabric`). -/
  l2FarSectors : Nat := 0
  /-- The busiest slice's read, write and atomic sectors (no single Nsight Compute metric): with
  the slices' count, how evenly the run's load fell on them (the SMs' split between the partitions,
  whose slices serve their own SMs' reads, and the line hash's spread, `Map.spread`). -/
  l2SliceMaxSectors : Nat := 0
  /-- The busiest GPC link's bytes back from the L2 to its SMs (`L2Res.gpc`; no single Nsight
  Compute metric). -/
  gpcLinkMaxBytes : Nat := 0
  /-- `dram__bytes_read.sum` -/
  dramReadBytes : Nat := 0
  /-- `dram__bytes_write.sum` -/
  dramWriteBytes : Nat := 0
  /-- Turns of a DRAM channel between reading and writing (no Nsight Compute metric). -/
  dramTurns : Nat := 0
  /-- Bytes requested over the SM-to-SM network (no single Nsight Compute metric). -/
  dsmemBytes : Nat := 0
  /-- The busiest SM's cycles of its tensor core's operand port into shared memory
  (`SmRes.tensor`: `tcgen05.mma`'s A and B reads; no Nsight Compute metric). -/
  tensorPortMax : Nat := 0
  deriving Repr, Inhabited

/-- Counters summed over the SMs and the L2 (`tensorPortMax`: the busiest's). -/
def Counters.add (a b : Counters) : Counters where
  globalLdRequests := a.globalLdRequests + b.globalLdRequests
  globalLdSectors := a.globalLdSectors + b.globalLdSectors
  globalLdHitSectors := a.globalLdHitSectors + b.globalLdHitSectors
  globalStRequests := a.globalStRequests + b.globalStRequests
  globalStSectors := a.globalStSectors + b.globalStSectors
  localLdSectors := a.localLdSectors + b.localLdSectors
  localStSectors := a.localStSectors + b.localStSectors
  globalAtomSectors := a.globalAtomSectors + b.globalAtomSectors
  sharedWavefronts := a.sharedWavefronts + b.sharedWavefronts
  sharedBankConflicts := a.sharedBankConflicts + b.sharedBankConflicts
  l2ReadSectors := a.l2ReadSectors + b.l2ReadSectors
  l2WriteSectors := a.l2WriteSectors + b.l2WriteSectors
  l2AtomSectors := a.l2AtomSectors + b.l2AtomSectors
  l2HitSectors := a.l2HitSectors + b.l2HitSectors
  l2MissSectors := a.l2MissSectors + b.l2MissSectors
  l2FarSectors := a.l2FarSectors + b.l2FarSectors
  l2SliceMaxSectors := max a.l2SliceMaxSectors b.l2SliceMaxSectors
  gpcLinkMaxBytes := max a.gpcLinkMaxBytes b.gpcLinkMaxBytes
  dramReadBytes := a.dramReadBytes + b.dramReadBytes
  dramWriteBytes := a.dramWriteBytes + b.dramWriteBytes
  dramTurns := a.dramTurns + b.dramTurns
  dsmemBytes := a.dsmemBytes + b.dsmemBytes
  tensorPortMax := max a.tensorPortMax b.tensorPortMax

/-- The L2 side's processes (`L2Sys`): one per partition (`Config.partOf`: its slices, their atomic units, tags and
fills, and the copy slices in it), the memory (`Config.memLp`: the DRAM channels, their queues, banks and refresh,
`dramQueue`'s held reads and `codeDram`), and the crossbar (`Config.xbarLp`: the link between the partitions, the GPC
and TPC links, and the answers to the SMs). -/
def Config.memLp (c : Config) : Nat := c.partitions
def Config.xbarLp (c : Config) : Nat := c.partitions + 1
def Config.lps (c : Config) : Nat := c.partitions + 2

/-- The partition a slice is in. -/
def Config.partOf (c : Config) (slice : Nat) : Nat := slice * c.partitions / c.slices

/-- The leg a message between the L2's processes takes, out of the latency of the path it cuts: the far link's
legs' extra over the near ones' (`out`, `back`), DRAM's (`dramExtra`) and an answer's way back (`back`), each at
least two legs, so a message and the one it causes fit (a read forwarded to the crossbar and on to its home slice;
a read to the memory and its fill back). The processes run apart a leg at a time (`L2Sys.run`). -/
def Config.leg (c : Config) : Nat :=
  let far := if c.partitions > 1 then min (c.out[1]! - c.out[0]!) (c.back[1]! - c.back[0]!) else c.dramExtra
  min (min far c.dramExtra) c.back[0]! / 2

/-- The fewest cycles between an SM sending anything off the SM (to the L2, or to a peer SM) and
anything it causes reaching any SM, where it is made: the longest quantum the two halves may run apart for. An
answer is made by the crossbar a leg after its slice sends it (`Config.leg`), in the phase B of that quantum, so its
way back bounds the quantum a leg less. The paths a launch does not use (0, `forLaunch`) bound nothing. -/
def Config.lookahead (c : Config) : Nat :=
  ([c.out[0]!, c.out[1]!, c.back[0]! - c.leg, c.back[1]! - c.leg] ++
    [c.dsmemOut, c.dsmemBack, c.pairOut, c.pairBack].filter (· > 0)).foldl min c.out[0]!

/-- Where local memory sits in the device address space, for the caches: above any real address. -/
def localBase : Nat := 1 <<< 56

/-- Loads that skip the L1: strong loads at GPU or system scope, and the `.cg`/`.cv` cache
operators (PTX ISA §9.7.9.1). -/
def bypassL1 (r : Req) : Bool :=
  (r.sem != .weak && (r.scope == .gpu || r.scope == .sys || r.scope == .cluster)) ||
    r.hint.ops.any (fun o => o == ".cg" || o == ".cv" || o == "STRONG" || o == "STRONG.GPU" ||
      o == "STRONG.SYS")

/-- The CTA rank and offset a `shared::cluster` address names: each CTA of the cluster has a
16 MiB window, rank in the bits above (the model's encoding; inferred). -/
def clusterRank (a : UInt64) : Nat := (a >>> 24).toNat
def clusterOffset (a : UInt64) : UInt64 := a &&& 0xFFFFFF

/-! ## Between the halves

In phase A of a quantum the SMs run apart; what leaves an SM is stamped with the cycle it leaves,
and the L2 half takes it in phase B, in stamp order. What reaches an SM is stamped with the cycle
it arrives, at least `lookahead` after it was caused. -/

/-- Who issues a request to the request machine: a warp, or a CTA's async unit. -/
inductive Agent where
  /-- Warp `slot` of CTA `cta` on `sm`. -/
  | warp (sm slot cta : Nat)
  /-- Asynchronous operation `op` (the async unit's agent) of CTA `cta` on `sm`: each copy,
  bulk operation or MMA is its own thread of the request machine, its requests in program order
  (a complete-tx after the copy's writes), independent of the CTA's other operations. -/
  | async (sm cta op : Nat)
  deriving BEq, Hashable, Repr, Inhabited

/-- A request (or, for a cluster request, the part going to one CTA) as the request machine knows
it: the SM's id for the request and the part. -/
structure Key where
  sm : Nat
  req : Nat
  part : Nat := 0
  deriving BEq, Hashable, Repr, Inhabited

/-- What an SM did to the request machine in phase A, replayed in phase B in stamp order. -/
inductive Log where
  /-- `agent` issued request part `key`, its shared addresses naming CTA `cta` (`(sm, index)`). -/
  | issue (key : Key) (agent : Agent) (cta : Nat × Nat) (r : Req)
  /-- Lanes of `key` performed together in phase A, in order, each with the bytes its reads returned
  there; a shared-memory lane's none (the request machine, which keeps no shared memory, checks its order only). -/
  | perform (key : Key) (reads : Array (Nat × List UInt8))
  /-- A warp's fence passed. -/
  | fence (agent : Agent)
  deriving Inhabited

/-- One line of a global request on its way from an SM to the L2. -/
structure LineReq where
  key : Key
  /-- The SM's transaction. -/
  txn : Nat
  req : Req
  line : Nat
  sectors : Nat
  /-- The lanes that perform at the slice. -/
  lanes : Array Nat
  /-- The line's home slice; for a line in the other partition, the slice in the SM's partition
  that holds copies, which every request of the SM to the line passes. -/
  slice : Nat
  copy : Option Nat
  /-- Bytes it carries (store and atomic data). -/
  bytes : Nat
  /-- A code line for the SM's instruction caches (`SmMem.issueCode`). -/
  code : Bool := false
  deriving Inhabited

/-- A cluster request's part for CTA `cta` of SM `to`, performed at that SM's data port. -/
structure PeerReq where
  key : Key
  req : Req
  to : Nat
  cta : Nat
  lanes : Array Nat
  deriving Inhabited

/-- A CTA pair's tensor-core traffic with the peer: an MMA's reads and writes of the peer's half of D in
the peer's tensor memory, and its operand reads of the peer's shared memory (an async-proxy load of
another CTA's shared memory is nothing else). The pair's tensor cores do these over their own path,
not the cluster network: no bytes cross the SMs' network ports, and the trip takes
`pairOut`/`pairBack` where the part sets them (`TensorParams.pairRoundTrip`). -/
def pairTensor (r : Req) : Bool :=
  r.space == .tmem || (r.proxy == .async && r.op == .ld && (r.space == .shared || r.space == .sharedCluster))

/-- What crosses between the halves. -/
inductive Msg where
  /-- SM → L2: a line request. -/
  | line (x : LineReq)
  /-- L2 → SM: transaction `txn` answered, with the response words of the lanes that performed. -/
  | answer (txn : Nat) (resp : Array (Nat × Array UInt32))
  /-- SM → peer SM, through the L2 half's network: a cluster request part. -/
  | peer (x : PeerReq)
  /-- Peer SM → SM: the answer to part `key`, with its lanes' response words; `pair`, a CTA pair's
  tensor-core traffic (`pairTensor`). -/
  | peerAnswer (key : Key) (resp : Array (Nat × Array UInt32)) (pair : Bool)
  deriving Inhabited

/-- A message, stamped with its cycle and its sender's sequence number (a total order). -/
structure Stamped (α : Type) where
  stamp : Nat
  sm : Nat
  seq : Nat
  body : α
  deriving Inhabited

def Stamped.before {α : Type} (a b : Stamped α) : Bool :=
  a.stamp < b.stamp || (a.stamp == b.stamp && (a.sm < b.sm || (a.sm == b.sm && a.seq < b.seq)))

/-- A lane's response words from the bytes its reads returned. -/
def laneWords (r : Req) (read : List UInt8) : Array UInt32 := (r.laneResp read).toArray

end Memory

end NV.Core
