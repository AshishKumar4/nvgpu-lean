import NV.Arch.H200
import NV.Arch.BlackwellRTX

/-!
# B200 (`sm_100a`) and B300 (`sm_103a`)

Blackwell's data-center part: two dies, 148 SMs in eight GPCs, four L2 partitions, eight HBM3e
stacks (jarmusch2025 §IV). The SM is Hopper's as compute capability 10.0 keeps its limits
(cuda-guide Tables 33–34, blackwell-tuning §1.4.1.1) with tensor memory and the 5th-generation
tensor cores in place of warpgroup MMA (`NV.Async.Tcgen05`).

Device facts are NVIDIA's documents, Jarmusch and Chandrasekaran's B200 measurements and our own;
a value taken from the H200 is labelled.
-/

namespace NV.Arch

open NV NV.Core Hopper

namespace Blackwell

def target : Fact String :=
  doc "sm_100a" "ptx-isa-9.5" "§9.7.18 Target ISA notes: tcgen05 requires sm_100a or sm_103a"

def features : Fact Features :=
  doc { cpAsync := true, tma := true, wgmma := false, clusters := true, tcgen05 := true } "cuda-guide"
    "§5.1, compute capability 10.0: asynchronous copies, the tensor memory accelerator, thread
    block clusters; tensor memory and tcgen05 (ptx-isa-9.5 §9.7.18); wgmma is sm_90a's only
    (ptx-isa-9.5 §9.7.17 Target ISA notes)"

/-- Hopper's rule for `opcode` (no modifiers), as the B200's for `as`, labelled. -/
private def asHopper (opcode as : String) : OpRule :=
  let r := (ops.find? fun r => r.opcode == opcode && r.mods.isEmpty).get!
  { r with opcode := as,
           timing := onH200 { r.timing with kind := .inferred,
                                            note := "" } }


/-- The issue of `tcgen05`'s instructions (`NV.SASS.Async`): the MMAs are their async unit's,
the moves and the allocator's atomic go through the MIO, as shared memory's; and sm_100a's other
new forms. -/
def tcgen05Ops : List OpRule :=
  ["UTCHMMA", "UTCQMMA", "UTCIMMA", "UTCOMMA"].map
      (asHopper "HGMMA" ·) ++
    [asHopper "SYNCS" "UTCBAR",
     asHopper "LDS" "LDTM",
     asHopper "STS" "STTM",
     asHopper "ATOMS" "UTCATOMSWS",
     asHopper "WARPGROUP" "UVIRTCOUNT",
     asHopper "UBLKCP" "UTCCP",
     asHopper "UBLKCP" "UTCSHIFT",
     asHopper "NOP" "PMTRIG",
     asHopper "UBLKCP" "UGETNEXTWORKID",
     asHopper "REDUX" "CREDUX",
     asHopper "FMNMX" "FMNMX3",
     asHopper "MOV" "RPCMOV"]

/-- Each fixed-latency opcode's latency cap on `sm_100a`. -/
private def encoded : List (String × Nat) := [
  ("BREV", 32), ("CREDUX", 13), ("CS2R", 5), ("DADD", 7), ("DFMA", 8), ("DMUL", 6), ("DSETP", 6),
  ("ELECT", 2), ("F2FP", 9), ("F2I", 17), ("F2IP", 16), ("FADD", 4), ("FADD2", 4), ("FFMA", 4),
  ("FFMA2", 4), ("FMNMX", 4), ("FMNMX3", 4), ("FMUL", 4), ("FMUL2", 4), ("FRND", 75), ("FSEL", 4),
  ("FSETP", 4), ("HADD2", 7), ("HFMA2", 11), ("HMMA", 19), ("HMNMX2", 23), ("HMUL2", 7),
  ("HSET2", 5), ("HSETP2", 56), ("I2F", 18), ("I2FP", 4), ("I2I", 21), ("I2IP", 5), ("IABS", 5),
  ("IADD3", 4), ("IDP", 16), ("IMAD", 3), ("IMMA", 19), ("ISETP", 4), ("LEA", 4), ("LOP3", 4),
  ("MOV", 4), ("MOVM", 6), ("MUFU", 25), ("PLOP3", 2), ("POPC", 62), ("PRMT", 4), ("QSPC", 52),
  ("R2UR", 8), ("SEL", 4), ("SGXT", 4), ("SHF", 4), ("SHFL", 23), ("UFLO", 6), ("UIADD3", 4),
  ("UISETP", 4), ("ULEA", 4), ("ULOP3", 4), ("UMOV", 2), ("UPOPC", 6), ("UPRMT", 7), ("USHF", 4),
  ("VABSDIFF", 102), ("VABSDIFF4", 19), ("VIADD", 4), ("VIADDMNMX", 4), ("VIMNMX", 4),
  ("VIMNMX3", 7), ("VOTE", 4), ("VOTEU", 2)]

/-- A rule's latency held to `encoded`. -/
private def retime (r : OpRule) : OpRule :=
  match (if r.indexed then none else encoded.lookup r.opcode) with
  | some d =>
    if d ≥ r.timing.value.latency then r else
    { r with timing := { r.timing with
        value := { r.timing.value with latency := d }
        kind := .inferred
        note := "" } }
  | none => r

end Blackwell

open Blackwell in
def b200 : Params := {
  name := "B200"
  target := Blackwell.target
  features := Blackwell.features
  sms := pub 148 "jarmusch2025" "§IV" "B200"
    ""
  -- `gpcs.cu` on the B200 (calibration-e83e389072c9): the SM numbers of each resident cluster of 16 deal
  -- whole TPCs round-robin over the GPCs, eight in each of the first five rounds and seven after, so
  -- GPC 0 holds five TPCs and the other seven share 69: six of ten and one of nine (the last round's six
  -- TPCs). 74 pair clusters and 7 of 16 run at once, as measured; 13 of the 16 cluster counts follow
  -- from these sizes, and clusters of 4, 5 and 10 run 3 fewer each than they give (the known gaps).
  gpcSMs := measOn [10, 20, 20, 20, 20, 20, 20, 18] "measurements/b200/out/gpcs.txt"
    ""
  smsps
  clockMHz := pub 1965 "jarmusch2025" "§IV" "B200"
    ""
  maxThreadsPerSM := doc 2048 "cuda-guide" "§5.1.3 Table 33, compute capability 10.0"
  maxCtasPerSM := doc 32 "cuda-guide" "§5.1.3 Table 33, compute capability 10.0"
    ""
  maxWarpsPerSM := doc 64 "cuda-guide" "§5.1.3 Table 33, compute capability 10.0"
  regsPerSM := doc 65536 "cuda-guide" "§5.1.3 Table 34, compute capability 10.0: 64 K"
  regAllocUnit
  smemPerSM := doc 233472 "cuda-guide" "§5.1.3 Table 34, compute capability 10.0: 228 KB"
  smemPerCtaMax := doc 232448 "cuda-guide" "§5.1.3 Table 34, compute capability 10.0: 227 KB"
  smemReservedPerCta := doc 1024 "blackwell-tuning" "§1.4.2.3: CUDA reserves 1 KB of shared memory per thread block"
  issuePolicy, readRelease
  maxClusterCtas := doc 16 "blackwell-tuning" "§1.4.1.2: B200 allows a nonportable cluster size of 16"
  regFile
  frontEnd := { frontEnd with
    codeCaches := inferred [(24576, 10), (49152, 25), (147456, 16)] "meas" "" ""
    -- The B200's icache rows (`measurements/b200/out/icache.txt`): a cold pass from L2 as fast as a
    -- warm one up to 4 KB, and code from DRAM past the launch's 64 KB streaming at about 140
    -- cycles a line where L2's streams at 24.
    codeLaunchNearBytes := inferred 4096 "meas" "icache.txt:14, a 4 KB body cold from L2 as fast as warm" ""
    codeDramReads := inferred 3 "meas" "icache.txt:43 and :49, code from DRAM past 64 KB" "" }
  barrierCycles := onH200 barrierCycles
  barrierArrivalCycles := onH200 barrierArrivalCycles
  ops := ((((ops : Array OpRule) ++ BlackwellRTX.added).map fun (r : OpRule) =>
    { r with timing := onH200 r.timing }) ++ tcgen05Ops.toArray).map retime
  mem := {
    sectorBytes, lineBytes, smemBanks, smemBankBytes, lsuInterval,
    l1BytesPerCycle, l1TagSectorsPerCycle, l1Ways, l1Mshrs, l1StoreInvalidates, l2Ways,
    l2SliceWriteBytesPerCycle, dsmemBytesPerCycle,
    smemAtomicInterval, l2FarCopiesNear, l2ClockRefMHz, l2LatencyFixedPermille, l2LatencyRefMHz, dramBankPs, xbarWriteBytesPerCycle, xbarRedBytesPerCycle
    dramQueue := onPart "H100 SXM5" dramQueue
    storeRegCycles := onH200 storeRegCycles
    -- mioq.cu's four warps of one sub-partition on the B300 (b300/modal/out/mioq.txt, LDS.32 N 16 and 32: 167, 302
    -- cycles; the model 166, 294 with the H100's measured depth and interval).
    mioQueueDepth := onPart "H100 SXM5" mioQueueDepth
    addressInterval := onPart "H100 SXM5" addressInterval
    subLoadBytesPerKCycle := onPart "H100 SXM5" subLoadBytesPerKCycle
    subStoreBytesPerKCycle := onPart "H100 SXM5" subStoreBytesPerKCycle
    -- `tma.cu`'s chip-wide TMA stream from DRAM (line 16): 6.835 TB/s on the B200 and 7.134 on the B300; the model's
    -- 5.71 and 5.57 with Hopper's 16 banks a channel, 6.28 and 6.29 with 32, 6.47 with 64 and with 128 alike.
    dramBanks := inferred 64 "meas" "b200/out/tma.txt:16"
      "the chip's TMA stream from DRAM within 6% on the B200 and 10% on the B300, where more banks add nothing"
    -- `l2tma.cu` (calibration-e83e389072c9), every CTA streaming its own L2-resident window through the TMA at
    -- 1965 MHz. One CTA, and 19, each SM at its own path's rate: 204 GB/s an SM, where the H200's 107 gave
    -- 190 (3602 GB/s for the 19); 115 scales both to the measured 204 and 3867 (these facts are at
    -- `l2ClockRefMHz`, 1830).
    xbarBytesPerCycle := measOn 115 "measurements/b200/out/l2tma.txt:1-4"
      ""
    -- The same bench at one CTA an SM and two: 19.0 and 19.4 TB/s over the chip, bound by the slices (the
    -- model's rate there scales with this fact: 16.5 TB/s at the GH200's 52, 18.3 at 58, both with no link
    -- bound); 60 gives 18.5 with the links at 1406, which still bind a little.
    l2SliceBytesPerCycle := measOn 60 "measurements/b200/out/l2tma.txt:5-8"
      ""
    -- `l2tma.cu`'s cluster of 16 (calibration-472713f0b792), 16 SMs of one GPC: 2655 GB/s, 166 an SM where
    -- one SM alone streams 204 and 19 SMs apart 201 each. A cluster of 16 fills 8 TPCs, both SMs of each:
    -- the TPC's link binds, 332 GB/s, 181 bytes a cycle at the reference clock. tcsupply (Wave 16, every SM,
    -- both of every TPC, more bytes in flight) takes 82.4 bytes an SM-cycle at 1965 MHz, 162 GB/s, as
    -- 181 gives (84 an SM), and tclat's 4-slot stream on one cluster (one TPC) 72 each.
    tpcLinkBytesPerCycle := inferred 181 "meas" "measurements/b200/out/l2tma.txt:9; tcsupply (Wave 16)"
      "the cluster of 16's 166 GB/s an SM, two SMs a TPC, at 1830 MHz"
    -- The GPC's link: tcsupply's 20-SM GPCs at 162 GB/s an SM (3.24 TB/s, 1770 bytes a cycle at 1830 MHz)
    -- show no GPC bound, so 1800 is a floor; l2tma's cluster of 16, once read as this link's (1451), is
    -- its TPCs'. Seven clusters, one a GPC, stream 17.6 TB/s (2.51 each), the slices starting to bind.
    gpcLinkBytesPerCycle := inferred 1800 "meas" "tcsupply (Wave 16): 20 SMs of a GPC at 162 GB/s each"
      "a floor: no GPC bound seen up to 3.24 TB/s a GPC"
    l2FarBytesPerCycle := inferred 2900 "meas" ""
      ""
    l1SmemBytes := doc 262144 "blackwell-tuning"
      "§1.4.2.3: the B200's combined L1, texture cache and shared memory is 256 KB, as Hopper's"
    smemCarveoutsKB := inferred smemCarveoutsKB.value "cuda-guide" "§5.1.3 Table 35, compute capability 9.0"
      ""
    smemLatency := onH200 smemLatency
    l1HitLatency := onH200 l1HitLatency
    dsmemLatency := inferred 207 "meas" ""
      ""
    l2Partitions := pub 4 "jarmusch2025" "§IV: four L2 cache partitions (double those in Hopper)" "B200"
    l2NearHitLatency := inferred 299 "meas" ""
      ""
    l2FarHitLatency := inferred 434 "luo2025" "Table 4: far hit − near hit = 156 cycles"
      "" (some "H800 PCIe")
    l2Bytes := doc 132120576 "blackwell-tuning" "§1.4.2.2: L2 cache capacity 126 MB"
      ""
    l2Slices := measOn 192 ""
      ""
    -- The B200's own red.cu row, as the H200's fact is its: f32 reductions alone, 4750.1 GB/s
    -- (the H200's doubled, 6927, overstated it by 46%).
    l2RedF32BytesPerSec := measOn 4750100000000 "b200/out/red.txt: kind=f32 alone"
    -- A relaxed atomic round trip runs 886 cycles on the B200 against the model's 628 at the
    -- far hit's latency: the atomic unit holds it the difference (sync.txt; reductions likewise).
    l2AtomicCycles := measOn 258 ""
    dramLatency := inferred 781 "jarmusch2025" "§V"
      "" (some "B200")
    dramBusBits := measOn 7680 ""
      ""
    dramClockMHz := measOn 3996 "" ""
    dramBytesPerSec := measOn 7672000000000 ""
      ""
    dramStreamBytesPerSec := measOn 7311000000000 ""
      ""
    -- `dram.cu`'s copy, 361.0 µs for 2 GiB by events (a few µs of it the launch's); with 50 thousandths of refresh the
    -- model's 360.8 µs at 1000 ps, 352.5 µs at 500.
    dramTurnaroundPs := inferred 1000 "meas" "b200/out/dram.txt:4" "the copy's best of five by events"
    -- `dram.cu`'s read, 167.7 µs a GiB by events (a few µs of it the launch's); the model's 155.3 µs at the
    -- channels' full rate, 174.3 µs at 50.
    dramRefreshPermille := inferred 25 "meas" "b200/out/dram.txt:2" "the read's best of five by events, less ~3 µs of launch"
    -- probes.py's dram_chase: one thread's loads over a random cycle of 512 MiB. The B200: median 936 cycles, past it by
    -- 183 at p95 and 512 at p99, 6.0% of loads by more than 150 and 3.6% by more than 300 (the B300: 946; 185, 505;
    -- 5.7%, 3.3%). A bank refreshing for 590 cycles (290 ns) once each 3.9 µs (HBM3's refresh interval, JEDEC JESD238)
    -- delays a load (590 - d) / 7920 of the time by more than d: 5.2%, 1.0%, 5.5% and 3.7% at the B200's four.
    dramRefreshIntervalPs := inferred 3900000 "meas" "measurements/b200/out/probes.txt:7"
      "the chase's tail; HBM3's 3.9 µs refresh interval fits it (the B300's alike, measurements/b300/out/probes.txt:7)"
    dramRefreshBankPs := inferred 290000 "meas" "measurements/b200/out/probes.txt:7"
      "the chase's tail: p95 and p99 past the median by 183 and 512 cycles (the B300's 185 and 505)"
    -- probes.py's ldsdep on a B300: a warp's dependent LDS.128 chain 52.2 cycles a load against LDS.32's 45.2 (the
    -- model's 46.2 and 45.2), and 16 and 32 warps' 80.5 and 160.6 (the model's 64.4 and 128.5): five cycles of the
    -- data stage a conflict-free LDS.128 where its four wavefronts take four. A B200 SM's taken as the B300's.
    smemWideLoadCycles := inferred 1 "meas" "measurements/b300/out/probes-loaded.txt:7-11"
      "LDS.128 at 16 and 32 warps: 80.5 and 160.6 cycles a load, five a warp's load"
    smemWideLoadLatency := inferred 5 "meas" "measurements/b300/out/probes-loaded.txt:2,7"
      "one warp's LDS.128 chain 7 cycles a load past LDS.32's, one of them the data stage's"
    dramChannels := inferred 120 "meas" ""
      "" }
  tensor := {
    fmaPerCycle16 := inferred 4096 "hgx-b200" "HGX B200: FP16/BF16 tensor 36 PFLOPS sparse for eight GPUs"
      ""
    fmaPerCycle8 := inferred 8192 "hgx-b200" "HGX B200: FP8/FP6 tensor 72 PFLOPS sparse" ""
    fmaPerCycle4 := inferred 16384 "hgx-b200" "HGX B200: FP4 tensor 144 PFLOPS sparse, 72 dense, for eight GPUs"
      "twice the FP8 rate, as the dense FP4 rate is twice FP8's 36 PFLOPS"
    fmaPerCycleTF32 := inferred 2048 "hgx-b200" "HGX B200: TF32 tensor 18 PFLOPS sparse" ""
    fmaPerCycleF64 := inferred 64 "hgx-b200" "HGX B200: FP64/FP64 tensor 296 TFLOPS for eight GPUs"
      ""
    mmaSyncLatency := onH200 mmaSyncLatency
    wgmmaLatency := doc [] "ptx-isa-9.5" "§9.7.17 Target ISA notes: wgmma requires sm_90a"
    wgmmaLatencyRS := doc [] "ptx-isa-9.5" "§9.7.17 Target ISA notes: wgmma requires sm_90a"
    tcgen05Latency := inferred 214 "meas" ""
      ""
    -- `tcgen05.cu`'s ld_chain_x1 (calibration-e83e389072c9): 28 cycles a dependent tcgen05.ld.x1, all of
    -- them the load's path through the MIO; its x8's 29 is three more than the model's (a known gap).
    tmemLatency := measOn 0 "measurements/b200/out/tcgen05.txt:13"
      ""
    -- `tcgen05_pair.cu` (calibration-0c7ef465bd77): one paired MMA to its commit's arrival takes 341 cycles
    -- against one CTA's 303 (tcgen05.cu), its peer's operand half and D half over the pair's own path. The
    -- cluster network's round trip (`dsmemLatency`) put it at 503.
    pairRoundTrip := measOn 38 "measurements/b200/out/tcgen05_pair.txt:1"
      ""
    -- `tcmx.cu` on a B300 (calibration-2e744dc3bc9b, lines 18-21): 32x128b.warpx4 copies back to back 48
    -- cycles apart, one CTA and a pair alike; three of them then four block-scaled MMAs reading the scales
    -- the next three overwrite, a step, 541 cycles for a pair's N 256 (its MMAs' own 524) and 325 for one
    -- CTA's N 128 (268): the next MMA some 124 to 148 cycles after the last one's start, about the three
    -- copies' own. The B200's own copies are unmeasured (its tensor core the B300's per cycle elsewhere:
    -- tcgen05.txt, tcmx lines 1-16).
    tcgen05CopyCycles := { measOn 48 "measurements/b300/out/tcmx.txt:18" with measuredOn := some "B300" } }
  sync := {
    mbarrierLatency := measOn 57 ""
    clusterMbarrierLatency := measOn 380 ""
    clusterBarrierCycles
    namedBarrierLatency := measOn 37 ""
    barArriveCycles := inferred 10 "meas" "" ""
    barSync := measOn [(64, 16), (128, 20), (256, 28), (512, 44), (1024, 76)] ""
    fenceProxyAsync := measOn 18 "" ""
    fenceAcqRelCta := measOn 30 "" ""
    fenceAcqRelGpu := measOn 275 "" ""
    fenceScGpu := measOn 274 "" ""
    fenceAcqRelSys := measOn 1710 "" ""
    fenceCycles := inferred [("MEMBAR.ALL.CTA", 7), ("FENCE.VIEW.ASYNC.S", 15), ("MEMBAR.ALL.GPU", 259),
      ("MEMBAR.SC.GPU", 258), ("MEMBAR.ALL.SYS", 1694)] "meas" ""
      ""
    -- After an atomic: sync.txt's acq_rel atomic (1662 cycles an iteration) less its relaxed one
    -- (886) and the acquire half's cache invalidation; after another request, the fence's own cost.
    fenceDrainCycles := inferred [("MEMBAR.ALL.GPU", 259, 750), ("MEMBAR.SC.GPU", 258, 750)] "meas"
      "b200/out/sync.txt:18"
      "" (some "B200")
    errbarCycles := inferred 0 "analogy" ""
      ""
    redReleaseGpu := measOn 796 "" ""
    atomAcqRelGpu := measOn 1662 ""
    atomRelaxedGpu := measOn 886 ""
    ldAcquireGpu := measOn 472 ""
    flagHopPs := measOn 793000 ""
    printfPs := measOn 23550000 ""
      ""
    printfLanePs := measOn 116000 ""
      ""
    tryWaitLimit := measOn 1941 ""
    tryWaitWake := inferred 16 "meas" ""
      ""
    -- `tcline.cu` on the B200 (one cluster and every SM alike): from a thread's commit to its wake on the next
    -- stage's barrier, already complete, 207 cycles (cta_group::1, N 64/128/256), against 57 for a wait
    -- alone; the warp's next request waits behind the commit (150 gives 208 and tcline's iteration 636 against
    -- the B200's 637-642). A B300 gives the same: 206-210 cycles for cta_group::1, 219 for ::2. The commit holds
    -- no issue slot: SASS profiles of pipelined GEMMs on a B200 and a
    -- B300 sample back-to-back commits a few cycles each on the MIO, and the wait after them not at all.
    commitCycles := inferred 150 "meas" "tcline: commit to the next stage's wake 207 cycles"
      "" }
  tma := {
    copyDram := onH200 h200.tma.copyDram
    copyL2 := onH200 h200.tma.copyL2
    issueBytesPerSec := onH200 h200.tma.issueBytesPerSec
    storeCreditBytes := onPart "GH200" Hopper.storeCreditBytes }
  launch := {
    emptyGraphPs := measOn 1220000 ""
    kernelGapPs := measOn 768000 "" ""
    kernelGapPdlPs := measOn 512000 ""
    ctaDispatchCycles
    gpcLaunchCycles := onH200 gpcLaunchCycles
    -- probes.py's ctagap on a B200 (24 CTAs an SM, 200 dependent multiply-adds a thread): a CTA's start less the latest
    -- end on its SM, median 741 and 734 cycles at 512 and 1024 threads, where the model with 350 took 500 and 506.
    ctaRelaunchCycles := inferred 585 "meas" "measurements/b200/out/probes-b200.txt:3-4"
      "the gaps' medians less the model's at 350, plus 350: 591 and 578" }
  link := {
    peerGBps := doc 900 "hgx-b200" "HGX B200 and HGX B300: NVLink GPU-to-GPU bandwidth 1.8 TB/s"
      ""
    kinds := Hopper.onOtherLinks Hopper.kinds } }

theorem b200_sms_gpcs : b200.gpcSMs.value.sum = b200.sms.value := by decide

namespace Blackwell

def ultraTarget : Fact String :=
  doc "sm_103a" "ptx-isa-9.5" "§9.7.18 Target ISA notes: tcgen05 on sm_103a"

/-- `MUFU.EX2` on Blackwell Ultra: twice Blackwell's rate (`pipes.cu`'s mufu_ex2 on a B300, 16 warps:
7.58 a cycle against the B200's 3.97) and three cycles sooner (14.2 against 17.2, one warp's chain). -/
private def ex2Ultra : OpRule :=
  let r := (b200.ops.find? fun r => r.opcode == "MUFU" && r.mods.isEmpty).get!
  { r with mods := #["EX2"],
           timing := { r.timing with
             value := { r.timing.value with interval := r.timing.value.interval / 2, latency := 14 }
             kind := .measured
             source := { ref := "meas", loc := "measurements/b300/out/pipes.txt:31" }
             note := "" } }

/-- `MUFU.EX2.F16x2`, sm_103a's packed half-precision EX2 (`ex2.approx.f16x2` in one instruction, where
sm_100a takes two): Blackwell's MUFU rate a packed pair and a cycle more than its own EX2 (`pipes.cu`'s
mufu_ex2_f16x2 on a B300: 3.97 a cycle at 16 warps, 18.2 cycles one warp's chain). Ahead of `ex2Ultra`,
whose modifiers it also has. -/
private def ex2x2Ultra : OpRule :=
  let r := (b200.ops.find? fun r => r.opcode == "MUFU" && r.mods.isEmpty).get!
  { r with mods := #["EX2", "F16x2"],
           timing := { r.timing with
             value := { r.timing.value with latency := 18 }
             kind := .measured
             source := { ref := "meas", loc := "measurements/b300/out/pipes.txt:34" }
             note := "" } }

end Blackwell

open Blackwell in
/-- The B300 (Blackwell Ultra): the B200 with Blackwell Ultra's documented differences and its own
SM clock; its SM count the B200's (inferred). -/
def b300 : Params := { b200 with
  name := "B300"
  target := ultraTarget
  -- The SM clock nvidia-smi reported while each of the calibration package's benches ran on an NVIDIA B300
  -- SXM6 AC (driver 620.70.10), and its maximum: every result's header.
  clockMHz := measOn 2032 "measurements/b300/out/tcgen05.txt:1"
    ""
  -- Nsight Compute's elapsed cycles over each kernel's duration on the same B300 (unlocked clocks): the
  -- longest dense GEMM's; Dew's other dense GEMMs held 1602 to 1669 MHz, its attention forward 1787, its
  -- lighter kernels (normalisation, convolution, recurrences) 1906 to 2032.
  clockSustainedMHz := some <| measOn 1577
    "measurements/b300/out/ncu-gdn32k.csv: dew_gmm__l653bb0addf, gpc__cycles_elapsed.avg.per_second over its 778 µs"
  sms := inferred 148 "hgx-b200" "HGX B300 and HGX B200: FP32 600 TFLOPS, FP16/BF16 36 and FP8 72 PFLOPS sparse alike"
    ""
  -- First match wins (`Params.timingOf`): MUFU.EX2's rule ahead of MUFU's.
  -- SHFL's latency 24 on the B300, a warp's dependent chain of shfl.sync.bfly (measurements/probes.py), though ptxas
  -- for sm_103a waits only 17 cycles after one (the differential test mmasp's SHFL.IDX, tests/diff/mmasp.ptx): the
  -- 17 the model took from it left a Rime RMS norm's reductions short of the B300's short-scoreboard stalls.
  ops := #[ex2x2Ultra, ex2Ultra] ++ b200.ops.map fun r =>
    if r.opcode == "SHFL" && !r.indexed then
      { r with timing := { r.timing with value := { r.timing.value with latency := 24 }, kind := .measured,
                                         source := { ref := "meas", loc := "measurements/b300/out/probes.txt:2" },
                                         note := "" } }
    else r
  -- `sync.cu` on the B300 (measurements/b300/out/sync.txt): the CTA's mbarrier hop slower, the cluster's
  -- faster, the system fence over twice the B200's, and L2's atomics and releases sooner. Each fence's own
  -- cycles are its iteration's less the loop's 123 (the B200's fence_acq_rel_sys 1833 against 1710).
  sync := { b200.sync with
    mbarrierLatency := measOn 63 "measurements/b300/out/sync.txt:2"
    clusterMbarrierLatency := measOn 332 "measurements/b300/out/sync.txt:3"
    namedBarrierLatency := measOn 36 "measurements/b300/out/sync.txt:4"
    fenceAcqRelSys := measOn 3940 "measurements/b300/out/sync.txt:21"
    fenceCycles := inferred [("MEMBAR.ALL.CTA", 7), ("FENCE.VIEW.ASYNC.S", 15), ("MEMBAR.ALL.GPU", 259),
      ("MEMBAR.SC.GPU", 258), ("MEMBAR.ALL.SYS", 3924)] "meas" "b300/out/sync.txt:21"
      ""
    -- After an atomic: the acq_rel atomic (1021) less the relaxed one (538) and the invalidation (26, the
    -- B200's).
    fenceDrainCycles := inferred [("MEMBAR.ALL.GPU", 259, 457), ("MEMBAR.SC.GPU", 258, 457)] "meas"
      "b300/out/sync.txt:23"
      ""
    redReleaseGpu := measOn 499 "measurements/b300/out/sync.txt:22"
    atomAcqRelGpu := measOn 1021 "measurements/b300/out/sync.txt:23"
    atomRelaxedGpu := measOn 538 "measurements/b300/out/sync.txt:24"
    ldAcquireGpu := measOn 514 "measurements/b300/out/sync.txt:25"
    flagHopPs := measOn 471000 "measurements/b300/out/sync.txt:26" }
  tensor := { b200.tensor with
    fmaPerCycleF64 := inferred 2 "hgx-b200" "HGX B300: FP64/FP64 Tensor Core 10 TFLOPS for eight GPUs"
      ""
    -- The 1.5x of the B300's dense FP4 over the B200's (HGX: 108 PFLOPS to 72) is sm_103a's K=96 FP4 MMA's (its
    -- instruction descriptor's K code 1, PTX ISA §9.7.18.4.2, which JAX's Mosaic and Rime emit for sm_103a): a K=64
    -- one takes its time on the B200, a K=96 one the same time for half as many again (inferred: one issue's time
    -- unchanged).
    fmaPerCycle4 := inferred 16384 "hgx-b200" "HGX B300: FP4 tensor 144 PFLOPS sparse, 108 dense, for eight GPUs"
      "a K=64 MMA at the B200's rate; the dense peak's 24576 is K=96's (fmaPerCycle4K96)"
    fmaPerCycle4K96 := inferred 24576 "hgx-b200" "HGX B300: FP4 tensor 144 PFLOPS sparse, 108 dense, for eight GPUs"
      "the dense peak, 1.5x the B200's 72: K=96's, the shape sm_103a adds" }
  -- `rwsweep.cu` on a Modal B300 at 2032 MHz: with the B200's 781 cycles a streaming warp's read rounds came
  -- 12% short at 2, 4 and 7 warps an SM and the chase's loads 2–9%; at 880, rounds within 4% and the chase
  -- within 9% (at 980, rounds 6–8% long and the chase 11–20%).
  -- probes.py's ctagap on a B300 (64 CTAs an SM, 200 dependent multiply-adds a thread, its CTAs' lives the model's
  -- within 2%): a CTA's start less the latest end on its SM, median 426, 531 and 524 cycles at 128, 512 and 1024
  -- threads, where the model's were 170, 166 and 194; its 10th percentile 201, 360 and 349 against 36, 40 and 66.
  launch := { b200.launch with
    ctaRelaunchCycles := inferred 350 "meas" "measurements/b300/out/probes-ctagap.txt:3-11"
      "the gaps' medians and 10th percentiles less the model's at 512 and 1024 threads: 365, 320, 330, 283" }
  mem := { b200.mem with
    dramLatency := inferred 880 "meas" "b300/out/modal-1224/rwsweep.txt:1-3"
      "read rounds -3, -4, -3% and the chase +1, +9, +4% against 781's -12, -13, -12% and -9, -2, -6%"
    dramLatencyRefMHz := measOn 2032 "measurements/b300/out/modal-1224/gpu.txt:1" "nvidia-smi's SM clock, unlocked"
    -- probes.py's bwilp on a B300 at 2032 MHz: 512-thread CTAs, four independent 16-byte loads a thread, four CTAs an
    -- SM, read 2982 bytes a cycle (6.06 TB/s) where the model at the B200's 7.672 TB/s read 3521; rowbar's read-only
    -- row kernel (Rime's RMS norm forward's shape, 32708 CTAs) took 2808 cycles an SM's CTA where it took 2384, and the
    -- norm forward itself 285 thousand where the model took 246 (-13.9%). At 80% of the B200's rate its replay takes
    -- 266 thousand (-6.9%) and the backward's 588 (-3.9%).
    dramBytesPerSec := inferred 6138000000000 "meas" "measurements/b300/out/probes-bwcurve.txt:13-15"
      "bwilp's read rate at four CTAs an SM, 2982 bytes a cycle at 2032 MHz, against the model's 3521 at 7.672 TB/s"
    dramStreamBytesPerSec := inferred 6060000000000 "meas" "measurements/b300/out/probes-bwcurve.txt:15"
      "bwilp at four CTAs an SM: 2982 bytes a cycle at 2032 MHz"
    -- mioq.cu's four warps of one sub-partition: LDS.64 117/403 and LDS.128 208/721 cycles at N 8/32, the model's
    -- 128/394 and 212/737 at 125000 (as the H100's); STS.32 107/524 and STS.64 154/710, its stores' least-squares
    -- fit over the address interval.
    subLoadBytesPerKCycle := measOn 125000 "b300/modal/out/mioq.txt" "one_partition lines, LDS.32 to LDS.128"
    subStoreBytesPerKCycle := measOn 69600 "b300/modal/out/mioq.txt" "one_partition lines, STS.32 and STS.64" } }

theorem b300_sms_gpcs : b300.gpcSMs.value.sum = b300.sms.value := by decide

end NV.Arch
