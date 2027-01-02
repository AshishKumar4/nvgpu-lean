import NV.Core.Params
import NV.Core.Heap
import NV.Core.Memory
import NV.Core.Async
import NV.Core.Port
import NV.SASS.Sem
import NV.SASS.Footprint
import NV.Core.Pending
import NV.Core.Tsim
import NV.Memory.Atomic
import NV.Memory.Events
import NV.Machine.Trace
import Std.Data.HashMap
import Std.Data.HashSet
import Std.Sync.Channel

/-!
# The engine

Runs a SASS kernel's grid on a `Params` machine: CTAs are dispatched to SMs as occupancy allows;
each cycle every sub-partition's scheduler issues at most one instruction from an eligible warp.
A warp is eligible when its stall count has elapsed, the dependence counters in the instruction's
wait mask are zero (and a `DEPBAR.LE`'s counter is low enough), and the instruction's pipe accepts
work (Huerta et al. 2025 §4–5). The scheduler keeps issuing from the warp it issued last while that
warp is eligible, unless it waited for room in a full MIO queue, and otherwise takes the oldest,
youngest or least recently issued eligible warp (`IssuePolicy`).

Data are computed only by `NV.SASS.exec`; the engine decides when. Register results are written
back after their class's latency. A memory instruction takes a slot of its sub-partition's MIO
queue at issue (it cannot issue while the queue is full) and reads its sources when its read
counter is released; its request then goes to the memory system (`NV.Core.Memory`), which
performs it and delivers it at a cycle of its timing: the delivery writes the response and
releases the instruction's write counter. A fence holds its warp until the memory system
delivers it, after every earlier request of the warp.

Time advances by events: every warp's next possible issue cycle is known when it is set (stall
counts, dependence-counter releases, pipe occupancy, barrier releases), so the engine visits only
the cycles at which some SM can issue, and an SM only when it can.

An SM's last code cache and its constant level are its GPC's to share: each quantum the master
counts the refills from that code cache and the constant misses of the GPC's SMs, and in the next
a refill or a miss costs its own time scaled by how far that demand exceeds what the shared level
serves in a quantum (`codeSharedLinesPerKCycle`, `constSharedLinesPerKCycle`; never less). The
scale depends only on the quantum before, so a run does not depend on how SMs are grouped.
-/

namespace NV.Core

open NV NV.SASS

structure Launch where
  kernel : Kernel
  grid : Nat × Nat × Nat
  block : Nat × Nat × Nat
  /-- The parameter block, laid out as the kernel's ELF says. -/
  params : ByteArray
  global : Store
  dynShared : Nat := 0
  /-- Workers the SMs are dealt to (0: 8); one runs them all in turn. Timed results do not depend
  on it; functional ones only where the program's outcome depends on how its threads interleave. -/
  workers : Nat := 0
  /-- The functional mode (no timing): each instruction completes at issue — results written,
  memory requests performed on the stores at once (`MemSys.performNow`), asynchronous operations
  run to completion (`Op.run`) — and a warp is ready whenever it is not at a barrier. Warps still
  interleave, so the run is one of the program's outcomes; the cycle count is not a time. Over
  several workers, an SM sees another worker's global writes from the next quantum (the memory
  model promises no sooner), and a global atomic that returns a value is performed by the master
  at the quantum's end, its warp waiting for it. -/
  functional : Bool := false
  /-- Print every issued instruction (cycle, SM, CTA, warp, pc, opcode) to standard error, to find
where a run goes wrong. -/
  trace : Bool := false
  /-- With `trace`, only this SM's issues: one SM of a full-chip launch in detail, without the
  text of every other SM's. -/
  traceSm : Option Nat := none
  /-- Print each warp of CTA 0's registers (per register, its 32 lanes in hex) to standard error
  when it issues the instruction at this byte offset, to inspect values mid-kernel. -/
  dumpAt : Option Nat := none
  /-- CTAs per cluster from the launch attribute; (1, 1, 1) takes the kernel's required shape
  (`Kernel.cluster`), if it declares one (`Launch.clusterShape`). -/
  cluster : Nat × Nat × Nat := (1, 1, 1)
  /-- The launch's texture and surface objects; handle `i + 1` names entry `i` (`NV.Tex`). -/
  textures : Array NV.Tex.Texture := #[]
  /-- Record each warp's trace (`Result.traces`), which `NV.Formal.Trace.check` replays against the
  program semantics. -/
  recordTrace : Bool := false
  /-- With `functional`: record each warp's issues for `tools/tsim` (`Result.tsim`, `NV.Core.Tsim`). -/
  tsim : Bool := false
  /-- Check the threads of each CTA for data races on shared and global memory
  (`NV.Core.Memory.RaceCheck`; `Result.races`). -/
  races : Bool := false
  /-- The request machine's checks of the SMs' shared-memory requests (`Memory.Config.checked`). -/
  checked : Bool := true
  /-- Stop the launch at this cycle, its counters those of the cycles run (a sample of a launch too
  long to simulate whole; its memory is then not the launch's result). -/
  untilCycle : Option Nat := none
  /-- `global` is already the image the launch runs on (`stageGlobal`), its parameter block at
  `paramAt`: staged once, for the accelerated mode's export and the run alike. -/
  staged : Bool := false
  paramAt : Option UInt64 := none
  /-- A gang launch's other parts (`Device.launchGang`): the same kernel and shape launched on other devices at the
  same time, each with its parameter block and that block's address. Their CTAs run beside this launch's, as one
  launch's do, after them in id order (part `i + 1`'s CTA `j` is CTA `(i + 1) * ctas + j`), each seeing its own
  part's CTA index, constants and parameters: kernels on different devices that wait on each other (a peer's flag
  in its memory) make progress together. -/
  peers : Array (ByteArray × UInt64) := #[]
  /-- Each CTA's span to standard error as it finishes, `cta ID sm SM start S end E` (its linear
  index, the cycle it was placed at and its last warp's exit): what a launch's per-CTA work costs,
  for scheduling the same CTAs over a larger grid. -/
  spans : Bool := false
  /-- Every this many milliseconds of wall time (0: never), a line to standard error, `KERNEL: cycle
  C, D of N CTAs done`: how far a long launch has come, with the quanta run and where the wall time
  went (the master waiting on the workers' phase A, its phase B), and the same at the launch's end.
  Only where the quanta run on worker threads (`runOnIO`), which have a clock. -/
  progressMs : Nat := 0
  /-- Where the kernel's code sits in device memory: each module's code image in its own 16 MB slot
  (named by `Kernel.module`), its kernels in file order (`Kernel.codeOffset`), so prefetching runs
  across kernel boundaries as on silicon and modules don't alias in a `Machine`'s caches. -/
  codeBase : Nat := kernel.module.toNat % 65536 * 16777216 + kernel.codeOffset
  /-- The device's clock at the launch's first cycle, in its cycles (`Device.cycles`, the launches before it and their
  gaps): what `%clock64` and `%globaltimer` count from, as a GPU's run on across its kernels. -/
  clockBase : Nat := 0

/-- Why a warp did not issue, after Nsight Compute's warp states
(`smsp__pcsamp_warps_issue_stalled_*`). -/
inductive Stall where
  /-- The previous instruction's stall count, yield, or a taken branch's redirect (`wait`,
  `branch_resolving`). -/
  | wait
  /-- A dependence counter set by a memory instruction (`long_scoreboard`). -/
  | longScoreboard
  /-- A dependence counter set by another variable-latency instruction (`short_scoreboard`). -/
  | shortScoreboard
  /-- The instruction's pipe busy (`math_pipe_throttle`). -/
  | pipe
  /-- The register file's read stage busy (bank conflicts). -/
  | regRead
  /-- The memory pipeline's queue full (`mio_throttle`, `lg_throttle`). -/
  | mio
  /-- The next instruction not yet fetched (`no_instruction`). -/
  | fetch
  /-- Waiting at a CTA barrier (`barrier`). -/
  | barrier
  /-- Waiting for a fence (`membar`). -/
  | fence
  /-- Eligible, but the scheduler issued another warp (`not_selected`). -/
  | notSelected
  /-- A cycle the sub-partition lost to its tensor core (`dispatch_stall`;
  `TensorParams.wgmmaIssueSharePermille`). -/
  | dispatch
  /-- Asleep after a `NANOSLEEP` (`sleeping`). -/
  | sleeping
  deriving DecidableEq, Repr, Inhabited

def Stall.index : Stall → Nat
  | .wait => 0 | .longScoreboard => 1 | .shortScoreboard => 2 | .pipe => 3 | .regRead => 4
  | .mio => 5 | .fetch => 6 | .barrier => 7 | .fence => 8 | .notSelected => 9 | .dispatch => 10
  | .sleeping => 11

def Stall.all : List Stall :=
  [.wait, .longScoreboard, .shortScoreboard, .pipe, .regRead, .mio, .fetch, .barrier, .fence,
   .notSelected, .dispatch, .sleeping]

/-- The launch's cluster shape: the attribute's, else the kernel's required one. -/
def Launch.clusterShape (l : Launch) : Nat × Nat × Nat :=
  if l.cluster != (1, 1, 1) then l.cluster else l.kernel.cluster.getD (1, 1, 1)

/-- Counters, named after the Nsight Compute metrics they correspond to. -/
structure Counters where
  /-- Instructions that issued while a register they read or write had a writeback pending, or
  wrote a register a pending request had yet to read: control bits that under-wait (a stale
  read or a lost write on silicon). The bridge to the program semantics assumes none. -/
  hazards : Nat := 0
  /-- Warp-cycles each live warp spent not issuing, by reason (`Stall.index`): the sum over warps
  of the cycles between its issues, attributed to the reason that held it last. -/
  stalls : Array Nat := Array.replicate 12 0
  /-- `gpc__cycles_elapsed.max`: cycles from the first CTA's start to the last warp's exit or the
  last memory request's delivery, whichever is later. -/
  cycles : Nat := 0
  /-- Cycles from the launch to the first CTA issuing (`LaunchParams`: the plain kernel gap less
  the PDL gap), and from the last warp's exit to the kernel's completion being visible to its
  dependents (the PDL gap). A source that times a kernel from launch to completion compares
  with `startCycles + cycles + endCycles`. -/
  startCycles : Nat := 0
  endCycles : Nat := 0
  /-- `smsp__inst_executed.sum`: warp instructions issued. -/
  instExecuted : Nat := 0
  /-- `smsp__inst_executed_op_global_ld.sum`, `…_st.sum`. -/
  globalLoads : Nat := 0
  globalStores : Nat := 0
  /-- `smsp__inst_executed_op_shared_ld.sum`, `…_st.sum`. -/
  sharedLoads : Nat := 0
  sharedStores : Nat := 0
  /-- CTAs of the launch one SM holds at once (its occupancy: the least of the CTA, thread,
  register and shared-memory limits). -/
  ctasPerSM : Nat := 0
  /-- Bytes the SMs' TMA units requested, and warpgroup MMA instructions (one per warp). -/
  tmaBytes : Nat := 0
  gmmaInsts : Nat := 0
  /-- The busiest tensor-core port's cycles of multiply-adds (`NV.Core.Async` `tensorBusy`). -/
  tensorBusyMax : Nat := 0
  /-- The MMAs' multiply-adds, by input width in bits. -/
  tensorMacs : List (Nat × Nat) := []
  /-- Per pipe (`Pipe.index`): the busiest sub-partition's cycles of that pipe's input port taken
  by the instructions it issued (each its opcode's `interval`). -/
  pipeBusyMax : Array Nat := Array.replicate Pipe.count 0
  /-- The busiest sub-partition's warp instructions issued (one a cycle at most). -/
  issueMax : Nat := 0
  /-- `sm__cycles_active.min`, `.avg` (rounded down) and `.max` over the part's SMs: the cycles each
  held at least one CTA. The busiest against `cycles` is the launch's spread over its SMs; `cycles`
  above every SM's is time no SM was working. -/
  smActiveMin : Nat := 0
  smActiveAvg : Nat := 0
  smActiveMax : Nat := 0
  /-- Per L2 partition, of the SMs it is near to (`Memory.Config.nearPartition`): their active
  cycles' average and maximum, a spread between the partitions told apart from one within them. -/
  smActiveParts : Array (Nat × Nat) := #[]
  memory : Memory.Counters := {}
  /-- What the launch's timing is not qualified for (`unqualified`): reasons a schedule ranked by
  its cycles would be ranked on time the model does not stand behind. -/
  unqualified : List String := []
  deriving Repr, Inhabited

/-- What a kernel's timing is not qualified for: instructions whose effect or time the model does
not measure. A cluster-launch-control cancel (`UGETNEXTWORKID`) always fails, prefetches
(`UTMAPF`, `UBLKPF`, `UTMACCTL`) do nothing, and a paired tcgen05 MMA (`.2CTA`) takes each SM's half at
`cta_group::1`'s rate, which alone was measured. -/
def unqualified (k : NV.SASS.Kernel) : List String :=
  let has (f : NV.SASS.Instr → Bool) : Bool := k.code.any f
  (if has (·.opcode == "UGETNEXTWORKID") then ["cluster launch control (UGETNEXTWORKID): every cancel fails"] else []) ++
  (if has (fun i => i.opcode ∈ ["UTMAPF", "UBLKPF", "UTMACCTL"]) then ["prefetches (UTMAPF, UBLKPF, UTMACCTL): not modelled"] else []) ++
  (if has (fun i => i.opcode.startsWith "UTC" && i.hasMod "2CTA" && (i.opcode.splitOn "MMA").length > 1) then
    ["paired tcgen05 MMA (cta_group::2): each SM's half at cta_group::1's rate"] else [])

/-- Two SMs' counters as one: sums, and the later end. -/
private def Counters.merge (a b : Counters) : Counters :=
  { a with
    hazards := a.hazards + b.hazards
    stalls := (a.stalls.zip b.stalls).map fun (x, y) => x + y
    cycles := max a.cycles b.cycles
    instExecuted := a.instExecuted + b.instExecuted
    globalLoads := a.globalLoads + b.globalLoads, globalStores := a.globalStores + b.globalStores
    sharedLoads := a.sharedLoads + b.sharedLoads, sharedStores := a.sharedStores + b.sharedStores }

/-- One device `printf` record: when and where it was produced, its format string's address and
its argument bytes (`NV.SASS.printfText` renders it). -/
structure PrintfRecord where
  cycle : Nat
  sm : Nat
  cta : Nat
  warp : Nat
  format : UInt64
  args : ByteArray

/-- What the engine did with one warp (`Launch.recordTrace`): its CTA (linear index) and warp,
its environment and state at the start, and its trace. -/
structure WarpTrace where
  cta : Nat
  warp : Nat
  env : Env
  init : Warp
  evs : Array TraceEv := #[]
  deriving Inhabited

/-- One side of a race between threads of a CTA: the warp that made the access, or that issued the asynchronous
operation that did (`async`: its instruction's byte offset), and the lane. -/
structure Racer where
  warp : Nat
  lane : Nat
  async : Option Nat := none
  deriving Repr, Inhabited

/-- A race between threads of a CTA (`Memory.Race`) as data: its CTA by its index in the grid, its threads by their
warp in the CTA. -/
structure RaceRecord where
  kind : String
  shared : Bool
  addr : Nat
  cycle : Nat
  sm : Nat
  cta : Nat
  first : Racer
  second : Racer
  deriving Repr, Inhabited

structure Result where
  global : Store
  counters : Counters
  /-- The launch's `printf` output, in the order the records were produced. -/
  printf : Array PrintfRecord := #[]
  /-- The first hazards (`Counters.hazards`), described. -/
  hazards : Array String := #[]
  /-- The data races found (`Launch.races`), up to 16 per SM, described. -/
  races : Array String := #[]
  /-- Of `races`, those between the threads of one CTA, as data. -/
  raceRecords : Array RaceRecord := #[]
  /-- Each warp's trace, CTA by CTA, when the launch records them. -/
  traces : Array WarpTrace := #[]
  /-- With `Launch.tsim`: the file `tools/tsim` replays (`NV.Core.Tsim.file`). -/
  tsim : ByteArray := ByteArray.empty
  /-- The cycle the launch was stopped at (`Launch.untilCycle`) with work left, if it was: its
  memory is then what the work had done by that cycle. -/
  stoppedAt : Option Nat := none
  /-- When it was stopped: each warp still live, its SM, CTA (its index in the grid) and slot, where its lanes are (`Warp.places`), and the
  lanes waiting at a convergence barrier (a hex mask), the first 64. -/
  stoppedWarps : Array String := #[]

/-- The GPU- and system-scope fences: their completion waits for their CTA's bulk copies in flight
(tchand.cu on the B200; a CTA-scope `MEMBAR.ALL.CTA` does not, nor `fence.proxy.async`) and for the
SM's memory requests in flight (`SmMem.fence`). -/
private def gpuFence (form : String) : Bool :=
  form == "MEMBAR.ALL.GPU" || form == "MEMBAR.SC.GPU" || form == "MEMBAR.ALL.SYS" || form == "MEMBAR.SC.SYS"

/-- Work in flight for warp `slot` of SM `sm`. -/
private inductive Ev where
  /-- A result: written into the warp. -/
  | wb (f : Warp → Warp) (pc : Option Nat := none) (land : Option Nat := none)
  /-- A fixed-latency instruction that reads its sources after issue: run it on the warp as it is
  now, and write its result at `at_`. -/
  | late (env : Env) (m : UInt32) (pc : Nat) (at_ : Nat) (land : Nat)
  /-- A memory instruction reading its sources: its request is built from the warp and goes to
  the memory system; its delivery writes `wb` and releases dependence counter `bar`. `load` numbers
  it among the warp's loads (0: it writes no register); it reads registers loads `after` write. With a
  read counter `rbar` it reads its vector registers when it reaches the memory system, which releases
  that counter. -/
  | mem (req : Warp → Req) (wb : Resp → Warp → Warp) (bar : Option (Fin 6)) (issued : Nat) (pc : Nat)
    (rbar : Option (Fin 6)) (tix land : Nat) (load : Nat) (after : Array Nat)
  /-- A fence reaching the memory system behind the warp's earlier requests. -/
  | fence (cost : Nat) (drain : Option (Nat × Nat)) (floor : Nat) (sm : Bool)
  /-- An asynchronous instruction reading its sources: its operation is built from the warp and
  handed to the async units (`NV.Core.Async`). -/
  | async (op : Warp → NV.Async.Op) (wb : Resp → Warp → Warp) (pc : Nat) (tix land : Nat) (rbar : Option (Fin 6))
  /-- A commit of the warp's open async operations of a kind, after the operations issued before
  it have reached the async units; `bar`'s pending entry is released when the group completes. -/
  | commit (g : NV.Async.Group) (bar : Option (Fin 6)) (onRead : Bool)
  deriving Inhabited

private structure Slot where
  w : Warp
  env : Env
  cta : Nat
  smsp : Nat
  age : Nat
  /-- Since the warp last issued converged: each uniform-datapath operation's instruction index and the lanes of the
  divergent groups that issued it (`uniformIssues`). -/
  uniformIssued : Array (Nat × UInt32) := #[]
  /-- At its last issue: whether the warp was diverged, its live lanes, and whether the instruction was a convergence
  barrier (`BSYNC`, `WARPSYNC`). -/
  lastDiverged : Bool := false
  lastLive : UInt32 := 0
  lastSync : Bool := false
  /-- Since then the warp's lanes met again only by the order the simulator ran its groups in, at no convergence
  barrier: the hardware may still run each group on its own (`merged`). -/
  merged : Bool := false
  /-- The cycle the warp last issued (`IssuePolicy.leastRecent`). -/
  issuedAt : Nat := 0
  readyAt : Nat := 0
  /-- Per dependence counter: release cycles of its outstanding events. -/
  sb : Array (Array Nat) := Array.replicate 6 #[]
  atBar : Option Nat := none
  /-- Registers a pending writeback will write, and registers a pending request has yet to read,
  with their counts (the hazard check). -/
  pw : Pending := {}
  pr : Pending := {}
  /-- The warp's loads (memory instructions writing registers), numbered from 1: the next number,
  per location the latest load writing it, and those not yet delivered. A request reading a
  register an earlier load has yet to write is held until that load's writeback, with the
  requests behind it (`readsBehindLoad`). -/
  loads : Nat := 1
  loadOf : Std.HashMap Nat Nat := {}
  inflight : Std.HashSet Nat := {}
  held : Array Ev := #[]
  /-- The warp's shared-memory loads (`LDS`, `LDSM`) not yet delivered, and its shuffles issued
  behind them: a shuffle's result returns through the MIO after theirs, in issue order (inferred).
  Each held shuffle: the shared loads it follows, the cycle its latency alone would land it, its
  writeback and its counter. -/
  sharedLoads : Std.HashSet Nat := {}
  mioHeld : Array (Array Nat × Nat × Ev × Option (Fin 6)) := #[]
  /-- The cluster barrier phase the warp last arrived in (if it has arrived), and whether it waits
  for that phase. -/
  clusterPhase : Nat := 0
  clusterArrived : Bool := false
  atClusterWait : Bool := false
  live : Bool := true
  /-- The cycle the warp's latest memory request reads its sources; requests reach the memory
  system in issue order. -/
  lastMem : Nat := 0
  /-- Waiting for a fence to deliver. -/
  atFence : Bool := false
  /-- A GPU-scope fence's wait, once it delivers: its CTA's bulk copies in flight when it issued. -/
  fenceCopies : Array Nat := #[]
  /-- The warp's first global memory request of the launch issued, and a fence of a form
  `SyncParams.fenceAfterAccessCycles` lists not yet issued after it. -/
  accessed : Bool := false
  firstAccessUnfenced : Bool := false
  /-- Suspended in a `try_wait` (`SYNCS.PHASECHK.TRANS64.TRYWAIT`) until it delivers: the warp
  issues nothing meanwhile (on the GH200, a try_wait on a barrier that never completes takes
  1941 cycles). -/
  atTryWait : Bool := false
  /-- Dependence counters whose latest event came from a memory instruction, one bit each. -/
  sbMem : Nat := 0
  /-- Whether the warp's last instruction had a stall count of 0 on a part where that interlocks
  (`FrontEndParams.stallZeroInterlocks`): the next waits for the fixed-latency results it reads. -/
  interlock : Bool := false
  /-- Per predicate: the cycle a pending write of it can first guard an instruction
  (`OpTiming.guardLatency`), for the hazard check. -/
  guardAt : Std.HashMap NV.SASS.Loc Nat := {}
  /-- Why the warp is waiting now, and the cycle of its last issue (for `Counters.stalls`). -/
  why : Stall := .wait
  lastIssue : Option Nat := none
  /-- Cycles since its last issue it was ready in but lost to its sub-partition's tensor core
  (`Stall.dispatch`), apart from the reason it waited for the rest. -/
  lost : Nat := 0
  /-- The functional mode over several workers: the writeback of the global atomic the warp waits
  on, which the master performs as the quantum ends. -/
  atomWb : Option (Resp → Warp → Warp) := none
  /-- The code line the warp last fetched from. -/
  codeLine : Option Nat := none
  /-- Per indirect branch (its code index), the target the warp last took from it. -/
  indirectLast : Std.HashMap Nat Nat := {}
  /-- The id the warp's next pending writeback takes in its trace. -/
  nextLand : Nat := 0
  deriving Inhabited

/-- A warp that has exited and has nothing in flight keeps no registers or pending tables: a
launch's retired warps would otherwise hold their register files to its end. -/
private def Slot.settle (s : Slot) : Slot :=
  if s.live || !s.held.isEmpty || !s.mioHeld.isEmpty || !s.pw.isEmpty || !s.pr.isEmpty then s
  else { s with w := Warp.init 0 0, pw := {}, pr := {}, loadOf := {} }

/-- A CTA's barriers: the 16 named ones (`BAR`), then one per warpgroup (`WARPGROUP.WAIT`, 8 for
1024 threads). -/
def ctaBarriers : Nat := 24

private structure Cta where
  warps : Array Nat
  /-- Per barrier (`ctaBarriers`): warps arrived in the current instance, and the warps expected (0:
  every live warp of the CTA). -/
  arrived : Array Nat := Array.replicate ctaBarriers 0
  expected : Array Nat := Array.replicate ctaBarriers 0
  /-- Per named barrier: the cycle its latest arrival was counted. -/
  lastArrival : Array Nat := Array.replicate ctaBarriers 0
  /-- Per named barrier, for `bar.red`: the reduction, its threads' contributions so far, and the
  waiting warps' writebacks with their instruction. -/
  redOp : Array (Option Collective) := Array.replicate ctaBarriers none
  redContrib : Array (Array (Option (Array UInt32))) := Array.replicate ctaBarriers #[]
  redWaiters : Array (Array (Nat × (Resp → Warp → Warp) × Nat × Nat × Nat)) := Array.replicate ctaBarriers #[]
  /-- Per named barrier: the instances completed. -/
  gen : Array Nat := Array.replicate ctaBarriers 0
  live : Nat
  /-- Its linear index in the grid and the cycle it was placed at (`Launch.spans`). -/
  id : Nat := 0
  placedAt : Nat := 0
  deriving Inhabited

/-- An address in hexadecimal. -/
private def hexAddr (a : Nat) : String := "0x" ++ String.ofList (Nat.toDigits 16 a)

/-- A cluster's barrier (`barrier.cluster`, PTX ISA §9.7.13.2), kept by the master: the warps that
arrived in the current phase, the cluster's live warps, the phase, and the cycle of the latest
arrival or exit counted. -/
private structure ClusterBar where
  arrived : Nat := 0
  live : Nat := 0
  phase : Nat := 0
  last : Nat := 0
  deriving Inhabited

/-- One level of the SM's instruction caches: the lines it holds with their last use, and the
port it is refilled through. -/
structure CodeLevel where
  lines : Std.HashMap Nat Nat := {}
  capacity : Nat
  /-- Cycles a line takes to refill it from the level below. -/
  lineCycles : Nat
  fill : Port := {}
  deriving Inhabited

/-- Record a use of `line` at `t`, inserting it and evicting the least recently used line if the
level is full, the lowest such line on a tie (whatever order the map holds its lines in, so a
machine restored from its lines evicts as the original). -/
def CodeLevel.touch (lv : CodeLevel) (line t : Nat) : CodeLevel := Id.run do
  -- Taken out, so the map is changed in place.
  let (lines, lv) := takeField lv (·.lines) ({ · with lines := {} })
  let mut lines := lines
  if !lines.contains line && lines.size ≥ lv.capacity then
    let victim := lines.fold (fun (best : Option (Nat × Nat)) l u => match best with
      | some (bl, bu) => if u < bu || (u == bu && l < bl) then some (l, u) else best
      | none => some (l, u)) none
    if let some (l, _) := victim then lines := lines.erase l
  return { lv with lines := lines.insert line t }

/-- Bring `line`, at level `j` from `t` (`levels.size`: arrived from the L2), into the nearest
level: it is refilled level by level down to the nearest through each level's port, its use
recorded at `epoch + t` (`Kit.codeEpoch`). A refill from the last level, which the GPC's SMs
share, costs `shared` thousandths of its own time (`Sm.codeShared`). The cycle it is in the
nearest level, and the levels after. -/
private def refill (levels : Array CodeLevel) (line j t epoch : Nat) (shared : Nat := 1000) :
    Array CodeLevel × Nat := Id.run do
  let mut lv := levels
  let mut at_ := t
  for k in [0:j] do
    let i := j - 1 - k
    let own := lv[i]!.lineCycles
    let cost := if i + 2 == lv.size then (own * shared + 999) / 1000 else own
    let (start, port) := lv[i]!.fill.reserve at_ cost
    at_ := start + cost
    lv := lv.modify i fun l => { l with fill := port }
  for i in [0:min (j + 1) lv.size] do
    lv := lv.modify i (·.touch line (epoch + t))
  return (lv, at_)

private structure Sm where
  slots : Array Slot := #[]
  ctas : Array Cta := #[]
  /-- Slots of live warps, per sub-partition. -/
  bySmsp : Array (Array Nat)
  /-- Per sub-partition and pipe: the pipe's input port, and the cycles it has been taken. -/
  pipes : Array Port
  pipeWork : Array Nat := #[]
  /-- Per sub-partition: warp instructions issued. -/
  issued : Array Nat := #[]
  /-- Per sub-partition: the register file's read stage, and the operand reuse cache (per source
  position: the warp and register it holds). -/
  rfRead : Array Port
  reuse : Array (Array (Option (Nat × Nat)))
  /-- Per sub-partition: the fraction of a cycle its stretched work has carried
  (`TensorParams.wgmmaPipeSharePermille`), in `1000 - share`ths. -/
  stealCarry : Array Nat := #[]
  last : Array (Option Nat)
  resident : Nat := 0
  /-- Cycles this SM has held a CTA (`Counters.smActiveMax`), and since when it has held one
  without a break. -/
  activeCycles : Nat := 0
  activeSince : Nat := 0
  /-- CTAs this SM has placed this launch (`FrontEndParams.rotateCtaWarps`). -/
  placed : Nat := 0
  /-- The instruction caches, nearest first, and the cycle each line being filled arrives. -/
  code : Array CodeLevel
  /-- Refills from the last code cache this quantum, and what one costs, in thousandths of its
  own time: the GPC's SMs' refills of the quantum before against what the cache serves them
  (`FrontEndParams.codeSharedLinesPerKCycle`). -/
  codeRefills : Nat := 0
  codeShared : Nat := 1000
  /-- Constant cache misses this quantum, and what one costs, in thousandths of
  `constMissCycles`: the GPC's SMs' misses of the quantum before against what the constant level
  they share serves them (`FrontEndParams.constSharedLinesPerKCycle`). -/
  constMisses : Nat := 0
  constShared : Nat := 1000
  codeReady : Std.HashMap Nat Nat := {}
  /-- Code lines on their way from the L2, by the memory system's request id. -/
  codeReqs : Std.HashMap Nat Nat := {}
  /-- The constant cache: the lines it holds (bank and line) with their last use, and the cycle
  each line being filled arrives. -/
  constLines : Std.HashMap (Nat × Nat) Nat := {}
  constReady : Std.HashMap (Nat × Nat) Nat := {}
  /-- Per sub-partition, the constant line (bank and line) its last indexed constant load read. -/
  constIndexedLast : Std.HashMap Nat (Nat × Nat) := {}
  /-- Per sub-partition: the cycle its scheduler may issue again after holding on a constant
  miss. -/
  smspHold : Array Nat := #[]
  /-- Per sub-partition, in thousandths of a cycle: when its fetch delivers the next instruction
  (`FrontEndParams.fetchPerKCycle`). -/
  fetchAt : Array Nat := #[]
  /-- The SM counts one barrier arrival per `barrierArrivalCycles`. -/
  barPort : Port := {}
  /-- The earliest cycle at which this SM may issue. -/
  next : Nat := 0
  deriving Inhabited

/-- The warps' slots out of `sm`, which keeps an empty array (not inlined: see `NV.takeAt`). -/
@[noinline] private def Sm.detachSlots (sm : Sm) : Array Slot × Sm := (sm.slots, { sm with slots := #[] })

/-- Slot `k` of `sm` out of it (its place empty), and `sm`, so the slot changes in place. -/
@[inline] private def Sm.takeSlot (sm : Sm) (k : Nat) : Slot × Sm :=
  let (slots, sm) := sm.detachSlots
  let (s, slots) := takeAt slots k default
  (s, { sm with slots })

/-- A memory request in flight: its response goes to warp `slot` of SM `sm`. -/
private structure MemWb where
  sm : Nat
  slot : Nat
  wb : Resp → Warp → Warp
  bar : Option (Fin 6)
  pc : Nat
  /-- The request, and its issue's index and writeback id in the warp's trace. -/
  req : Req := default
  tix : Nat := 0
  land : Nat := 0
  /-- The warp's number for the load (`Ev.mem`), 0 for none. -/
  load : Nat := 0
  deriving Inhabited

/-- The vector registers among `ls`: what a read counter covers (uniform registers and predicates
are read at issue). -/
private def vectorRegs (ls : Array NV.SASS.Loc) : Array NV.SASS.Loc :=
  ls.filter fun | .r _ => true | _ => false

/-- Whether memory event `ev` reads a vector register an earlier load of the warp has yet to
write. The warp's memory instructions pass the MIO queue in order: a request reads its data
after an earlier load's writeback (inferred). -/
private def readsBehindLoad (s : Slot) : Ev → Bool
  | .mem _ _ _ _ _ _ _ _ _ after => after.any s.inflight.contains
  | _ => false

/-- The release cycle a dependence counter holds for a memory request not yet delivered, or a deferred
request that has yet to read its registers. -/
private def pendingAt : Nat := 1000000000000000

/-- A deferred request read its vector registers at `t`: its read counter `rbar`'s pending release is `t` (its issue
left it pending, `pendingAt`), and a warp waiting on it looks again then. -/
private def readsDone (s : Slot) (rbar : Option (Fin 6)) (t : Nat) : Slot :=
  match rbar with
  | none => s
  | some b =>
    let s := match s.sb[b.val]!.findIdx? (· ≥ pendingAt) with
      | some i => { s with sb := s.sb.modify b.val (·.set! i t) }
      | none => s
    if s.readyAt ≥ pendingAt then { s with readyAt := t } else s

/-- Memory event `ev` of warp `slot` of SM `si` reaches the memory system at `t`: a request is
built from the warp and issued, a fence is entered. -/
private def toMemory (fps : Array NV.SASS.Footprint) (t si slot : Nat) (s : Slot) (ev : Ev)
    (mem : MemSys) (memWbs : Std.HashMap Nat MemWb) (c : Counters) :
    Slot × MemSys × Std.HashMap Nat MemWb × Counters :=
  match ev with
  | .mem req wb bar issued pc rbar tix land load _ =>
    let r := req s.w
    let s := if rbar.isSome then
        let (pr, s) := takeField s (·.pr) (fun x => { x with pr := Pending.hole })
        readsDone { s with pr := pr.remove (vectorRegs fps[pc]!.reads) } rbar t
      else s
    let (mem, id) := mem.issue t { sm := si, smsp := s.smsp, cta := s.cta, slot } r issued
    let memWbs := memWbs.insert id { sm := si, slot, wb, bar, pc, req := r, tix, land, load }
    let c := match r.space, r.op.returns with
      | .global, true => { c with globalLoads := c.globalLoads + 1 }
      | .global, false => { c with globalStores := c.globalStores + 1 }
      | .shared, true => { c with sharedLoads := c.sharedLoads + 1 }
      | .shared, false => { c with sharedStores := c.sharedStores + 1 }
      | _, _ => c
    (s, mem, memWbs, c)
  | .fence cost drain floor sm =>
    let (mem, _) := mem.fence t { sm := si, smsp := s.smsp, cta := s.cta, slot } cost drain floor sm
    (s, mem, memWbs, c)
  | _ => (s, mem, memWbs, c)

/-- Asynchronous event `op` of warp `slot` of SM `si` reaches the async units at `t`: its operation
is built from the warp and started. -/
private def toAsync (p : Params) (fps : Array NV.SASS.Footprint) (t si slot : Nat) (s : Slot)
    (op : Warp → NV.Async.Op) (wb : Resp → Warp → Warp) (pc : Nat) (trace : Option (Nat × Nat))
    (u : AsyncUnit.State) (mem : MemSys) (rbar : Option (Fin 6) := none) :
    Except String (Slot × AsyncUnit.State × MemSys × Array AsyncUnit.Out) := do
  let x := op s.w
  let (pr, s) := takeField s (·.pr) (fun x => { x with pr := Pending.hole })
  let (pw, s) := takeField s (·.pw) (fun x => { x with pw := Pending.hole })
  let s := readsDone s rbar t
  let s := { s with pr := pr.remove (vectorRegs fps[pc]!.reads),
                    pw := if x.writesRegisters then (pw.add fps[pc]!.writes).setMma fps[pc]!.writes else pw }
  match AsyncUnit.start p u mem t { sm := si, smsp := s.smsp, cta := s.cta, slot } x wb pc (trace := trace) with
  | .error e => throw s!"cycle {t}: {e}"
  | .ok (u, mem, o) => return (s, u, mem, o)

/-- What a writeback left in its write set, for the trace: each location's 32 lanes (the `printf`
records, which the engine hands to the run's output, are not compared). -/
private def landed (writes : Array NV.SASS.Loc) (w : Warp) : Array (Option UInt64) :=
  writes.map fun l => if l == .log then none else some (digest (w.get l))

private structure Wb where
  sm : Nat
  slot : Nat
  ev : Ev
  deriving Inhabited

private def count (sb : Array Nat) (t : Nat) : Nat := (sb.filter (· > t)).size

private def cdiv (a b : Nat) : Nat := (a + b - 1) / b

/-- What a CTA of cluster rank `rank` holds at launch in its reserved shared memory: on a part with
tensor memory, in a cluster, the pair allocator's state (`NV.Async.Tcgen05.reservedInit`). -/
def reservedInit (p : Params) (k : Kernel) (clusterCtas rank : Nat) : Array (Nat × UInt32) :=
  if p.features.value.tcgen05 && clusterCtas > 1 then NV.Async.Tcgen05.reservedInit rank k.tmemAllocSlots
  else #[]

/-- Where the launch's values sit in constant bank 0, per target:
`%ntid`, `%nctaid`, the local stack's top, `%dynamic_smem_size`, the reserved shared memory
(`%total_smem` is `SR_SMEMSZ` less it) and the cluster's geometry. `sm_100a`, `sm_103a` and
`sm_120a` share one layout; there `%dynamic_smem_size`, `%cluster_nctaid`,
`%nclusterid` and `%cluster_nctarank` are tables indexed by `SR_CgaSize`, whose value the model
takes as 0 (inferred), so the launch's values sit at the tables' first entries. The table at
0x2b0 holds `%cluster_nctaid`'s reciprocals in binary32, as sm_90a's layout does (inferred). -/
structure ConstLayout where
  ntid : Nat
  nctaid : Nat
  stack : Nat
  dynSmem : Nat
  reservedSmem : Nat
  /-- `sm_90a`: is-explicit-cluster, `%cluster_nctaid`, its reciprocals, `%nclusterid`, and
  `%cluster_nctarank` at +0x48. -/
  cluster : Option Nat := none
  /-- `sm_100a`, `sm_120a`: the tables of `%cluster_nctaid` (x, y, z, and its reciprocals 0x10 on),
  `%nclusterid` (x, y, z, then `%cluster_nctarank`) and `%is_explicit_cluster`'s word. -/
  clusterTables : Option (Nat × Nat × Nat) := none
  /-- 64-bit words holding the parameter block's address in device memory (`cvta.param`: the
  word at 0x198 on sm_90a, 0x348 on sm_100a and sm_120a), and words holding constant bank 0's address (the parameter block's less `paramBase`:
  sm_80's `cvta.param` adds the offset in the bank to the word at 0x40; sm_90a's cuBLAS kernels
  (`nvjet_*`) add a `__grid_constant__` tensor map's offset in the bank to the word at 0xc0, sm_100a's
  to the word at 0x110: cuBLASLt's block-scaled 2-CTA kernel stores its output through bank offset
  0x6c0, inside the parameter block, which read as an address past 0 named an all-zero map). -/
  paramAddr : List Nat := []
  bankAddr : List Nat := []
  /-- A 64-bit word holding the shared window's base (`cvta.shared` on sm_80, at 0x18; later
  targets read `SR_SWINHI`). -/
  sharedWindow : Option Nat := none

/-- The layout of a cubin's target. Blackwell's (sm_100 on: sm_100, sm_101, sm_103, sm_120, ...) reads the launch's
values at 0x360 on: a library's fat binary may carry an sm_101 cubin, which a B300 runs (`tools/cudadev`'s `fits`),
and read as Hopper's it found `%ntid` 0 (raft's warpsort `block_kernel` then strode by 0 and never ended). -/
def ConstLayout.ofSm (sm : Nat) : ConstLayout :=
  if sm ≥ 100 then
    { ntid := 0x360, nctaid := 0x370, stack := 0x37c, dynSmem := 0x2ac, reservedSmem := 0x16c,
      clusterTables := some (0x2a0, 0x2c0, 0x36c), paramAddr := [0x348], bankAddr := [0x110] }
  else if sm == 80 then
    { ntid := 0x0, nctaid := 0xc, stack := 0x28, dynSmem := 0x2c, reservedSmem := 0x114,
      bankAddr := [0x40], sharedWindow := some 0x18 }
  else
    { ntid := 0x0, nctaid := 0xc, stack := 0x28, dynSmem := 0x2c, reservedSmem := 0x114,
      cluster := some 0x140, paramAddr := [0x198], bankAddr := [0xc0] }

/-- The parameter block's address in device memory: just past the launch's global memory
(`Env.paramAddr`). -/
def paramAddrOf (l : Launch) : UInt64 :=
  l.paramAt.getD ((l.global.base.toNat + l.global.size + 4095) / 4096 * 4096).toUInt64

/-- The global memory a launch runs on, one image for the engine and for the accelerated mode's
export (`NV.Launch.exportLaunch`): `l.global` with the parameter block at `paramAddrOf l`, covered
128 bytes past its end (a 128-byte tensor-map fetch from the block's tail reads zeros past it), and,
unless the machine holds it already (`Kernel.dataLoaded`), the module's data (`__device__`
variables, `printf` format strings) at the addresses its relocations name, the store grown to
cover them. A launch already staged (`Launch.staged`) runs on its own `global`. -/
def stageGlobal (l : Launch) : Except String Store := do
  if l.staged then return l.global
  let k := l.kernel
  let paramAddr := paramAddrOf l
  let mut global := l.global
  global := global.cover paramAddr (l.params.size + 128)
  for i in [0:l.params.size] do
    global := global.writeByte ((paramAddr - global.base).toNat + i) l.params[i]!
  for (params, at_) in l.peers do
    global := global.cover at_ (params.size + 128)
    for i in [0:params.size] do
      global := global.writeByte ((at_ - global.base).toNat + i) params[i]!
  for (addr, bytes) in if k.dataLoaded then #[] else k.data do
    -- The store's page table spans what it covers: module data a terabyte or more from the
    -- launch's memory would take more host memory than the machine has (`Elf.dataBase`).
    let hex (n : Nat) : String := "0x" ++ String.ofList (Nat.toDigits 16 n)
    if (max (global.base.toNat + global.size) (addr + bytes.size)) - min global.base.toNat addr ≥ 1 <<< 40 then
      throw s!"the module's data at {hex addr} is a terabyte or more from the launch's global memory at {hex global.base.toNat}: place the launch's buffers near the module's data (`Elf.dataBase`)"
    global := global.cover addr.toUInt64 bytes.size
    for i in [0:bytes.size] do
      global := global.writeByte (addr - global.base.toNat + i) bytes[i]!
  return global

/-- Constant bank 0 at launch: the launch's values where the kernel's target reads them
(`ConstLayout`), the parameter block's and the bank's addresses in device memory, and the
parameters at `paramBase`. -/
def constBank0 (l : Launch) : Store := Id.run do
  let k := l.kernel
  let c := ConstLayout.ofSm k.sm
  let mut s := Store.empty 0 (max 0x400 (k.paramBase + max k.paramBytes l.params.size + 16))
  let (bx, by_, bz) := l.block
  let (gx, gy, gz) := l.grid
  let (cx, cy, cz) := l.clusterShape
  let explicit := l.cluster != (1, 1, 1) || k.cluster.isSome
  let mut words : List (Nat × Nat) :=
    [(c.ntid, bx), (c.ntid + 4, by_), (c.ntid + 8, bz), (c.nctaid, gx), (c.nctaid + 4, gy),
     (c.nctaid + 8, gz), (c.stack, k.localBytes), (c.dynSmem, l.dynShared),
     (c.reservedSmem, k.sharedReserved)]
  if let some b := c.cluster then
    words := words ++ [(b, if explicit then 1 else 0), (b + 0x4, cx), (b + 0x8, cy), (b + 0xc, cz),
      (b + 0x1c, gx / cx), (b + 0x20, gy / cy), (b + 0x24, gz / cz), (b + 0x48, cx * cy * cz)]
    for (off, n) in [(b + 0x10, cx), (b + 0x14, cy), (b + 0x18, cz)] do
      s := s.writeWord off (Float32.ofNat 1 / Float32.ofNat n).toBits
  if let some (nctaid, ncluster, expl) := c.clusterTables then
    words := words ++ [(nctaid, cx), (nctaid + 4, cy), (nctaid + 8, cz), (ncluster, gx / cx),
      (ncluster + 4, gy / cy), (ncluster + 8, gz / cz), (ncluster + 0xc, cx * cy * cz),
      (expl, if explicit then 1 else 0)]
    for (off, n) in [(nctaid + 0x10, cx), (nctaid + 0x14, cy), (nctaid + 0x18, cz)] do
      s := s.writeWord off (Float32.ofNat 1 / Float32.ofNat n).toBits
  -- The local window's base, where `cvta.local` reads it (a generic address of a thread's
  -- local memory: the stack pointer over it).
  let lw := ({} : NV.Windows).local.toNat
  let lo := NV.SASS.Exec.localWindowAt k.sm
  words := words ++ [(lo, lw % 2 ^ 32), (lo + 4, lw / 2 ^ 32)]
  if let some sw := c.sharedWindow then
    let b := ({} : NV.Windows).shared.toNat
    words := words ++ [(sw, b % 2 ^ 32), (sw + 4, b / 2 ^ 32)]
  let pa := (paramAddrOf l).toNat
  for off in c.paramAddr do words := words ++ [(off, pa % 2 ^ 32), (off + 4, pa / 2 ^ 32)]
  for off in c.bankAddr do
    words := words ++ [(off, (pa - k.paramBase) % 2 ^ 32), (off + 4, (pa - k.paramBase) / 2 ^ 32)]
  for (off, v) in words do
    s := s.writeWord off v.toUInt32
  for i in [0:l.params.size] do
    s := s.writeByte (k.paramBase + i) l.params[i]!
  return s

/-- The lanes of `m` whose guard holds (all of `m` without one). -/
private def guarded (i : Instr) (w : Warp) (m : UInt32) : UInt32 :=
  match i.guard with
  | none => m
  | some (g, neg) =>
    if g.file == .up then (if w.getUP g.idx != neg then m else 0)
    else (List.range 32).foldl (fun acc l =>
      if (m >>> l.toUInt32) &&& 1 == 1 && w.getP g.idx l != neg then acc ||| ((1 : UInt32) <<< l.toUInt32) else acc) 0

/-- A CTA's index in its grid, x fastest. -/
private def ctaLinear (c : Ctx) : Nat :=
  let (x, y, z) := c.ctaid
  let (gx, gy, _) := c.nctaid
  x + gx * (y + gy * z)

/-- A CTA's cluster's index in its grid, x fastest. -/
private def clusterOfDims (c : Ctx) (cl : Nat × Nat × Nat) : Nat :=
  let (x, y, z) := c.ctaid
  let (gx, gy, _) := c.nctaid
  let (cx, cy, cz) := cl
  x / cx + (gx / cx) * (y / cy + (gy / cy) * (z / cz))

/-- Cycles beyond which an SM with nothing in flight is deadlocked. -/
private def never : Nat := 1000000000

/-- Whether sub-partition `q`'s tensor core is running a warpgroup MMA at `t`: the
sub-partition's other work slows (`TensorParams.wgmmaIssueSharePermille`, `wgmmaPipeSharePermille`). -/
private def tensorBusy (p : Params) (au : AsyncUnit.State) (si q t : Nat) : Bool :=
  (au.gmma[si * p.smsps.value + q]?.any (·.free > t))

/-- Cycle `t` is one sub-partition `q` loses to its tensor core: `wgmmaIssueSharePermille` of the
cycles it is busy, spread evenly. -/
private def lostCycle (p : Params) (au : AsyncUnit.State) (si q t : Nat) : Bool :=
  let share := p.tensor.wgmmaIssueSharePermille.value
  share > 0 && (t + 1) * share / 1000 > t * share / 1000 && tensorBusy p au si q t

/-- Whether slot `s` can issue at `t`, and if not, the earliest cycle it might and the reason
holding it longest. -/
private def readiness (k : Kernel) (timings : Array (Option OpTiming))
    (fps : Array NV.SASS.Footprint) (mem : MemSys)
    (au : AsyncUnit.State) (si : Nat) (sm : Sm) (q : Nat) (i : Nat) (s : Slot) (t : Nat)
    (functional : Bool) (p : Params) : Bool × Nat × Stall := Id.run do
  if s.readyAt > t then return (false, s.readyAt, s.why)
  let some (pc, _) := s.w.current | return (false, 0, s.why)
  let some ins := k.code[pc]? | return (true, t, s.why)
  -- Functionally everything an instruction waits on has completed.
  if functional then return (true, t, s.why)
  let mut wait := t
  let mut why := Stall.wait
  -- After a stall count of 0 on an interlocking part, the fixed-latency results this
  -- instruction reads (variable-latency ones are the dependence counters' business).
  if s.interlock then
    for l in fps[pc]!.reads do
      let at_ := s.pw.landing l pendingAt
      if at_ < pendingAt && at_ > wait then wait := at_; why := .shortScoreboard
  let counterWhy (b : Nat) : Stall :=
    if (s.sbMem >>> b) % 2 == 1 then .longScoreboard else .shortScoreboard
  for b in [0:6] do
    if (ins.ctrl.wait >>> b) % 2 == 1 then
      for x in s.sb[b]! do
        if x > wait then wait := x; why := counterWhy b
  -- `DEPBAR.LE SBk, n`: wait until counter k holds at most n events.
  if ins.opcode == "DEPBAR" then
    match ins.operands[0]?, ins.operands[1]? with
    | some (Operand.name sbk), some (Operand.imm n) =>
      let b := (sbk.drop 2).toNat?.getD 0
      let pend := (s.sb[b]!.filter (· > t)).qsort (· < ·)
      if pend.size > n.toNat && pend[pend.size - 1 - n.toNat]! > wait then
        wait := pend[pend.size - 1 - n.toNat]!; why := counterWhy b
    | _, _ => pure ()
  -- `WARPGROUP.DEPBAR.LE gsb0, n`: wait until at most n of the warp's wgmma groups are pending;
  -- waiting for all of them, the last group's completion reaches the wait
  -- `TensorParams.wgmmaWaitCycles` after its last result.
  if ins.opcode == "WARPGROUP" && ins.hasMod "DEPBAR" then
    if let some (Operand.imm n) := ins.operands[1]? then
      -- A group whose completion is not known yet holds the warp until the async unit wakes it.
      let drain := if n.toNat == 0 then p.tensor.wgmmaWaitCycles.value else 0
      let pend := (AsyncUnit.wgmmaPending au si i (t - drain)).map (fun d => (d.map (· + drain)).getD pendingAt)
        |>.qsort (· < ·)
      if pend.size > n.toNat && pend[pend.size - 1 - n.toNat]! > wait then
        wait := pend[pend.size - 1 - n.toNat]!; why := .shortScoreboard
  -- A barrier orders the warp's earlier memory accesses before the accesses other warps make after
  -- it (PTX ISA §9.7.13.1), so the warp arrives once its requests have reached the memory system
  -- and performed.
  if ins.opcode == "BAR" then
    let drained := if s.lastMem > t then s.lastMem
      else if !s.held.isEmpty || !mem.performed si i then max (t + 1) ((mem.nextSm si).getD (t + 1)) else t
    if drained > wait then wait := drained; why := .barrier
  -- A warp's lanes leave only once its memory requests have left the SM: an `EXIT` every lane takes holds it
  -- until they have performed, as a barrier arrival does (ncu's "drain" stall, the warp "after EXIT waiting for all
  -- memory instructions to complete so that warp resources can be freed"). One CTA an SM at a time, each 16-byte
  -- store a thread lengthens a CTA's residency by the time its data takes to leave, about 75 cycles for 128
  -- threads on the A100, the H100, the B200 and the B300 alike (measurements/probes.py): not by an L2 round trip.
  if ins.opcode == "EXIT" && ins.guard.isNone then
    let drained := if s.lastMem > t then s.lastMem
      else if !s.held.isEmpty || !s.mioHeld.isEmpty || !mem.performed si i then
        max (t + 1) ((mem.nextSm si).getD (t + 1)) else t
    if drained > wait then wait := drained; why := .fence
  if let some tm := timings[pc]?.join then
    let free := sm.pipes[q * Pipe.count + tm.pipe.index]!.free
    if free > wait then wait := free; why := .pipe
    -- A full queue (shared memory's MIO queue, the global and local accesses' LG queue; a generic
    -- access either) frees when the memory system next dispatches.
    let full := match ins.opcode with
      | "LD" | "ST" | "ATOM" | "RED" => !mem.accepts si q 0 || !mem.accepts si q 1
      | op => !mem.accepts si q (if op.endsWith "S" || op.startsWith "LDS" || op.startsWith "STS" ||
          op == "SYNCS" then 0 else 1)
    if tm.pipe == .lsu && full then
      let next := max (t + 1) ((mem.nextSm si).getD (t + 1))
      if next > wait then wait := next; why := .mio
  if sm.rfRead[q]!.free > wait then wait := sm.rfRead[q]!.free; why := .regRead
  -- A cycle the sub-partition's tensor core takes: a warp ready in it waits for the next.
  if wait ≤ t && lostCycle p au si q t then return (false, t + 1, .dispatch)
  return (wait ≤ t, wait, why)

/-- The regular-register sources of an instruction by operand position (a, b, c): the register
operands after the destination. -/
def regSources (i : Instr) : Array Nat :=
  let regs := i.operands.filterMap fun
    | .reg ⟨.r, n⟩ _ => some n
    | _ => none
  let srcs := match i.operands[0]? with
    | some (.reg ⟨.r, _⟩ _) => regs.extract 1 regs.size
    | _ => regs
  srcs.extract 0 3

/-- Cycles a fixed-latency instruction holds the register file's read stage: the most reads any
bank must serve, over its read ports (Huerta et al. 2025 §5.3: a conflict costs a bubble). Sources
found in the reuse cache are not read, and a register named twice is read once. -/
def readCycles (p : Params) (srcs : Array Nat) (hit : Nat → Bool) : Nat := Id.run do
  let banks := max p.regFile.banks.value 1
  let mut per := Array.replicate banks 0
  let mut seen : Array Nat := #[]
  for i in [0:srcs.size] do
    let r := srcs[i]!
    if r != 255 && !hit i && !seen.contains r then
      seen := seen.push r
      per := per.modify (r % banks) (· + 1)
  let ports := max p.regFile.readPortsPerBank.value 1
  return max 1 (per.foldl (fun m c => max m ((c + ports - 1) / ports)) 0)

/-- The candidate the policy takes when the greedy warp is not eligible. -/
private def byAge (p : Params) (cands : Array Nat) (sm : Sm) : Nat :=
  let older (a b : Nat) : Bool := sm.slots[a]!.age < sm.slots[b]!.age
  -- Issued longer ago, or as long ago and younger.
  let staler (a b : Nat) : Bool :=
    let (x, y) := (sm.slots[a]!, sm.slots[b]!)
    x.issuedAt < y.issuedAt || (x.issuedAt == y.issuedAt && y.age < x.age)
  cands.foldl (fun a i => match p.issuePolicy.value with
    | .greedyThenOldest => if older i a then i else a
    | .greedyThenYoungest => if older a i then i else a
    | .leastRecent | .greedyThenLeastRecent => if staler i a then i else a) cands[0]!

/-- Opcodes that transfer control. -/
private def transfers : List String := ["BRA", "BRX", "JMP", "JMX", "CALL", "RET"]



/-- What every SM of a launch reads and none changes. -/
private structure Kit where
  p : Params
  k : Kernel
  l : Launch
  ops : Array NV.SASS.Op
  fps : Array NV.SASS.Footprint
  timings : Array (Option OpTiming)
  sources : Array (Array Nat)
  /-- Per instruction, the constant-cache lines its immediate-offset constant operands read. -/
  constRefs : Array (Array (Nat × Nat))
  /-- Per instruction, a constant operand a uniform register indexes: its bank, the register and
  the offset (`ULDC c[0x0][UR4+0x210]`); its line is known from the register at issue. -/
  constIndexed : Array (Option (Nat × Nat × Int))
  constLine : Nat
  constCapacity : Nat
  lineBytes : Nat
  prefetch : Nat
  codeLines : Nat
  smsps : Nat
  nSms : Nat
  /-- For placing CTAs: constant bank 0, threads and warps per CTA, the cluster shape. -/
  const0 : Store
  threads : Nat
  nWarps : Nat
  cluster : Nat × Nat × Nat
  /-- The parameter block's address in device memory (`Env.paramAddr`). -/
  paramAddr : UInt64 := 0
  /-- What the instruction caches' uses are recorded against: the machine's clock at the launch's
  start (`Machine.clock`), so lines a later launch uses count as newer than an earlier launch's. -/
  codeEpoch : Nat := 0
  /-- A gang launch's other parts (`Launch.peers`): each one's constant bank 0 and parameter block address. -/
  peers : Array (Store × UInt64) := #[]

/-- The launch's changing state. -/
private structure St where
  sms : Array Sm
  mem : MemSys
  memWbs : Std.HashMap Nat MemWb
  wbs : Heap Wb
  printfOut : Array PrintfRecord
  asyncU : AsyncUnit.State
  outs : Array AsyncUnit.Out
  doneCtas : Nat
  c : Counters
  t : Nat
  hazards : Array String
  /-- Each cluster's barrier phase as the quantum began (the master completes phases between
  quanta), and the arrivals (`1`) and exits of this quantum: cluster, cycle (`0` an exit, `-1` the exit
  of a warp that arrived in the phase still open, its arrival taken back: an exited warp counts as
  arrived once). -/
  phases : Array Nat
  clusterLog : Array (Nat × Nat × Int) := #[]
  /-- With a focus SM: the CTAs reserved for it this quantum, each started as soon as one of its
  CTAs completes (the dispatcher fills a freed slot; `ctaDispatchCycles`' replacement cost). -/
  reserved : Array Nat := #[]
  /-- With a focus SM: the CTAs it placed this quantum (SM, CTA slot, cluster, rank, shared
  bytes), which the quantum's end registers with the memory system's L2 side. -/
  placed : Array (Nat × Nat × Nat × Nat × Nat) := #[]
  /-- Warp traces (`Launch.recordTrace`), by CTA and warp (`ctaLinear * warps + warp`), and the
  writebacks whose landing a trace has, by warp key and id: an MMA's lands early, before an MMA
  chained onto it, and not again when the engine applies it. -/
  traces : Std.HashMap Nat WarpTrace := {}
  landedIds : Std.HashSet (Nat × Nat) := {}
  /-- The functional mode over several workers: the global atomics its warps issued this quantum
  (warp slot, CTA slot, request), for the master. -/
  atoms : Array (Nat × Nat × Req) := #[]
  /-- CTAs that finished this quantum (SM, CTA slot), for the master's directory. -/
  exited : Array (Nat × Nat) := #[]
  /-- With `Launch.tsim`: per warp key, its CTA and warp index, its issues and their records. -/
  tsimEvs : Std.HashMap Nat (Nat × Nat × Nat × ByteArray) := {}
  deriving Inhabited

/-- Place CTA `id` on SM `si`, its warps ready at `start`: the SM and the memory system after. A
warp's age (the scheduler's oldest/youngest order) is its CTA's id and warp index. -/
private def placeCta (kit : Kit) (sm : Sm) (mem : MemSys) (si id start : Nat)
    (traces : Std.HashMap Nat WarpTrace) : Sm × MemSys × Std.HashMap Nat WarpTrace := Id.run do
  let ⟨_, k, l, _, _, _, _, _, _, _, _, _, _, _, smsps, _, const0, threads, nWarps, (cx, cy, cz), paramAddr, _,
    peers⟩ := kit
  let (gx, gy, gz) := l.grid
  -- A gang launch's part (`Launch.peers`): its CTA index within the part, its constants and parameters.
  let part := id / (gx * gy * gz)
  let (const0, paramAddr) := if part == 0 then (const0, paramAddr) else peers[part - 1]!
  let local_ := id % (gx * gy * gz)
  let ctaid := (local_ % gx, (local_ / gx) % gy, local_ / (gx * gy))
  let (x, y, z) := ctaid
  let rank := x % cx + cx * (y % cy + cy * (z % cz))
  let cluster := x / cx + (gx / cx) * (y / cy + (gy / cy) * (z / cz))
  let mut sm := sm
  let mut mem := mem
  let mut traces := traces
  let ci := sm.ctas.size
  let mut ws := #[]
  for wi in [0:nWarps] do
    let lanes := min 32 (threads - wi * 32)
    -- The warp's slot and sub-partition: the SM's k-th CTA takes the slots after the k before it,
    -- rotated within each row of sub-partitions by k when its warps fill whole rows
    -- (`FrontEndParams.rotateCtaWarps`).
    let base := sm.placed * nWarps
    let slot := if kit.p.frontEnd.rotateCtaWarps.value && nWarps % smsps == 0 then
        base + wi / smsps * smsps + (wi + sm.placed) % smsps
      else if kit.p.frontEnd.rotateCtaWarps.value then base + wi
      else wi
    let q := slot % smsps
    let env : Env := { ctx := { ntid := l.block, nctaid := l.grid, ctaid, warp := wi,
                                threads, smid := si, clusterRank := rank,
                                clusterSize := l.clusterShape.1 * l.clusterShape.2.1 * l.clusterShape.2.2,
                                warpSlot := slot % kit.p.maxWarpsPerSM.value,
                                smemSize := k.sharedReserved + k.sharedBytes + l.dynShared }, const0,
                       textures := l.textures, paramAddr }
    ws := ws.push sm.slots.size
    sm := { sm with bySmsp := sm.bySmsp.modify q (·.push sm.slots.size) }
    mem := mem.addWarp si ci sm.slots.size k.localBytes
    let w0 := Warp.init (max k.regs k.regFile) lanes
    if l.recordTrace then
      traces := traces.insert (id * nWarps + wi) { cta := id, warp := wi, env, init := w0 }
    sm := { sm with slots := sm.slots.push { w := w0, env, cta := ci,
                                             smsp := q, age := id * nWarps + wi, readyAt := start } }
  mem := mem.addCta si ci cluster rank (k.sharedReserved + k.sharedBytes + l.dynShared)
    (reservedInit kit.p k (cx * cy * cz) rank) k.sharedReserved
  sm := { sm with ctas := sm.ctas.push { warps := ws, live := nWarps, id, placedAt := start },
                  resident := sm.resident + 1, placed := sm.placed + 1, next := min sm.next start,
                  activeSince := if sm.resident == 0 then start else sm.activeSince }
  return (sm, mem, traces)

/-- One step of the launch: to the next cycle at which anything can happen, and everything that
happens then. With `focus`, the step is SM `focus`'s alone (phase A of a quantum: its warps, its
side of the memory system, its async unit), and nothing at or after `stop` happens; whether it
stepped. Without, every SM steps and the memory system runs its quanta itself. -/
private def pass (kit : Kit) (focus : Nat) (stop : Nat) (st : St) :
    Except String (St × Bool) := Id.run do
  let ⟨p, k, l, ops, fps, timings, sources, constRefs, constIndexed, constLine, constCapacity, lineBytes, prefetch,
    codeLines, smsps, _, _, _, nWarps, _, _, epoch, _⟩ := kit
  let banks := max 1 p.regFile.banks.value
  let slots := max 1 (p.regFile.reuseEntriesPerBank.value * p.regFile.reuseSlotsPerEntry.value)
  let clusterOf (c : Ctx) : Nat := clusterOfDims c l.clusterShape
  let mut sms := st.sms
  let mut mem := st.mem
  let mut memWbs := st.memWbs
  let mut wbs := st.wbs
  let mut printfOut := st.printfOut
  let mut asyncU := st.asyncU
  let mut outs := st.outs
  let mut doneCtas := st.doneCtas
  let mut c := st.c
  let mut t := st.t
  let mut hazards := st.hazards
  let phases := st.phases
  let mut clusterLog := st.clusterLog
  let mut reserved := st.reserved
  let mut placed := st.placed
  let mut traces := st.traces
  let mut landedIds := st.landedIds
  let mut atoms := st.atoms
  let mut finished := st.exited
  let mut tsimEvs := st.tsimEvs
  let tkey (c : Ctx) : Nat := ctaLinear c * nWarps + c.warp
  -- The next cycle at which anything can happen.
  let mut tn : Option Nat := wbs.minKey?
  if let some x := mem.nextSm focus then tn := some (match tn with | some y => min x y | none => x)
  if !outs.isEmpty then tn := some t
  if sms[focus]!.resident > 0 then
    let n := sms[focus]!.next
    tn := some (match tn with | some x => min x n | none => n)
  -- The state is rebuilt whole, never from `st`, here and at the end: a field read back from `st`
  -- would keep `st` and so every field alive through the step, and each change to the SM's record
  -- or its memory side would copy them, with everything kept of the launch.
  let unchanged : St :=
    { phases, sms := sms, mem := mem, memWbs := memWbs, wbs := wbs, printfOut := printfOut, asyncU := asyncU, outs := outs, doneCtas := doneCtas, c := c, t := t, hazards := hazards, clusterLog := clusterLog, reserved := reserved, placed := placed, traces := traces, landedIds := landedIds, atoms := atoms, exited := finished, tsimEvs := tsimEvs }
  let some tNext := tn | return .ok (unchanged, false)
  if tNext ≥ stop then return .ok (unchanged, false)
  if tNext ≥ t + never then
    return .error s!"deadlock at cycle {t}: no warp can issue and nothing is in flight"
  t := max t tNext
  -- Writebacks due.
  for _ in [0:wbs.size] do
    match wbs.minKey? with
    | some at_ => if at_ > t then break
    | none => break
    let h0 := wbs
    wbs := {}
    if h0.isEmpty then break
    let d := h0.min!
    wbs := h0.dropMin
    let (sm0, sms0) := takeAt sms d.sm default
    sms := sms0
    let mut sm := sm0
    let (s0, sm0) := sm.takeSlot d.slot
    sm := sm0
    let s := s0
    match d.ev with
    | .late env m pc at_ land =>
      match (ops[pc]!).run env s.w m with
      | .reg _ wb =>
        wbs := wbs.push at_ { sm := d.sm, slot := d.slot, ev := .wb wb (some pc) (some land) }
        sm := { sm with slots := sm.slots.set! d.slot s }
      | _ => return .error s!"cycle {t}: a late-reading instruction at {pc} changed its effect"
    | .wb f pc land =>
      let (w, s) := takeField s (·.w) (fun x => { x with w := default })
      let (pw, s) := takeField s (·.pw) (fun x => { x with pw := Pending.hole })
      let pw := match pc with | some pc => pw.remove fps[pc]!.writes | none => pw
      let w := f w
      if l.recordTrace then
        if let (some pc, some id) := (pc, land) then
          if !landedIds.contains (tkey s.env.ctx, id) then
            let ev : TraceEv := .land id (landed fps[pc]!.writes w)
            traces := traces.modify (tkey s.env.ctx) fun wt => { wt with evs := wt.evs.push ev }
            landedIds := landedIds.insert (tkey s.env.ctx, id)
      sm := { sm with slots := sm.slots.set! d.slot { s with w, pw }.settle }
    | .mem .. | .fence .. =>
      -- Behind a held request, or reading what an earlier load has yet to write: held.
      if !s.held.isEmpty || readsBehindLoad s d.ev then
        sm := { sm with slots := sm.slots.set! d.slot { s with held := s.held.push d.ev } }
      else
        let (s, m', mw', c') := toMemory fps t d.sm d.slot s d.ev mem memWbs c
        mem := m'; memWbs := mw'; c := c'
        sm := { sm with slots := sm.slots.set! d.slot s.settle }
        -- Its read counter released now (`readsDone`): the SM looks at its warps again now.
        if (match d.ev with | .mem _ _ _ _ _ rbar .. => rbar.isSome | _ => false) then
          sm := { sm with next := min sm.next t }
    | .commit g bar onRead =>
      let (u, released, done) := AsyncUnit.commit asyncU t d.sm d.slot g bar onRead
      asyncU := u
      mem := mem.raceAgentsDone d.sm d.slot done
      if let some b := bar then
        if let some r := released then outs := outs.push (.release d.sm d.slot b (max t r))
      sm := { sm with slots := sm.slots.set! d.slot s }
    | .async op wb pc tix land rbar =>
      -- Behind held requests it waits its turn in MIO order too.
      if !s.held.isEmpty then
        sm := { sm with slots := sm.slots.set! d.slot { s with held := s.held.push d.ev } }
      else
        match toAsync p fps t d.sm d.slot s op wb pc (if l.recordTrace then some (tix, land) else none) asyncU mem rbar with
        | .error e => return .error e
        | .ok (s, u, m', o') =>
          asyncU := u; mem := m'; outs := outs ++ o'
          sm := { sm with slots := sm.slots.set! d.slot s }
          if rbar.isSome then sm := { sm with next := min sm.next t }
    sms := sms.set! d.sm sm
  -- Memory deliveries due: responses written, write counters released, fences passed.
  let m0 := mem
  mem := default
  match m0.advanceSm focus t with
  | .error e => return .error s!"cycle {t}: {e}"
  | .ok (m', ds) =>
    mem := m'
    -- The async units' deliveries first; the rest are the warps'.
    let ds ← match AsyncUnit.deliver p asyncU mem ds with
      | .error e => return .error s!"cycle {t}: async unit: {e}"
      | .ok (u, m', o, rest) => asyncU := u; mem := m'; outs := outs ++ o; pure rest
    for d in ds do
      let o := d.origin
      -- A code line from the L2: into the SM's caches, and the warps waiting to fetch look again.
      if let some line := sms[o.sm]!.codeReqs.get? d.id then
        let (sm0, sms0) := takeAt sms o.sm default
        sms := sms0
        let sm := sm0
        let (code, r) := refill sm.code line sm.code.size d.at_ epoch sm.codeShared
        let slots := sm.slots.map fun w =>
          if w.why == .fetch && w.readyAt ≥ pendingAt then { w with readyAt := r } else w
        sms := sms.set! o.sm { sm with code, slots, codeReady := sm.codeReady.insert line r,
                                       codeRefills := sm.codeRefills + (if sm.code.size ≥ 2 then 1 else 0),
                                       codeReqs := sm.codeReqs.erase d.id, next := min sm.next r }
        continue
      let (sm0, sms0) := takeAt sms o.sm default
      sms := sms0
      let mut sm := sm0
      let (s0, sm0) := sm.takeSlot o.slot
      sm := sm0
      let mut s := s0
      if d.fence then
        if s.fenceCopies.isEmpty then s := { s with atFence := false, readyAt := max s.readyAt d.at_ }
        else
          -- Past once its copies are done too: now, or when the last finishes (`Out.fenceDone`).
          let (u, past) := AsyncUnit.fenceWait asyncU o.sm o.slot s.fenceCopies d.at_
          asyncU := u
          s := { s with fenceCopies := #[] }
          if let some r := past then s := { s with atFence := false, readyAt := max s.readyAt r }
      else if let some mw := memWbs.get? d.id then
        memWbs := memWbs.erase d.id
        if s.atTryWait && (k.code[mw.pc]?.any fun i => i.opcode == "SYNCS" && i.hasMod "TRYWAIT") then
          s := { s with atTryWait := false, readyAt := max s.readyAt d.at_ }
        let (w, s0) := takeField s (·.w) (fun x => { x with w := default })
        let (pw, s0) := takeField s0 (·.pw) (fun x => { x with pw := Pending.hole })
        s := { s0 with w := mw.wb d.resp w, pw := pw.remove fps[mw.pc]!.writes,
                       inflight := s0.inflight.erase mw.load, sharedLoads := s0.sharedLoads.erase mw.load }
        -- Shuffles held behind shared loads land, in order, once those have: no earlier than
        -- this delivery, nor than their own latency; their counters release then.
        while !s.mioHeld.isEmpty && !(s.mioHeld[0]!.1.any s.inflight.contains) do
          let (_, due, ev, bar) := s.mioHeld[0]!
          s := { s with mioHeld := s.mioHeld.extract 1 s.mioHeld.size }
          let at_ := max due (d.at_ + 1)
          wbs := wbs.push at_ { sm := o.sm, slot := o.slot, ev }
          if let some b := bar then
            if let some i := s.sb[b.val]!.findIdx? (· ≥ pendingAt) then
              s := { s with sb := s.sb.modify b.val (·.set! i at_) }
            if s.readyAt ≥ pendingAt then s := { s with readyAt := at_ }
        -- Requests held behind the load go on, in order, as far as the next still waiting.
        while !s.held.isEmpty && !readsBehindLoad s s.held[0]! do
          let ev := s.held[0]!
          s := { s with held := s.held.extract 1 s.held.size }
          match ev with
          | .async op wb pc tix land rbar =>
            match toAsync p fps t o.sm o.slot s op wb pc (if l.recordTrace then some (tix, land) else none) asyncU mem rbar with
            | .error e => return .error e
            | .ok (s', u, m', o') => s := s'; asyncU := u; mem := m'; outs := outs ++ o'
          | _ =>
            let (s', m', mw', c') := toMemory fps t o.sm o.slot s ev mem memWbs c
            s := s'; mem := m'; memWbs := mw'; c := c'
        -- The trace: the request's reads, now known, and the landing.
        if l.recordTrace then
          let issue : TraceEv := .issue mw.pc (.mem (readBytes mw.req d.resp)) (some mw.land)
          let land : TraceEv := .land mw.land (landed fps[mw.pc]!.writes s.w)
          traces := traces.modify (tkey s.env.ctx) fun wt => { wt with evs := (wt.evs.set! mw.tix issue).push land }
        -- A writeback may complete a `printf` call: its record leaves the warp for the run's output.
        if !s.w.printf.isEmpty then
          for (format, args) in s.w.printf do
            let r : PrintfRecord := { cycle := d.at_, sm := o.sm, cta := ctaLinear s.env.ctx,
                                      warp := s.env.ctx.warp, format := format, args := args }
            printfOut := printfOut.push r
          s := { s with w := { s.w with printf := #[] } }
        if let some b := mw.bar then
          -- One of the counter's pending entries becomes this delivery's cycle; a readiness
          -- cached behind a pending entry is recomputed from it.
          let (sb0, s0) := takeField s (·.sb) (fun x => { x with sb := #[] })
          s := s0
          let mut sb := sb0
          if let some i := sb[b.val]!.findIdx? (· ≥ pendingAt) then
            sb := sb.modify b.val (·.set! i d.at_)
          s := { s with sb }
          if s.readyAt ≥ pendingAt then s := { s with readyAt := d.at_ }
      sm := { sm with slots := sm.slots.set! o.slot s.settle, next := min sm.next d.at_ }
      sms := sms.set! o.sm sm
      c := { c with cycles := max c.cycles (d.at_ + 1) }
  -- What the async units' progress asks of the warps: results to write, dependence counters
  -- to release, waits to recheck.
  for o in outs do
    match o with
    | .wb si slot at_ f pc land => wbs := wbs.push at_ { sm := si, slot, ev := .wb f (some pc) land }
    | .trace si slot tix pc land reads res =>
      let issue : TraceEv := .issue pc (.async reads res) (some land)
      traces := traces.modify (tkey sms[si]!.slots[slot]!.env.ctx) fun wt => { wt with evs := wt.evs.set! tix issue }
    | .earlyLand si slot ix pc land f =>
      let key := tkey sms[si]!.slots[slot]!.env.ctx
      let ev : TraceEv := .land land (landed fps[pc]!.writes (f sms[si]!.slots[slot]!.w))
      traces := traces.modify key fun wt => { wt with evs := wt.evs.set! ix ev }
      landedIds := landedIds.insert (key, land)
    | .release si slot b at_ =>
      let (sm0, sms0) := takeAt sms si default
      sms := sms0
      let mut sm := sm0
      let (s0, sm0) := sm.takeSlot slot
      sm := sm0
      let mut s := s0
      if let some i := s.sb[b.val]!.findIdx? (· ≥ pendingAt) then
        s := { s with sb := s.sb.modify b.val (·.set! i at_) }
      if s.readyAt ≥ pendingAt then s := { s with readyAt := at_ }
      sms := sms.set! si { sm with slots := sm.slots.set! slot s, next := min sm.next at_ }
    | .fenceDone si slot at_ =>
      let sm := sms[si]!
      let sm := { sm with slots := sm.slots.modify slot fun (w : Slot) =>
        { w with atFence := false, readyAt := max w.readyAt at_ } }
      sms := sms.set! si { sm with next := min sm.next at_ }
    | .wake si slot at_ =>
      let sm := sms[si]!
      let sm := if sm.slots[slot]!.readyAt ≥ pendingAt then
          { sm with slots := sm.slots.modify slot fun (w : Slot) => { w with readyAt := at_ } } else sm
      sms := sms.set! si { sm with next := min sm.next at_ }
  outs := #[]
  -- Issue on every SM that can.
  for si in #[focus] do
    if sms[si]!.resident == 0 || sms[si]!.next > t then continue
    let (sm0, sms0) := takeAt sms si default
    sms := sms0
    let mut sm := sm0
    let mut issued := false
    let mut wake : Nat := t + never
    for q in [0:smsps] do
      -- A scheduler that met an unserved constant miss holds before switching warps
      -- (`constMissSwitchCycles`).
      if sm.smspHold[q]! > t then
        wake := min wake sm.smspHold[q]!
        continue
      -- Eligible warps, and the earliest cycle an ineligible one may become eligible.
      let mut cands : Array Nat := #[]
      for i in sm.bySmsp[q]! do
        let s := sm.slots[i]!
        if s.atBar.isSome || s.atFence || s.atTryWait || s.atClusterWait || s.readyAt > t then
          if s.atBar.isNone && !s.atFence && !s.atTryWait && !s.atClusterWait then wake := min wake s.readyAt
          continue
        -- Instruction delivery: a warp entering a code line the nearest cache lacks waits for it.
        if let some (pc, _) := s.w.current then
          let line := (l.codeBase + (k.code[pc]?.map (·.pc)).getD 0) / lineBytes
          if s.codeLine != some line then
            -- The line, then the stream prefetcher's window after it (`codePrefetchLines`):
            -- each line neither held nearest nor in flight is requested now, from the farthest
            -- level holding it, or from the L2 like any line (contending with data there, from
            -- DRAM on a miss).
            for ahead in [0:prefetch + 1] do
              let l := line + ahead
              if l ≥ codeLines then break
              if sm.codeReady.contains l || (sm.code[0]?.map (·.lines.contains l)).getD true then
                continue
              match sm.code.findIdx? (·.lines.contains l) with
              | some j =>
                let levels := sm.code.size
                let (code, sm1) := takeField sm (·.code) ({ · with code := #[] })
                let (code, r) := refill code l j t epoch sm1.codeShared
                sm := { sm1 with code, codeReady := sm1.codeReady.insert l r,
                                 codeRefills := sm1.codeRefills + (if j + 1 == levels && j ≥ 1 then 1 else 0) }
              | none =>
                let (m', id) := mem.issueCode t { sm := si, smsp := q, cta := s.cta, slot := i } (l * lineBytes)
                mem := m'
                sm := { sm with codeReady := sm.codeReady.insert l pendingAt, codeReqs := sm.codeReqs.insert id l }
            let ready := (sm.codeReady[line]?).getD t
            if ready > t then
              wake := min wake ready
              sm := { sm with slots := sm.slots.modify i fun (w : Slot) =>
                { w with readyAt := ready, why := .fetch } }
              continue
            let (code, sm1) := takeField sm (·.code) ({ · with code := #[] })
            sm := { sm1 with code := code.modify 0 (·.touch line (epoch + t)),
                             codeReady := sm1.codeReady.erase line,
                             slots := sm1.slots.modify i fun (w : Slot) => { w with codeLine := some line } }
        -- Constant operands: an instruction reading a constant line the SM's constant cache lacks
        -- waits for it (`constMissCycles`; the cache holds `constCacheBytes`, LRU).
        if let some (pc, _) := s.w.current then
          let mut late := t
          let refs := constRefs[pc]! ++ (match constIndexed[pc]! with
            | some (b, r, off) => #[(b, ((s.w.getUR r).toNat + off).toNat / constLine)]
            | none => #[])
          for (bank, line) in refs do
            match sm.constReady[(bank, line)]? with
            | some r => late := max late r
            | none =>
              if sm.constLines.contains (bank, line) then
                sm := { sm with constLines := sm.constLines.insert (bank, line) t }
              else
                let r := t + (p.frontEnd.constMissCycles.value * sm.constShared + 999) / 1000
                sm := { sm with constReady := sm.constReady.insert (bank, line) r,
                                constMisses := sm.constMisses + 1,
                                smspHold := sm.smspHold.set! q (t + p.frontEnd.constMissSwitchCycles.value) }
                late := max late r
          if late > t then
            wake := min wake late
            sm := { sm with slots := sm.slots.modify i fun (w : Slot) =>
              { w with readyAt := late, why := .fetch } }
            continue
          -- Lines that arrived join the cache, evicting the least recently used beyond capacity.
          for (bank, line) in refs do
            if sm.constReady.contains (bank, line) then
              let mut lines := sm.constLines
              if lines.size ≥ constCapacity then
                -- The least recently used, the lowest line on a tie (whatever order the map holds them in).
                let victim := lines.fold (fun (b : Option ((Nat × Nat) × Nat)) key u => match b with
                  | some (bk, bu) =>
                    if u < bu || (u == bu && (key.1 < bk.1 || (key.1 == bk.1 && key.2 < bk.2))) then some (key, u) else b
                  | none => some (key, u)) none
                if let some (key, _) := victim then lines := lines.erase key
              sm := { sm with constLines := lines.insert (bank, line) t,
                              constReady := sm.constReady.erase (bank, line) }
        let s := sm.slots[i]!
        let (ok, at_, why) := readiness k timings fps mem asyncU si sm q i s t l.functional p
        if ok then cands := cands.push i
        else if at_ > t then
          wake := min wake at_
          -- No warp can become eligible before the cycle computed here (counter releases are
          -- fixed when set, ports only move later), so remember it and skip the warp until then.
          if at_ > s.readyAt then
            sm := { sm with slots := sm.slots.modify i fun (w : Slot) =>
              if why == .dispatch then { w with readyAt := at_, lost := w.lost + 1 } else { w with readyAt := at_, why } }
      if cands.isEmpty then continue
      -- A warp that waited for room in a full MIO queue is not the greedy choice when room frees:
      -- the slot goes by age, so a warp streaming stores does not take every slot from another
      -- warp of its sub-partition (wglds16 on the GH200: a wgmma loop beside an STS.128 stream).
      let pick := match sm.last[q]!, p.issuePolicy.value with
        | _, .leastRecent => byAge p cands sm
        | some i, _ => if cands.contains i && sm.slots[i]!.why != .mio then i else byAge p cands sm
        | none, _ => byAge p cands sm
      for i in cands do
        if i != pick then
          sm := { sm with slots := sm.slots.modify i fun (w : Slot) => { w with why := .notSelected } }
      let (s0, sm0) := sm.takeSlot pick
      sm := sm0
      let mut s := s0
      -- The cycles since the warp's last issue go to the reason that held it last.
      let held := s.why
      if let some li := s.lastIssue then
        if t > li + 1 then
          let lost := min s.lost (t - li - 1)
          c := { c with stalls := (c.stalls.modify held.index (· + (t - li - 1 - lost))).modify
                                    Stall.dispatch.index (· + lost) }
      s := { s with lastIssue := some t, why := .wait, lost := 0 }
      let some (pc, m) := s.w.current | return .error "an eligible warp with no live lane"
      let some ins := k.code[pc]? | return .error s!"pc {pc} outside the code"
      let some tm := timings[pc]?.join
        | return .error s!"{ins.opcode}{ins.mods.toList} at pc {ins.pc}: no timing class"
      -- An indexed constant load of the line the sub-partition's last one read does not hold its
      -- warp, its result there within the stall count ptxas encodes (an A100's loop of one at a
      -- fixed index, or chained through one 64-byte table, runs at the speed of the work beside
      -- it: uldc.cu); another line's does (`tm.holds`).
      let tm ← match constIndexed[pc]! with
        | some (b, r, off) =>
          let key := (b, ((s.w.getUR r).toNat + off).toNat / constLine)
          let same := sm.constIndexedLast[q]? == some key
          sm := { sm with constIndexedLast := sm.constIndexedLast.insert q key }
          pure (if same then { tm with holds := false, latency := max 1 ins.ctrl.stall } else tm)
        | none => pure tm
      let env := { s.env with clock := l.clockBase + t, timeNs := (l.clockBase + t) * 1000 / p.clockMHz.value }
      s := match l.dumpAt with
        | some at_ =>
          if ins.pc == at_ && ctaLinear s.env.ctx == 0 then
            let rows := (List.range (max k.regs k.regFile)).map fun r =>
              s!"R{r}: " ++ " ".intercalate ((List.range 32).map fun ln =>
                let v := s.w.getR r ln
                String.ofList (Nat.toDigits 16 v.toNat))
            dbgTrace (s!"dump cycle {t} warp {s.env.ctx.warp} pc {ins.pc} (registers before it)\n" ++ "\n".intercalate rows) fun _ => s
          else s
        | none => s
      s := if l.trace && l.traceSm.all (· == si) then
          dbgTrace (s!"issue cycle {t} SM {si} CTA {ctaLinear s.env.ctx} warp {s.env.ctx.warp} pc {ins.pc} " ++
            s!"{ins.opcode}{ins.mods.toList} after {repr held}") fun _ => s
        else s
      -- The race check counts a proxy fence as it issues: a `MEMBAR.ALL.CTA` precedes
      -- `FENCE.VIEW.ASYNC.S`, so the warp's earlier requests have reached memory by then.
      if l.races && ins.opcode == "FENCE" && ins.mods.contains "ASYNC" then mem := mem.raceProxyFence si pick
      -- `tools/tsim`'s extras of the issue, from the warp before it: an indexed constant operand's line, a
      -- `NANOSLEEP`'s nanoseconds (as the timed engine reads them).
      let tsimLine : Option Nat := if !l.tsim then none else
        (constIndexed[pc]!).map fun (_, r, off) => ((s.w.getUR r).toNat + off).toNat / constLine
      let tsimSleep : Option Nat := if !l.tsim || ins.opcode != "NANOSLEEP" then none else
        let lane := (List.range 32).find? (fun i => (s.w.live >>> i.toUInt32) &&& 1 == 1) |>.getD 0
        some (match ins.operands[0]? with
          | some (NV.SASS.Operand.imm v) => v.toNat
          | some (NV.SASS.Operand.reg ⟨.r, r⟩ _) => (s.w.getR r lane).toNat
          | _ => 0)
      let (w, s0) := takeField s (·.w) (fun x => { x with w := default })
      s := s0
      let on := guarded ins w m
      let ex := (ops[pc]!).run env w m
      -- A uniform-datapath operation (`UTMALDG`, `UBLKCP`, `UTCMMA`, …) issues once for the lanes at it. Two divergent
      -- groups of one warp reaching it before the warp converges again each issue it: ptxas makes that shape by
      -- turning a one-thread guard into a warp-uniform predicate where the warp is diverged, and the copy then goes
      -- out twice (a hang on an H100: the duplicate's bytes complete on a barrier no one expects them on). Refused.
      let uniformAsync := match ex with | .async .. => ins.opcode.startsWith "U" | _ => false
      -- Lanes that met again where no convergence barrier made them (the simulator ran one group up to where the
      -- other waited) are converged here alone: on the hardware the group that went ahead may run on, and each
      -- group then issues a uniform operation it reaches. Lanes exiting meanwhile are no meeting.
      if w.conv.isSome && s.lastDiverged && !s.lastSync && w.live == s.lastLive then s := { s with merged := true }
      if ins.opcode == "BSYNC" || ins.opcode == "WARPSYNC" then s := { s with merged := false }
      if s.merged && uniformAsync then
        return .error s!"{ins.opcode}{ins.mods.toList} at pc {ins.pc}: reached by warp {s.env.ctx.warp}'s lanes after they \
          met again at no convergence barrier: on the hardware each group may issue it, so twice; issue it from a \
          warp a convergence barrier (BSYNC, WARPSYNC) or a warp-uniform branch keeps together"
      s := { s with lastDiverged := w.conv.isNone, lastLive := w.live,
                    lastSync := ins.opcode == "BSYNC" || ins.opcode == "WARPSYNC" }
      if w.conv.isSome then
        if !s.uniformIssued.isEmpty then s := { s with uniformIssued := #[] }
      else if uniformAsync then
        match s.uniformIssued.findIdx? (·.1 == pc) with
        | some j =>
          let seen := s.uniformIssued[j]!.2
          if seen &&& m == 0 then
            return .error s!"{ins.opcode}{ins.mods.toList} at pc {ins.pc}: issued by two divergent groups of warp \
              {s.env.ctx.warp} (lanes {seen} and {m}) before it converged, so twice; issue it from a converged warp"
          s := { s with uniformIssued := s.uniformIssued.set! j (pc, seen ||| m) }
        | none => s := { s with uniformIssued := s.uniformIssued.push (pc, m) }
      -- `tools/tsim`'s record of the issue (`NV.Core.Tsim`): what the effect asks, from the warp as it is now.
      let asked : Option Tsim.Asked := if !l.tsim then none else some <| match ex with
        | .next _ => .next | .reg .. => .reg | .mem req w' _ => .mem (req w') | .sync op _ => .sync op
        | .collect (.barRed id cnt _) .. => .barRed id cnt | .collect .. => .next | .async op w' _ => .async (op w')
        | .exit | .fault _ => .exit
      let mut tryWaitTrue := false
      -- The functional mode: results, requests and asynchronous operations complete now.
      let mut ex := ex
      let mut atomWb : Option (Resp → Warp → Warp) := none
      if l.functional then
        let perform (r : Req) : StateT MemSys (Except String) Resp := fun m =>
          (m.performNow si s.cta pick r).map fun (m', resp) =>
            -- With the trace, each mbarrier operation and the word it found.
            if l.trace && (match r.op with | .mbar _ => true | _ => false) then
              dbgTrace (s!"mbar cycle {t} SM {si} CTA {ctaLinear s.env.ctx} warp {s.env.ctx.warp} pc {ins.pc} " ++
                s!"{repr r.op} {repr r.space} at {(r.addrs.filterMap id).toList.take 2} found " ++
                s!"{(resp.toList.take 2).map fun (x : UInt32) => String.ofList (Nat.toDigits 16 x.toNat)}")
                fun _ => (resp, m')
            else (resp, m')
        -- Each branch drops the effect (`ex := .exit`) before it writes the warp back: the effect holds the
        -- issued warp, and a memory effect's request the warp before it, both sharing its registers, so
        -- a writeback while it is live copies the whole register file (every instruction's).
        match ex with
        | .reg w wb => ex := .exit; ex := .next (wb w)
        | .mem req w wb =>
          let r := req w
          ex := .exit
          -- Over several workers, a global atomic that returns a value is the master's to perform,
          -- at the quantum's end, in SM order; the warp waits for its answer.
          if mem.logGlobal && r.space == .global && (match r.op with | .atom .. => true | _ => false) then
            -- A generic atomic's lanes into the CTA's shared memory (`Req.sharedPart`) are this worker's, performed
            -- now on its shared memory; only the global lanes wait for the master, their answers merged in after.
            if r.sharedPart.isEmpty then
              atoms := atoms.push (pick, s.cta, r)
              atomWb := some wb
            else
              let m0 := mem
              mem := default
              match (perform { r with space := .shared, addrs := r.sharedPart, sharedPart := #[] }).run m0 with
              | .ok (respS, m') =>
                mem := m'
                atoms := atoms.push (pick, s.cta, { r with sharedPart := #[] })
                let n := words r.bytes
                let part := r.sharedPart
                atomWb := some fun respG w' => wb ((List.range part.size).foldl (fun out l =>
                  if (part[l]?.join).isSome && r.op.returns then
                    (List.range n).foldl (fun o j => o.set! (l * n + j) (respS[l * n + j]?.getD 0)) out
                  else out) respG) w'
              | .error e => return .error s!"{ins.opcode} at pc {ins.pc}: {e}"
            ex := .next w
          else
            -- The memory system taken out while the request performs, so its stores are written in place
            -- (held here as well, a store's every first write to a page copied the page and its table).
            let m0 := mem
            mem := default
            match (perform r).run m0 with
            | .ok (resp, m') =>
              mem := m'
              -- A barrier phase test's answer (a try_wait's or test_wait's, `SASS.phaseChk`): its first lane's barrier
              -- past the phase its lanes wait past.
              if ins.opcode == "SYNCS" && ins.hasMod "PHASECHK" then
                if let some want := (r.hint.ops.find? (·.startsWith "want")).bind fun o => (o.drop 4).toNat? then
                  if let some l := (List.range 32).find? (fun l => (r.addrs[l]?).join.isSome) then
                    tryWaitTrue := ((resp[2 * l + 1]?.getD 0) >>> 31).toNat != want
              ex := .next (wb resp w)
            | .error e => return .error s!"{ins.opcode} at pc {ins.pc}: {e}"
        | .async op w wb =>
          let run := (op w).run perform
          ex := .exit
          let m0 := mem
          mem := default
          match run.run m0 with
          | .ok (resp, m') =>
            mem := m'
            ex := .next (wb resp w)
          | .error e => return .error s!"{ins.opcode} at pc {ins.pc}: {e}"
        | .sync (.fence ..) w | .sync (.proxyFence _) w | .sync .aliasFence w
        | .sync (.asyncCommit _) w => ex := .next w
        | _ => pure ()
      if let some a := asked then
        let key := tkey s.env.ctx
        -- Taken out of the map before it grows, so the warp's bytes are appended in place, not copied each issue.
        let entry := tsimEvs.get? key
        tsimEvs := tsimEvs.erase key
        let (cta, wi, count, evs) := entry.getD (ctaLinear s.env.ctx, s.env.ctx.warp, 0, ByteArray.empty)
        -- A tensor copy's map, as memory holds it now (`AsyncUnit.startOne` reads a cached one alike).
        let desc : Option (Array UInt32) := match a with
          | .async (.tensor tc) =>
            let addr := (tc.desc.addrs[0]?.join).getD 0
            let gm := mem.global
            if gm.contains addr 128 then
              some ((Array.range 32).map fun w => gm.readWord (addr.toNat - gm.base.toNat + 4 * w))
            else none
          | _ => none
        tsimEvs := tsimEvs.insert key (cta, wi, count + 1,
          Tsim.event evs pc m.toNat on.toNat a tryWaitTrue tsimLine tsimSleep desc)
      let isMem := match ex with | .mem .. => true | _ => false
      let viaMio := match ex with | .mem .. | .async .. => true | _ => false
      -- Asynchronous MMAs chain on their accumulators in the tensor unit, in issue order: one
      -- may read or write what an earlier one has pending (wgmma's accumulate).
      let chained (l : NV.SASS.Loc) : Bool :=
        (match ex with | .async .. => true | _ => false) && s.pw.isMma l
      -- The hazard check: what the instruction touches against what is pending.
      let fp := fps[pc]!
      -- A memory instruction may overwrite what an earlier one has yet to read: the warp's
      -- memory instructions pass the MIO queue in order, so the earlier reads first.
      -- A later write to a register with a write pending is safe when it lands after it.
      -- A shuffle behind the warp's shared loads still in flight lands after them (`mioHeld`).
      let shfl := ins.opcode == "SHFL" && tm.lateRead == 0
      let behindShared : Array Nat :=
        if shfl then s.sharedLoads.toArray.filter s.inflight.contains else #[]
      -- A shuffle also leaves the MIO after the warp's earlier requests: its result lands after
      -- they read their sources (`lastMem`), so it may overwrite one a store has yet to read.
      let shflLands := if shfl then max (t + tm.latency) (s.lastMem + 1) else t + tm.latency
      let lands := match ex with
        | .reg .. => if behindShared.isEmpty then shflLands else pendingAt
        | _ => pendingAt
      -- Pending entries are per lane: an instruction conflicts only on lanes it runs.
      -- Two writes landing in one cycle land in issue order (an LEA's result overwritten one cycle
      -- later by an IMAD, whose latency is one less, as compiled sm_100 code does).
      let waw (l : NV.SASS.Loc) : Bool :=
        s.pw.hasFor on l && lands < s.pw.landing l pendingAt && !chained l
      -- A late-reading instruction reads after its pending writebacks land by then; a request
      -- reading its vector registers when its read counter releases reads them after the
      -- warp's earlier loads have written them (`readsBehindLoad`).
      let behindLoad (l : NV.SASS.Loc) : Bool :=
        isMem && ins.ctrl.rbar.isSome && (match l with | .r _ => true | _ => false) &&
          (s.loadOf.get? l.index).any s.inflight.contains
      let raw (l : NV.SASS.Loc) : Bool :=
        s.pw.hasFor on l && !chained l && !behindLoad l &&
          !(tm.lateRead > 0 && s.pw.landing l pendingAt ≤ t + tm.lateRead)
      -- A guard reads its predicate later in the pipeline than a data operand does: on parts
      -- that measure it, a predicate can guard only `guardLatency` after its producer issued.
      let guardLoc : Option NV.SASS.Loc := ins.guard.map fun (g, _) =>
        if g.file == .up then .up g.idx else .p g.idx
      let guardEarly := match guardLoc with
        | some gl => (s.guardAt.get? gl).any (· > t)
        | none => false
      let clash := ((fp.reads ++ fp.sets).find? raw).map (·, "writeback") <|>
        (fp.writes.find? waw).map (·, "writeback") <|>
        (if viaMio || shfl then none else ((fp.writes ++ fp.sets).find? (s.pr.hasFor on)).map (·, "source read")) <|>
        (if guardEarly then guardLoc.map (·, "guard latency") else none)
      -- Functionally nothing is pending: timing hazards do not apply.
      if let some (loc, what) := if l.functional then none else clash then
        c := { c with hazards := c.hazards + 1 }
        if hazards.size < 8 then
          let src := if what == "source read" then s.pr else s.pw
          let by_ := match k.code[src.by_[loc.index]!]? with
            | some i => s!"{i.opcode}{i.mods.toList} at {i.pc}"
            | none => "?"
          hazards := hazards.push s!"cycle {t}, SM {si}, CTA {ctaLinear s.env.ctx}, warp {s.env.ctx.warp}: {ins.opcode}{ins.mods.toList} at {ins.pc} uses {repr loc} while its {what} by {by_} is pending"
      s := { s with pw := s.pw.landsBy fp.writes lands pc, pr := s.pr.markBy fp.reads pc }
      if tm.guardLatency > 0 then
        for l in fp.writes do
          match l with
          | .p _ | .up _ => s := { s with guardAt := s.guardAt.insert l (t + tm.guardLatency) }
          | _ => pure ()
      -- The trace: this issue, and the id a writeback it leaves pending takes. A request's reads
      -- and a reduction's answer are filled in when they arrive.
      let land := s.nextLand
      let tix := if l.recordTrace then ((traces.get? (tkey s.env.ctx)).map (·.evs.size)).getD 0 else 0
      if l.recordTrace then
        let pends := match ex with | .reg .. | .mem .. | .collect .. | .async .. => true | _ => false
        let choice : Choice := match ex with
          | .mem .. => .mem #[]
          | .sync (.bar id _ _) _ => .sync (sm.ctas[s.cta]!.gen[id]!)
          | .sync .clusterArrive _ => .sync phases[clusterOf s.env.ctx]!
          | .sync .clusterWait _ => .sync s.clusterPhase
          | .sync .. => .sync 0
          | .collect (.barRed id _ _) _ _ _ _ => .collect (sm.ctas[s.cta]!.gen[id]!) (.ok #[])
          | .async .. => .async #[] (.ok #[])
          | _ => .none
        let issue : TraceEv := .issue pc choice (if pends then some land else none)
        traces := traces.modify (tkey s.env.ctx) fun wt => { wt with evs := wt.evs.push issue }
        if pends then s := { s with nextLand := land + 1 }
      let mut commitBar : Option (Fin 6 × Nat) := none
      -- A memory or asynchronous request whose vector sources are read when its read counter releases, behind the
      -- warp's earlier requests (`lastMem`): the cycle it reads them, which the counter does not release before.
      -- A memory or asynchronous request that reads its vector sources when it reaches the memory system or the async
      -- units (behind the warp's earlier requests, and behind loads still to write them): its read counter releases
      -- then (`readsDone`), not at issue.
      let mut readsLater := false
      match ex with
      | .next w => s := { s with w }
      | .reg w wb =>
        if !behindShared.isEmpty then
          let held := (behindShared, t + tm.latency, Ev.wb wb (some pc) (some land), ins.ctrl.wbar)
          s := { s with mioHeld := s.mioHeld.push held }
        else if tm.lateRead == 0 then
          wbs := wbs.push shflLands { sm := si, slot := pick, ev := .wb wb (some pc) (some land) }
        else
          -- Sources read `lateRead` after issue: the instruction's result is computed then, from
          -- the warp as it is then, and written at its latency.
          wbs := wbs.push (t + tm.lateRead)
            { sm := si, slot := pick, ev := .late env m pc (t + tm.latency) land }
        s := { s with w, pw := s.pw.add fp.writes on }
      | .mem req w wb =>
        -- The request takes its MIO slot now and reaches the memory system no earlier than the
        -- warp's previous request, in issue order. With a read counter it reads its sources when
        -- that releases; without one it reads them now.
        let rr := if tm.readRelease == 0 then p.readRelease.value else tm.readRelease
        let at_ := max (t + rr) s.lastMem
        mem := mem.reserve si q s.cta (Memory.SmMem.queueOf (req w).space)
        -- The earlier loads still to write what it reads; then its own number, if it loads.
        let after := (vectorRegs fp.reads).filterMap fun l =>
          (s.loadOf.get? l.index).filter s.inflight.contains
        let load := if fp.writes.isEmpty then 0 else s.loads
        if load != 0 then
          s := { s with loads := load + 1, inflight := s.inflight.insert load,
                        loadOf := fp.writes.foldl (fun h l => h.insert l.index load) s.loadOf }
          if ins.opcode == "LDS" || ins.opcode == "LDSM" then
            s := { s with sharedLoads := s.sharedLoads.insert load }
        if ins.ctrl.rbar.isSome then
          -- The read counter covers the vector registers; uniform registers and predicates are
          -- read now.
          let (ur, up, pr) := (w.ur, w.up, w.p)
          let req' (x : Warp) : Req := req { x with ur, up, p := pr }
          wbs := wbs.push at_ { sm := si, slot := pick, ev := .mem req' wb ins.ctrl.wbar t pc ins.ctrl.rbar tix land load after }
          readsLater := true
          s := { s with w, lastMem := at_, pr := s.pr.add (vectorRegs fp.reads) on,
                        pw := s.pw.add fp.writes on }
        else
          let r := req w
          wbs := wbs.push at_ { sm := si, slot := pick, ev := .mem (fun _ => r) wb ins.ctrl.wbar t pc none tix land load after }
          s := { s with w, lastMem := at_, pw := s.pw.add fp.writes on }
        if (req w).space == .global && !s.accessed then s := { s with accessed := true, firstAccessUnfenced := true }
        if ins.opcode == "SYNCS" && ins.hasMod "TRYWAIT" then s := { s with atTryWait := true, why := .longScoreboard }
      | .sync (.bar id cnt arrive) w =>
        let ct := sm.ctas[s.cta]!
        let expected := match cnt with | some n => cdiv n 32 | none => 0
        -- Arrivals are counted one per `barrierArrivalCycles` per SM (`facts-h200.md`).
        -- An arrival counts at the end of its slot of the SM's barrier unit; a `BAR.ARV`'s
        -- reaches the unit `sync.barArriveCycles` later than a `BAR.SYNC`'s.
        let reach := t + if arrive then p.sync.barArriveCycles.value else 0
        let (slot, port) := sm.barPort.reserve reach p.barrierArrivalCycles.value
        let counted := slot + p.barrierArrivalCycles.value
        sm := { sm with barPort := port }
        let ct := { ct with arrived := ct.arrived.set! id (ct.arrived[id]! + 1),
                            expected := ct.expected.set! id expected,
                            lastArrival := ct.lastArrival.set! id counted }
        sm := { sm with ctas := sm.ctas.set! s.cta ct }
        mem := mem.barArrive si s.cta id pick
        s := { s with w, atBar := if arrive then none else some id, why := if arrive then .wait else .barrier }
      -- A fence holds the warp until the memory system delivers it, behind the warp's earlier
      -- requests, and then for the fence's own cost (`SyncParams.fenceCycles`, by SASS form; a
      -- form not listed costs nothing more). No proxy but the generic one reaches memory yet, so
      -- a proxy fence orders the same requests.
      | .sync (.fence ..) w | .sync (.proxyFence _) w | .sync .aliasFence w =>
        let form := ".".intercalate (ins.opcode :: ins.mods.toList)
        let own := ((p.sync.fenceCycles.value.find? (·.1 == form)).map (·.2)).getD 0
        let drain := (p.sync.fenceDrainCycles.value.find? (·.1 == form)).map (·.2)
        let after := (p.sync.fenceAfterAccessCycles.value.find? (·.1 == form)).map (·.2)
        let floor := if s.firstAccessUnfenced then after.getD 0 else 0
        wbs := wbs.push (max t s.lastMem) { sm := si, slot := pick, ev := .fence own drain floor (gpuFence form) }
        -- A GPU- or system-scope fence (`fence.acq_rel.cluster` and the release of a cluster-scope
        -- arrive compile to `MEMBAR.ALL.GPU`) also waits for its CTA's bulk copies in flight
        -- (tchand.cu on the B200: a release.cluster arrive's round trip 801 cycles, 3273 with
        -- another warp's four 32 KB copies from L2 in flight, the relaxed arrive's 382 and 311).
        let copies := if l.functional || !gpuFence form then #[]
          else AsyncUnit.pendingCopies asyncU si s.cta
        s := { s with fenceCopies := copies }
        s := { s with w, atFence := true, why := .fence,
                      firstAccessUnfenced := s.firstAccessUnfenced && after.isNone }
      -- A commit's group releases the instruction's dependence counter when it completes.
      -- An async instruction issued before the commit may not have reached the async units yet
      -- (it reads its sources at its read release): the commit follows it there.
      -- On its read counter alone, the counter is released once the group's operations have read
      -- their sources, their data sent on (`UTMACMDFLUSH`).
      | .sync (.asyncCommit g) w =>
        let bar := ins.ctrl.wbar <|> ins.ctrl.rbar
        let onRead := ins.ctrl.wbar.isNone && ins.ctrl.rbar.isSome
        if s.lastMem > t then
          wbs := wbs.push s.lastMem { sm := si, slot := pick, ev := .commit g bar onRead }
          if let some b := bar then commitBar := some (b, pendingAt)
        else
          let (u, released, done) := AsyncUnit.commit asyncU t si pick g bar onRead
          asyncU := u
          mem := mem.raceAgentsDone si pick done
          if let some b := bar then commitBar := some (b, match released with | some r => max (t + 1) r | none => pendingAt)
        s := { s with w }
      -- SASS waits on async groups through dependence counters and `readiness`.
      | .sync (.asyncWait ..) w => s := { s with w }
      -- `barrier.cluster.arrive`: the warp's arrival in the cluster's current phase, which the
      -- master counts between quanta; the last live warp's completes the phase, and the waiters go
      -- on `clusterBarrierCycles` later.
      | .sync .clusterArrive w =>
        let cid := clusterOf s.env.ctx
        s := { s with w, clusterPhase := phases[cid]!, clusterArrived := true }
        clusterLog := clusterLog.push (cid, t, 1)
        mem := mem.barArrive si s.cta Memory.RaceCheck.clusterBarId pick
      -- `barrier.cluster.wait`: on once the phase the warp last arrived in has completed.
      | .sync .clusterWait w =>
        let done := phases[clusterOf s.env.ctx]! > s.clusterPhase
        s := { s with w, atClusterWait := !done, why := if done then .wait else .barrier }
      -- `bar.red` (BAR.RED): a CTA barrier arrival whose threads' predicates are reduced; every
      -- participating warp gets the reduction when the barrier releases.
      | .collect op@(.barRed id cnt _) mask contrib w wb =>
        let ct := sm.ctas[s.cta]!
        let expected := match cnt with | some n => cdiv n 32 | none => 0
        let (slot, port) := sm.barPort.reserve t p.barrierArrivalCycles.value
        let counted := slot + p.barrierArrivalCycles.value
        sm := { sm with barPort := port }
        let mine := (List.range 32).filterMap fun l =>
          if Collective.bit mask l then some (some #[contrib[l]!]) else none
        let ct := { ct with arrived := ct.arrived.set! id (ct.arrived[id]! + 1),
                            expected := ct.expected.set! id expected,
                            lastArrival := ct.lastArrival.set! id counted,
                            redOp := ct.redOp.set! id (some op),
                            redContrib := ct.redContrib.modify id (· ++ mine.toArray),
                            redWaiters := ct.redWaiters.modify id (·.push (pick, wb, pc, tix, land)) }
        sm := { sm with ctas := sm.ctas.set! s.cta ct }
        s := { s with w, atBar := some id, why := .barrier, pw := s.pw.add fp.writes on }
      | .collect .. => return .error s!"{ins.opcode}: thread-level collectives are PTX's"
      -- An asynchronous instruction with a read counter reads its sources when that releases,
      -- like a memory instruction; one without (`HGMMA`) reads them at issue.
      | .async op w wb =>
        -- The race check: a copy's shared-memory sources, read by the async proxy, as the warp's
        -- reads now (its `wait_group.read` releases them before the copy completes); an MMA's are
        -- its own (`AsyncUnit.issue`).
        if l.races then
          let reads : Array Req := match op w with
            | .copy c => (c.moves.map (·.src)).filter fun r => r.space == .shared && r.addrs.any (·.isSome)
            | _ => #[]
          mem := mem.raceAsyncReads t si s.cta pick reads
        -- A `tcgen05.commit` issues at once; the warp's next request reaches memory behind it
        -- (`SyncParams.commitCycles`).
        if ins.opcode == "UTCBAR" then
          s := { s with lastMem := max s.lastMem (t + p.sync.commitCycles.value) }
        -- An arrive-on that tracks the warp's earlier cp.async operations (`ARRIVES.LDGSTSBAR`,
        -- `Copy.afterGroup`) starts after those still to read their sources, in MIO order.
        if ins.opcode == "ARRIVES" && (s.lastMem > t || !s.held.isEmpty) then
          let (ur, up, pr) := (w.ur, w.up, w.p)
          let op' (x : Warp) := op { x with ur, up, p := pr }
          wbs := wbs.push (max t s.lastMem) { sm := si, slot := pick, ev := .async op' wb pc tix land ins.ctrl.rbar }
          readsLater := ins.ctrl.rbar.isSome
          s := { s with w, pr := s.pr.add (vectorRegs fp.reads) on }
        else if ins.ctrl.rbar.isSome then
          let rr := if tm.readRelease == 0 then p.readRelease.value else tm.readRelease
          let at_ := max (t + rr) s.lastMem
          let (ur, up, pr) := (w.ur, w.up, w.p)
          let op' (x : Warp) := op { x with ur, up, p := pr }
          wbs := wbs.push at_ { sm := si, slot := pick, ev := .async op' wb pc tix land ins.ctrl.rbar }
          readsLater := true
          s := { s with w, lastMem := at_, pr := s.pr.add (vectorRegs fp.reads) on }
        else
          let o : Origin := { sm := si, smsp := q, cta := s.cta, slot := pick }
          let x := op w
          match AsyncUnit.start p asyncU mem t o x wb pc (trace := if l.recordTrace then some (tix, land) else none) with
          | .error e => return .error s!"{ins.opcode} at pc {ins.pc}: {e}"
          | .ok (u, m', o') => asyncU := u; mem := m'; outs := outs ++ o'
          -- The trace: an MMA chained onto one whose result has not landed reads that result, so
          -- the trace lands it first (now if known, else when it is).
          if l.recordTrace && x.writesRegisters then
            let a := asyncU.agents.size - 1
            let g := asyncU.agents[a]!
            if let (true, some pr) := (g.chained, g.source) then
              let pg := asyncU.agents[pr]!
              let key := tkey s.env.ctx
              if !landedIds.contains (key, pg.land) then
                let early : TraceEv := .land pg.land #[]
                traces := traces.modify key fun wt => { wt with evs := wt.evs.insertIdxIfInBounds tix early }
                asyncU := { asyncU with agents := asyncU.agents.modify a ({ · with tix := some (tix + 1) }) }
                match pg.task with
                | some tk =>
                  let ev : TraceEv := .land pg.land (landed fps[pg.pc]!.writes (pg.wb tk.get w))
                  traces := traces.modify key fun wt => { wt with evs := wt.evs.set! tix ev }
                  landedIds := landedIds.insert (key, pg.land)
                | none => asyncU := { asyncU with agents := asyncU.agents.modify pr ({ · with early := some tix }) }
          s := { s with w, pw := if x.writesRegisters then (s.pw.add fp.writes on).setMma fp.writes else s.pw }
      | .exit => s := { s with live := false }
      | .fault msg => return .error msg
      -- A counter gaining an event drops its released ones.
      let (sb0, s0) := takeField s (·.sb) (fun x => { x with sb := #[] })
      s := s0
      let mut sb := sb0
      if let some b := ins.ctrl.wbar then
        -- A memory request's counter is released by its delivery; until then it is pending.
        let release := if isMem || !behindShared.isEmpty then pendingAt else max (t + max tm.latency 1) shflLands
        let release := match commitBar with | some (b', r) => if b' == b then r else release | none => release
        sb := sb.modify b fun es => (es.filter (· > t)).push release
        s := { s with sbMem := if isMem then s.sbMem ||| (1 <<< b.val) else s.sbMem - (s.sbMem &&& (1 <<< b.val)) }
      if let some b := ins.ctrl.rbar then
        let rr := if tm.readRelease == 0 then p.readRelease.value else tm.readRelease
        -- A deferred read's when the request reads the registers it covers (`readsLater`, `readsDone`): an instruction
        -- waiting on it overwrote a source ~130 cycles before an `SYNCS.ARRIVE` behind a `UTCBAR` read it
        -- (a Rime kernel on the B200).
        let own := if readsLater then pendingAt else t + rr
        let release := match commitBar with
          | some (b', r) => if b' == b && ins.ctrl.wbar != some b then r else own
          | none => own
        sb := sb.modify b fun es => (es.filter (· > t)).push release
      -- Yield: the warp does not issue in the next cycle, and the scheduler's greedy choice
      -- moves on (Huerta et al. 2025 §4; measured on Ampere, inferred for Hopper). A taken
      -- control transfer redirects the warp's fetch: back to code it has run (`takenBranchCycles`),
      -- or forward a cycle an instruction it skips, to `forwardBranchCycles`.
      -- An indirect branch to a target other than the one it took last costs
      -- `indirectMissCycles`; to the same one, as a direct branch there.
      let indirect := ins.opcode == "BRX" || ins.opcode == "JMX"
      let redirect : Nat := match s.w.current with
        | some (next, _) =>
          if next == pc + 1 || !transfers.contains ins.opcode then 0
          else if indirect && s.indirectLast[pc]? != some next then p.frontEnd.indirectMissCycles.value
          else if next > pc then min (next - pc - 1) p.frontEnd.forwardBranchCycles.value
          else p.frontEnd.takenBranchCycles.value
        | none => 0
      if indirect then
        if let some (next, _) := s.w.current then
          s := { s with indirectLast := s.indirectLast.insert pc next }
      -- Functionally a warp waits for every other warp's turn (none is ever stalled, so the
      -- greedy choice would keep a spinning warp).
      let hold := if l.functional then sm.slots.size else
        max (if ins.ctrl.yield then max ins.ctrl.stall 2 else max ins.ctrl.stall 1) (if tm.holds then tm.latency else 0) +
        redirect + (if ins.opcode == "ERRBAR" then p.sync.errbarCycles.value else 0)
      -- While the sub-partition's tensor core runs a warpgroup MMA, its pipes lose a share of
      -- their time: the instruction's occupancy stretches (`TensorParams.wgmmaPipeSharePermille`).
      let share := p.tensor.wgmmaPipeSharePermille.value
      let mut interval := tm.interval
      if share > 0 && !l.functional && tm.pipe != .gmma && tensorBusy p asyncU si q t then
        let den := 1000 - share
        let b := interval * share + sm.stealCarry[q]!
        sm := { sm with stealCarry := sm.stealCarry.set! q (b % den) }
        interval := interval + b / den
      s := { s with readyAt := max s.readyAt (t + hold), sb, live := s.live && !s.w.done,
                    interlock := ins.ctrl.stall == 0 && p.frontEnd.stallZeroInterlocks.value }
      -- An `HGMMA` behind more queued tensor-core work than the core holds returns once it has
      -- drained to that (`TensorParams.wgmmaQueueCycles`).
      let queue := p.tensor.wgmmaQueueCycles.value
      if queue > 0 && !l.functional && tm.pipe == .gmma then
        let free := (asyncU.gmma[si * p.smsps.value + q]?.map (·.free)).getD 0
        if free > t + queue then s := { s with readyAt := max s.readyAt (free - queue), why := .pipe }
      -- `NANOSLEEP t` suspends the warp for about `t` ns, at most 1 ms (PTX `nanosleep`: between 0
      -- and twice `t`; the model takes `t`), when its guard lets a lane run: a spin's `@!P0 NANOSLEEP`
      -- after a wait that succeeded sleeps not at all. `NANOSLEEP.SYNCS`, a barrier wait's backoff, wakes
      -- on the barrier and is not held here.
      if ins.opcode == "NANOSLEEP" && !ins.mods.contains "SYNCS" && !l.functional && on != 0 then
        let lane := (List.range 32).find? (fun i => (s.w.live >>> i.toUInt32) &&& 1 == 1) |>.getD 0
        let ns : Nat := match ins.operands[0]? with
          | some (NV.SASS.Operand.imm v) => v.toNat
          | some (NV.SASS.Operand.reg ⟨.r, r⟩ _) => (s.w.getR r lane).toNat
          | _ => 0
        let sleep := min ns 1000000 * p.clockMHz.value / 1000
        if sleep > hold then s := { s with readyAt := max s.readyAt (t + sleep), why := .sleeping }
      if atomWb.isSome then s := { s with readyAt := pendingAt, atomWb }
      -- A `printf` call holds the warp until it returns (`SyncParams.printfPs`), timed alone.
      if s.w.printing > 0 then
        if !l.functional then
          let ps := p.sync.printfPs.value + p.sync.printfLanePs.value * (s.w.printing - 1)
          s := { s with readyAt := max s.readyAt (t + ps * p.clockMHz.value / 1000000), why := .fence }
        s := { s with w := { s.w with printing := 0 } }
      let ci := s.cta
      let exited := !s.live
      -- Fixed-latency instructions read their sources through the register banks; the reuse
      -- cache serves a source the same warp flagged at the same position.
      let srcs := sources[pc]!
      -- The reuse cache (Huerta et al. 2025 §5.3.1): per bank, one entry of a slot per operand
      -- position. A source hits the slot of its register's bank and its position holding the
      -- same warp and register; any read of that bank at that position replaces the slot, kept
      -- only if the operand's reuse bit is set.
      let cache := sm.reuse[q]!
      let at_ (i : Nat) : Nat := (srcs[i]! % banks) * slots + i
      let hit (i : Nat) : Bool := i < slots && cache[at_ i]! == some (pick, srcs[i]!)
      if ins.ctrl.wbar.isNone then
        let rc := readCycles p srcs hit
        sm := { sm with rfRead := sm.rfRead.modify q (fun (port : Port) => (port.reserve t rc).2) }
      if !srcs.isEmpty then
        let mut cache := cache
        for i in [0:min srcs.size slots] do
          if srcs[i]! != 255 then
            cache := cache.set! (at_ i) (if (ins.ctrl.reuse >>> i) % 2 == 1 then some (pick, srcs[i]!) else none)
        sm := { sm with reuse := sm.reuse.set! q cache }
      sm := { sm with slots := sm.slots.set! pick { s.settle with issuedAt := t },
                      pipes := sm.pipes.modify (q * Pipe.count + tm.pipe.index)
                        (fun (port : Port) => (port.reserve t interval).2),
                      pipeWork := sm.pipeWork.modify (q * Pipe.count + tm.pipe.index) (· + interval),
                      issued := sm.issued.modify q (· + 1),
                      last := sm.last.set! q (if ins.ctrl.yield then none else some pick) }
      -- The sub-partition's fetch delivers `fetchPerKCycle` instructions a thousand cycles: past one a
      -- cycle, its scheduler holds a cycle when the fetch falls behind.
      let rate := p.frontEnd.fetchPerKCycle.value
      if 0 < rate && rate < 1000 then
        let due := max sm.fetchAt[q]! (t * 1000) + 1000000 / rate
        sm := { sm with fetchAt := sm.fetchAt.set! q due, smspHold := sm.smspHold.set! q (max sm.smspHold[q]! (due / 1000)) }
      c := { c with instExecuted := c.instExecuted + 1 }
      issued := true
      if exited then
        -- An exited warp no longer counts toward its cluster's barrier.
        let cid := clusterOf s.env.ctx
        clusterLog := clusterLog.push (cid, t, if s.clusterArrived && s.clusterPhase == phases[cid]! then -1 else 0)
        sm := { sm with bySmsp := sm.bySmsp.modify q (·.filter (· != pick)) }
        let ct := sm.ctas[ci]!
        sm := { sm with ctas := sm.ctas.set! ci { ct with live := ct.live - 1 } }
        if ct.live == 1 then
          sm := if l.spans then dbgTrace s!"cta {ct.id} sm {si} start {ct.placedAt} end {t + 1}" fun _ => sm else sm
          sm := { sm with resident := sm.resident - 1,
                          activeCycles := if sm.resident == 1 then sm.activeCycles + (t + 1 - min (t + 1) sm.activeSince)
                            else sm.activeCycles }
          doneCtas := doneCtas + 1
          mem := mem.removeCta si ci
          finished := finished.push (si, ci)
          c := { c with cycles := max c.cycles (t + 1) }
          -- A CTA reserved for this SM starts in the freed slot.
          if !reserved.isEmpty then
            let id := reserved[0]!
            reserved := reserved.extract 1 reserved.size
            let ci := sm.ctas.size
            let (sm', m', tr) := placeCta kit sm mem si id
              (t + p.launch.ctaDispatchCycles.value.2 + p.launch.ctaRelaunchCycles.value) traces
            sm := sm'; mem := m'; traces := tr
            placed := placed.push (si, ci, id, 0, k.sharedReserved + k.sharedBytes + l.dynShared)
      -- A barrier whose expected warps have all arrived releases its waiters `barrierCycles`
      -- after the last arrival was counted (only an arrival or an exit can complete one).
      let ct := sm.ctas[ci]!
      let barrierMoved := exited || ins.opcode == "BAR" || ins.opcode == "WARPGROUP"
      for id in [0:if barrierMoved then ctaBarriers else 0] do
        let expected := if ct.expected[id]! == 0 then ct.live else ct.expected[id]!
        if ct.arrived[id]! > 0 && ct.arrived[id]! ≥ expected then
          let release := ct.lastArrival[id]! + p.barrierCycles.value
          -- A reduction's answer, the same for every participant, written at the release.
          if let some op := ct.redOp[id]! then
            match Collective.answer op 0 ct.redContrib[id]! with
            | .error e => return .error s!"bar.red: {e}"
            | .ok answers =>
              let resp := (answers.find? (!·.isEmpty)).getD #[0]
              for (slot, wb, wpc, wtix, wland) in ct.redWaiters[id]! do
                if l.recordTrace then
                  let issue : TraceEv := .issue wpc (.collect ct.gen[id]! (.ok resp)) (some wland)
                  traces := traces.modify (tkey sm.slots[slot]!.env.ctx) fun wt => { wt with evs := wt.evs.set! wtix issue }
                wbs := wbs.push release { sm := si, slot, ev := .wb (wb resp) (some wpc) (some wland) }
            let c0 := sm.ctas[ci]!
            let c1 := { c0 with redOp := c0.redOp.set! id none, redContrib := c0.redContrib.set! id #[],
                                redWaiters := c0.redWaiters.set! id #[] }
            sm := { sm with ctas := sm.ctas.set! ci c1 }
          mem := mem.barRelease si ci id (ct.warps.filter fun i => sm.slots[i]!.atBar == some id)
          for i in ct.warps do
            let w := sm.slots[i]!
            if w.atBar == some id then
              let w := { w with atBar := none, readyAt := release }
              sm := { sm with slots := sm.slots.set! i w }
          let ct := sm.ctas[ci]!
          let ct := { ct with arrived := ct.arrived.set! id 0, gen := ct.gen.modify id (· + 1) }
          sm := { sm with ctas := sm.ctas.set! ci ct }
          wake := min wake release
    sm := { sm with next := if issued then t + 1 else wake }
    sms := sms.set! si sm
  let final : St :=
    { phases, sms := sms, mem := mem, memWbs := memWbs, wbs := wbs, printfOut := printfOut, asyncU := asyncU, outs := outs, doneCtas := doneCtas, c := c, t := t, hazards := hazards, clusterLog := clusterLog, reserved := reserved, placed := placed, traces := traces, landedIds := landedIds, atoms := atoms, exited := finished, tsimEvs := tsimEvs }
  return .ok (final, true)

/-- Phase A of a quantum for SMs `ids`, one after another on one copy of the SMs and the memory
system: each runs its own events up to `stop`. The SMs, the memory system and each SM's state
after (whose own `sms` and `mem` are dropped: the group's copy holds them). -/
private def runGroup (kit : Kit) (ids : Array Nat) (stop : Nat) (sms : Array Sm) (mem : MemSys)
    (states : Array St) : Except String (Array Sm × MemSys × Array St) := do
  let mut sms := sms
  let mut mem := mem
  let mut out := #[]
  let mut states := states
  for j in [0:ids.size] do
    -- Taken from the array, so its fields are the step's alone.
    let (st0, rest) := takeAt states j default
    states := rest
    let mut st := { st0 with sms, mem }
    sms := #[]; mem := default
    -- Each step moves the SM's time forward; the bound only guards a defect.
    for _ in [0:4000000000] do
      let (st', moved) ← pass kit ids[j]! stop st
      st := st'
      if !moved then break
    sms := st.sms; mem := st.mem
    out := out.push { st with sms := #[], mem := default }
  return (sms, mem, out)

/-! ## Workers

When SMs run in parallel, each belongs to one worker for the whole launch: SM `i` to worker
`i % n`. A worker holds its SMs' cores, their halves of the memory system and their run states, and
runs phase A of each quantum on them; the master keeps the L2 side, dispatches CTAs and runs phase
B. Only small messages pass between them, so a worker's state never leaves its thread. -/

/-- What the master asks of a worker for one quantum. -/
private structure Cmd where
  /-- The quantum `[t, stop)`. -/
  t : Nat
  stop : Nat
  /-- Global memory, the directory and the quantum's start, as the quantum begins. -/
  global : Store
  dir : Memory.Directory
  start : Nat
  /-- The L2 side's answers for the worker's SMs. -/
  answers : Array (Memory.Stamped Memory.Msg) := #[]
  /-- CTAs to place: SM, CTA id, the cycle its warps may start. -/
  placements : Array (Nat × Nat × Nat) := #[]
  /-- Per SM: waiting CTAs it may start in slots its CTAs free this quantum. -/
  reserved : Array (Nat × Array Nat) := #[]
  /-- Cluster barrier phases the master completed: cluster, its phase now, the cycle its waiters
  go on. -/
  releases : Array (Nat × Nat × Nat) := #[]
  /-- The functional mode over several workers: the answers to its warps' global atomics (SM,
  warp slot, response). -/
  atomAnswers : Array (Nat × Nat × Resp) := #[]
  /-- Per SM of the worker's: what a refill from the last code cache costs this quantum
  (`Sm.codeShared`). -/
  codeShared : Array (Nat × Nat) := #[]
  /-- Per SM of the worker's: what a constant cache miss costs this quantum (`Sm.constShared`). -/
  constShared : Array (Nat × Nat) := #[]
  /-- Hand back the SMs' state instead: the launch is over. -/
  finish : Bool := false

private instance : Inhabited Cmd := ⟨{ t := 0, stop := 0, global := Store.empty 0 0, dir := {}, start := 0 }⟩

/-- What a worker reports of one SM after a quantum. -/
private structure SmReport where
  sm : Nat
  resident : Nat
  /-- The earliest cycle it has something to do. -/
  earliest : Option Nat
  doneCtas : Nat
  /-- Reserved CTAs it did not start. -/
  returned : Array Nat
  /-- CTAs it placed in slots its CTAs freed (`Cmd.reserved`), for the L2 side and the directory:
  SM, CTA slot, cluster, rank, shared bytes. -/
  placed : Array (Nat × Nat × Nat × Nat × Nat)
  /-- Its messages and records for the L2 side. -/
  msgs : Array (Memory.Stamped Memory.Msg)
  logs : Array (Memory.Stamped Memory.Log)
  /-- Its warps' cluster barrier arrivals and exits (`St.clusterLog`). -/
  clusterLog : Array (Nat × Nat × Int)
  /-- Its warps' global atomics, for the master (`St.atoms`). -/
  atoms : Array (Nat × Nat × Req) := #[]
  /-- Its CTAs that finished (`St.exited`), which the master's directory drops. -/
  exited : Array (Nat × Nat) := #[]
  /-- Its refills from the last code cache this quantum (`Sm.codeRefills`), and its constant
  cache misses (`Sm.constMisses`). -/
  codeRefills : Nat := 0
  constMisses : Nat := 0
  deriving Inhabited

private structure Rep where
  error : Option String := none
  /-- The functional mode on one worker: the global store, handed back (`Cmd.global` is the store
  itself); on several, the global writes its SMs made (`MemSys.globalLog`). -/
  global : Option Store := none
  globalLog : Array (Nat × Req) := #[]
  sms : Array SmReport := #[]
  /-- At the end: each SM's core, memory-system half and run state. -/
  final : Array (Nat × Sm × Memory.SmMem × St) := #[]
  deriving Inhabited

private structure Worker where
  ids : Array Nat
  sms : Array Sm
  mem : MemSys
  runs : Array St
  /-- Each cluster's barrier phase, as the master last sent it. -/
  phases : Array Nat
  deriving Inhabited

/-- One quantum on a worker's SMs: deliver the L2's answers and the cluster barriers' releases,
place the CTAs it is given, run phase A on each SM to the quantum's end, and report. -/
private def Worker.step (kit : Kit) (w : Worker) (cmd : Cmd) : Except String (Worker × Rep) := do
  if cmd.finish then
    return (w, { final := (Array.range w.ids.size).map fun j =>
                   let si := w.ids[j]!
                   (si, w.sms[si]!, w.mem.sms[si]!, w.runs[j]!) })
  -- The worker taken apart, so nothing it holds is shared while it changes: an SM's record, or its
  -- memory side's, changed while the worker still held it would be copied, each quantum, with
  -- everything it has kept of the launch (its slots, its CTAs' shared memory).
  let { ids, sms, mem, runs, phases } := w
  let mut mem := (mem.atQuantum cmd.global cmd.dir cmd.start).deliverAnswers cmd.answers
  let mut sms := sms
  let mut runs := runs
  let mut phases := phases
  -- Global atomics the master performed: their warps go on.
  for (si, slot, resp) in cmd.atomAnswers do
    let sm := sms[si]!
    let x := sm.slots[slot]!
    if let some wb := x.atomWb then
      let x' : Slot := { x with w := wb resp x.w, atomWb := none, readyAt := cmd.t }
      sms := sms.set! si { sm with slots := sm.slots.set! slot x', next := min sm.next cmd.t }
  -- A completed cluster phase lets its waiting warps on. Only live warps wait or count: an SM's
  -- live warps are its sub-partitions' lists (`bySmsp`), while its slots hold every warp it ran.
  for (cid, phase, release) in cmd.releases do
    phases := phases.set! cid phase
    for si in ids do
      let members := ((sms[si]!.bySmsp.foldl (· ++ ·) #[]).qsort (· < ·)).filter fun i =>
        clusterOfDims sms[si]!.slots[i]!.env.ctx kit.cluster == cid
      if members.isEmpty then continue
      let (sm0, sms0) := takeAt sms si default
      sms := sms0
      let mut sm := sm0
      let mut woke := false
      for i in members do
        let x := sm.slots[i]!
        if x.atClusterWait then
          sm := { sm with slots := sm.slots.set! i { x with atClusterWait := false, readyAt := max x.readyAt release } }
          woke := true
      -- The race check: each of the cluster's CTAs here completes the phase as a CTA barrier.
      for cta in (members.toList.map (sm.slots[·]!.cta)).eraseDups do
        mem := mem.barRelease si cta Memory.RaceCheck.clusterBarId (members.filter (sm.slots[·]!.cta == cta))
      sms := sms.set! si (if woke then { sm with next := min sm.next release } else sm)
  -- The master's placements (it registered them with the L2 side and the directory already).
  for (si, id, start) in cmd.placements do
    let j := ids.idxOf si
    let (sm0, sms0) := takeAt sms si default
    sms := sms0
    let sm := sm0
    let tr := runs[j]!.traces
    runs := runs.modify j fun r => { r with traces := {} }
    let (sm, m', tr) := placeCta kit sm mem si id start tr
    sms := sms.set! si sm
    mem := m'
    runs := runs.modify j fun r => { r with traces := tr }
  let states := (Array.range ids.size).map fun j =>
    { runs[j]! with t := max runs[j]!.t cmd.t, doneCtas := 0, phases, clusterLog := #[],
                    reserved := ((cmd.reserved.find? (·.1 == ids[j]!)).map (·.2)).getD #[] }
  for (si, shared) in cmd.codeShared do
    sms := sms.modify si ({ · with codeShared := shared })
  for (si, shared) in cmd.constShared do
    sms := sms.modify si ({ · with constShared := shared })
  let (sms', mem', states) ← runGroup kit ids cmd.stop sms mem states
  -- The snapshot is dropped, so the master's global memory stays unshared; functionally it is the
  -- store itself, handed back. So is the directory, which the next quantum's command brings again:
  -- kept here, it would be shared with the master's, which would copy it to place a CTA.
  let global := if kit.l.functional && !mem'.logGlobal then some mem'.global else none
  let globalLog := mem'.globalLog
  mem := { mem'.atQuantum (Store.empty 0 0) {} mem'.start with globalLog := #[] }
  let mut reports : Array SmReport := #[]
  let mut sms' := sms'
  for j in [0:ids.size] do
    let si := ids[j]!
    let st := states[j]!
    let (m2, o, lg) := mem.takeOutSm si
    mem := m2
    let sm := sms'[si]!
    sms' := sms'.modify si ({ · with codeRefills := 0, constMisses := 0 })
    let cands := [st.wbs.minKey?, mem.nextSm si, if sm.resident > 0 then some sm.next else none,
                  if st.outs.isEmpty && st.atoms.isEmpty then none else some cmd.stop]
    let earliest := cands.foldl (fun acc x => match acc, x with
      | some a, some b => some (min a b) | none, x => x | a, none => a) none
    reports := reports.push { sm := si, resident := sm.resident, earliest, doneCtas := st.doneCtas,
                              returned := st.reserved, placed := st.placed,
                              msgs := o, logs := lg, clusterLog := st.clusterLog, atoms := st.atoms, exited := st.exited,
                              codeRefills := sm.codeRefills, constMisses := sm.constMisses }
  let runs' := states.map fun st =>
    { st with reserved := #[], placed := #[], doneCtas := 0, atoms := #[], phases := #[], exited := #[] }
  return ({ ids, sms := sms', mem, runs := runs', phases }, { sms := reports, global, globalLog })

/-- How the workers run: in place, one after another, or each on its own thread. `σ` is what the
master holds of them. -/
private structure Pool (m : Type → Type) (σ : Type) where
  start : Kit → Array Worker → m σ
  /-- One command per worker; their reports, in worker order. -/
  round : σ → Array Cmd → m (σ × Array (Except String Rep))
  /-- Wall-clock nanoseconds, for `Launch.progressMs`; none where there is no clock. -/
  clock : m (Option Nat)
  /-- A line to standard error. -/
  say : String → m Unit
  /-- Phase B at the quantum's end: the L2 side's timing and its request machine on the SMs' messages and
  records (`MemSys.endQuantumWith`), the one beside the other where there are threads; with them, the
  nanoseconds the timing, done, waited for the request machine. -/
  phaseB : MemSys → Array (Memory.Stamped Memory.Msg) → Array (Memory.Stamped Memory.Log) → Nat →
    m (Except String (MemSys × Array (Memory.Stamped Memory.Msg) × Nat))

private def inlinePool : Pool Id (Kit × Array Worker) where
  clock := none
  say _ := ()
  phaseB mem msgs logs stop := (mem.endQuantumWith msgs logs stop).map fun (m, a) => (m, a, 0)
  start kit ws := (kit, ws)
  round := fun (kit, ws) cmds => Id.run do
    let mut ws := ws
    let mut reps := #[]
    for i in [0:ws.size] do
      let (w, rest) := takeAt ws i default
      ws := rest
      match Worker.step kit w cmds[i]! with
      | .error e => reps := reps.push (.error e)
      | .ok (w', rep) => ws := ws.set! i w'; reps := reps.push (.ok rep)
    return ((kit, ws), reps)

/-- A worker thread's mailbox: the command, the promise its reply resolves, and the promise that
wakes it for the next command. -/
private abbrev Box := IO.Ref (Cmd × IO.Promise Rep × IO.Promise Unit)

private structure Handle where
  box : Box
  wake : IO.Promise Unit

/-- A worker thread: wait to be woken, run the command in the mailbox, reply; until the last. -/
private def workerLoop (kit : Kit) (w0 : Worker) (box : Box) (wake0 : IO.Promise Unit) : IO Unit := do
  let mut w := w0
  let mut wake := wake0
  -- Each pass is one quantum's command; the bound only guards a defect.
  for _ in [0:4000000000] do
    let _ ← IO.wait wake.result?
    let (cmd, reply, next) ← box.get
    box.set (default, reply, next)
    wake := next
    -- The worker handed over whole: kept here for an error's sake, everything it holds would be
    -- shared during the step, and copied as the step changed it.
    let cur := w
    w := default
    -- The command handed over whole too: read after the reply, it would still hold the quantum's
    -- global store as the master, woken, wrote it in phase B, which would copy the page table's
    -- chunk index and every chunk it wrote (a timed B300 launch spent a tenth of its time there).
    let finish := cmd.finish
    match Worker.step kit cur cmd with
    -- The master stops the launch and sends every worker its finish, this one included (an empty
    -- worker's, after an error: the master reads nothing of it).
    | .error e => reply.resolve { error := some e }
    | .ok (w', rep) =>
      w := w'
      reply.resolve rep
      if finish then return

/-- The request machine's thread for a quantum: the work the timing hands it (`RmOp`), batch by batch in order
until `none`; the machine after it and the answers of its performs, or the first error. -/
private def rmLoop (rm0 : Memory.Rm) (ops : Std.Channel.Sync (Option (Array Memory.RmOp))) :
    IO (Except String (Memory.Rm × Array (Array (Nat × Array UInt32)))) := do
  let mut rm := rm0
  let mut answers : Array (Array (Nat × Array UInt32)) := #[]
  -- Each pass is one batch; the bound only guards a defect.
  for _ in [0:4000000000] do
    let some batch ← ops.recv | break
    -- The machine and its answers handed over whole, so they are updated in place.
    let cur := rm
    rm := default
    let got := answers
    answers := #[]
    match cur.run batch got with
    | .error e => return .error e
    | .ok (rm', got') => rm := rm'; answers := got'
  return .ok (rm, answers)

/-- Events the timing runs between handing the request machine its work. -/
private def opsEvery : Nat := 256

/-- `MemSys.endQuantumWith` with the request machine in its own thread beside the timing (`L2Mem.run` in two):
the timing hands it the quantum's records, then its performs as it makes them (`L2Mem.takeOps`), and fills in
their answers once it has done them all (`L2Mem.finish`). The same work in the same order, so the same machine,
answers and error: an error the timing meets (`L2Mem.receive`) yields to the request machine's, which its work
before came first. -/
private def phaseBThreaded (mem : MemSys) (msgs : Array (Memory.Stamped Memory.Msg)) (logs : Array (Memory.Stamped Memory.Log)) (stop : Nat) :
    IO (Except String (MemSys × Array (Memory.Stamped Memory.Msg) × Nat)) := do
  let (l2, rm, mem) := mem.takeL2
  let ops : Std.Channel.Sync (Option (Array Memory.RmOp)) ← Std.Channel.Sync.new
  let worker ← IO.asTask (rmLoop rm ops) (prio := .dedicated)
  ops.send (some #[.replay logs])
  let timed : Except String Memory.L2Mem ← match l2.receive msgs with
    | .error e => pure (.error e)
    | .ok l2 => do
      let mut l2 := l2
      -- Each pass runs `opsEvery` events; the bound only guards a defect.
      for _ in [0:4000000000] do
        let (l2', done) := l2.runSome stop opsEvery
        let (l2', batch) := l2'.takeOps
        l2 := l2'
        if !batch.isEmpty then ops.send (some batch)
        if done then break
      pure (.ok l2)
  ops.send none
  let w0 ← IO.monoNanosNow
  let done ← IO.wait worker
  let waited := (← IO.monoNanosNow) - w0
  match done with
  | .error e => return .error s!"the request machine's thread failed: {e}"
  | .ok (.error e) => return .error e
  | .ok (.ok (rm, answers)) =>
    match timed with
    | .error e => return .error e
    | .ok l2 =>
      let (l2, out) := l2.finish answers
      return (mem.endQuantumAt l2 rm out stop).map fun (m, a) => (m, a, waited)

private def threadPool : Pool IO (Array Handle) where
  clock := do return some (← IO.monoNanosNow)
  say s := IO.eprintln s
  phaseB := phaseBThreaded
  start kit ws := ws.mapM fun w => do
    let wake ← IO.Promise.new
    let reply ← IO.Promise.new
    let box ← IO.mkRef ((default : Cmd), reply, wake)
    let _ ← IO.asTask (workerLoop kit w box wake) (prio := .dedicated)
    return { box, wake }
  round hs cmds := do
    let mut next : Array Handle := #[]
    let mut replies : Array (IO.Promise Rep) := #[]
    for (h, cmd) in hs.zip cmds do
      let reply ← IO.Promise.new
      let wake ← IO.Promise.new
      h.box.set (cmd, reply, wake)
      h.wake.resolve ()
      next := next.push { h with wake }
      replies := replies.push reply
    let mut reps := #[]
    for r in replies do
      match (← IO.wait r.result? : Option Rep) with
      | some rep => reps := reps.push (match rep.error with | some e => .error e | none => .ok rep)
      | none => reps := reps.push (.error "a worker thread ended without replying")
    return (next, reps)

/-- `inlinePool` with `threadPool`'s clock and voice: one worker, run in place. Nothing it holds is
handed to another thread, so nothing is marked shared and every reference count stays a plain one. -/
private def ioInlinePool : Pool IO (Kit × Array Worker) where
  clock := do return some (← IO.monoNanosNow)
  say s := IO.eprintln s
  phaseB mem msgs logs stop := pure ((mem.endQuantumWith msgs logs stop).map fun (m, a) => (m, a, 0))
  start kit ws := pure (kit, ws)
  round st cmds := pure (inlinePool.round st cmds)

/-- The microarchitectural state that persists from one launch to the next on a GPU: what its
caches hold, and the time elapsed. Memory contents flow through `Launch.global` and
`Result.global`; this is everything else. -/
structure Machine where
  /-- Per SM: its instruction caches, nearest first. -/
  code : Array (Array CodeLevel)
  /-- What the L2 holds (`NV.Core.Memory`); empty when fresh. -/
  l2 : Array Memory.Tags := #[]
  /-- Cycles elapsed since the machine was fresh. -/
  clock : Nat := 0
  /-- The modules whose code has been loaded onto it (`Kernel.module`). -/
  modules : List UInt64 := []
  deriving Inhabited

/-- A machine with every cache empty (after a reset, or caches flushed). -/
def Machine.fresh (p : Params) : Machine where
  code := Array.replicate p.sms.value <|
    (p.frontEnd.codeCaches.value.map fun (bytes, lineCycles) =>
      ({ capacity := bytes / p.mem.lineBytes.value, lineCycles } : CodeLevel)).toArray

/-- Run the launch on a machine in a given state, to completion, the SMs' quanta run by `pool`:
the machine after it, and the launch's result. -/
private def runOnWith {m : Type → Type} {σ : Type} [Monad m] (pool : Pool m σ) (p : Params)
    (machine : Machine) (l : Launch) : m (Except String (Machine × Result)) := do
  let k := l.kernel
  let (bx, by_, bz) := l.block
  let (gx, gy, gz) := l.grid
  let threads := bx * by_ * bz
  let nWarps := cdiv threads 32
  -- A gang launch runs its parts' CTAs together (`Launch.peers`).
  let ctaCount := gx * gy * gz * (1 + l.peers.size)
  let regsPerWarp := cdiv (max k.regs 1 * 32) p.regAllocUnit.value * p.regAllocUnit.value
  let smemPerCta := k.sharedBytes + l.dynShared + p.smemReservedPerCta.value
  if threads == 0 || threads > 1024 then return .error s!"block of {threads} threads"
  -- A kernel using a unit its part lacks was built for another target.
  for i in k.code do
    if let some what := p.features.value.lacks i.opcode then
      return .error s!"{i.opcode} at pc {i.pc} needs {what}, which the {p.name} lacks; build the kernel for {p.target.value}"
  if l.clusterShape != (1, 1, 1) && !p.features.value.clusters then
    return .error s!"a launch with clusters on the {p.name}, which has none"
  if smemPerCta > p.smemPerCtaMax.value + p.smemReservedPerCta.value then
    return .error s!"{smemPerCta} bytes of shared memory per CTA"
  let ctasPerSM := min p.maxCtasPerSM.value <| min (p.maxWarpsPerSM.value / nWarps) <|
    min (p.maxThreadsPerSM.value / (nWarps * 32)) <|
    min (p.regsPerSM.value / (regsPerWarp * nWarps)) (p.smemPerSM.value / max smemPerCta 1)
  if ctasPerSM == 0 then return .error "the CTA does not fit on an SM"
  let const0 := constBank0 l
  -- Each instruction's timing class, looked up once.
  let timings := k.code.map p.timing
  let sources := k.code.map regSources
  -- Each instruction's semantics, decoded once.
  let ops := decode k
  let fps := k.code.map NV.SASS.footprint
  let lineBytes := p.mem.lineBytes.value
  let prefetch := p.frontEnd.codePrefetchLines.value
  let codeLines := (l.codeBase + k.code.foldl (fun m i => max m i.pc) 0) / lineBytes + 1
  let smsps := p.smsps.value
  let banks := max 1 p.regFile.banks.value
  let slots := max 1 (p.regFile.reuseEntriesPerBank.value * p.regFile.reuseSlotsPerEntry.value)
  let nSms := p.sms.value
  let (cx, cy, cz) := l.clusterShape
  let csize := cx * cy * cz
  if gx % cx != 0 || gy % cy != 0 || gz % cz != 0 then
    return .error s!"grid {l.grid} is not a whole number of {l.clusterShape} clusters"
  if csize > p.maxClusterCtas.value then
    return .error s!"clusters of {csize} CTAs on the {p.name}, whose limit is {p.maxClusterCtas.value}"
  -- The GPCs' SMs, in index order (inferred: SM indices follow GPCs).
  let gpcSize := p.gpcSMs.value.toArray
  let gpcStart := (gpcSize.foldl (fun (acc : Array Nat × Nat) n => (acc.1.push acc.2, acc.2 + n)) (#[], 0)).1
  if csize > 1 && gpcSize.all (· * ctasPerSM < csize) then
    return .error s!"a cluster of {csize} CTAs fits on no GPC of the {p.name}"
  let constLine := p.frontEnd.constLineBytes.value
  let constRefs := k.code.map fun i => (i.operands.filterMap fun
    | .cbank b none off => some (b, off.toNat / constLine)
    | _ => none).toList.eraseDups.toArray
  let constIndexed := k.code.map fun i => i.operands.findSome? fun
    | .cbank b (some ⟨.ur, r⟩) off => some (b, r, off)
    | _ => none
  let constCapacity := p.frontEnd.constCacheBytes.value / constLine
  -- The parameter block in device memory (`paramAddrOf`), where the async unit fetches a
  -- parameter's tensor map.
  let paramAddr := paramAddrOf l
  let kit : Kit := { p, k, l, ops, fps, timings, sources, constRefs, constIndexed, constLine, constCapacity, lineBytes,
                     prefetch, codeLines, smsps, nSms, const0, threads, nWarps,
                     cluster := l.clusterShape, paramAddr, codeEpoch := machine.clock,
                     peers := l.peers.map fun (params, at_) => (constBank0 { l with params, paramAt := some at_ }, at_) }
  -- Each cluster's barrier, kept by the master (`ClusterBar`).
  let mut clusterBars : Array ClusterBar := Array.replicate (ctaCount / csize) {}
  let clustered := csize > 1 || k.code.any (·.opcode.startsWith "UCGABAR")
  -- A gang's parts each number their CTAs from 0, so clusters, which the engine names by CTA index, would collide.
  if clustered && !l.peers.isEmpty then return .error "a gang launch of a kernel with clusters"
  let clusterOfId (id : Nat) : Nat :=
    let (x, y, z) := (id % gx, (id / gx) % gy, id / (gx * gy))
    x / cx + (gx / cx) * (y / cy + (gy / cy) * (z / cz))
  let mut global ← match stageGlobal l with
    | .ok g => pure g
    | .error e => return .error e
  let memCfg := Memory.Config.forLaunch p (ctasPerSM * smemPerCta) csize
  let mut mem := MemSys.init { memCfg with races := l.races, checked := l.checked }
    nSms global machine.l2
  -- Without clusters each CTA is its own cluster of one (`Directory.solo`).
  mem := { mem with dir := { solo := csize == 1 } }
  -- A module's first launch on the machine loads its code, through the L2 (inferred).
  let firstLoad := !machine.modules.contains k.module
  if firstLoad then
    mem := mem.loadCode (List.range' (l.codeBase / lineBytes) (codeLines - l.codeBase / lineBytes))
  -- The parameter block, which the launch writes, is in the L2 when the kernel starts: a tensor
  -- map passed as a parameter is fetched from there.
  let paramLine := paramAddr.toNat / lineBytes
  mem := mem.loadCode (List.range' paramLine ((paramAddr.toNat + l.params.size + lineBytes - 1) / lineBytes - paramLine))
  let sm0 : Sm :=
    { bySmsp := Array.replicate smsps #[], pipes := Array.replicate (smsps * Pipe.count) {},
      pipeWork := Array.replicate (smsps * Pipe.count) 0, issued := Array.replicate smsps 0,
      rfRead := Array.replicate smsps {}, stealCarry := Array.replicate smsps 0,
      reuse := Array.replicate smsps (Array.replicate (banks * slots) none), smspHold := Array.replicate smsps 0,
      fetchAt := Array.replicate smsps 0, code := #[], last := Array.replicate smsps none }
  let quantum := mem.quantum
  -- The kernel's first `codeLaunchBytes` are in every SM's last instruction cache when its CTAs
  -- start, and its entry line and the prefetcher's window after it, or its first
  -- `codeLaunchNearBytes` if more, in every one: they are fetched during the launch.
  let entry := l.codeBase / lineBytes
  let launched := min (p.frontEnd.codeLaunchBytes.value / lineBytes) (codeLines - entry)
  let near := max (prefetch + 1) (p.frontEnd.codeLaunchNearBytes.value / lineBytes)
  let warm (levels : Array CodeLevel) : Array CodeLevel :=
    let levels := (List.range' entry launched).foldl
      (fun lv line => lv.modify (lv.size - 1) (·.touch line machine.clock)) levels
    (List.range' entry (min near (codeLines - entry))).foldl
      (fun lv line => lv.map (·.touch line machine.clock)) levels
  let run0 : St := { sms := #[], mem := default, memWbs := {}, wbs := {}, printfOut := #[],
                     -- The issue trace of one SM carries its async agents' lives (`AsyncUnit.State.traceSm`).
                     asyncU := AsyncUnit.init nSms smsps (if l.trace then l.traceSm else none),
                     outs := #[], doneCtas := 0, c := {}, t := 0,
                     hazards := #[], phases := Array.replicate clusterBars.size 0 }
  -- The SMs move to `nW` workers for the whole launch, a TPC's two SMs together, TPC `i / 2` to worker
  -- `i / 2 % nW`; timed results do not depend on how they are grouped (`Launch.workers`). A CTA pair's
  -- MMAs are its even SM's (`cta_group::2`'s issuer): dealt SM by SM over an even count of workers,
  -- every even SM went to an even worker, which did all of a pair GEMM's tensor work as half the workers
  -- idled. Each quantum a worker runs its SMs'
  -- phase A; the master keeps the L2 side, dispatches CTAs, counts the cluster barriers and runs
  -- phase B, and keeps per SM its resident CTAs and the earliest cycle it has something to do.
  -- Functionally a CTA reaches its cluster peers' shared memory at once, so with clusters the SMs
  -- are dealt by GPC (a cluster's CTAs are on one GPC); over several workers each works on its
  -- own copy of global memory, whose writes the master makes at the quantum's end
  -- (`MemSys.globalLog`).
  let byGpc := l.functional && csize > 1
  let gpcOf (i : Nat) : Nat :=
    ((List.range gpcSize.size).find? fun g => gpcStart[g]! ≤ i && i < gpcStart[g]! + gpcSize[g]!).getD i
  let nW := min (if byGpc then gpcSize.size else nSms) (if l.workers == 0 then 8 else l.workers)
  -- Tabled once: the master asks them of every SM every quantum.
  let gpcOfSm : Array Nat := (Array.range nSms).map gpcOf
  let wOfSm : Array Nat := (Array.range nSms).map fun i => (if byGpc then gpcOfSm[i]! else i / 2) % nW
  let wOf (i : Nat) : Nat := wOfSm[i]!
  let idsOf : Array (Array Nat) := (Array.range nW).map fun w => (Array.range nSms).filter (wOf · == w)
  let ws := (Array.range nW).map fun w =>
    let ids := idsOf[w]!
    ({ ids, sms := ids.foldl (fun a i => a.set! i { sm0 with code := warm (machine.code[i]?.getD #[]) })
                    (Array.replicate nSms default),
       mem := { mem.forWorker ids with logGlobal := l.functional && nW > 1 }, runs := ids.map fun _ => run0,
       phases := Array.replicate clusterBars.size 0 } : Worker)
  mem := mem.withoutSms (Array.range nSms)
  let mut ps ← pool.start kit ws
  -- On an error the workers are finished first: a worker thread left waiting for its next
  -- command keeps the process from exiting.
  let abort (ps : σ) (e : String) : m (Except String (Machine × Result)) := do
    let _ ← pool.round ps (Array.replicate nW { (default : Cmd) with finish := true })
    return .error e
  let mut nextCta := 0
  -- The first CTA dispatches once the kernel has started on the GPCs.
  let mut dispatcher : Port := { free := p.launch.gpcLaunchCycles.value }
  let mut doneCtas := 0
  -- CTA ids handed back unused by a quantum's reservations, dispatched before fresh ones.
  let mut returned : Array Nat := #[]
  let mut t := 0
  let mut resident : Array Nat := Array.replicate nSms 0
  -- Per SM: what a refill from the last code cache costs, in thousandths of its own time: its
  -- GPC's SMs' refills of the quantum before against what the cache serves them in a quantum
  -- (`codeSharedLinesPerKCycle`), so one SM refilling alone pays its own time.
  let mut codeShared : Array Nat := Array.replicate nSms 1000
  -- The same for a constant cache miss, against the constant level the GPC's SMs share
  -- (`constSharedLinesPerKCycle`).
  let mut constShared : Array Nat := Array.replicate nSms 1000
  let mut earliest : Array (Option Nat) := Array.replicate nSms none
  let mut answersFor : Array (Array (Memory.Stamped Memory.Msg)) := Array.replicate nW #[]
  let mut placeFor : Array (Array (Nat × Nat × Nat)) := Array.replicate nW #[]
  let mut atomsFor : Array (Array (Nat × Nat × Resp)) := Array.replicate nW #[]
  let mut releases : Array (Nat × Nat × Nat) := #[]
  -- Per SM: CTAs placed on it so far (the next one's slot), and each CTA's shared bytes.
  let mut ctasOn : Array Nat := Array.replicate nSms 0
  let ctaBytes := k.sharedReserved + k.sharedBytes + l.dynShared
  -- The cycle the launch was stopped at (`Launch.untilCycle`), if it was.
  let mut stopped : Option Nat := none
  -- When the last progress line was written (`Launch.progressMs`).
  let mut noted ← if l.progressMs > 0 then pool.clock else pure none
  -- With progress lines, where the wall time goes: the quanta, the master waiting on the workers'
  -- phase A, and phase B (the L2 side); the rest is the master's dispatch and merging.
  let began := noted
  let mut quanta := 0
  let mut waitA := 0
  let mut phaseB := 0
  let mut waitRm := 0
  -- (A function of them, not a closure over them: a closure would keep their values as they were.)
  let wallSplit (now quanta waitA phaseB waitRm : Nat) : String := match began with
    | some b => s!"; {quanta} quanta, {(now - b) / 1000000} ms: phase A {waitA / 1000000} ms, phase B {phaseB / 1000000} ms (its timing then waiting on the request machine {waitRm / 1000000} ms)"
    | none => ""
  -- Each pass is one quantum; the bound only guards a defect.
  for _ in [0:4000000000] do
    if let some last := noted then
      if let some now := (← pool.clock) then
        if now ≥ last + l.progressMs * 1000000 then
          pool.say s!"nvgpu-lean: {k.name}: cycle {t}, {doneCtas} of {ctaCount} CTAs done{wallSplit now quanta waitA phaseB waitRm}"
          noted := some now
    -- Dispatch breadth first: each CTA to the SM with the fewest resident CTAs, among equals the one
    -- whose TPC sibling (SM `i ^^^ 1`) has the fewest, then the lowest index, so a small grid gets an
    -- SM per CTA and a TPC per CTA while it can (l2tma on the B200: 19 CTAs stream 201 GB/s each, as
    -- one alone does, where two SMs of a TPC share its link). A cluster's CTAs are
    -- dispatched together, all on SMs of one GPC (CUDA Programming Guide §"Thread Block
    -- Clusters"), on the GPC with the most free CTA slots; the GPCs' SMs are taken in index order.
    let mut placements : Array (Nat × Nat) := #[]
    -- Per SM: the CTAs placed on it so far this pass (kept beside `placements`: counting them there for
    -- every SM and every CTA cost a large grid's first quantum the square of its CTAs).
    let mut placedOn : Array Nat := Array.replicate nSms 0
    for _ in [0:ctaCount] do
      if nextCta ≥ ctaCount && returned.isEmpty then break
      -- Free CTA slots, and the SM of `is` with the most, given the placements so far (passed in:
      -- a closure would keep the placements as they were when it was made).
      let freeIn (po : Array Nat) (i : Nat) : Nat := ctasPerSM - min ctasPerSM (resident[i]! + po[i]!)
      let most (po : Array Nat) (is : List Nat) : Option Nat := is.foldl (fun best i =>
          if freeIn po i == 0 then best
          else match best with
            | some b => if freeIn po i > freeIn po b then some i else best
            | none => some i) none
      let free := freeIn placedOn
      if csize == 1 then
        let sib (po : Array Nat) (i : Nat) : Nat := if i ^^^ 1 < nSms then freeIn po (i ^^^ 1) else ctasPerSM
        let some si := (List.range nSms).foldl (fun best i =>
            if freeIn placedOn i == 0 then best
            else match best with
              | some b =>
                if freeIn placedOn i > freeIn placedOn b ||
                   (freeIn placedOn i == freeIn placedOn b && sib placedOn i > sib placedOn b) then some i else best
              | none => some i) none
          | break
        placedOn := placedOn.modify si (· + 1)
        if let some id := returned[0]? then
          placements := placements.push (si, id)
          returned := returned.extract 1 returned.size
        else
          placements := placements.push (si, nextCta)
          nextCta := nextCta + 1
      else
        let room (g : Nat) : Nat := (List.range' gpcStart[g]! gpcSize[g]!).foldl (· + free ·) 0
        let some g := (List.range gpcSize.size).foldl (fun best g =>
            if room g < csize then best
            else match best with
              | some b => if room g > room b then some g else best
              | none => some g) none
          | break
        -- The cluster's CTAs in rank order, each to the GPC's SM with the most free slots.
        let cl := nextCta / csize
        let (ncx, ncy) := (gx / cx, gy / cy)
        let (ox, oy, oz) := ((cl % ncx) * cx, ((cl / ncx) % ncy) * cy, (cl / (ncx * ncy)) * cz)
        for r in [0:csize] do
          let some si := most placedOn (List.range' gpcStart[g]! gpcSize[g]!) | break
          placedOn := placedOn.modify si (· + 1)
          let (x, y, z) := (ox + r % cx, oy + (r / cx) % cy, oz + r / (cx * cy))
          placements := placements.push (si, x + gx * (y + gy * z))
        nextCta := nextCta + csize
    -- The GPU's dispatcher hands out one CTA at a time (`LaunchParams.ctaDispatchCycles`); each
    -- goes to the worker that owns its SM.
    for (si, id) in placements do
      let (firstWave, later) := p.launch.ctaDispatchCycles.value
      let (start, port) := dispatcher.reserve t (if id < nSms * ctasPerSM then firstWave else later)
      dispatcher := port
      -- A CTA past the first wave takes a slot another left: its launch on the SM after (`ctaRelaunchCycles`).
      let start := if id < nSms * ctasPerSM then start else start + p.launch.ctaRelaunchCycles.value
      resident := resident.modify si (· + 1)
      placeFor := placeFor.modify (wOf si) (·.push (si, id, start))
      -- Registered with the L2 side and the cluster directory now, so its cluster's peers reach its
      -- shared memory from the quantum it starts in.
      let (x, y, z) := (id % gx, (id / gx) % gy, id / (gx * gy))
      mem := mem.addCtaL2 si ctasOn[si]! (clusterOfId id) (x % cx + cx * (y % cy + cy * (z % cz))) ctaBytes
        (reservedInit p k (cx * cy * cz) (x % cx + cx * (y % cy + cy * (z % cz))))
      ctasOn := ctasOn.modify si (· + 1)
      earliest := earliest.modify si fun e => some (min start (e.getD start))
      clusterBars := clusterBars.modify (clusterOfId id) fun cb => { cb with live := cb.live + nWarps }
    let busy := earliest.any (·.isSome) || answersFor.any (!·.isEmpty) || mem.l2Waiting ||
      !releases.isEmpty
    if doneCtas == ctaCount && !busy then break
    if l.untilCycle.any (t ≥ ·) then
      stopped := some t
      break
    let stop := t + quantum
    -- Each SM with work this quantum reserves as many waiting CTAs as it has resident (each may
    -- complete), round-robin over the SMs, at most as many as the dispatcher hands out in a
    -- quantum (`ctaDispatchCycles`' replacement rate); what is unused comes back. A cluster's CTAs
    -- start together, and the master counts each cluster's warps for its barrier, so a launch with
    -- clusters or cluster barriers is dispatched only between quanta.
    let mut res : Array (Array Nat) := Array.replicate nSms #[]
    let mut budget := if clustered then 0 else max 1 (quantum / max 1 p.launch.ctaDispatchCycles.value.2)
    for round in [0:ctasPerSM] do
      for i in [0:nSms] do
        if resident[i]! > round && earliest[i]!.any (· < stop) && budget > 0 then
          if let some id := returned[0]? then
            budget := budget - 1
            res := res.modify i (·.push id); returned := returned.extract 1 returned.size
          else if nextCta < ctaCount then
            budget := budget - 1
            res := res.modify i (·.push nextCta); nextCta := nextCta + 1
    let cmds := (Array.range nW).map fun w =>
      ({ t, stop, global := mem.global, dir := mem.dir, start := mem.start,
         answers := answersFor[w]!, placements := placeFor[w]!, releases, atomAnswers := atomsFor[w]!,
         reserved := idsOf[w]!.filterMap fun i =>
           if res[i]!.isEmpty then none else some (i, res[i]!),
         codeShared := idsOf[w]!.map fun i => (i, codeShared[i]!),
         constShared := idsOf[w]!.map fun i => (i, constShared[i]!) } : Cmd)
    answersFor := Array.replicate nW #[]
    placeFor := Array.replicate nW #[]
    atomsFor := Array.replicate nW #[]
    releases := #[]
    -- Functionally one worker takes the global store itself: the master lets go of it.
    if l.functional && nW == 1 then mem := mem.atQuantum (Store.empty 0 0) mem.dir mem.start
    let a0 ← if began.isSome then pool.clock else pure none
    let (ps', reps) ← pool.round ps cmds
    ps := ps'
    quanta := quanta + 1
    if let some a0 := a0 then
      if let some a1 := (← pool.clock) then waitA := waitA + (a1 - a0)
    -- The SMs' reports, in SM order.
    let mut reports : Array SmReport := Array.replicate nSms default
    for r in reps do
      match r with
      | .error e => return ← abort ps e
      | .ok rep =>
        for x in rep.sms do reports := reports.set! x.sm x
        if let some g := rep.global then mem := mem.atQuantum g mem.dir mem.start
        -- Over several workers, each one's global writes, in worker order.
        for (cta, r) in rep.globalLog do
          let mem0 := mem
          mem := default
          match mem0.performNow 0 cta 0 r with
          | .ok (m', _) => mem := m'
          | .error e => return ← abort ps e
    -- Then the quantum's global atomics, in SM order; their warps go on in the next quantum.
    for x in reports do
      for (slot, cta, r) in x.atoms do
        let mem0 := mem
        mem := default
        match mem0.performNow x.sm cta slot r with
        | .ok (m', resp) =>
          mem := m'
          atomsFor := atomsFor.modify (wOf x.sm) (·.push (x.sm, slot, resp))
        | .error e => return ← abort ps e
    let mut msgs := #[]
    let mut logs := #[]
    let mut touched : Array Nat := #[]
    let cap := p.frontEnd.codeSharedLinesPerKCycle.value * (stop - t)
    let ccap := p.frontEnd.constSharedLinesPerKCycle.value * (stop - t)
    let mut refills : Array Nat := Array.replicate gpcSize.size 0
    let mut misses : Array Nat := Array.replicate gpcSize.size 0
    for x in reports do
      let g := gpcOfSm[x.sm]!
      if g < refills.size then
        refills := refills.modify g (· + x.codeRefills)
        misses := misses.modify g (· + x.constMisses)
    codeShared := (Array.range nSms).map fun i =>
      let d := (refills[gpcOfSm[i]!]?).getD 0
      if cap == 0 then 1000 else max 1000 (d * 1000000 / cap)
    constShared := (Array.range nSms).map fun i =>
      let d := (misses[gpcOfSm[i]!]?).getD 0
      if ccap == 0 then 1000 else max 1000 (d * 1000000 / ccap)
    for x in reports do
      resident := resident.set! x.sm x.resident
      earliest := earliest.set! x.sm x.earliest
      doneCtas := doneCtas + x.doneCtas
      returned := returned ++ x.returned
      for (psm, pci, cl, rk, bytes) in x.placed do
        mem := mem.addCtaL2 psm pci cl rk bytes (reservedInit p k (cx * cy * cz) rk)
        ctasOn := ctasOn.modify psm (max (pci + 1))
      -- A finished CTA leaves the directory, as it left the worker's copy when it finished: kept,
      -- the directory would grow with the launch's CTAs, and each worker copy it each quantum.
      for (psm, pci) in x.exited do
        mem := { mem with dir := mem.dir.remove psm pci }
      msgs := msgs ++ x.msgs
      logs := logs ++ x.logs
      for (cid, at_, d) in x.clusterLog do
        clusterBars := clusterBars.modify cid fun cb =>
          if d == 1 then { cb with arrived := cb.arrived + 1, last := max cb.last at_ }
          else { cb with live := cb.live - 1, arrived := if d == -1 then cb.arrived - 1 else cb.arrived,
                         last := max cb.last at_ }
        touched := touched.push cid
    -- A cluster whose live warps have all arrived completes its phase: its waiters go on
    -- `clusterBarrierCycles` after the last arrival or exit, no earlier than the next quantum
    -- (the cost exceeds the lookahead on every part with clusters, so never later than serially).
    for cid in touched do
      let cb := clusterBars[cid]!
      if cb.arrived > 0 && cb.arrived ≥ cb.live then
        let release := max (cb.last + p.sync.clusterBarrierCycles.value) stop
        clusterBars := clusterBars.set! cid { cb with arrived := 0, phase := cb.phase + 1 }
        releases := releases.push (cid, cb.phase + 1, release)
        mem := { mem with dir := mem.dir.sync cid }
    -- The memory system handed over whole: an early return packs the loop's mutable variables, so
    -- `mem` named on the error path would stay alive through phase B, and every page, chunk and
    -- page table the L2 side wrote would be copied first (a timed B300 spray of scattered stores
    -- spent a fifteenth of its time copying pages). The same at each `performNow` above.
    let mem0 := mem
    mem := default
    let b0 ← if began.isSome then pool.clock else pure none
    match ← pool.phaseB mem0 msgs logs stop with
    | .error e => return ← abort ps e
    | .ok (m', answers, waited) =>
      mem := m'
      waitRm := waitRm + waited
      if let some b0 := b0 then
        if let some b1 := (← pool.clock) then phaseB := phaseB + (b1 - b0)
      for a in answers do
        answersFor := answersFor.modify (wOf a.sm) (·.push a)
        earliest := earliest.modify a.sm fun e => some (min a.stamp (e.getD a.stamp))
    t := stop
    -- Nothing before a later quantum: skip to the quantum it starts in.
    let next := (earliest ++ releases.map (some ·.2.2)).foldl (fun acc x => match acc, x with
      | some a, some b => some (min a b) | none, x => x | a, none => a) none
    if !mem.l2Waiting && doneCtas < ctaCount then
      match next with
      | none =>
        if nextCta ≥ ctaCount && returned.isEmpty then
          return ← abort ps s!"deadlock at cycle {t}: no warp can issue and nothing is in flight"
      | some e =>
        -- Not past a stop (`Launch.untilCycle`): the launch ends at its quantum.
        let e := match l.untilCycle with
          | some u => min e (max u (t + quantum))
          | none => e
        if e > t then
          t := t + (e - t) / quantum * quantum
          mem := { mem with start := t }
  if began.isSome then
    if let some now := (← pool.clock) then pool.say s!"nvgpu-lean: {k.name}: done at cycle {t}{wallSplit now quanta waitA phaseB waitRm}"
  -- The workers hand back their SMs.
  let mut sms : Array Sm := Array.replicate nSms default
  let mut runs : Array St := #[]
  let (_, reps) ← pool.round ps (Array.replicate nW { (default : Cmd) with finish := true })
  for r in reps do
    match r with
    | .error e => return .error e
    | .ok rep =>
      for (si, sm, smm, st) in rep.final do
        sms := sms.set! si sm
        mem := { mem with sms := mem.sms.set! si smm }
        runs := runs.push st
  let mut c : Counters := {}
  let mut printfOut : Array PrintfRecord := #[]
  let mut hazards : Array String := #[]
  let mut traces : Std.HashMap Nat WarpTrace := {}
  let mut tsimEvs : Std.HashMap Nat (Nat × Nat × Nat × ByteArray) := {}
  for r in runs do
    c := c.merge r.c
    tsimEvs := r.tsimEvs.fold (fun acc key v => acc.insert key v) tsimEvs
    printfOut := printfOut ++ r.printfOut
    hazards := hazards ++ r.hazards
    traces := r.traces.fold (fun acc key wt => acc.insert key wt) traces
  printfOut := printfOut.qsort fun a b => a.cycle < b.cycle || (a.cycle == b.cycle && a.sm < b.sm)
  hazards := hazards.extract 0 8
  let toCycles (ps : Nat) : Nat := ps * p.clockMHz.value / 1000000
  -- The launch ends once the L2 side has taken in what its warps sent: stores the SMs let go of
  -- (a bulk store waited for by its reads) still queue at the slices.
  c := { c with cycles := max c.cycles (mem.l2BusyUntil + 1) }
  -- A launch stopped early ran until then: what was still queued is not counted.
  if let some at_ := stopped then c := { c with cycles := at_ }
  c := { c with startCycles := toCycles (p.launch.kernelGapPs.value - p.launch.kernelGapPdlPs.value),
                endCycles := toCycles p.launch.kernelGapPdlPs.value, memory := mem.counters,
                ctasPerSM, tmaBytes := runs.foldl (· + ·.asyncU.copyBytes) 0,
                gmmaInsts := runs.foldl (· + ·.asyncU.mmas) 0
                tensorBusyMax := runs.foldl (fun m r => r.asyncU.tensorBusy.fold (fun m _ v => max m v) m) 0
                tensorMacs := (runs.foldl (fun (acc : Std.HashMap Nat Nat) r =>
                  r.asyncU.macs.fold (fun acc b v => acc.insert b (acc.getD b 0 + v)) acc) {}).toList
                pipeBusyMax := sms.foldl (fun acc sm =>
                  (List.range sm.pipeWork.size).foldl (fun acc i =>
                    acc.modify (i % Pipe.count) (max · sm.pipeWork[i]!)) acc) (Array.replicate Pipe.count 0)
                issueMax := sms.foldl (fun m sm => sm.issued.foldl max m) 0
                unqualified := unqualified k }
  let hex (m : UInt32) : String := String.ofList (Nat.toDigits 16 m.toNat)
  let stoppedWarps : Array String := if stopped.isNone then #[] else Id.run do
    let mut out := #[]
    for si in [0:sms.size] do
      for slot in [0:sms[si]!.slots.size] do
        let s := sms[si]!.slots[slot]!
        if s.w.live != 0 && out.size < 64 then
          let cta := (sms[si]!.ctas[s.cta]?.map (·.id)).getD s.cta
          out := out.push (s!"SM {si} CTA {cta} slot {slot}: lanes at {s.w.places fun q => (k.code[q]?).map (·.pc)}; " ++
            s!"waiting {hex s.w.waiting}")
    return out
  -- Each SM's active cycles, one still holding a CTA (a launch stopped early) counted to the end.
  let active := sms.map fun sm =>
    sm.activeCycles + (if sm.resident > 0 then c.cycles - min c.cycles sm.activeSince else 0)
  let near := mem.cfg.nearPartition
  let parts := (List.range ((near.foldl max 0) + 1)).toArray.map fun q =>
    let xs := (List.range active.size).filterMap fun i => if near[i]? == some q then active[i]? else none
    (xs.foldl (· + ·) 0 / max xs.length 1, xs.foldl max 0)
  c := { c with smActiveMin := active.foldl min (active[0]?.getD 0), smActiveMax := active.foldl max 0,
                smActiveAvg := active.foldl (· + ·) 0 / max active.size 1, smActiveParts := parts }
  let machine := { machine with code := sms.map (·.code.map ({ · with fill := {} })), l2 := mem.l2Tags,
                                clock := machine.clock + c.startCycles + c.cycles + c.endCycles,
                                modules := if firstLoad then k.module :: machine.modules else machine.modules }
  -- An access's thread: a warp's, or an async operation's, named by its issuing warp and pc.
  let who (si slot : Nat) : String :=
    if slot < Memory.RaceCheck.agentSlot 0 then s!"warp slot {slot}" else
    let a := slot - Memory.RaceCheck.agentSlot 0
    match runs.findSome? fun r => (r.asyncU.agents[a]?).filter (·.origin.sm == si) with
    | some g => s!"the async operation of warp slot {g.origin.slot} from {(k.code[g.pc]?.map fun i => s!"pc {i.pc} {i.full}").getD s!"instruction {g.pc}"}"
    | none => s!"async operation {a}"
  let races := (Array.range nSms).flatMap fun si => (mem.races si).map fun r =>
    s!"{r.kind} on {if r.shared then "shared" else "global"} byte {hexAddr r.addr} at cycle {r.at_}, SM {si}, " ++
    s!"CTA index {r.cta}: {who si r.first.1} lane {r.first.2}, then {who si r.second.1} lane {r.second.2}"
  let raceRecords := (Array.range nSms).flatMap fun si => (mem.races si).map fun r =>
    let racer (slot lane : Nat) : Racer :=
      let agent := if slot < Memory.RaceCheck.agentSlot 0 then none else
        runs.findSome? fun run => (run.asyncU.agents[slot - Memory.RaceCheck.agentSlot 0]?).filter (·.origin.sm == si)
      let warpOf (slot : Nat) : Nat := ((sms[si]!.slots[slot]?).map (·.env.ctx.warp)).getD 0
      match agent with
      | some g => { warp := warpOf g.origin.slot, lane, async := (k.code[g.pc]?).map (·.pc) }
      | none => { warp := warpOf slot, lane }
    { kind := r.kind, shared := r.shared, addr := r.addr, cycle := r.at_, sm := si,
      cta := ((sms[si]!.ctas[r.cta]?).map (·.id)).getD 0,
      first := racer r.first.1 r.first.2, second := racer r.second.1 r.second.2 : RaceRecord }
  -- Stores of two CTAs to one global byte: each SM's, then across SMs (`RaceCheck.CrossWrite`).
  let races := Id.run do
    if !l.races then return races
    let mut seen : Std.HashMap Nat (Nat × Nat × Nat × UInt8) := {}
    let mut count := 0
    let mut differ := 0
    let mut examples : Array Memory.CrossWrite := #[]
    for si in [0:nSms] do
      let rc := mem.sms[si]!.race
      count := count + rc.crossCount
      differ := differ + rc.crossDiffer
      examples := examples ++ rc.crossWrites.map fun x =>
        { x with first := (si, x.first.2), second := (si, x.second.2) }
      for (addr, w) in rc.global do
        if let some (sj, c, g, v) := seen.get? addr then
          count := count + 1
          if v != w.value then differ := differ + 1
          if examples.size < Memory.RaceCheck.cap then
            examples := examples.push { addr, first := (sj, c, g), second := (si, w.cta, w.gen), differ := v != w.value }
        seen := seen.insert addr (si, w.cta, w.gen, w.value)
    -- Bytes one CTA read and another stored: each SM's, then a read against another SM's store.
    let mut reads := 0
    let mut readEx : Array Memory.CrossWrite := #[]
    for si in [0:nSms] do
      let rc := mem.sms[si]!.race
      reads := reads + rc.crossReadCount
      readEx := readEx ++ rc.crossReads.map fun x => { x with first := (si, x.first.2), second := (si, x.second.2) }
      for (addr, (c, g)) in rc.globalReads do
        if let some (sj, c', g', _) := seen.get? addr then
          if sj != si then
            reads := reads + 1
            if readEx.size < Memory.RaceCheck.cap then
              readEx := readEx.push { addr, first := (sj, c', g'), second := (si, c, g), differ := false }
    -- A CTA: its SM, its index there and which of that index's CTAs it was (from 0).
    let cta (c : Nat × Nat × Nat) : String := s!"SM {c.1} CTA index {c.2.1} #{c.2.2}"
    let mut races := races
    if count > 0 then
      let ex := examples.toList.take 4 |>.map fun x =>
        s!"{hexAddr x.addr} by {cta x.first} and {cta x.second}{if x.differ then ", values differ" else ""}"
      races := races.push (s!"stores of two CTAs to one global byte: {count} bytes, {differ} with different values; " ++
        String.intercalate "; " ex)
    if reads > 0 then
      let ex := readEx.toList.take 4 |>.map fun x => s!"{hexAddr x.addr} by {cta x.first} and {cta x.second}"
      races := races.push (s!"a global byte one CTA read and another stored, in either order: {reads} bytes; " ++
        String.intercalate "; " ex)
    -- Floating-point atomic additions to one address by several warps: each SM's, then across SMs.
    let mut adders : Std.HashMap Nat Nat := {}
    let mut adds := 0
    let mut addEx : Array Nat := #[]
    for si in [0:nSms] do
      let rc := mem.sms[si]!.race
      adds := adds + rc.floatAddCount
      addEx := addEx ++ rc.floatAddClashes
      for (addr, _) in rc.floatAdds do
        if adders.contains addr && !rc.floatAddClashes.contains addr then
          adds := adds + 1
          if addEx.size < Memory.RaceCheck.cap then addEx := addEx.push addr
        adders := adders.insert addr si
    if adds > 0 then
      races := races.push (s!"floating-point atomic additions to one address from several warps, whose sum " ++
        s!"depends on their order: {adds} addresses; {String.intercalate ", " ((addEx.toList.take 4).map hexAddr)}")
    return races
  return .ok (machine, { global := mem.global, counters := c, printf := printfOut, hazards, races, raceRecords,
                         stoppedAt := stopped, stoppedWarps,
                         traces := (traces.toArray.qsort (·.1 < ·.1)).map (·.2),
                         tsim := if !l.tsim then ByteArray.empty else
                           let launch := Lean.Json.mkObj [
                             ("grid", Lean.toJson [gx, gy, gz]), ("block", Lean.toJson [bx, by_, bz]),
                             ("cluster", Lean.toJson [cx, cy, cz]), ("threads", Lean.toJson threads),
                             ("ctasPerSM", Lean.toJson ctasPerSM), ("warps", Lean.toJson nWarps),
                             ("smemDemand", Lean.toJson (ctasPerSM * smemPerCta)),
                             ("codeBase", Lean.toJson l.codeBase), ("codeLines", Lean.toJson codeLines),
                             ("paramAddr", Lean.toJson paramAddr.toNat),
                             ("paramBytes", Lean.toJson l.params.size), ("kernel", Lean.toJson k.name),
                             ("module", Lean.toJson k.module.toNat), ("localBytes", Lean.toJson k.localBytes),
                             ("unqualified", Lean.toJson (unqualified k)),
                             -- Per cluster rank, the words its CTA's reserved shared memory starts with (a CTA pair's
                             -- allocator state and barrier: `reservedInit`).
                             ("reserved", Lean.toJson ((List.range (cx * cy * cz)).map fun rank =>
                               (reservedInit p k (cx * cy * cz) rank).toList.map fun (off, v) => [off, v.toNat]))]
                           let json := Lean.Json.mkObj [("config", Tsim.config memCfg), ("params", Tsim.params p),
                             ("launch", launch)]
                           let statics := (Array.range k.code.size).map fun i =>
                             let target := match k.code[i]!.operands.toList.getLast? with
                               | some (.target t) => k.code.findIdx? (·.pc == t)
                               | _ => none
                             Tsim.static ByteArray.empty p k.code[i]! fps[i]! sources[i]! constRefs[i]! constIndexed[i]! target
                           Tsim.file json statics ((tsimEvs.toArray.qsort (·.1 < ·.1)).map (·.2)) })

/-- Run the launch on a machine in a given state, to completion: the machine after it, and the
launch's result. SMs run their quanta one after another (`runOnIO` runs them in parallel; the
results are the same). -/
def runOn (p : Params) (machine : Machine) (l : Launch) : Except String (Machine × Result) :=
  Id.run (runOnWith inlinePool p machine l)

/-- `runOn`, with the SMs' quanta on worker threads. -/
def runOnIO (p : Params) (machine : Machine) (l : Launch) : IO (Except String (Machine × Result)) :=
  if l.workers == 1 then runOnWith ioInlinePool p machine l else runOnWith threadPool p machine l

/-- Run the launch on a fresh machine. -/
def run (p : Params) (l : Launch) : Except String Result :=
  (runOn p (Machine.fresh p) l).map (·.2)

/-- `run`, with the SMs' quanta on worker threads. -/
def runIO (p : Params) (l : Launch) : IO (Except String Result) :=
  return (← runOnIO p (Machine.fresh p) l).map (·.2)

end NV.Core
