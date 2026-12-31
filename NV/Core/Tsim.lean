import NV.Core.Params
import NV.Core.Pending
import NV.Core.Memory.Config
import NV.SASS.Footprint
import Lean.Data.Json

/-!
# A launch for `tsim`

`tools/tsim`, the C++ timing core, replays a launch the functional mode ran: it decides when things happen,
and this module tells it what (`tools/tsim/trace.h` reads what is written here). Three parts: the
configuration the engine and the memory system run on (`Memory.Config` as `Config.ofParams` derived it, and
the engine's parameters), each instruction's static timing facts, and each warp's issues with what each one's
effect asked of the machine.
-/

namespace NV.Core.Tsim

open NV NV.SASS Lean

/-! ## Little-endian words -/

def u8 (b : ByteArray) (v : Nat) : ByteArray := b.push v.toUInt8
def u16 (b : ByteArray) (v : Nat) : ByteArray := (b.push (v % 256).toUInt8).push (v / 256 % 256).toUInt8
def u32 (b : ByteArray) (v : Nat) : ByteArray := u16 (u16 b (v % 65536)) (v / 65536 % 65536)
def u64 (b : ByteArray) (v : Nat) : ByteArray := u32 (u32 b (v % 2 ^ 32)) (v / 2 ^ 32 % 2 ^ 32)
def str (b : ByteArray) (s : String) : ByteArray := let bs := s.toUTF8; u32 b bs.size ++ bs
def strs (b : ByteArray) (ss : Array String) : ByteArray := ss.foldl str (u8 b ss.size)
def locs (b : ByteArray) (ls : Array NV.SASS.Loc) : ByteArray := ls.foldl (fun b l => u16 b l.index) (u16 b ls.size)

/-- Per lane an address or none: the lanes' count, a mask of those with one per 32 lanes, then their
addresses. -/
def lanes (b : ByteArray) (as : Array (Option UInt64)) : ByteArray :=
  let b := (List.range ((as.size + 31) / 32)).foldl (fun b k =>
    u32 b ((List.range 32).foldl (fun m j => if (as[32 * k + j]?.join).isSome then m ||| (1 <<< j) else m) 0))
    (u16 b as.size)
  as.foldl (fun b a => match a with | some a => u64 b a.toNat | none => b) b

/-! ## Codes -/

def spaceCode : Space → Nat
  | .global => 0 | .shared => 1 | .sharedCluster => 2 | .«local» => 3 | .tmem => 4 | .const _ => 5 | .param => 6

def semCode : Sem → Nat
  | .weak => 0 | .relaxed => 1 | .acquire => 2 | .release => 3 | .acqRel => 4 | .volatile => 5

def scopeCode : NV.PTX.Scope → Nat
  | .thread => 0 | .cta => 1 | .cluster => 2 | .gpu => 3 | .sys => 4

def atomCode : AtomOp → Nat
  | .add => 0 | .min => 1 | .max => 2 | .inc => 3 | .dec => 4 | .and => 5 | .or => 6 | .xor => 7
  | .exch => 8 | .cas => 9 | .findSetAlign => 10 | .findSet => 11 | .arrive80 => 12

def proxyCode : NV.PTX.Proxy → Nat
  | .generic => 0 | .async => 1 | .texture => 2 | .surface => 3 | .constant => 4 | .tensormap => 5

def groupCode : NV.Async.Group → Nat
  | .cpAsync => 0 | .bulk => 1 | .wgmma => 2 | .tcgen05 => 3

/-- `trace.h`'s `Req`: the request without its data. -/
def req (b : ByteArray) (r : Req) : ByteArray :=
  let (op, sub, words, a, b', c) : Nat × Nat × Nat × Nat × Nat × Nat := match r.op with
    | .ld => (0, 0, 1, 0, 0, 0)
    | .st => (1, 0, 1, 0, 0, 0)
    | .atom o t => (2, atomCode o, t.words, 0, 0, 0)
    | .red o t => (3, atomCode o, t.words, 0, 0, 0)
    | .mbar (.init n ph) => (4, 0, 2, n, ph, 0)
    | .mbar (.arrive n tx drop) => (4, 1, 2, n, tx, if drop then 1 else 0)
    | .mbar (.completeTx n) => (4, 2, 2, n, 0, 0)
    | .mbar .inval => (4, 3, 2, 0, 0, 0)
  let b := u16 (u8 (u8 (u8 b (spaceCode r.space)) op) sub) r.bytes
  let b := u8 (u8 (u8 (u8 b (semCode r.sem)) (scopeCode r.scope)) (proxyCode r.proxy)) words
  let b := strs b r.hint.ops
  let b := lanes (lanes b r.addrs) r.sharedPart
  u32 (u32 (u32 b a) b') c

/-- A synchronizing operation (`trace.h`'s `SyncKind` and operands): the code, a barrier's id and count
(0: the CTA's), a group (an async group; a fence's scope; a proxy fence's proxy), a count, two flags (a
barrier's arrive; a fence's `sc`) and (an async wait's read). -/
def sync (b : ByteArray) (code id count group n : Nat) (flag read : Bool) : ByteArray :=
  u8 (u8 (u32 (u32 (u32 (u32 (u8 b code) id) count) group) n) (if flag then 1 else 0)) (if read then 1 else 0)

def syncOp (b : ByteArray) : SyncOp → ByteArray
  | .bar id cnt arrive => sync b 0 id (cnt.getD 0) 0 0 arrive false
  | .clusterArrive => sync b 1 0 0 0 0 false false
  | .clusterWait => sync b 2 0 0 0 0 false false
  | .fence sc scope => sync b 3 0 0 (scopeCode scope) 0 sc false
  | .proxyFence p => sync b 4 0 0 (proxyCode p) 0 false false
  | .aliasFence => sync b 5 0 0 0 0 false false
  | .asyncCommit g => sync b 6 0 0 (groupCode g) 0 false false
  | .asyncWait g n read => sync b 7 0 0 (groupCode g) n false read

def groupOpt (b : ByteArray) (g : Option NV.Async.Group) : ByteArray :=
  u8 b (match g with | some g => groupCode g | none => 255)

def opt (b : ByteArray) (v : Option Nat) : ByteArray := u32 b (v.getD 0xFFFFFFFF)

/-- A copy (`trace.h`'s `readCopy`): its group, whether it waits for its group's earlier operations, each
move's source, whether it stores register values, and its destinations' store requests, then its signals. -/
def copyRec (b : ByteArray) (c : NV.Async.Copy) : ByteArray :=
  let b := u8 (groupOpt b c.group) (if c.afterGroup then 1 else 0)
  let b := c.moves.foldl (fun b mv =>
    let b := u8 (req b mv.src) (if mv.imm.isEmpty then 0 else 1)
    mv.dsts.foldl (fun b d => req b (mv.store d #[])) (u32 b mv.dsts.size)) (u32 b c.moves.size)
  c.signals.foldl req (u32 b c.signals.size)

/-- An asynchronous operation (`trace.h`'s `readAsync`): its kind, then its requests and the numbers the
async units time it by. A tensor copy is recorded with the copy its map builds (`desc`: the map's words
as the recording run read them); its stores' and an MMA's results are data, not recorded. -/
def asyncOp (b : ByteArray) (op : NV.Async.Op) (desc : Option (Array UInt32)) : ByteArray :=
  match op with
  | .copy c => copyRec (u8 b 0) c
  | .tensor tc => match desc.map tc.build with
    | some (.ok c) => copyRec (groupOpt (req (u8 b 1) tc.desc) tc.group) c
    | _ => u8 b 255
  | .mma m =>
    let b := m.loads.foldl req (u32 (u8 b 2) m.loads.size)
    let b := u8 (u8 (u8 (u32 (u64 b m.macs) m.n) m.inBits) (if m.aRegs then 1 else 0)) (if m.commit then 1 else 0)
    opt (opt (opt (u32 b m.dst) m.src) m.warpInGroup) m.bFrom
  | .mmaT m =>
    let b := m.loads.foldl req (u32 (u8 b 3) m.loads.size)
    let words := m.loads.foldl (fun n r => n + r.addrs.size * NV.words r.bytes) 0
    let stores := m.stores (m.result (Array.replicate words 0))
    let b := stores.foldl req (u32 b stores.size)
    -- Bit 7 of the input width: a K of 96 (`fmaPerCycle4K96`).
    let b := u8 (u32 (u64 b m.macs) m.n) (m.inBits + if m.k96 then 128 else 0)
    let b := match m.accIn with | some (o, n) => u32 (u32 (u8 b 1) o) n | none => u32 (u32 (u8 b 0) 0) 0
    u32 (u32 (u8 (u64 b m.dKey) (if m.paired then 1 else 0)) m.dLoads.1) m.dLoads.2
  | .prefetch _ => u8 b 4
  | .fault _ => u8 b 255

/-- What an issue's effect asked of the machine, for `trace.h`'s `readEvent`: `r` the request a memory
effect builds from the warp as it is at issue. -/
inductive Asked where
  | next | reg | mem (r : Req) | sync (op : SyncOp) | barRed (id : Nat) (count : Option Nat)
  | async (op : NV.Async.Op) | exit

/-- One issue: the code index, the active lanes, those the guard lets run, what it asked, and the extras
(`tryWaitTrue`, an indexed constant operand's line, a `NANOSLEEP`'s nanoseconds). -/
def event (b : ByteArray) (pc m on : Nat) (a : Asked) (tryWaitTrue : Bool := false)
    (constLine : Option Nat := none) (sleepNs : Option Nat := none) (desc : Option (Array UInt32) := none) : ByteArray :=
  let kind := match a with
    | .next => 0 | .reg => 1 | .mem _ => 2 | .sync _ => 3 | .barRed .. => 4 | .async _ => 5 | .exit => 6
  let flags := (if tryWaitTrue then 1 else 0) ||| (if constLine.isSome then 2 else 0) ||| (if sleepNs.isSome then 4 else 0)
  let b := u8 (u8 (u32 (u32 (u32 b pc) m) on) kind) flags
  let b := match constLine with | some l => u32 b l | none => b
  let b := match sleepNs with | some n => u32 b n | none => b
  match a with
  | .mem r => req b r
  | .sync op => syncOp b op
  | .barRed id cnt => sync b 0 id (cnt.getD 0) 0 0 false false
  | .async op => asyncOp b op desc
  | _ => b

/-! ## Static facts -/

/-- Instruction `i`'s static record (`trace.h`'s `readStatic`). -/
def static (b : ByteArray) (p : Params) (i : Instr) (fp : Footprint) (srcs : Array Nat)
    (constRefs : Array (Nat × Nat)) (constIndexed : Option (Nat × Nat × Int)) (target : Option Nat) : ByteArray :=
  let ctrl := i.ctrl
  let bar (x : Option (Fin 6)) : Nat := match x with | some v => v.val | none => 255
  let guard := match i.guard with
    | some (g, _) => (if g.file == .up then Loc.up g.idx else Loc.p g.idx).index
    | none => 0xFFFF
  let b := u32 b i.pc
  let b := strs (str b i.opcode) i.mods
  let b := u8 (u8 (u8 (u8 b ctrl.stall) (if ctrl.yield then 1 else 0)) ctrl.wait) ctrl.reuse
  let b := u16 (u8 (u8 b (bar ctrl.wbar)) (bar ctrl.rbar)) guard
  let b := match p.timing i with
    | some tm =>
      let b := u8 (u8 (u8 b 1) tm.pipe.index) (if tm.holds then 1 else 0)
      u32 (u32 (u32 (u32 (u32 b tm.interval) tm.latency) tm.readRelease) tm.lateRead) tm.guardLatency
    | none => u32 (u32 (u32 (u32 (u32 (u8 (u8 (u8 b 0) 0) 0) 0) 0) 0) 0) 0
  let b := locs (locs (locs b fp.reads) fp.writes) fp.sets
  let b := srcs.foldl u16 (u8 b srcs.size)
  let b := constRefs.foldl (fun b (bank, line) => u32 (u32 b bank) line) (u16 b constRefs.size)
  let b := u32 b (match constIndexed with | some (bank, _, _) => bank | none => 0xFFFFFFFF)
  -- `DEPBAR.LE SBk, n`'s counter and count, `WARPGROUP.DEPBAR.LE gsb0, n`'s count (as `readiness` reads them).
  let (sb, n) : Nat × Nat := if i.opcode != "DEPBAR" then (255, 0) else match i.operands[0]?, i.operands[1]? with
    | some (Operand.name sbk), some (Operand.imm n) => ((sbk.drop 2).toNat?.getD 0, n.toNat)
    | _, _ => (255, 0)
  let wg : Nat := if !(i.opcode == "WARPGROUP" && i.hasMod "DEPBAR") then 0xFFFFFFFF else match i.operands[1]? with
    | some (Operand.imm n) => n.toNat
    | _ => 0xFFFFFFFF
  let b := u32 (u32 (u8 b sb) n) wg
  -- For replaying a try_wait's spin: a branch's target's code index, its guard's negation, whether it names
  -- predicate operands of its own.
  let neg := match i.guard with | some (_, true) => 1 | _ => 0
  let preds := i.operands.any fun
    | .reg ⟨.p, _⟩ _ | .reg ⟨.up, _⟩ _ | .not (.reg ⟨.p, _⟩ _) | .not (.reg ⟨.up, _⟩ _) => true
    | _ => false
  -- A read of the SM clock (1) or the global timer (2): the cycle it issues at is the value it reads (`Exec.specialReg`).
  let clock := if i.operands.any (fun o => o == .name "SR_CLOCKLO" || o == .name "SR_CLOCKHI") then 1
    else if i.operands.any (fun o => o == .name "SR_GLOBALTIMERLO" || o == .name "SR_GLOBALTIMERHI") then 2 else 0
  u8 (u8 (u8 (opt b target) neg) (if preds then 1 else 0)) clock

/-! ## Configuration -/

private def n (v : Nat) : Json := toJson v
private def rate (r : Rate) : Json := Json.mkObj [("units", n r.units), ("cycles", n r.cycles)]
private def arr (xs : Array Nat) : Json := Json.arr (xs.map n)

/-- The memory system's derived timing, every field `Memory.Config` has. -/
def config (c : Memory.Config) : Json := Json.mkObj [
  ("smsps", n c.smsps), ("nearPartition", arr c.nearPartition), ("sectorBytes", n c.sectorBytes),
  ("lineBytes", n c.lineBytes), ("banks", n c.banks), ("bankBytes", n c.bankBytes), ("mioDepth", n c.mioDepth),
  ("lsuInterval", n c.lsuInterval), ("addressInterval", n c.addressInterval), ("storeRegCycles", n c.storeRegCycles),
  ("subLoadBytes", n c.subLoadBytes), ("subStoreBytes", n c.subStoreBytes),
  ("wavefrontCycles", n c.wavefrontCycles), ("l1Sets", n c.l1Sets), ("l1Ways", n c.l1Ways), ("l1Mshrs", n c.l1Mshrs),
  ("l1TagSectors", n c.l1TagSectors), ("storeInvalidates", toJson c.storeInvalidates), ("front", n c.front),
  ("backL1", n c.backL1), ("backShared", n c.backShared), ("out", arr c.out), ("back", arr c.back),
  ("dramExtra", n c.dramExtra), ("codeDramReads", n c.codeDramReads), ("slices", n c.slices),
  ("partitions", n c.partitions), ("farCopies", toJson c.farCopies), ("l2Sets", n c.l2Sets), ("l2Ways", n c.l2Ways),
  ("channels", n c.channels), ("slice", rate c.slice), ("xbar", rate c.xbar), ("gpcOf", arr c.gpcOf),
  ("gpcs", n c.gpcs), ("tpcs", n c.tpcs), ("gpcLink", rate c.gpcLink), ("tpcLink", rate c.tpcLink),
  ("sliceRead", n c.sliceRead), ("sliceWrite", n c.sliceWrite), ("xbarWrite", rate c.xbarWrite),
  ("xbarWriteBytes", n c.xbarWriteBytes), ("xbarRed", n c.xbarRed), ("far", rate c.far), ("channel", rate c.channel),
  ("turnBytes", n c.turnBytes), ("dramBanks", n c.dramBanks), ("bankCycles", n c.bankCycles), ("refreshInterval", n c.refreshInterval),
  ("refreshCycles", n c.refreshCycles), ("chanShift", n c.chanShift), ("dramSchedQueue", n c.dramSchedQueue), ("l2Mshrs", n c.l2Mshrs), ("dramQueue", n c.dramQueue),
  ("atom", rate c.atom),
  ("atomCycles", n c.atomCycles), ("dsmem", rate c.dsmem), ("dsmemOut", n c.dsmemOut), ("dsmemBack", n c.dsmemBack),
  ("pairOut", n c.pairOut), ("pairBack", n c.pairBack), ("smemAtomInterval", n c.smemAtomInterval),
  ("wideLoadCycles", n c.wideLoadCycles), ("wideLoadLatency", n c.wideLoadLatency),
  ("tmemLatency", n c.tmemLatency), ("wgmmaOperandData", n c.wgmmaOperandData), ("tryWaitLimit", n c.tryWaitLimit),
  ("tryWaitWake", n c.tryWaitWake), ("lookahead", n c.lookahead)]

/-- The engine's parameters: every one `NV.Core.Engine` reads outside the memory system. -/
def params (p : Params) : Json :=
  let f := p.frontEnd
  let s := p.sync
  let t := p.tensor
  let pairs (xs : List (String × Nat)) : Json := Json.arr (xs.toArray.map fun (k, v) => Json.arr #[toJson k, n v])
  Json.mkObj [
    ("name", toJson p.name), ("sms", n p.sms.value), ("gpcSMs", arr p.gpcSMs.value.toArray), ("smsps", n p.smsps.value),
    ("clockMHz", n p.clockMHz.value), ("maxWarpsPerSM", n p.maxWarpsPerSM.value),
    ("issuePolicy", n (match p.issuePolicy.value with
      | .greedyThenOldest => 0 | .greedyThenYoungest => 1 | .leastRecent => 2 | .greedyThenLeastRecent => 3)),
    ("readRelease", n p.readRelease.value), ("barrierCycles", n p.barrierCycles.value),
    ("barrierArrivalCycles", n p.barrierArrivalCycles.value),
    ("regBanks", n p.regFile.banks.value), ("readPortsPerBank", n p.regFile.readPortsPerBank.value),
    ("reuseEntriesPerBank", n p.regFile.reuseEntriesPerBank.value), ("reuseSlotsPerEntry", n p.regFile.reuseSlotsPerEntry.value),
    ("fetchPerKCycle", n f.fetchPerKCycle.value),
    ("codeCaches", Json.arr (f.codeCaches.value.toArray.map fun (bytes, cyc) => Json.arr #[n bytes, n cyc])),
    ("codePrefetchLines", n f.codePrefetchLines.value), ("codeLaunchBytes", n f.codeLaunchBytes.value),
    ("codeLaunchNearBytes", n f.codeLaunchNearBytes.value), ("codeSharedLinesPerKCycle", n f.codeSharedLinesPerKCycle.value),
    ("takenBranchCycles", n f.takenBranchCycles.value), ("forwardBranchCycles", n f.forwardBranchCycles.value),
    ("indirectMissCycles", n f.indirectMissCycles.value), ("stallZeroInterlocks", toJson f.stallZeroInterlocks.value),
    ("constCacheBytes", n f.constCacheBytes.value), ("constLineBytes", n f.constLineBytes.value),
    ("constMissCycles", n f.constMissCycles.value), ("constMissSwitchCycles", n f.constMissSwitchCycles.value),
    ("constSharedLinesPerKCycle", n f.constSharedLinesPerKCycle.value), ("rotateCtaWarps", toJson f.rotateCtaWarps.value),
    ("wgmmaIssueSharePermille", n t.wgmmaIssueSharePermille.value), ("wgmmaQueueCycles", n t.wgmmaQueueCycles.value),
    ("fmaPerCycle16", n t.fmaPerCycle16.value), ("fmaPerCycle8", n t.fmaPerCycle8.value),
    ("fmaPerCycleTF32", n t.fmaPerCycleTF32.value), ("fmaPerCycle4", n t.fmaPerCycle4.value),
    ("fmaPerCycle4K96", n t.fmaPerCycle4K96.value),
    ("wgmmaLatency", Json.arr (t.wgmmaLatency.value.toArray.map fun (x, y) => Json.arr #[n x, n y])),
    ("wgmmaLatencyRS", Json.arr (t.wgmmaLatencyRS.value.toArray.map fun (x, y) => Json.arr #[n x, n y])),
    ("tcgen05Latency", n t.tcgen05Latency.value), ("tcgen05MinCycles", n t.tcgen05MinCycles.value),
    ("tcgen05CopyCycles", n t.tcgen05CopyCycles.value),
    ("tmaIssueBytesPerSec", n p.tma.issueBytesPerSec.value), ("tmaStoreCreditBytes", n p.tma.storeCreditBytes.value),
    ("wgmmaWaitCycles", n t.wgmmaWaitCycles.value), ("wgmmaPipeSharePermille", n t.wgmmaPipeSharePermille.value),
    ("clusterBarrierCycles", n s.clusterBarrierCycles.value), ("barArriveCycles", n s.barArriveCycles.value),
    ("fenceCycles", pairs s.fenceCycles.value),
    ("fenceDrainCycles", Json.arr (s.fenceDrainCycles.value.toArray.map fun (k, a, b) => Json.arr #[toJson k, n a, n b])),
    ("fenceAfterAccessCycles", pairs s.fenceAfterAccessCycles.value), ("errbarCycles", n s.errbarCycles.value),
    ("printfPs", n s.printfPs.value), ("printfLanePs", n s.printfLanePs.value), ("commitCycles", n s.commitCycles.value),
    ("kernelGapPs", n p.launch.kernelGapPs.value), ("kernelGapPdlPs", n p.launch.kernelGapPdlPs.value),
    ("ctaDispatchCycles", Json.arr #[n p.launch.ctaDispatchCycles.value.1, n p.launch.ctaDispatchCycles.value.2]),
    ("gpcLaunchCycles", n p.launch.gpcLaunchCycles.value), ("ctaRelaunchCycles", n p.launch.ctaRelaunchCycles.value)]

/-- The file `trace.h`'s `Reader.read` reads: its JSON (`config`, `params`, `launch`), the instructions' static
records, and each warp's events (by key `cta * warps + warp`, in key order), each warp's preceded by their bytes. -/
def file (json : Json) (statics : Array ByteArray) (warps : Array (Nat × Nat × Nat × ByteArray)) : ByteArray :=
  let b := "TSIM0003".toUTF8
  let b := str b json.compress
  let b := statics.foldl (· ++ ·) (u32 b statics.size)
  warps.foldl (fun b (cta, warp, count, evs) => u64 (u32 (u32 (u32 b cta) warp) count) evs.size ++ evs) (u32 b warps.size)

/-! ## Another clock -/

/-- `n` bytes from `h`, all of them (a read may return fewer; each that returns any brings one byte at least). -/
private def readExact (h : IO.FS.Handle) (n : Nat) : IO ByteArray := do
  let mut acc := ByteArray.empty
  for _ in [0:n] do
    if acc.size ≥ n then break
    let b ← h.read (n - acc.size).toUSize
    if b.isEmpty then throw (IO.userError s!"tsim recording: {n} bytes expected, {acc.size} read")
    acc := acc ++ b
  return acc

/-- The recording `src` as part `p` (its clock, its facts) would have timed it, written to `dst`: its configuration
and parameters derived again (`Memory.Config.forLaunch`, `params`) for the launch's shared-memory demand and
clusters, its instructions and warps' events as recorded (a functional run's issues do not depend on the clock). One
functional run then times its launches at each launch's own clock. -/
def retime (p : Params) (src dst : System.FilePath) : IO Unit := do
  let h ← IO.FS.Handle.mk src .read
  let magic ← readExact h 8
  unless magic == "TSIM0002".toUTF8 || magic == "TSIM0003".toUTF8 do
    throw (IO.userError s!"{src}: not a TSIM0002 or TSIM0003 recording")
  let nb ← readExact h 4
  let len := nb[0]!.toNat + 256 * (nb[1]!.toNat + 256 * (nb[2]!.toNat + 256 * nb[3]!.toNat))
  let some text := String.fromUTF8? (← readExact h len)
    | throw (IO.userError s!"{src}: its header is not UTF-8")
  let json ← IO.ofExcept (Json.parse text)
  let launch ← IO.ofExcept (json.getObjVal? "launch")
  let demand ← IO.ofExcept (launch.getObjValAs? Nat "smemDemand")
  let cluster ← IO.ofExcept (launch.getObjValAs? (List Nat) "cluster")
  let header := Json.mkObj [("config", config (Memory.Config.forLaunch p demand (cluster.foldl (· * ·) 1))),
    ("params", params p), ("launch", launch)]
  let o ← IO.FS.Handle.mk dst .write
  o.write (str magic header.compress)
  repeat
    let b ← h.read (64 * 1024 * 1024)
    if b.isEmpty then break
    o.write b

end NV.Core.Tsim
