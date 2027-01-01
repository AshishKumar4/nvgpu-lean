import Std.Data.HashMap
import NV.Core.Heap
import NV.Core.Memory.Config
import NV.Core.Memory.Tags
import NV.Core.Memory.Race
import NV.Take

/-!
# The SM's side of the memory system

One SM's memory pipeline: its sub-partitions' MIO queues, the address and LSU ports, the
coalescer, the L1 tag stage with its MSHRs, the data port where shared memory and L1 hits are
served, its CTAs' shared memory and its warps' local memory, and its crossbar and SM-to-SM ports.
An SM runs alone for a quantum (phase A): what it sends off the SM leaves stamped in `outbox`,
what it does to the request machine is recorded in `log`, and what reaches it was stamped by the
L2 half at least a quantum earlier.

Data. A shared or local access performs at the data port, on the SM's own copy of the CTA's
shared memory (the request machine replays it in phase B and must agree). An L1 hit performs at
the tag stage on the global memory as it was when the quantum began; it is refused (sent on as a
miss) while the SM has a request to the same sector unanswered, so an SM's accesses to a sector
stay in issue order, and anything that could causally precede the hit crossed between SMs, which
takes at least a quantum, so is in that memory. Every other global access performs at its L2
slice (`NV.Core.Memory.L2`), reached by every request of the SM to a line along one path, in
order.
-/

namespace NV.Core.Memory

open NV

/-- A request on the SM. -/
structure ReqState where
  origin : Origin
  req : Req
  resp : Resp
  /-- Parts (lines, shared requests, cluster peers) not yet back. -/
  parts : Nat := 0
  ready : Nat := 0
  fence : Bool := false
  /-- From the SM's async unit: no MIO queue, no L1, not ordered by the warp's fences. -/
  async : Bool := false
  /-- A tensor-core operand read (`wgmma`'s and `tcgen05.mma`'s shared-memory A and B): through the
  tensor core's own port into shared memory (`SmRes.tensor`), not the data stage. -/
  tensor : Bool := false
  /-- The warpgroup MMA's shares that read this operand together (B: the four warps'), each
  charged its share of the port time. -/
  tensorShares : Nat := 1
  /-- A warpgroup MMA's operand read (not `tcgen05.mma`'s). -/
  wgmma : Bool := false
  /-- For an async request, the async unit's operation it belongs to. -/
  op : Nat := 0
  /-- The cycle its instruction issued, which the pipeline's latencies count from. -/
  issued : Nat := 0
  /-- Parts not yet past the SM's ordering point. -/
  toOrder : Nat := 0
  /-- An instruction-cache refill (`issueCode`): timed through the L2, no lane performs. -/
  code : Bool := false
  /-- The cycle its last data left the SM for the L2 (stores, reductions). -/
  departAt : Nat := 0
  /-- A `try_wait` held at the data port (`SmMem.parked`): the cycle it returns false at. -/
  heldUntil : Option Nat := none
  deriving Inhabited

/-- A GPU- or system-scope fence (`SmMem.fence` with `sm`) waiting for the SM's memory requests in
flight at its issue, all warps': how many have not delivered, the time it delivers at given the
last of them delivered, and that time from its own warp's requests once they have. -/
structure Gate where
  left : Nat
  atSm : Nat → Nat
  last : Nat := 0
  warpAt : Option Nat := none

/-- A `try_wait` held at the data port while its barrier stays in the phase it waits past, with
what its data-port event needs to look again. -/
structure Held where
  req : Nat
  cta : Nat
  lanes : Array Nat
  key : Key
  r : Req
  /-- The cycle it returns false at (`Config.tryWaitLimit` after it first arrived). -/
  deadline : Nat
  deriving Inhabited

/-- A line request of the SM waiting for its answer. -/
structure Txn where
  req : Nat
  line : Nat
  sectors : Nat
  /-- The sectors whose L1 miss it fills. -/
  fills : Nat := 0
  write : Bool
  /-- Loads merged into it: their requests and the lanes that perform when it arrives. -/
  waiters : Array (Nat × Array Nat) := #[]
  deriving Inhabited

/-- What a fence waited for last (`SmMem.fence`): loads, a write, or a global atomic. -/
inductive Drained where
  | load | write | atomic
  deriving Inhabited, BEq

/-- What request `r` is to a fence behind it. -/
def Drained.of (r : Req) : Drained :=
  if r.space == .global && r.op.isAtom then .atomic else if r.op.writes then .write else .load

/-- A warp's requests on the SM, for fences, release/acquire and barriers. -/
structure WarpMem where
  /-- Requests not yet past the SM's ordering point (tag stage, data port, network port). -/
  unordered : Nat := 0
  queued : Nat := 0
  inflight : Nat := 0
  acquiring : Nat := 0
  /-- Global atomics among them, and other writes. -/
  writes : Nat := 0
  stores : Nat := 0
  /-- Fences waiting for the warp to drain: their ids and the cycle each delivers at given the
  cycle the warp drained. -/
  fences : Array (Nat × (Nat → Nat)) := #[]
  deriving Inhabited

/-- The SM's rate-limited resources, each one `Port` of `SmMem.ports`. -/
inductive SmRes where
  /-- A sub-partition's address calculation, one instruction per `addressInterval`. -/
  | addr (q : Nat)
  /-- The LSU: one instruction per `lsuInterval` from all sub-partitions. -/
  | lsu
  /-- The L1 tag stage: one line per cycle. -/
  | tag
  /-- The L1/shared data stage: one wavefront per `wavefrontCycles`. -/
  | data
  /-- The crossbar port, towards the L2 and back. -/
  | xout | xin
  /-- The port into the SM-to-SM network, and back. -/
  | dsOut | dsIn
  /-- The tensor core's operand port into shared memory (`tcgen05.mma`'s A and B): one 128-byte
  wavefront a cycle, apart from the data stage the warps' loads and stores take. -/
  | tensor
  deriving Repr, Inhabited, DecidableEq

/-- Cycles the tag stage spends on one line's access: its sectors at `l1TagSectors` per cycle. -/
def tagCycles (c : Config) (g : LineAccess) : Nat :=
  max 1 ((popcount g.sectors + c.l1TagSectors - 1) / max 1 c.l1TagSectors)

def SmRes.index (c : Config) : SmRes → Nat
  | .addr q => q
  | .lsu => c.smsps
  | .tag => c.smsps + 1
  | .data => c.smsps + 2
  | .xout => c.smsps + 3
  | .xin => c.smsps + 4
  | .dsOut => c.smsps + 5
  | .dsIn => c.smsps + 6
  | .tensor => c.smsps + 7

def SmRes.count (c : Config) : Nat := c.smsps + 8

/-- What a resource serves per cycle: instructions, lines and wavefronts are whole cycles of work;
the network ports move bytes. -/
def SmRes.rate (c : Config) : SmRes → Rate
  | .addr _ | .lsu | .tag | .data | .tensor => { units := 1 }
  | .xout => c.xbarWrite
  | .xin => c.xbar
  | .dsOut | .dsIn => c.dsmem

inductive SmEv where
  /-- The LSU takes the next request from the sub-partitions' MIO queues. -/
  | dispatch
  /-- One line of a global or local request at the tag stage. -/
  | tag (req : Nat) (g : LineAccess)
  /-- A shared request (or the part `key` of a cluster request for this SM's own CTA) at the data
  port, for CTA `cta`. -/
  | bank (req cta : Nat) (lanes : Array Nat) (key : Key) (r : Req)
  /-- Another SM's cluster request part at the data port. -/
  | remote (x : PeerReq)
  /-- A tensor-memory request's lanes, at the SM's tensor memory. -/
  | tmem (req : Nat) (lanes : Array Nat)
  /-- A warpgroup MMA's operand read takes the data stage for `cycles`
  (`Config.wgmmaOperandData`). -/
  | dataShare (cycles : Nat)
  /-- Held `try_wait` `req` on CTA `cta`'s barrier at `addr` reaches its limit `deadline`. -/
  | tryWaitEnd (cta addr req deadline : Nat)
  /-- A cluster request part leaving for another SM. -/
  | send (x : PeerReq)
  /-- A message from the other half arriving. -/
  | arrive (m : Msg)
  | done (req : Nat)
  deriving Inhabited

/-- Where the CTAs of clusters run: `(cluster, rank)` ↦ `(sm, cta)`, and back. The engine places
CTAs; the SMs only read it. In a launch without clusters (`solo`) each CTA is its own cluster of
one, its only rank itself: nothing is kept, so the directory the master sends every worker each
quantum does not grow with the launch's CTAs. `synced`: the clusters a `barrier.cluster` phase has
completed in, so every CTA of theirs has started (the master's, as it completes the phase). -/
structure Directory where
  slot : Std.HashMap (Nat × Nat) (Nat × Nat) := {}
  rank : Std.HashMap (Nat × Nat) (Nat × Nat) := {}
  solo : Bool := false
  synced : Std.HashSet Nat := {}
  deriving Inhabited

namespace Directory

/-- CTA `cta` of SM `sm` is rank `rank` of cluster `cluster`. -/
def add (d : Directory) (cluster rank sm cta : Nat) : Directory :=
  if d.solo then d else
  let { slot, rank := ranks, solo, synced } := d
  { slot := slot.insert (cluster, rank) (sm, cta), rank := ranks.insert (sm, cta) (cluster, rank), solo,
    synced }

/-- A `barrier.cluster` phase of cluster `cluster` has completed. -/
def sync (d : Directory) (cluster : Nat) : Directory :=
  if d.solo then d else { d with synced := d.synced.insert cluster }

/-- CTA `cta` of SM `sm` has finished: no peer reaches it, while its rank stays known for its own
requests still in flight. -/
def remove (d : Directory) (sm cta : Nat) : Directory :=
  match d.rank.get? (sm, cta) with
  | some k => { d with slot := d.slot.erase k }
  | none => d

end Directory

structure SmMem where
  cfg : Config
  sm : Nat
  /-- Per CTA index on this SM: its shared memory. -/
  shared : Array Store := #[]
  /-- The SM's tensor memory (`Space.tmem`), allocated on its first write. -/
  tmem : Store := Store.empty 0 Space.tmemBytes
  /-- Per warp slot: each lane's local memory; per CTA its warps. -/
  locals : Std.HashMap Nat (Array Store) := {}
  ctaWarps : Std.HashMap Nat (Array Nat) := {}
  /-- CTAs removed while requests of theirs were in flight; freed when those deliver. -/
  retired : Std.HashMap Nat Unit := {}
  ctaInflight : Std.HashMap Nat Nat := {}
  reqs : Array ReqState := #[]
  freeReqs : Array Nat := #[]
  /-- Ids delivered by the current `advance`, reusable from the next one, so the ids of one batch
  of deliveries stay distinct while the caller answers them. -/
  delivered : Array Nat := #[]
  txns : Array Txn := #[]
  freeTxns : Array Nat := #[]
  events : Heap SmEv := {}
  /-- Per sub-partition and queue (`queueOf`: shared memory's MIO queue 0, apart from the global
  and local accesses' LG queue 1; index `2 * q + queue`): accepted requests not yet dispatched,
  and slots taken by issued instructions whose requests have not arrived yet. -/
  mio : Array (Array Nat)
  reserved : Array Nat
  armed : Bool := false
  rr : Nat := 0
  /-- When the shared stores dispatched so far leave the data stage: a store waits in its queue
  behind them, not behind the loads' and the tensor core's backlog there. -/
  storesFree : Nat := 0
  warps : Std.HashMap Nat WarpMem := {}
  /-- Per warp slot: when its last request delivered, and what it was (`fence`). -/
  lastDone : Std.HashMap Nat (Nat × Drained) := {}
  ports : Array Port
  l1 : Tags
  /-- Line ↦ the transactions filling it, each with the sectors it fills. -/
  mshr : Std.HashMap Nat (Array (Nat × Nat)) := {}
  /-- Lines with a load waiting for an MSHR, or a write waiting for loads merged into a fill, and that
  request: every other request to the line waits behind it. -/
  mshrBlocked : Std.HashMap Nat Nat := {}
  /-- Lines with requests sent back from the tag stage (`tagStage`), each line's in the order they first came
  back: one sent back never passes an earlier one, nor does a request coming to the line while any waits. -/
  lineWait : Std.HashMap Nat (Array Nat) := {}
  /-- Sector ↦ the SM's requests to it sent to the L2 and not answered, and of those the writes. -/
  pending : Std.HashMap Nat Nat := {}
  pendingWrites : Std.HashMap Nat Nat := {}
  outbox : Array (Stamped Msg) := #[]
  /-- Per line, the last cycle a write of this SM to it occupies the crossbar port: a later request
  to the line leaves no earlier, so it reaches the L2 behind the write (`sendLine`). -/
  writeOut : Std.HashMap Nat Nat := {}
  /-- Line ↦ when the latest request routed to it reaches the tag stage (`tagAt`): a later request's line
  reaches it no sooner, so the SM's accesses to a line come to the tag stage in the order it routed them. -/
  lastTag : Std.HashMap Nat Nat := {}
  /-- The data-race check (`Config.races`): its state, kept only when on. -/
  race : RaceCheck := {}
  /-- Per CTA and barrier address, the `try_wait`s held on it (`bankStage`). -/
  held : Std.HashMap (Nat × Nat) (Array Held) := {}
  /-- GPU-scope fences waiting for the SM's requests (`Gate`), and per request the fences it holds. -/
  gates : Std.HashMap Nat Gate := {}
  gating : Std.HashMap Nat (Array Nat) := {}
  log : Array (Stamped Log) := #[]
  seq : Nat := 0
  counters : Counters := {}
  deriving Inhabited

namespace SmMem

def init (c : Config) (sm : Nat) : SmMem :=
  { cfg := c, sm, mio := Array.replicate (2 * c.smsps) #[], reserved := Array.replicate (2 * c.smsps) 0,
    ports := Array.replicate (SmRes.count c) {}, l1 := Tags.empty c.l1Sets c.l1Ways }

/-- CTA `cta` starts with `bytes` of shared memory. -/
def addCta (m : SmMem) (cta bytes : Nat) (init : Array (Nat × UInt32) := #[]) (reserved := 0) : SmMem :=
  let s := init.foldl (fun s (off, w) => if off + 4 ≤ bytes then s.writeWord off w else s) (Store.empty 0 bytes)
  -- Grown within the update: grown before it, while the record still held it, the SM's every CTA's
  -- shared memory was copied for each CTA.
  let n := m.shared.size
  { m with shared := (m.shared ++ Array.replicate (cta + 1 - n) (Store.empty 0 0)).set! cta s,
           race := if m.cfg.races then m.race.newCta cta reserved else m.race }

/-- Warp `slot` of CTA `cta` starts, each lane with `bytes` of local memory. -/
def addWarp (m : SmMem) (cta slot bytes : Nat) : SmMem :=
  { m with race := if m.cfg.races then m.race.start slot else m.race,
           locals := m.locals.insert slot (Array.replicate 32 (Store.empty 0 bytes)),
           ctaWarps := m.ctaWarps.insert cta ((m.ctaWarps.getD cta #[]).push slot) }

private def free (m : SmMem) (cta : Nat) : SmMem :=
  let ws := m.ctaWarps.getD cta #[]
  { m with shared := m.shared.set! cta (Store.empty 0 0),
           locals := ws.foldl (fun h w => h.erase w) m.locals,
           ctaWarps := m.ctaWarps.erase cta, retired := m.retired.erase cta }

/-- CTA `cta` has finished: its memory is freed once its requests in flight have delivered. -/
def removeCta (m : SmMem) (cta : Nat) : SmMem :=
  if m.ctaInflight.getD cta 0 == 0 then m.free cta else { m with retired := m.retired.insert cta () }

/-- The queue a request of `space` waits in: shared memory's (MIO, 0) or the global and local
accesses' (LG, 1), apart, so a shared store held for the data stage does not hold a global load
(wgmio on the GH200: an LDG chain beside an STS.128 stream runs 13% slower). -/
def queueOf (space : Space) : Nat :=
  match space with
  | .shared | .sharedCluster => 0
  | _ => 1

/-- Whether sub-partition `q`'s queue `queue` has room. -/
def accepts (m : SmMem) (q : Nat) (queue : Nat) : Bool :=
  m.mio[2 * q + queue]!.size + m.reserved[2 * q + queue]! < m.cfg.mioDepth

/-- A memory instruction of CTA `cta` issued on sub-partition `q` takes a slot in its queue; its
request, which `issue` brings later, fills it. The CTA's memory is kept from then on. -/
def reserve (m : SmMem) (q cta queue : Nat) : SmMem :=
  { m with reserved := m.reserved.modify (2 * q + queue) (· + 1),
           ctaInflight := m.ctaInflight.insert cta (m.ctaInflight.getD cta 0 + 1) }

/-- Whether every request warp `slot` has issued is past the SM's ordering point, so the SM's later
accesses, by any warp, follow it: a barrier may count the warp's arrival. -/
def ordered (m : SmMem) (slot : Nat) : Bool := (m.warps.get? slot).all (·.unordered == 0)

def next (m : SmMem) : Option Nat := m.events.minKey?

private def push (m : SmMem) (t : Nat) (e : SmEv) : SmMem := { m with events := m.events.push t e }

private def take (m : SmMem) (r : SmRes) (t n : Nat) : Nat × Nat × SmMem :=
  let i := r.index m.cfg
  let (s, l, p) := m.ports[i]!.take (r.rate m.cfg) t n
  (s, l, { m with ports := m.ports.set! i p })

private def alloc (m : SmMem) (r : ReqState) : SmMem × Nat :=
  match m.freeReqs.back? with
  | some i => ({ m with freeReqs := m.freeReqs.pop, reqs := m.reqs.set! i r }, i)
  | none => let i := m.reqs.size; ({ m with reqs := m.reqs.push r }, i)

private def allocTxn (m : SmMem) (x : Txn) : SmMem × Nat :=
  match m.freeTxns.back? with
  | some i => ({ m with freeTxns := m.freeTxns.pop, txns := m.txns.set! i x }, i)
  | none => let i := m.txns.size; ({ m with txns := m.txns.push x }, i)

private def modReq (m : SmMem) (id : Nat) (f : ReqState → ReqState) : SmMem :=
  { m with reqs := m.reqs.modify id f }

private def warp (m : SmMem) (slot : Nat) : WarpMem := m.warps.getD slot {}

private def setWarp (m : SmMem) (slot : Nat) (w : WarpMem) : SmMem :=
  if w.unordered == 0 && w.queued == 0 && w.inflight == 0 && w.acquiring == 0 && w.fences.isEmpty then
    { m with warps := m.warps.erase slot }
  else { m with warps := m.warps.insert slot w }

private def record (m : SmMem) (t : Nat) (e : Log) : SmMem :=
  { m with log := m.log.push { stamp := t, sm := m.sm, seq := m.seq, body := e }, seq := m.seq + 1 }

private def send (m : SmMem) (t : Nat) (msg : Msg) : SmMem :=
  { m with outbox := m.outbox.push { stamp := t, sm := m.sm, seq := m.seq, body := msg }, seq := m.seq + 1 }

/-- Make sure the LSU will look at the queues at `t` or later. -/
private def arm (m : SmMem) (t : Nat) : SmMem :=
  if m.armed then m
  else { (m.push (max t m.ports[SmRes.lsu.index m.cfg]!.free) .dispatch) with armed := true }

private def agent (m : SmMem) (r : ReqState) : Agent :=
  if r.async then .async m.sm r.origin.cta r.op else .warp m.sm r.origin.slot r.origin.cta

/-- Warp `slot`'s held `try_wait`s answer now (`bankStage`), ahead of a request of the warp
passing the LSU after its wait (a cp.async's copy starting late): the request machine performs a
thread's accesses after its earlier acquire. -/
private def releaseHeld (m : SmMem) (t slot : Nat) : SmMem := Id.run do
  if m.held.isEmpty then return m
  let mut m := m
  for (k, hs) in m.held.toList do
    let (mine, rest) := hs.partition fun h => m.reqs[h.req]!.origin.slot == slot
    if mine.isEmpty then continue
    m := { m with held := if rest.isEmpty then m.held.erase k else m.held.insert k rest }
    for h in mine do
      m := (m.modReq h.req fun q => { q with heldUntil := some t }).push t (.bank h.req h.cta h.lanes h.key h.r)
  return m

/-- Accept a request from warp `o` at cycle `t` into its sub-partition's MIO queue. Its
instruction issued at `issued`; the pipeline's latencies count from there. -/
def issue (m : SmMem) (t : Nat) (o : Origin) (r : Req) (issued : Nat := t) : SmMem × Nat :=
  let m := if m.cfg.races then { m with race := m.race.access issued o.cta o.slot r } else m
  let (m, id) := m.alloc { origin := o, req := r, resp := Array.replicate (r.addrs.size * words r.bytes) 0,
                           issued }
  let m := match r.op with
    | .mbar (.arrive ..) => if m.cfg.races then { m with race := m.race.mbarArrive o.slot id } else m
    | _ => m
  let qi := 2 * o.smsp + queueOf r.space
  let m := { m with mio := m.mio.modify qi (·.push id) }
  -- The engine reserved the slot (and counted the request against its CTA) at issue.
  let m := if m.reserved[qi]! > 0 then { m with reserved := m.reserved.modify qi (· - 1) }
    else { m with ctaInflight := m.ctaInflight.insert o.cta (m.ctaInflight.getD o.cta 0 + 1) }
  let w := m.warp o.slot
  let kind := Drained.of r
  let m := m.setWarp o.slot { w with queued := w.queued + 1, unordered := w.unordered + 1,
                                     writes := w.writes + (if kind == .atomic then 1 else 0),
                                     stores := w.stores + (if kind == .write then 1 else 0) }
  (m.arm t, id)

/-- Fence `f` may go at `at_` as far as its own warp's requests go: now, or once its `Gate` opens. -/
private def letGo (m : SmMem) (f at_ : Nat) : SmMem :=
  match m.gates.get? f with
  | none => m.push at_ (.done f)
  | some g =>
    if g.left == 0 then { m with gates := m.gates.erase f }.push (max at_ (g.atSm g.last)) (.done f)
    else { m with gates := m.gates.insert f { g with warpAt := some at_ } }

/-- Request `id` has delivered at `t`: the fences it held (`Gate`) count it, and those with
nothing more to wait for go. -/
private def ungate (m : SmMem) (t id : Nat) : SmMem := Id.run do
  let some fs := m.gating.get? id | return m
  let mut m := { m with gating := m.gating.erase id }
  for f in fs do
    let some g := m.gates.get? f | continue
    let g := { g with left := g.left - 1, last := max g.last t }
    match g.left, g.warpAt with
    | 0, some w => m := { m with gates := m.gates.erase f }.push (max w (g.atSm g.last)) (.done f)
    | _, _ => m := { m with gates := m.gates.insert f g }
  return m

/-- A fence from warp `o` at `t` costing `cost` cycles of its own (`SyncParams.fenceCycles`): it
delivers `cost` cycles after every earlier request of the warp has delivered or, with `drain`
(`SyncParams.fenceDrainCycles`: after loads, after writes), `cost` cycles after it issues or,
if later, `drain`'s cycles after the warp's last request delivered, an atomic's or another's (an
atomic no fence has followed yet and already delivered: from now).

A GPU- or system-scope fence (`sm`) waits as well for every global or local request in flight on
the SM at its issue, every warp's, delivering as it would after its own warp's last load then:
on an H100 and a B300 a `MEMBAR.ALL.GPU` after a CTA's loads have all arrived took as long past
them with one CTA an SM whatever the loads (H100 1629 cycles at four loads a thread, 1703 at
one; B300 1851, 1986), and longer with more CTAs an SM, whose loads were in flight (H100 2711 at
two, 4665 at four; B300 2540, 3800: measurements/h100-sxm5/out/probes-dramgap.txt,
measurements/b300/out/probes-dramgap.txt). -/
def fence (m : SmMem) (t : Nat) (o : Origin) (cost : Nat) (drain : Option (Nat × Nat) := none)
    (floor : Nat := 0) (sm : Bool := false) : SmMem × Nat :=
  let (m, id) := m.alloc { origin := o, req := default, resp := #[], fence := true }
  let held := if !sm then #[] else (Array.range m.reqs.size).filter fun i =>
    let r := m.reqs[i]!
    i != id && !r.fence && !r.code && !r.async && (r.req.space == .global || r.req.space == .local) &&
      r.req.addrs.size > 0
  let m := if held.isEmpty then m else
    let atSm (d : Nat) := max (t + cost + floor) (d + (drain.map (·.1)).getD cost)
    { m with gates := m.gates.insert id { left := held.size, atSm },
             gating := held.foldl (fun g i => g.insert i ((g.getD i #[]).push id)) m.gating }
  let w := m.warp o.slot
  -- After a write other than an atomic, the fence's own cost follows the drain as without `drain`;
  -- `floor` cycles more than its own cost after it issues, at the least.
  let at_ (d : Nat) (kind : Drained) : Nat := match drain, kind with
    | some (afterLoad, _), .load => max (t + cost + floor) (d + afterLoad)
    | some (_, afterAtomic), .atomic => max (t + cost + floor) (d + afterAtomic)
    | _, _ => max (t + cost + floor) (d + cost)
  if w.queued == 0 && w.inflight == 0 then
    -- An atomic the warp's last request was, not yet behind a fence, holds this one its cycles
    -- after an atomic from now: the warp saw it complete only after it was delivered.
    let (d, kind) := m.lastDone.getD o.slot (0, .load)
    let m := { m with lastDone := m.lastDone.insert o.slot (d, .load) }
    let d := if kind == .load then d else t
    (m.letGo id (if drain.isSome then at_ d kind else t + cost + floor), id)
  else
    let kind : Drained := if w.writes > 0 then .atomic else if w.stores > 0 then .write else .load
    (m.setWarp o.slot { w with fences := w.fences.push (id, fun d => at_ d kind) }, id)

/-- One part of request `id` is back, ready at `ready`. -/
private def complete (m : SmMem) (id ready : Nat) : SmMem :=
  let m := m.modReq id fun r => { r with parts := r.parts - 1, ready := max r.ready ready }
  let r := m.reqs[id]!
  if r.parts == 0 then m.push r.ready (.done id) else m

/-- Write lane `lane`'s response words into request `id`. -/
private def answerLane (m : SmMem) (id lane : Nat) (ws : Array UInt32) : SmMem :=
  let n := words m.reqs[id]!.req.bytes
  m.modReq id fun r =>
    let resp := (List.range ws.size).foldl (fun resp j => resp.set! (lane * n + j) ws[j]!) r.resp
    { r with resp }

/-- One of request `id`'s parts has passed the SM's ordering point (the tag stage, the data port,
the network port); once all have, the warp's barrier arrivals no longer wait for it. -/
private def passed (m : SmMem) (id : Nat) : SmMem :=
  let m := m.modReq id fun r => { r with toOrder := r.toOrder - 1 }
  let r := m.reqs[id]!
  if r.toOrder == 0 && !r.async then
    let w := m.warp r.origin.slot
    m.setWarp r.origin.slot { w with unordered := w.unordered - 1 }
  else m

/-- Perform `lanes` of `key`'s request `r` on store `s` as the request machine does, recording
them; the request `id`'s response gets their words. -/
private def performOn (m : SmMem) (t : Nat) (s : Store) (cta id : Nat) (key : Key) (r : Req)
    (lanes : Array Nat) (writes : Bool) (answer := true) :
    Except String (SmMem × Store × Array (Nat × Array UInt32)) := do
  let mut m := m
  let mut s := s
  let mut out := #[]
  let mut reads : Array (Nat × List UInt8) := #[]
  for lane in lanes do
    let some l := Flat.loc cta r lane | continue
    -- Writing, the store is handed over (its only reference), so it is written in place.
    let mut read := []
    if writes then
      let (s', rd) ← Flat.perform r lane l s
      s := s'; read := rd
    else
      let (_, rd) ← Flat.perform r lane l s
      read := rd
    reads := reads.push (lane, if r.space == .shared then [] else read)
    -- The race check's synchronization: an mbarrier arrive's release, an acquire read's acquire.
    if m.cfg.races && answer && r.space == .shared then
      if let some (a : UInt64) := r.addrs[lane]! then
        m := match r.op with
          | .mbar (.arrive ..) | .mbar (.completeTx _) => { m with race := m.race.mbarPerformed cta a.toNat id }
          | .ld => if r.sem == Sem.acquire || r.sem == Sem.acqRel then
              { m with race := m.race.acquire cta m.reqs[id]!.origin.slot a.toNat } else m
          | _ => m
    let ws := laneWords r read
    if answer then m := m.answerLane id lane ws
    out := out.push (lane, ws)
  if !reads.isEmpty then m := m.record t (.perform key reads)
  return (m, s, out)

/-- Perform lanes of a local request on the warp's lanes' stores, in issue order per thread
(local memory is thread-private; the request machine does not see it). -/
private def performLocal (m : SmMem) (id : Nat) (r : Req) (lanes : Array Nat) : Except String SmMem := do
  let slot := m.reqs[id]!.origin.slot
  let some ls := m.locals.get? slot | throw "local memory of a warp that is gone"
  let mut m := { m with locals := m.locals.erase slot }
  let mut ls := ls
  let n := words r.bytes
  for lane in lanes do
    let st := ls[lane]!
    ls := ls.set! lane default
    let (st, out) ← st.perform r lane
    ls := ls.set! lane st
    m := m.answerLane id lane (out.extract 0 n)
  return { m with locals := m.locals.insert slot ls }

/-- Whether the head of a warp's queue must wait: anything behind an acquire of the warp in flight
or waiting in the sub-partition's other queue, and a release behind the warp's earlier requests,
those in the other queue and those in flight. -/
private def gated (m : SmMem) (id : Nat) : Bool :=
  let r := m.reqs[id]!
  let w := m.warp r.origin.slot
  let earlier := m.mio[2 * r.origin.smsp + (1 - queueOf r.req.space)]!.filter fun j =>
    m.reqs[j]!.origin.slot == r.origin.slot && m.reqs[j]!.issued < r.issued
  let acquire (j : Nat) := m.reqs[j]!.req.sem == .acquire || m.reqs[j]!.req.sem == .acqRel
  w.acquiring > 0 || earlier.any acquire ||
    ((r.req.sem == .release || r.req.sem == .acqRel) && (!earlier.isEmpty || w.inflight > 0))

/-- The sector index of sector `s` of `line`. -/
private def sectorKey (c : Config) (line s : Nat) : Nat := line * (c.lineBytes / c.sectorBytes) + s

private def countSectors (m : SmMem) (line mask : Nat) (write : Bool) (d : Int) : SmMem := Id.run do
  let c := m.cfg
  let mut m := m
  for s in [0:c.lineBytes / c.sectorBytes] do
    if (mask >>> s) % 2 == 1 then
      let k := sectorKey c line s
      let bump (h : Std.HashMap Nat Nat) :=
        let n := ((h.getD k 0 : Int) + d).toNat
        if n == 0 then h.erase k else h.insert k n
      m := { m with pending := bump m.pending }
      if write then m := { m with pendingWrites := bump m.pendingWrites }
  return m

/-- The sectors of `mask` of `line` that the SM has requests to unanswered (`writes`: writes). -/
private def busy (m : SmMem) (line mask : Nat) (writes : Bool) (atLeast : Nat := 1) : Nat := Id.run do
  let c := m.cfg
  let h := if writes then m.pendingWrites else m.pending
  let mut out := 0
  for s in [0:c.lineBytes / c.sectorBytes] do
    if (mask >>> s) % 2 == 1 && h.getD (sectorKey c line s) 0 ≥ atLeast then out := out ||| (1 <<< s)
  return out

/-- Send a line of request `id` to the L2 at `t`: the crossbar port, then the message. -/
private def sendLine (m : SmMem) (t id : Nat) (g : LineAccess) (fills : Nat) (waiters : Array (Nat × Array Nat) := #[]) :
    SmMem := Id.run do
  let c := m.cfg
  let r := m.reqs[id]!
  let req := r.req
  let write := req.op.writes
  let n := popcount g.sectors
  let bytes := match req.op with
    | .ld => 0
    | .st => n * c.sectorBytes
    | _ => g.lanes.size * req.bytes
  -- Reduction and atomic operands leave at `xbarRed` bytes per cycle, slower than stores' data.
  let cost := match req.op with
    | .ld | .st => bytes
    | _ => (bytes * c.xbarWriteBytes + c.xbarRed - 1) / max c.xbarRed 1
  -- A request to a line leaves behind the SM's earlier writes to it, whose data may still be on the
  -- port: an access may not reach a byte before its thread's earlier write to it does (the request
  -- machine's per-thread order, `Flat.blocker`); a load moves no data, so the port alone would let
  -- it pass.
  -- Entries pruned at the event's own time `t0`, not this request's start behind its line's write (`L2Mem.enterStage`).
  let t0 := t
  let t := max t (m.writeOut.getD g.line 0)
  let (_, last, m) := m.take .xout t cost
  let m := if !write then m else
    let wo := if m.writeOut.size < 4096 then m.writeOut else m.writeOut.filter fun _ v => v > t0
    { m with writeOut := wo.insert g.line last }
  let m := m.modReq id fun r => { r with departAt := max r.departAt last }
  let (m, txn) := m.allocTxn { req := id, line := g.line, sectors := g.sectors, fills, write, waiters }
  let m := m.countSectors g.line g.sectors write 1
  let slice := spread g.line c.slices
  let home := slice * c.partitions / c.slices
  let near := c.nearPartition[m.sm]!
  -- A far line's copy serves reads; a write goes to its home slice, which drops the copies. A read
  -- behind the SM's own write to the line in flight goes to the home slice too, after the write.
  let copy := if home != near && c.farCopies && !write && busy m g.line g.sectors true == 0 then
    some (copySlice c g.line near) else none
  let x : LineReq := { key := { sm := m.sm, req := id }, txn := txn, req := req, line := g.line,
                       sectors := g.sectors, lanes := g.lanes, slice := slice, copy := copy, bytes := bytes,
                       code := r.code }
  return m.send last (.line x)

/-- A line of the async unit's write (bulk or tensor store, reduction) at `t`: it passes the tag
stage without looking up the L1 and leaves for the L2 at once, so when its data leaves the SM is
known as it is issued (`ReqState.departAt`, which the async unit's read release waits for). -/
private def asyncWriteLine (m : SmMem) (t id : Nat) (g : LineAccess) : SmMem :=
  let n := popcount g.sectors
  let m := m.passed id
  let m := match m.reqs[id]!.req.op with
    | .st => { m with counters := { m.counters with globalStRequests := m.counters.globalStRequests + 1,
                                                    globalStSectors := m.counters.globalStSectors + n } }
    | _ => { m with counters := { m.counters with globalAtomSectors := m.counters.globalAtomSectors + n },
                    l1 := m.l1.invalidate g.line g.sectors }
  m.sendLine t id g 0

/-- The race check (`Config.races`): warp `slot` of CTA index `cta` starts async-proxy reads `rs`
at `t` (`RaceCheck.access`), or issues a proxy fence. -/
def raceAsyncReads (m : SmMem) (t cta slot : Nat) (rs : Array Req) : SmMem :=
  if m.cfg.races then { m with race := rs.foldl (fun rc r => rc.access t cta slot r (async := true)) m.race }
  else m

/-- The race check: warp `slot` issues async operation `a`, or acquires the writes of the
completed group `ops` it issued. -/
def raceAgentStart (m : SmMem) (slot a : Nat) (deps : Array Nat := #[]) : SmMem :=
  if m.cfg.races then { m with race := m.race.agentStart slot a deps } else m

/-- The race check: async operation `a` of warp `slot` of CTA index `cta` reads `rs` at `t`. -/
def raceAgentReads (m : SmMem) (t cta slot a : Nat) (rs : Array Req) : SmMem :=
  if m.cfg.races then
    { m with race := rs.foldl (fun rc r => rc.access t cta slot r (async := true) (agent := some a)) m.race }
  else m

def raceAgentsDone (m : SmMem) (slot : Nat) (ops : Array Nat) : SmMem :=
  if m.cfg.races then { m with race := m.race.agentsDone slot ops } else m

def raceProxyFence (m : SmMem) (slot : Nat) : SmMem :=
  if m.cfg.races then { m with race := m.race.proxyFence slot } else m

/-- A code line's refill for the SM's instruction caches at `t`, for warp `o`: the line at `addr`
from the L2 like a load of all its sectors, which no lane performs (code is not in the modelled
memory) and no warp or CTA waits on as a request; its delivery says when the line is here. -/
def issueCode (m : SmMem) (t : Nat) (o : Origin) (addr : Nat) : SmMem × Nat :=
  let c := m.cfg
  let req : Req := { space := .global, op := .ld, bytes := 4, addrs := #[some addr.toUInt64] }
  let (m, id) := m.alloc { origin := o, req, resp := #[], parts := 1, code := true }
  let all := (1 <<< (c.lineBytes / c.sectorBytes)) - 1
  let g : LineAccess := { line := addr / c.lineBytes, sectors := all, lanes := #[] }
  (m.sendLine t id g 0, id)

/-- A `shared::cluster` request of CTA `cta` on SM `sm`, split by the CTA each lane's address names
(`dir`): per part, that CTA's SM and slot, its lanes, and the part as a `.shared` request at
offsets in that CTA's window.

A part for another CTA before a `barrier.cluster` phase of the cluster has completed
(`Directory.synced`) is an error: nothing has ordered it after that CTA's start (PTX ISA §2.2.2:
"The executing CTA has to make sure that the shared memory of the peer CTA exists before
communicating with it via shared memory"). On silicon a peer that has not started yet initializes
its shared memory when it does, over what reached it first: a B300 `tcgen05.alloc.cta_group::2`
pair whose first arrive on the peer's mbarrier came before the peer started hung. A peer's write
cannot order it instead (the peer's own first access needs the same), and ordering through global
memory (a flag the peer stores) is not followed: such an access is reported too. -/
def clusterParts (dir : Directory) (sm cta : Nat) (req : Req) (space := Space.shared) :
    Except String (Array (Nat × Nat × Array Nat × Req)) := do
  let some (cl, own) := if dir.solo then some (0, 0) else dir.rank.get? (sm, cta)
    | throw s!"shared::cluster access from a CTA with no cluster rank"
  let mut groups : Array (Nat × Array Nat) := #[]
  for lane in [0:req.addrs.size] do
    if let some a := req.addrs[lane]! then
      let k := clusterRank a
      match groups.findIdx? (·.1 == k) with
      | some i => groups := groups.modify i fun (k, ls) => (k, ls.push lane)
      | none => groups := groups.push (k, #[lane])
  groups.mapM fun (k, lanes) => do
    let some (psm, pcta) := if dir.solo then (if k == 0 then some (sm, cta) else none) else dir.slot.get? (cl, k)
      | throw s!"shared::cluster access to rank {k}, not in the cluster"
    unless k == own || dir.synced.contains cl do
      throw s!"shared::cluster access from rank {own} to rank {k} of cluster {cl} before any barrier.cluster phase of the cluster has completed: nothing orders it after rank {k}'s start (PTX ISA §2.2.2)"
    let addrs := (List.range req.addrs.size).toArray.map fun l =>
      if lanes.contains l then req.addrs[l]!.map clusterOffset else none
    return (psm, pcta, lanes, { req with space, addrs })

/-- Line `g`'s tag-stage event for request `id` at `t`, or past the line's latest one (`lastTag`): each line
of a request takes the tag port's first free slot from its route time, so a later load's line could be
stamped ahead of an earlier store's to the same line and perform first (Rime's wider diagonal walk on a
B300: a lane's checkpoint read back before its own store). Pushed after an equal time's, it follows it. -/
private def tagAt (m : SmMem) (t id : Nat) (g : LineAccess) : SmMem :=
  let t := max t (m.lastTag.getD g.line 0)
  let lt := if m.lastTag.size < 4096 then m.lastTag else m.lastTag.filter fun _ v => v > t
  { m with lastTag := lt.insert g.line t }.push t (.tag id g)

/-- Send request `id`, past the LSU at `t`, to the stage its space starts at. -/
private def route (m : SmMem) (t id : Nat) (dir : Directory) : Except String SmMem := do
  let c := m.cfg
  let r := m.reqs[id]!
  let req := r.req
  let key : Key := { sm := m.sm, req := id }
  let active := req.addrs.any (·.isSome)
  let mut m := if r.async then m else m.releaseHeld t r.origin.slot
  match req.space with
  | .global =>
    let groups := coalesce c.sectorBytes c.lineBytes req.bytes req.addrs
    if active then m := m.record t (.issue key (m.agent r) (m.sm, r.origin.cta) req)
    m := (m.modReq id ({ · with parts := groups.size, toOrder := groups.size + 1 })).passed id
    if groups.isEmpty then m := m.push t (.done id)
    for g in groups do
      if r.async && req.op.writes then m := m.asyncWriteLine t id g
      else if r.async then m := m.push t (.tag id g)
      else
        let i := SmRes.tag.index c
        let (tt, p) := m.ports[i]!.reserve t (tagCycles c g)
        m := { m with ports := m.ports.set! i p }.tagAt tt id g
  | .«local» =>
    -- Local memory lives in device memory, interleaved so that consecutive 32-bit words belong to
    -- consecutive lanes (CUDA Programming Guide, "Local Memory"): the lines it occupies there. An
    -- 8- or 16-byte access touches that many interleaved words; a line performs the lanes whose
    -- first word it holds.
    let bytes := ((m.locals.getD r.origin.slot #[]).getD 0 default).size
    let window := (m.sm * 65536 + r.origin.slot) * 32 * ((bytes + 3) / 4 * 4)
    let at_ (lane : Nat) (a : UInt64) : UInt64 :=
      (localBase + window + a.toNat / 4 * 128 + lane * 4 + a.toNat % 4).toUInt64
    let wordsPer := max 1 (req.bytes / 4)
    let mut taddrs : Array (Option UInt64) := #[]
    for l in [0:req.addrs.size] do
      for k in [0:wordsPer] do taddrs := taddrs.push (req.addrs[l]!.map fun a => at_ l (a + (4 * k).toUInt64))
    let groups := (coalesce c.sectorBytes c.lineBytes (min req.bytes 4) taddrs).map fun g =>
      { g with lanes := (g.lanes.filter (· % wordsPer == 0)).map (· / wordsPer) }
    m := (m.modReq id ({ · with parts := groups.size, toOrder := groups.size + 1 })).passed id
    if groups.isEmpty then m := m.push t (.done id)
    for g in groups do
      let i := SmRes.tag.index c
      let (tt, p) := m.ports[i]!.reserve t (tagCycles c g)
      m := { m with ports := m.ports.set! i p }.tagAt tt id g
  | .shared =>
    if active then m := m.record t (.issue key (m.agent r) (m.sm, r.origin.cta) req)
    m := m.modReq id ({ · with parts := 1, toOrder := 1 })
    let lanes := (List.range req.addrs.size).toArray.filter (req.addrs[·]!.isSome)
    m := m.push t (.bank id r.origin.cta lanes key req)
  | .sharedCluster =>
    let parts ← clusterParts dir m.sm r.origin.cta req
    m := (m.modReq id ({ · with req := { req with addrs := req.addrs.map (·.map clusterOffset) },
                                  parts := parts.size, toOrder := parts.size + 1 })).passed id
    if parts.isEmpty then m := m.push t (.done id)
    for i in [0:parts.size] do
      let (psm, pcta, lanes, part) := parts[i]!
      let pkey := { key with part := i }
      m := m.record t (.issue pkey (m.agent r) (psm, pcta) part)
      -- A CTA on this SM, the issuer's own or a peer's, is reached through the SM's own data port.
      if psm == m.sm && m.cfg.races && pcta != r.origin.cta then
        m := { m with race := m.race.peerWrite pcta part lanes }
      if psm == m.sm then m := m.push t (.bank id pcta lanes pkey part)
      else m := m.push t (.send { key := pkey, req := part, to := psm, cta := pcta, lanes })
  | .tmem =>
    -- The SM's own tensor memory, and a CTA pair's peer's (`Tcgen05.peerByte`: past `2 ^ 24`),
    -- reached over the network as the peer's shared memory is.
    let lanes := (List.range req.addrs.size).toArray.filter fun l => match req.addrs[l]! with
      | some a => a < 2 ^ 24 | none => false
    let peer : Req := { req with addrs := req.addrs.map (·.bind fun a => if a < 2 ^ 24 then none else some (a - 2 ^ 24)) }
    let parts ← if peer.addrs.any (·.isSome) then clusterParts dir m.sm r.origin.cta peer .tmem else pure #[]
    let own := if lanes.isEmpty then 0 else 1
    m := (m.modReq id ({ · with parts := parts.size + own, toOrder := parts.size + own + 1 })).passed id
    if parts.size + own == 0 then m := m.push t (.done id)
    if own == 1 then m := m.push (t + c.tmemLatency) (.tmem id lanes)
    for i in [0:parts.size] do
      let (psm, pcta, plns, part) := parts[i]!
      if psm == m.sm then throw "tcgen05: a CTA pair on one SM"
      m := m.push t (.send { key := { key with part := i }, req := part, to := psm, cta := pcta, lanes := plns })
  | s => throw s!"{repr s} memory is not modelled yet"
  -- A generic access's lanes into the CTA's shared memory (`Req.sharedPart`): one more part, at
  -- the shared stage.
  if !req.sharedPart.isEmpty then
    let part : Req := { req with space := .shared, addrs := req.sharedPart, sharedPart := #[] }
    let lanes := (List.range part.addrs.size).toArray.filter (part.addrs[·]!.isSome)
    let pkey := { key with part := 1000 }
    if !lanes.isEmpty then m := m.record t (.issue pkey (m.agent r) (m.sm, r.origin.cta) part)
    -- The other space's path counted its parts (and finished the request if it had none).
    let r' := m.reqs[id]!
    m := m.modReq id ({ · with parts := r'.parts + 1, toOrder := r'.toOrder + 1 })
    m := m.push t (.bank id r.origin.cta lanes pkey part)
  return m

/-- A sub-partition's address port counts thousandths of a cycle (`addrTicks`). -/
def addrRate : Rate := { units := 1000 }

/-- What a request holds its sub-partition's address port for, in thousandths of a cycle: an instruction takes
`addressInterval`; a global store also moves its data through it (`storeRegCycles` per 32-bit register); a shared
access moves its lanes' bytes through the sub-partition's data path, a load at `subLoadBytes` a thousand cycles
beside its address, a store at `subStoreBytes` after it (mioq.cu). -/
def addrTicks (c : Config) (r : Req) : Nat :=
  let base := 1000 * c.addressInterval
  let bytes := r.addrs.foldl (fun n a => if a.isSome then n + 1 else n) 0 * r.bytes
  let through (rate : Nat) := if rate == 0 then 0 else (bytes * 1000000 + rate - 1) / rate
  match r.space, r.op with
  | .global, .st => base + 1000 * c.storeRegCycles * words r.bytes
  | .shared, .ld => max base (through c.subLoadBytes)
  | .shared, .st => base + through c.subStoreBytes
  | _, _ => base

private def dispatch (m : SmMem) (t : Nat) (dir : Directory) : Except String SmMem := do
  let c := m.cfg
  let mut m := { m with armed := false }
  -- The shared stage takes the next request whose sub-partition has its address calculated, in
  -- round-robin order among those ready first (Huerta et al. 2025 §5.4: each sub-core computes
  -- addresses at its own rate, the shared structures accept from any of them), so a sub-partition
  -- still calculating does not hold the others back.
  let mut pick : Option Nat := none
  let mut best := t
  for k in [0:2 * c.smsps] do
    let qi := (m.rr + k) % (2 * c.smsps)
    let q := qi / 2
    if let some id := m.mio[qi]![0]? then
      if !m.gated id then
        -- A shared-memory store leaves its queue once the stores before it would have left the
        -- data stage as it arrives (`front` later): their backlog holds the queue, and through it
        -- the warps' issue (four warps streaming STS.128 run at the stage's rate). A store beside
        -- a load stream or the tensor core's operand reads is not held, nor are loads.
        let r := m.reqs[id]!.req
        let data := if r.space == .shared && r.op == .st then m.storesFree - min c.front m.storesFree else t
        let ready := max (max t data) (m.ports[(SmRes.addr q).index c]!.free / addrRate.units)
        if pick.isNone || ready < best then
          pick := some qi; best := ready
  -- Every head waits on its warp: a delivery re-arms the LSU.
  let some qi := pick | return m
  if best > t then return m.arm best
  let q := qi / 2
  let id := m.mio[qi]![0]!
  m := { m with mio := m.mio.modify qi (·.eraseIdxIfInBounds 0), rr := qi + 1 }
  let r := m.reqs[id]!
  let w := m.warp r.origin.slot
  let acq := r.req.sem == .acquire || r.req.sem == .acqRel
  m := m.setWarp r.origin.slot { w with queued := w.queued - 1, inflight := w.inflight + 1,
                                        acquiring := w.acquiring + (if acq then 1 else 0) }
  let ai := (SmRes.addr q).index c
  let (a, _, ap) := m.ports[ai]!.take addrRate t (addrTicks c r.req)
  let li := SmRes.lsu.index c
  let (s0, lp) := m.ports[li]!.reserve a c.lsuInterval
  m := { m with ports := (m.ports.set! ai ap).set! li lp }
  m ← m.route (max s0 (r.issued + c.front)) id dir
  if m.mio.any (!·.isEmpty) then m := m.arm (t + 1)
  return m

/-- Accept a request from the SM's async unit (TMA, bulk copies, `LDGSTS`'s shared write) at `t`:
it skips the MIO queue and the LSU, a global request skips the L1 and goes to its slice, a shared
request goes to the data port, contending with the LSU's wavefronts. It delivers like any
request; the warp's fences do not wait for it (the async proxy is ordered by mbarriers and proxy
fences, PTX ISA §8.6). -/
def issueAsync (m : SmMem) (t : Nat) (o : Origin) (r : Req) (dir : Directory) (op : Nat)
    (tensor : Bool := false) (tensorShares : Nat := 1) (wgmma : Bool := false) : Except String (SmMem × Nat) := do
  let (m, id) := m.alloc { origin := o, req := r, resp := Array.replicate (r.addrs.size * words r.bytes) 0,
                           async := true, op, tensor, tensorShares, wgmma }
  -- The race check: the operation's writes, and the release its signals carry.
  let m := if !m.cfg.races then m else match r.op with
    | .mbar (.arrive ..) | .mbar (.completeTx _) => { m with race := m.race.agentSignal op id }
    | .mbar _ => m
    | .ld => { m with race := m.race.globalLoad o.cta r }
    | _ => { m with race := m.race.access t o.cta o.slot r (agent := some op) }
  let m := { m with ctaInflight := m.ctaInflight.insert o.cta (m.ctaInflight.getD o.cta 0 + 1) }
  return (← m.route t id dir, id)

/-- The lanes of `g` whose access starts in a sector of `mask`. -/
private def lanesIn (c : Config) (r : Req) (lanes : Array Nat) (mask : Nat) : Array Nat :=
  lanes.filter fun l => match r.addrs[l]! with
    | some a => (mask >>> (a.toNat % c.lineBytes / c.sectorBytes)) % 2 == 1
    | none => false

private def tagStage (m : SmMem) (t id : Nat) (g : LineAccess) (snapshot : Store) :
    Except String SmMem := do
  let c := m.cfg
  let r := m.reqs[id]!
  let req := r.req
  let n := popcount g.sectors
  let isLocal := req.space == .«local»
  -- Sent back to try again; a warp's request (not the async unit's, whose times its own completions
  -- assume) also into the line's queue of those sent back (`lineWait`), which it leaves only at its head.
  -- Each sent back tried again on its own cadence, so once a line was let go the first to try went
  -- first: a later load before its own thread's store (Rime's wider diagonal walk on a B300, request
  -- 364081 before 363608: the line held by an earlier load waiting for an MSHR, the store and the load
  -- behind it).
  let back (m : SmMem) : SmMem :=
    let m := if r.async then m else
      let w := m.lineWait.getD g.line #[]
      if w.contains id then m else { m with lineWait := m.lineWait.insert g.line (w.push id) }
    m.push (t + c.wavefrontCycles) (.tag id g)
  if !r.async then
    if let some w := m.lineWait.get? g.line then
      if w.size > 0 && w[0]! != id then return back m
  -- A load that would miss on a new line while every MSHR is taken waits at the tag stage and
  -- tries again (`l1Mshrs`); while it waits, later accesses to that line wait behind it, so the
  -- SM's accesses to a line keep their order.
  if m.mshrBlocked.contains g.line && m.mshrBlocked.get? g.line != some id then
    return back m
  if req.op == .ld && !(bypassL1 req || r.async) && !m.mshr.contains g.line &&
      m.l1.present g.line g.sectors != g.sectors && m.mshr.size ≥ c.l1Mshrs then
    let m := { m with mshrBlocked := m.mshrBlocked.insert g.line id }
    return back m
  let m := if m.mshrBlocked.get? g.line == some id then { m with mshrBlocked := m.mshrBlocked.erase g.line } else m
  -- A write to a line with loads merged into a fill still in flight waits until they have
  -- performed: they perform when the fill returns, and must stay ahead of it. The line is held for it
  -- (`mshrBlocked`) meanwhile: a later load of it merged into the same fill, or hitting, performed before
  -- the write, its thread's own store passed (Rime's diagonal walk on a B300: a lane's checkpoint stored
  -- and read back, the read refused as overtaking the store, `Flat.deliverAt`).
  if req.op.writes && !r.async &&
      ((m.mshr.get? g.line).getD #[]).any (fun (tx, _) => !m.txns[tx]!.waiters.isEmpty) then
    let m := { m with mshrBlocked := m.mshrBlocked.insert g.line id }
    return back m
  -- Past every wait: out of its line's queue, at whose head it was.
  let m := match m.lineWait.get? g.line with
    | some w =>
      let w := w.erase id
      if w.isEmpty then { m with lineWait := m.lineWait.erase g.line } else { m with lineWait := m.lineWait.insert g.line w }
    | none => m
  -- Local memory performs here, in issue order; its lines still cost the caches' time.
  let mut m ← if isLocal then m.performLocal id req g.lanes else pure m
  m := m.passed id
  match req.op with
  | .ld =>
    m := { m with counters := if isLocal then { m.counters with localLdSectors := m.counters.localLdSectors + n }
      else { m.counters with globalLdRequests := m.counters.globalLdRequests + 1,
                             globalLdSectors := m.counters.globalLdSectors + n } }
    if (bypassL1 req || r.async) && !isLocal then return m.sendLine t id g 0
    -- Sectors with a write of the SM unanswered go on behind it; sectors being filled for a
    -- single earlier miss wait for that fill; valid sectors with nothing unanswered hit.
    let written := m.busy g.line g.sectors true
    let valid := m.l1.present g.line g.sectors
    let pending := (m.mshr.get? g.line).getD #[]
    let mut merged := 0
    let mut waitOn : Array (Nat × Nat) := #[]
    for (tx, mask) in pending do
      -- The fill's sectors for which it is the SM's only request unanswered.
      let alone := mask ^^^ m.busy g.line mask false 2
      let want := g.sectors &&& alone
      let want := want ^^^ (want &&& (written ||| merged))
      if want != 0 then
        waitOn := waitOn.push (tx, want)
        merged := merged ||| want
    let unanswered := m.busy g.line g.sectors false
    let hit := valid ^^^ (valid &&& (unanswered ||| merged ||| written))
    let fresh := g.sectors ^^^ (hit ||| merged)
    m := { m with l1 := m.l1.touch g.line,
                  counters := { m.counters with globalLdHitSectors := m.counters.globalLdHitSectors + popcount hit } }
    let parts := (if hit != 0 then 1 else 0) + waitOn.size + (if fresh != 0 then 1 else 0)
    m := m.modReq id fun q => { q with parts := q.parts + parts - 1 }
    if hit != 0 then
      if !isLocal then
        let (m', _, _) ← m.performOn t snapshot r.origin.cta id { sm := m.sm, req := id } req
          (lanesIn c req g.lanes hit) false
        m := m'
      let (_, last, m') := m.take .data t c.wavefrontCycles
      m := m'.complete id (last + c.backL1)
    for (tx, want) in waitOn do
      m := { m with txns := m.txns.modify tx fun y =>
        { y with waiters := y.waiters.push (id, if isLocal then #[] else lanesIn c req g.lanes want) } }
    if fresh != 0 then
      let tid := m.freeTxns.back?.getD m.txns.size
      m := { m with mshr := m.mshr.insert g.line (pending.push (tid, fresh)) }
      m := m.sendLine t id { g with sectors := fresh, lanes := if isLocal then #[] else lanesIn c req g.lanes fresh } fresh
    return m
  | .st =>
    m := { m with counters := if isLocal then { m.counters with localStSectors := m.counters.localStSectors + n }
      else { m.counters with globalStRequests := m.counters.globalStRequests + 1,
                             globalStSectors := m.counters.globalStSectors + n } }
    if !r.async then
      m := { m with l1 := if c.storeInvalidates then m.l1.invalidate g.line g.sectors
                          else (m.l1.fill g.line g.sectors false).1 }
    return m.sendLine t id (if isLocal then { g with lanes := #[] } else g) 0
  | .atom .. | .red .. =>
    m := { m with counters := { m.counters with globalAtomSectors := m.counters.globalAtomSectors + n },
                  l1 := m.l1.invalidate g.line g.sectors }
    return m.sendLine t id g 0
  | .mbar _ => throw "an mbarrier object lives in shared memory (PTX ISA 9.5 §9.7.15.16.1)"

/-- A shared load of 16 bytes a lane (`Config.wideLoadCycles`). -/
private def wideLoad (r : Req) : Bool := r.op == .ld && r.bytes ≥ 16

/-- The data port's wavefronts for `lanes` of `r`, the cycles they take, and the bank conflicts. -/
private def bankCost (c : Config) (r : Req) (lanes : Array Nat) : Nat × Nat × Nat :=
  let addrs := (List.range r.addrs.size).toArray.map fun l => if lanes.contains l then r.addrs[l]! else none
  let (w, ideal) := wavefronts c.banks c.bankBytes r.bytes addrs
  let per := match r.op with | .atom .. | .red .. | .mbar _ => c.smemAtomInterval | _ => c.wavefrontCycles
  (w, w * per + (if wideLoad r then c.wideLoadCycles else 0), w - ideal)

private def countBank (m : SmMem) (w conflicts : Nat) : SmMem :=
  { m with counters := { m.counters with sharedWavefronts := m.counters.sharedWavefronts + w,
                                         sharedBankConflicts := m.counters.sharedBankConflicts + conflicts } }

/-- Perform `lanes` of `r` on CTA `cta`'s shared memory, as part `key`: the SM and the answers. -/
private def performShared (m : SmMem) (t cta id : Nat) (key : Key) (r : Req) (lanes : Array Nat)
    (answer := true) : Except String (SmMem × Array (Nat × Array UInt32)) := do
  let (s, m) := takeField m (·.shared[cta]!) (fun m => { m with shared := m.shared.set! cta default })
  let (m, s, out) ← m.performOn t s cta id key r lanes true answer
  let mut m := { m with shared := m.shared.set! cta s }
  -- A write to a barrier a `try_wait` is held on: the wait looks again (`bankStage`), its wake
  -- (`Config.tryWaitWake`) later.
  if r.op.writes && !m.held.isEmpty then
    for lane in lanes do
      if let some a := (r.addrs[lane]?).join then
        if let some hs := m.held.get? (cta, a.toNat) then
          m := { m with held := m.held.erase (cta, a.toNat) }
          for h in hs do m := m.push (t + m.cfg.tryWaitWake) (.bank h.req h.cta h.lanes h.key h.r)
  return (m, out)

/-- `r` is a `try_wait` (`SASS.phaseChk`: hint "TRYWAIT" and "want" the phase bit) whose lanes
all read its barrier still in the phase they wait past. -/
private def tryWaitHeld (m : SmMem) (cta : Nat) (r : Req) (lanes : Array Nat) : Bool := Id.run do
  let some want := (r.hint.ops.find? (·.startsWith "want")).bind fun o => (o.drop 4).toNat? | return false
  let some s := m.shared[cta]? | return false
  for lane in lanes do
    let some l := Flat.loc cta r lane | return false
    match Flat.perform r lane l s with
    | .ok (_, read) =>
      let ws := laneWords r read
      if (ws[1]?.getD 0 >>> 31).toNat != want then return false
    | .error _ => return false
  return true

private def bankStage (m : SmMem) (t id cta : Nat) (lanes : Array Nat) (key : Key) (r : Req) :
    Except String SmMem := do
  let c := m.cfg
  let (w, cost, conflicts) := bankCost c r lanes
  -- A tensor-core operand read takes its own port, at its conflict-free wavefronts.
  if m.reqs[id]!.tensor then
    let busy := ((w - conflicts) * c.wavefrontCycles + m.reqs[id]!.tensorShares - 1) / max m.reqs[id]!.tensorShares 1
    let m := { m with counters := { m.counters with tensorPortMax := m.counters.tensorPortMax + busy } }
    let (start, last, m) := m.take .tensor t busy
    -- On a part where a warpgroup MMA's reads share the data stage with the warps' accesses
    -- (`Config.wgmmaOperandData`), they take it too, when the tensor core starts on them: the
    -- warps' loads and stores then wait for the MMA being read, not for every queued MMA's reads
    -- (a burst of four HGMMAs left FA3's shared loads 400 cycles behind it). They wait for nothing
    -- themselves (wgmma beside a TMA stream runs at its rate).
    let mut m := m
    if c.wgmmaOperandData > 0 && m.reqs[id]!.wgmma then
      m := m.push start (.dataShare ((busy * c.wgmmaOperandData + 999) / 1000))
    let (m', _) ← m.performShared t cta id key r lanes
    return (m'.passed id).complete id (last + c.backShared)
  let (_, last, m) := m.take .data t cost
  let m := if r.op == .st then { m with storesFree := max m.storesFree last } else m
  -- `try_wait` (SASS `SYNCS.PHASECHK.TRANS64.TRYWAIT`, marked by `SASS.phaseChk`): while its
  -- barrier is in the phase it waits past, held until a write to the barrier or its time limit
  -- (GH200, B200: a waiter resumes 93 cycles after a late arrival, an unfinished wait returns
  -- false after 1941).
  if c.tryWaitLimit > 0 && r.hint.ops.contains "TRYWAIT" then
    let first := m.reqs[id]!.heldUntil.isNone
    let deadline := m.reqs[id]!.heldUntil.getD (t + c.tryWaitLimit)
    -- Not while another request of the warp is in flight: the request machine would see it
    -- perform behind the wait's acquire (`releaseHeld` for those that pass the LSU later).
    let alone := (m.warp m.reqs[id]!.origin.slot).inflight ≤ 1
    if t < deadline && alone && m.tryWaitHeld cta r lanes then
      if let some a := (lanes[0]?.bind fun l => (r.addrs[l]?).join) then
        let k := (cta, a.toNat)
        let m := m.modReq id fun q => { q with heldUntil := some deadline }
        let m := { m with held := m.held.insert k ((m.held.getD k #[]).push { req := id, cta, lanes, key, r, deadline }) }
        return if first then m.push deadline (.tryWaitEnd cta a.toNat id deadline) else m
  let (m, _) ← (m.countBank w conflicts).performShared t cta id key r lanes
  return (m.passed id).complete id (last + c.backShared + (if wideLoad r then c.wideLoadLatency else 0))

/-- A held `try_wait` reaching its limit: its data-port event runs again, and answers. -/
private def tryWaitEnd (m : SmMem) (t cta addr id deadline : Nat) : SmMem :=
  match (m.held.get? (cta, addr)).bind fun hs => hs.find? fun h => h.req == id && h.deadline == deadline with
  | none => m
  | some h =>
    let rest := (m.held.getD (cta, addr) #[]).filter fun h => !(h.req == id && h.deadline == deadline)
    let m := { m with held := if rest.isEmpty then m.held.erase (cta, addr) else m.held.insert (cta, addr) rest }
    m.push t (.bank h.req h.cta h.lanes h.key h.r)

/-- A tensor-memory request performs, lane by lane in lane order, and delivers. -/
private def tmemStage (m : SmMem) (t id : Nat) (lanes : Array Nat) : Except String SmMem := do
  let r := m.reqs[id]!.req
  let mut s := m.tmem
  let mut m := { m with tmem := default }
  for lane in lanes do
    let (s', ws) ← s.perform r lane
    s := s'
    if r.op.returns then m := m.answerLane id lane ws
  return ({ m with tmem := s }.passed id).complete id t

/-- Another SM's cluster request part reaches this SM's data port: performed, and answered over
the network. -/
private def remoteStage (m : SmMem) (t : Nat) (x : PeerReq) : Except String SmMem := do
  -- A CTA pair's tensor-memory access, at this SM's tensor memory.
  if x.req.space == .tmem then
    let mut s := m.tmem
    let mut out : Array (Nat × Array UInt32) := #[]
    for lane in x.lanes do
      let (s', ws) ← s.perform x.req lane
      s := s'
      out := out.push (lane, ws)
    let m := { m with tmem := s }
    return m.send (t + m.cfg.tmemLatency) (.peerAnswer x.key (if x.req.op.returns then out else #[]) true)
  let (w, cost, conflicts) := bankCost m.cfg x.req x.lanes
  -- A CTA pair's operand read is this SM's tensor core reading its own shared memory, through its
  -- port at its conflict-free wavefronts (as `bankStage`'s), not the warps' data stage.
  let (_, last, m) := if pairTensor x.req then m.take .tensor t ((w - conflicts) * m.cfg.wavefrontCycles)
    else m.take .data t cost
  let m := if m.cfg.races then { m with race := m.race.peerWrite x.cta x.req x.lanes } else m
  -- The answer goes back over the network, even to a peer CTA on this SM.
  let (m, out) ← (m.countBank w conflicts).performShared t x.cta 0 x.key x.req x.lanes (answer := false)
  return m.send last (.peerAnswer x.key (if x.req.op.returns then out else #[]) (pairTensor x.req))

/-- A cluster request part leaves for its SM over the network port. -/
private def sendStage (m : SmMem) (t : Nat) (x : PeerReq) : SmMem :=
  let bytes := if pairTensor x.req then 0 else x.lanes.size * x.req.bytes
  let (_, last, m) := m.take .dsOut t bytes
  let m := { m with counters := { m.counters with dsmemBytes := m.counters.dsmemBytes + bytes } }
  (m.passed x.key.req).send last (.peer x)

/-- A message from the other half arrives at `t`. -/
private def arriveStage (m : SmMem) (t : Nat) (msg : Msg) (snapshot : Store) : Except String SmMem := do
  let c := m.cfg
  match msg with
  | .answer txn resp =>
    let x := m.txns[txn]!
    let r := m.reqs[x.req]!
    let mut m := { m with freeTxns := m.freeTxns.push txn }.countSectors x.line x.sectors x.write (-1)
    let bytes := match r.req.op with
      | .ld => popcount x.sectors * c.sectorBytes
      | .atom .. => resp.size * r.req.bytes
      | _ => 0
    let (_, l, m') := m.take .xin t bytes
    m := m'
    if r.code then return m.complete x.req l
    for (lane, ws) in resp do m := m.answerLane x.req lane ws
    if !r.req.op.returns then return m.complete x.req l
    if x.fills != 0 then
      let rest := ((m.mshr.get? x.line).getD #[]).filter (·.1 != txn)
      m := { m with l1 := (m.l1.fill x.line x.fills false).1,
                    mshr := if rest.isEmpty then m.mshr.erase x.line else m.mshr.insert x.line rest }
    -- A load's data returns through the L1's data stage to the registers; an async unit's (a bulk
    -- copy's source) goes on to its shared-memory destination, whose write takes the stage then.
    if r.async && x.fills == 0 then return m.complete x.req l
    let (_, last, m') := m.take .data l c.wavefrontCycles
    let ready := last + c.backL1
    m := m'.complete x.req ready
    -- Loads merged into it perform now, on the memory as the quantum began, after the fill.
    for (w, lanes) in x.waiters do
      let q := m.reqs[w]!
      let (m', _, _) ← m.performOn t snapshot q.origin.cta w { sm := m.sm, req := w } q.req lanes false
      m := m'.complete w ready
    return m
  | .peer x => return m.push t (.remote x)
  | .peerAnswer key resp _ =>
    let r := m.reqs[key.req]!
    let (_, l, m) := m.take .dsIn t (if pairTensor r.req then 0 else resp.size * r.req.bytes)
    let m := resp.foldl (fun m (lane, ws) => m.answerLane key.req lane ws) m
    return m.complete key.req (l + c.backShared)
  | .line _ => throw "a line request delivered to an SM"

/-- Request `id` reaches its issuer at `t`. -/
private def finish (m : SmMem) (t id : Nat) : SmMem × Delivery := Id.run do
  let r := m.reqs[id]!
  let o := r.origin
  let d : Delivery := { id, origin := o, at_ := t, resp := r.resp, fence := r.fence }
  let mut m := { m with reqs := m.reqs.set! id default, delivered := m.delivered.push id }
  if r.fence then return (m.record t (.fence (.warp m.sm o.slot o.cta)), d)
  if r.code then return (m, d)
  let n := m.ctaInflight.getD o.cta 1 - 1
  m := { m with ctaInflight := if n == 0 then m.ctaInflight.erase o.cta else m.ctaInflight.insert o.cta n }
  if n == 0 && m.retired.contains o.cta then m := m.free o.cta
  if r.async then return (m, d)
  let w := m.warp o.slot
  let acq := r.req.sem == .acquire || r.req.sem == .acqRel
  let kind := Drained.of r.req
  let mut w := { w with inflight := w.inflight - 1, acquiring := w.acquiring - (if acq then 1 else 0),
                        writes := w.writes - (if kind == .atomic then 1 else 0),
                        stores := w.stores - (if kind == .write then 1 else 0) }
  -- A fence waiting for this delivery follows it: a later fence is not held for its atomic again.
  let drained := w.queued == 0 && w.inflight == 0 && !w.fences.isEmpty
  m := { m with lastDone := m.lastDone.insert o.slot (t, if drained then .load else kind) }
  if w.queued == 0 && w.inflight == 0 then
    for (f, at_) in w.fences do m := m.letGo f (at_ t)
    w := { w with fences := #[] }
  m := (m.setWarp o.slot w).ungate t id
  return (m.arm t, d)

private def step (m : SmMem) (t : Nat) (snapshot : Store) (dir : Directory) :
    SmEv → Except String (SmMem × Option Delivery)
  | .dispatch => do return (← m.dispatch t dir, none)
  | .tag id g => do return (← m.tagStage t id g snapshot, none)
  | .bank id cta lanes key r => do return (← m.bankStage t id cta lanes key r, none)
  | .remote x => do return (← m.remoteStage t x, none)
  | .tmem id lanes => do return (← m.tmemStage t id lanes, none)
  | .dataShare n => pure ((m.take .data t n).2.2, none)
  | .tryWaitEnd cta addr id deadline => pure (m.tryWaitEnd t cta addr id deadline, none)
  | .send x => pure (m.sendStage t x, none)
  | .arrive msg => do return (← m.arriveStage t msg snapshot, none)
  | .done id => let (m, d) := m.finish t id; pure (m, some d)

/-- Run the SM's events up to cycle `t`, global memory being `snapshot` (as the current quantum
began): the requests delivered by then, in delivery order. -/
def advance (m : SmMem) (t : Nat) (snapshot : Store) (dir : Directory) :
    Except String (SmMem × Array Delivery) := do
  let mut m := { m with freeReqs := m.freeReqs ++ m.delivered, delivered := #[] }
  let mut out := #[]
  -- Each event is taken once; the bound only guards a defect.
  for _ in [0:1000000000] do
    let some at_ := m.events.minKey? | break
    if at_ > t then break
    -- `m` itself the one without them: were it still the one before, live past the `break`, the heap
    -- would be shared, and each pop copy it.
    let (h, m0) := takeField m (·.events) (fun x => { x with events := {} })
    m := m0
    let e := h.min!
    let (m', d) ← { m with events := h.dropMin }.step at_ snapshot dir e
    m := m'
    if let some d := d then out := out.push d
  return (m, out)

/-- What left the SM, and what it did to the request machine, since last asked. -/
def takeOut (m : SmMem) : SmMem × Array (Stamped Msg) × Array (Stamped Log) :=
  -- Fresh arrays as large as the last quantum's, so the next does not grow them again push by push.
  ({ m with outbox := Array.mkEmpty m.outbox.size, log := Array.mkEmpty m.log.size }, m.outbox, m.log)

/-- A message for this SM, taken when its stamp comes. -/
def deliverIn (m : SmMem) (msg : Stamped Msg) : SmMem := m.push msg.stamp (.arrive msg.body)

end SmMem

end NV.Core.Memory
