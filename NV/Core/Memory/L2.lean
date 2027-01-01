import Std.Data.HashMap
import NV.Core.Heap
import NV.Core.Memory.Config
import NV.Core.Memory.Tags
import NV.Take

/-!
# The L2 side of the memory system

The crossbar's far side, the L2 slices and their two partitions, the DRAM channels, the slices'
atomic units, each GPC's link from the L2 (which its SMs' answers share: a GH200's SMs of one GPC
copying from L2 together take 690 bytes a cycle, as many spread over the GPCs take each its own
port's rate) and the SM-to-SM network, and the request machine (`NV.Memory.Flat`) that holds
every byte of global and shared memory. It runs in phase B of a quantum, in two parts the timing
never waits on each other for: the timing takes the SMs' messages, in stamp order, and runs its
events up to the quantum's end; the request machine (`Rm`) replays what the SMs did to it in the
quantum (`Log`), checking that it gives every lane the bytes the SM gave it, then performs the lanes
the timing performs at the slices, in the order the timing performs them (`RmOp`), their answers'
words filled in as the quantum ends (`L2Mem.finish`). The answers reach the SMs at least a quantum later.

A read's sectors a slice lacks come from DRAM through the line's channel, which serves the reads
queued at it one SM at a time in turn, each SM's in the order they came (a GH200's 132 SMs copying
32 KB each from DRAM at once all finish within 15% of the median, where serving them in arrival
order let the first to issue finish at half of it).

A global access performs at the slice that serves it: its home slice, or for a read of a line
homed in the other partition, the copy slice of the SM's partition when that holds the line.
Every request of an SM to a far line passes that copy slice (writes drop the copy there and go
on), so an SM's requests to a line reach the slice that performs them in the order the SM sent
them. A copy slice keeps one miss in flight per line, as a slice does for its DRAM fills: a read
missing sectors already on their way over the link waits for them there rather than crossing too.
-/

namespace NV.Core.Memory

open NV

/-- The L2 side's rate-limited resources, each one `Port` of `L2Mem.ports`. -/
inductive L2Res where
  | slice (s : Nat)
  /-- The slice's atomic unit. -/
  | atom (s : Nat)
  | chan (c : Nat)
  /-- The link between the L2 partitions, each way. -/
  | farOut | farIn
  /-- A GPC's link from the L2, its SMs' answers' way. -/
  | gpc (g : Nat)
  /-- A TPC's link from the L2, its two SMs' answers' way (`Config.tpcLink`). -/
  | tpc (k : Nat)
  deriving Repr, Inhabited, DecidableEq

/-! The ports in one array, by kind in this order: slices, their atomic units, the DRAM channels, the
link between partitions (out, in), the GPCs' links, the TPCs' links. `L2Res.index` places a resource
from the bases here; `L2Res.rates` lays out every port's rate once, in the same order, and the ports'
scheduling (`take`) and drain horizon (`busyUntil`) both read it (`L2Mem.rates`). -/

/-- Where each kind's ports start, and the count. -/
private def L2Res.atomBase (c : Config) : Nat := c.slices
private def L2Res.chanBase (c : Config) : Nat := 2 * c.slices
private def L2Res.farBase (c : Config) : Nat := 2 * c.slices + c.channels
private def L2Res.gpcBase (c : Config) : Nat := L2Res.farBase c + 2
private def L2Res.tpcBase (c : Config) : Nat := L2Res.gpcBase c + c.gpcs

def L2Res.count (c : Config) : Nat := L2Res.tpcBase c + c.tpcs

def L2Res.index (c : Config) : L2Res → Nat
  | .slice s => s
  | .atom s => L2Res.atomBase c + s
  | .chan ch => L2Res.chanBase c + ch
  | .farOut => L2Res.farBase c
  | .farIn => L2Res.farBase c + 1
  | .gpc g => L2Res.gpcBase c + g
  | .tpc k => L2Res.tpcBase c + k

/-- Every port's rate, by index: bytes a cycle, operations for an atomic unit. -/
def L2Res.rates (c : Config) : Array Rate :=
  Array.replicate c.slices c.slice ++ Array.replicate c.slices c.atom ++ Array.replicate c.channels c.channel ++
    #[c.far, c.far] ++ Array.replicate c.gpcs c.gpcLink ++ Array.replicate c.tpcs c.tpcLink

/-- A line request on the L2 side. -/
structure L2Txn where
  sm : Nat
  x : LineReq
  /-- Its line's home slice is in the other partition from the SM. -/
  far : Bool
  /-- A far request that went on from its copy slice to the home slice. -/
  forwarded : Bool := false
  /-- The answers of the lanes performed; while the request machine owes them, its perform's number
  (`L2Mem.performs`). -/
  resp : Array (Nat × Array UInt32) := #[]
  answer : Option Nat := none
  deriving Inhabited

/-- Whether a request crosses the partition link: a far line not served by its copy slice. -/
def L2Txn.crosses (x : L2Txn) : Bool := x.far && (x.x.copy.isNone || x.forwarded)

inductive L2Ev where
  /-- A line request leaving its SM's crossbar port. -/
  | enter (sm : Nat) (x : LineReq)
  | slice (txn : Nat)
  /-- An atomic reaching its slice's atomic unit, its line present. -/
  | atom (txn : Nat)
  /-- A DRAM fill of `line` in `slice` arriving at the cycle it was recorded with. -/
  | filled (slice line ready : Nat)
  | ret (txn : Nat)
  /-- DRAM channel `ch` free to start its next queued read (`chanStage`). -/
  | chan (ch : Nat)
  /-- Channel `ch`'s held requests looking again: it has room (`Config.dramQueue`). -/
  | wake (ch : Nat)
  deriving Inhabited

/-- A read of a line's sectors from DRAM, queued for its channel: the requests waiting for it, each
with the cycle it is otherwise ready and the event it then takes, and the arrival of the line's
sectors already on their way when it was queued (0: none). -/
structure DramRead where
  slice : Nat
  line : Nat
  mask : Nat
  after : Nat := 0
  waiters : Array (Nat × L2Ev) := #[]
  deriving Inhabited

instance : Inhabited (Std.Queue Nat) := ⟨Std.Queue.empty⟩

/-- The L2 side's request machine (`NV.Memory.Flat`, every byte of global memory and the requests in flight),
with its slot of each agent, its CTA index of each `(sm, cta)`, and its `(slot, id)` of each request part
in flight. The L2's timing never reads it: it hands it its work (`RmOp`), which it does in order. -/
structure Rm where
  flat : Flat
  /-- The request machine's checks of the SMs' shared-memory requests (`Config.checked`). -/
  checked : Bool := true
  slots : Std.HashMap Agent Nat := {}
  ctas : Std.HashMap (Nat × Nat) Nat := {}
  keys : Std.HashMap Key (Nat × Nat) := {}
  deriving Inhabited

/-- The request machine's work, in the order the L2 side makes it. -/
inductive RmOp where
  /-- The SMs' records of a quantum (`Log`), replayed in stamp order. -/
  | replay (logs : Array (Stamped Log))
  /-- Lanes `lanes` of request part `key` (`req`) performed at their slice: the next answer owed. -/
  | perform (key : Key) (lanes : Array Nat) (req : Req)
  deriving Inhabited

structure L2Mem where
  cfg : Config
  /-- The request machine's work made since it was last taken (`takeOps`); the performs made so far (the
  next one's number), and the first of the quantum's; the quantum's performs, each with its txn; and the
  answers in the outbox that wait for theirs, each at its index there. -/
  ops : Array RmOp := #[]
  performs : Nat := 0
  base : Nat := 0
  performed : Array (Nat × Nat) := #[]
  pending : Array (Nat × Nat) := #[]
  ports : Array Port
  /-- Each port's rate (`L2Res.rates`), beside it by index. -/
  rates : Array Rate
  l2 : Array Tags
  /-- Per slice: line ↦ the sectors being filled from DRAM and the cycle they arrive. -/
  l2Fill : Array (Std.HashMap Nat (Nat × Nat))
  /-- Per `(copy slice, line)`: the sectors reads forwarded from there are bringing, how many such
  reads are in flight, and the reads waiting for them. -/
  copyFill : Std.HashMap (Nat × Nat) (Nat × Nat × Array Nat) := {}
  txns : Array L2Txn := #[]
  freeTxns : Array Nat := #[]
  events : Heap L2Ev := {}
  outbox : Array (Stamped Msg) := #[]
  seq : Nat := 0
  counters : Counters := {}
  /-- Per DRAM channel, whether its last transfer wrote (absent: read). -/
  chanWrite : Array Bool := #[]
  /-- DRAM reads queued for their channels, and their free slots; per `(slice, line)` its queued
  read, which later misses on the line join. -/
  dram : Array DramRead := #[]
  freeDram : Array Nat := #[]
  dramOf : Std.HashMap (Nat × Nat) Nat := {}
  /-- Per line, the last cycle of the latest write's data on the far link (`enterStage`). -/
  farWriteOut : Std.HashMap Nat Nat := {}
  /-- Per `(channel, SM)`, the SM's queued reads in order; per channel, the SMs with reads queued,
  in turn; whether the channel's next start is scheduled. -/
  chanQ : Std.HashMap (Nat × Nat) (Std.Queue Nat) := {}
  chanTurn : Array (Std.Queue Nat) := #[]
  chanArmed : Array Bool := #[]
  /-- Under `Config.dramQueue`: per channel, its reads waiting, and the requests for its lines held in arrival order. -/
  chanWaiting : Array Nat := #[]
  held : Array (Std.Queue Nat) := #[]
  /-- Per DRAM channel and bank (`Config.dramBanks`), the cycle the bank frees. -/
  bankFree : Array Nat := #[]
  /-- Per DRAM channel and bank, its open row (its interleave group, plus one; 0: none) and the cycle it opened. -/
  bankRow : Array (Nat × Nat) := #[]
  /-- Per SM, the cycles its code lines reading from DRAM arrive (`Config.codeDramReads`). -/
  codeDram : Std.HashMap Nat (Array Nat) := {}
  /-- Per slice, the read, write and atomic sectors it served (`Counters.l2SliceMaxSectors`). -/
  sliceSectors : Array Nat := #[]
  /-- Per GPC, the bytes its link carried back to its SMs (`Counters.gpcLinkMaxBytes`). -/
  gpcBytes : Std.HashMap Nat Nat := {}
  deriving Inhabited

namespace L2Mem

/-- The request machine, taken out so that it (and the stores in it) update in place. -/
/-- The L2 side, its tags holding `l2` from an earlier launch on the same machine (empty tags if they do
not fit this configuration). -/
def init (c : Config) (l2 : Array Tags := #[]) : L2Mem :=
  { cfg := c, ports := Array.replicate (L2Res.count c) {}, rates := L2Res.rates c,
    l2 := if l2.size == c.slices then l2 else Array.replicate c.slices (Tags.empty c.l2Sets c.l2Ways),
    l2Fill := Array.replicate c.slices {}, chanTurn := Array.replicate c.channels Std.Queue.empty,
    chanArmed := Array.replicate c.channels false, chanWaiting := Array.replicate c.channels 0,
    held := Array.replicate c.channels Std.Queue.empty, sliceSectors := Array.replicate c.slices 0 }

/-- The counters, the busiest slice's sectors and the busiest GPC link's bytes among them. -/
def countersNow (m : L2Mem) : Counters :=
  { m.counters with l2SliceMaxSectors := m.sliceSectors.foldl max 0,
                    gpcLinkMaxBytes := m.gpcBytes.fold (fun b _ v => max b v) 0 }

def next (m : L2Mem) : Option Nat := m.events.minKey?

/-- The last cycle any of the L2 side's resources (slices, their atomic units, the DRAM channels,
the link between partitions) is busy with work already taken. -/
def busyUntil (m : L2Mem) : Nat := Id.run do
  let c := m.cfg
  let mut last := 0
  for i in [0:m.ports.size] do
    let r := m.rates[i]!
    let f := m.ports[i]!.free
    if f > 0 then last := max last ((f + r.units - 1) / max r.units 1 - 1)
  return last

private def take (m : L2Mem) (r : L2Res) (t n : Nat) : Nat × Nat × L2Mem :=
  let i := r.index m.cfg
  let (s, l, p) := m.ports[i]!.take m.rates[i]! t n
  (s, l, { m with ports := m.ports.set! i p })

private def push (m : L2Mem) (t : Nat) (e : L2Ev) : L2Mem := { m with events := m.events.push t e }

private def send (m : L2Mem) (t sm : Nat) (msg : Msg) : L2Mem :=
  { m with outbox := m.outbox.push { stamp := t, sm, seq := m.seq, body := msg }, seq := m.seq + 1 }

private def allocTxn (m : L2Mem) (x : L2Txn) : L2Mem × Nat :=
  match m.freeTxns.back? with
  | some i => ({ m with freeTxns := m.freeTxns.pop, txns := m.txns.set! i x }, i)
  | none => let i := m.txns.size; ({ m with txns := m.txns.push x }, i)

/-- A line request leaves its SM at `t`: to its copy slice (far lines, with copies), across the
link to its home slice (far lines, without), or to its home slice. -/
private def enterStage (m : L2Mem) (t sm : Nat) (x : LineReq) : L2Mem :=
  let c := m.cfg
  let far := x.slice * c.partitions / c.slices != c.nearPartition[sm]!
  let (m, id) := m.allocTxn { sm, x, far }
  if far && x.copy.isNone then
    -- A request to a line crosses behind the writes to it still on the link: a read moves no data
    -- there, so the port alone would let it pass a write and perform at the slice first, ahead of its
    -- own thread's store (Rime's diagonal walk on a B300: a lane's checkpoint stored and read back
    -- ~470 requests later, the read refused as overtaking the store, `Flat.deliverAt`; the SM's own
    -- port keeps the same order, `SmMem.writeOut`).
    -- Entries pruned at the event's own time `t0`: a line's write ending after it may still be crossing when a later
    -- event reaches the line, though before this request's start behind its own line's write.
    let t0 := t
    let t := max t (m.farWriteOut.getD x.line 0)
    let (_, last, m) := m.take .farOut t x.bytes
    let m := if !x.req.op.writes then m else
      let wo := if m.farWriteOut.size < 4096 then m.farWriteOut else m.farWriteOut.filter fun _ v => v > t0
      { m with farWriteOut := wo.insert x.line last }
    let m := { m with counters := { m.counters with l2FarSectors := m.counters.l2FarSectors + popcount x.sectors } }
    m.push (last + c.out[1]!) (.slice id)
  else m.push (t + c.out[0]!) (.slice id)

/-- DRAM channel of a line: lines interleave over channels in groups of four (inferred). -/
private def channelOf (c : Config) (line : Nat) : Nat := spread (line >>> c.chanShift) c.channels

/-- A transfer of `bytes` on DRAM channel `ch` from `t`, writing or reading: a turn from the other
direction costs the channel `turnBytes` more (`MemParams.dramTurnaroundPs`). -/
private def takeChan (m : L2Mem) (ch t bytes : Nat) (write : Bool) : Nat × Nat × L2Mem :=
  let turn := m.chanWrite.getD ch false != write
  let m := if turn then { m with counters := { m.counters with dramTurns := m.counters.dramTurns + 1 } } else m
  let m := { m with chanWrite := (if m.chanWrite.size > ch then m.chanWrite
      else m.chanWrite ++ Array.replicate (ch + 1 - m.chanWrite.size) false).set! ch write }
  m.take (.chan ch) t (bytes + if turn then m.cfg.turnBytes else 0)

/-- An access at `t` to `line`'s DRAM bank (`Config.dramBanks`; its interleave group's, `channelOf`'s) on channel
`ch`: with the group's row open it waits only for the row's activation to start; another group's waits for the bank
to free, then opens its row and holds the bank `cycles`. The access's wait, and the banks after it. -/
private def bankAccess (m : L2Mem) (ch line t cycles : Nat) : Nat × L2Mem := Id.run do
  let c := m.cfg
  if c.dramBanks == 0 then return (0, m)
  let grp := (line >>> c.chanShift) / c.channels
  let i := ch * c.dramBanks + spread grp c.dramBanks
  let n := c.channels * c.dramBanks
  let m := if m.bankFree.size > i then m else
    { m with bankFree := m.bankFree ++ Array.replicate (n - m.bankFree.size) 0,
             bankRow := m.bankRow ++ Array.replicate (n - m.bankRow.size) (0, 0) }
  -- Its refresh (`Config.refreshInterval`): bank `i`'s windows begin `i`'s share of the interval in. An access the bank
  -- would start in one starts at its end, and a refresh since a row opened has closed it: both judged at the cycle the
  -- access reaches the bank, after the accesses queued before it, not at its arrival.
  let refreshing := c.refreshInterval != 0 && c.refreshCycles != 0
  let offset := i * c.refreshInterval / n
  let window (s : Nat) : Nat := if refreshing then (s + offset) / c.refreshInterval else 0
  let pastRefresh (s : Nat) : Nat :=
    let x := if refreshing then (s + offset) % c.refreshInterval else c.refreshCycles
    if refreshing && x < c.refreshCycles then s + (c.refreshCycles - x) else s
  let (row, opened) := m.bankRow[i]!
  if row == grp + 1 && pastRefresh t == t && window t == window opened then return (opened - min opened t, m)
  let start := pastRefresh (max t m.bankFree[i]!)
  return (start - t, { m with bankFree := m.bankFree.set! i (start + cycles), bankRow := m.bankRow.set! i (grp + 1, start) })

/-- Write a dirty line evicted from the L2 back to DRAM. -/
private def writeBack (m : L2Mem) (t : Nat) (victim : Option (Nat × Nat)) : L2Mem :=
  match victim with
  | some (line, dirty) =>
    if dirty == 0 then m else
    let bytes := popcount dirty * m.cfg.sectorBytes
    let (_, _, m) := m.takeChan (channelOf m.cfg line) t bytes true
    { m with counters := { m.counters with dramWriteBytes := m.counters.dramWriteBytes + bytes } }
  | none => m

/-- The slices' tags out of `m`, which keeps an empty array (not inlined: see `NV.takeAt`). -/
@[noinline] private def detachTags (m : L2Mem) : Array Tags × L2Mem := (m.l2, { m with l2 := #[] })

/-- Fill sectors of a line in slice `s` (dirty for a write), writing back what it evicts. The slice's
tags are taken out, so they are filled in place. -/
private def fillL2 (m : L2Mem) (t s line mask : Nat) (write : Bool) : L2Mem :=
  let (l2, m) := detachTags m
  let (tags, l2) := takeAt l2 s default
  let (tags, victim) := tags.fill line mask write
  { m with l2 := l2.set! s tags }.writeBack t victim

/-- The cycle a fill still queued for its channel arrives at: none yet. -/
private def queuedFill : Nat := 1000000000000000

/-- Start channel `ch`'s next queued read at `t` unless a start is already scheduled. -/
private def armChan (m : L2Mem) (ch t : Nat) : L2Mem :=
  if m.chanArmed.getD ch false then m
  else { m with chanArmed := m.chanArmed.modify ch (fun _ => true) }.push t (.chan ch)

/-- Queue a DRAM read of `mask` of `line` for slice `s` on its channel, from SM `sm`, leaving the
slice at `t`; `waiter` waits for it. -/
private def queueRead (m : L2Mem) (t sm s line mask after : Nat) (waiter : Nat × L2Ev) : L2Mem :=
  let d : DramRead := { slice := s, line, mask, after, waiters := #[waiter] }
  let (m, id) := match m.freeDram.back? with
    | some i => ({ m with freeDram := m.freeDram.pop, dram := m.dram.set! i d }, i)
    | none => ({ m with dram := m.dram.push d }, m.dram.size)
  let ch := channelOf m.cfg line
  let m := if m.chanTurn.size > ch then m else
    { m with chanTurn := m.chanTurn ++ Array.replicate (ch + 1 - m.chanTurn.size) Std.Queue.empty,
             chanArmed := m.chanArmed ++ Array.replicate (ch + 1 - m.chanArmed.size) false }
  let q := m.chanQ.getD (ch, sm) Std.Queue.empty
  let m := if q.isEmpty then { m with chanTurn := m.chanTurn.modify ch (·.enqueue sm) } else m
  let m := { m with chanQ := m.chanQ.insert (ch, sm) (q.enqueue id), dramOf := m.dramOf.insert (s, line) id,
                    chanWaiting := m.chanWaiting.modify ch (· + 1) }
  m.armChan ch t

/-- Channel `ch` at `t`: once it is free, the next read in turn starts, one SM's at a time in turn,
each SM's in the order queued (the channel serves the SMs a burst of misses comes from alike); the
line arrives `dramExtra` after the transfer, and its waiters go on. -/
private def chanStage (m : L2Mem) (t ch : Nat) : L2Mem := Id.run do
  let c := m.cfg
  let mut m := { m with chanArmed := m.chanArmed.modify ch (fun _ => false) }
  -- The cycle the channel frees in, so that transfers follow each other at the channel's own tick.
  let freeIn (m : L2Mem) : Nat := m.ports[(L2Res.chan ch).index c]!.free / max c.channel.units 1
  if freeIn m > t then return m.armChan ch (freeIn m)
  let some (sm, turn) := (m.chanTurn.getD ch Std.Queue.empty).dequeue? | return m
  let some (id, q) := (m.chanQ.getD (ch, sm) Std.Queue.empty).dequeue? | return { m with chanTurn := m.chanTurn.set! ch turn }
  m := { m with chanTurn := m.chanTurn.set! ch (if q.isEmpty then turn else turn.enqueue sm),
                chanQ := if q.isEmpty then m.chanQ.erase (ch, sm) else m.chanQ.insert (ch, sm) q,
                chanWaiting := m.chanWaiting.modify ch (· - 1) }
  let d := m.dram[id]!
  let (_, cLast, m') := m.takeChan ch t (popcount d.mask * c.sectorBytes) false
  m := m'
  -- The read's bank: it waits while another access holds it, and holds it a row cycle when it opens a row.
  let (wait, m') := m.bankAccess ch d.line t c.bankCycles
  m := m'
  let fill := max d.after (cLast + wait + c.dramExtra)
  m := { m with l2Fill := m.l2Fill.modify d.slice fun f =>
                  f.insert d.line (((f.get? d.line).map (·.1)).getD d.mask, fill),
                dramOf := m.dramOf.erase (d.slice, d.line), freeDram := m.freeDram.push id }
  m := m.push fill (.filled d.slice d.line fill)
  for (ready, ev) in d.waiters do m := m.push (max ready fill) ev
  -- The channel has room: its held requests look again (`Config.dramQueue`).
  if !(m.held.getD ch Std.Queue.empty).isEmpty then m := m.push t (.wake ch)
  if !(m.chanTurn.getD ch Std.Queue.empty).isEmpty then m := m.armChan ch (max t (freeIn m))
  return m

/-- A write at the home slice drops the line's copies in the other partitions. -/
private def dropCopies (m : L2Mem) (x : LineReq) : L2Mem := Id.run do
  let c := m.cfg
  if !c.farCopies then return m
  let home := x.slice * c.partitions / c.slices
  let mut m := m
  for q in [0:c.partitions] do
    if q != home then
      let cs := copySlice c x.line q
      m := { m with l2 := m.l2.modify cs (·.invalidate x.line x.sectors) }
  return m

/-- The request's lanes performed here: the request machine's next perform (`RmOp.perform`), its answer owed
to the txn (none without lanes). -/
private def performLanes (m : L2Mem) (id : Nat) : L2Mem :=
  let y := m.txns[id]!
  if y.x.lanes.isEmpty then { m with txns := m.txns.modify id ({ · with resp := #[], answer := none }) } else
  let n := m.performs
  { m with ops := m.ops.push (.perform y.x.key y.x.lanes y.x.req), performs := n + 1,
           performed := m.performed.push (n, id), txns := m.txns.modify id ({ · with answer := some n }) }

/-- A far read at its copy slice: served there if every sector is present, held there if the
missing ones are on their way from reads forwarded before it, else sent on over the partition link
to the home slice. -/
private def copyStage (m : L2Mem) (t id cs : Nat) : L2Mem := Id.run do
  let c := m.cfg
  let y := m.txns[id]!
  let n := popcount y.x.sectors
  let present := m.l2[cs]!.present y.x.line y.x.sectors
  -- The copy slice's data port serves the reads it holds; one it sends on, or holds until the line
  -- arrives, passes it as an idle port would (as at the home slice, `sliceStage`).
  let (sLast, m) := if present == y.x.sectors then
      let (_, l, m) := m.take (.slice cs) t (n * c.sectorBytes)
      (l, m)
    else ((({} : Port).take c.slice t (n * c.sectorBytes)).2.1, m)
  let mut m := m
  let key := (cs, y.x.line)
  let (coming, leaders, waiting) := (m.copyFill.get? key).getD (0, 0, #[])
  if present != y.x.sectors && (y.x.sectors ^^^ present) &&& coming == y.x.sectors ^^^ present then
    return { m with copyFill := m.copyFill.insert key (coming, leaders, waiting.push id) }
  if present == y.x.sectors then
    m := { m with l2 := m.l2.modify cs (·.touch y.x.line),
                  counters := { m.counters with l2HitSectors := m.counters.l2HitSectors + n,
                                                l2ReadSectors := m.counters.l2ReadSectors + n },
                  sliceSectors := m.sliceSectors.modify cs (· + n) }
    m := m.performLanes id
    return m.push sLast (.ret id)
  let (_, last, m') := m.take .farOut sLast y.x.bytes
  m := { m' with txns := m'.txns.modify id ({ · with forwarded := true }),
                 copyFill := m'.copyFill.insert key (coming ||| y.x.sectors, leaders + 1, waiting),
                 counters := { m'.counters with l2FarSectors := m'.counters.l2FarSectors + n } }
  return m.push (last + c.out[1]! - c.out[0]!) (.slice id)

/-- The request, at its slice now, would queue one more DRAM read on its line's channel, full (`Config.dramQueue`). -/
private def blocks (m : L2Mem) (x : LineReq) : Bool :=
  m.chanWaiting[channelOf m.cfg x.line]! ≥ m.cfg.dramQueue && x.req.op != .st &&
    (x.sectors ^^^ m.l2[x.slice]!.present x.line x.sectors) != 0 && !m.dramOf.contains (x.slice, x.line)

private def sliceStage (m : L2Mem) (t id : Nat) (resumed : Bool := false) : L2Mem := Id.run do
  let c := m.cfg
  let y := m.txns[id]!
  if let some cs := y.x.copy then
    if !y.forwarded then return m.copyStage t id cs
  -- A channel's lines are its own slices' (as its controller owns them on the chip): with `dramQueue` reads waiting
  -- for it, a request for one of its lines that would queue another, and every later request for its lines, waits in
  -- order until the channel starts one (`resume`).
  if c.dramQueue != 0 && !resumed then
    let ch := channelOf c y.x.line
    if !m.held[ch]!.isEmpty || m.blocks y.x then return { m with held := m.held.modify ch (·.enqueue id) }
  let x := y.x
  let n := popcount x.sectors
  -- Writes go into a slice at `sliceWrite` bytes per cycle, against reads' `slice` rate.
  let bytes := n * c.sectorBytes
  let cost := if x.req.op == .ld then bytes else (bytes * c.sliceRead + c.sliceWrite - 1) / max c.sliceWrite 1
  -- A read's sectors the slice lacks pass it as DRAM brings them, their channel's pace: they hold
  -- its data port only as an idle one would, so hits behind a burst of misses are not queued
  -- behind DRAM's backlog (a slice serves hits under misses).
  let missing := if x.req.op == .ld then x.sectors ^^^ m.l2[x.slice]!.present x.line x.sectors else 0
  let (_, sLast, m) := m.take (.slice x.slice) t (cost - popcount missing * c.sectorBytes)
  let sLast := if missing == 0 then sLast else max sLast (({} : Port).take c.slice t cost).2.1
  let mut m := m.performLanes id
  -- Sectors still arriving from DRAM.
  let (pmask, pready) := (m.l2Fill[x.slice]!.get? x.line).getD (0, 0)
  let (pmask, pready) := if pready ≤ t then (0, 0) else (pmask, pready)
  let mut ready := sLast
  match x.req.op with
  | .st =>
    m := { m with counters := { m.counters with l2WriteSectors := m.counters.l2WriteSectors + n },
                  sliceSectors := m.sliceSectors.modify x.slice (· + n) }
    m := (m.fillL2 sLast x.slice x.line x.sectors true).dropCopies x
  | _ =>
    let miss := x.sectors ^^^ m.l2[x.slice]!.present x.line x.sectors
    -- Sectors on their way: arriving at `pready`, or with a read still queued for its channel.
    let queued := pready == queuedFill
    if x.sectors &&& pmask != 0 && !queued then ready := max ready pready
    let k := { m.counters with l2HitSectors := m.counters.l2HitSectors + (n - popcount miss),
                               l2MissSectors := m.counters.l2MissSectors + popcount miss }
    let k := if x.req.op == .ld then { k with l2ReadSectors := k.l2ReadSectors + n }
      else { k with l2AtomSectors := k.l2AtomSectors + n }
    m := { m with counters := k, sliceSectors := m.sliceSectors.modify x.slice (· + n) }
    let write := x.req.op != .ld
    m := m.fillL2 sLast x.slice x.line x.sectors write
    let ev : L2Ev := if write then .atom id else .ret id
    if write then m := m.dropCopies x
    -- A miss reads its sectors from DRAM through the line's channel (`chanStage`), joining the
    -- line's read still queued there if there is one; a request needing sectors a queued read
    -- brings waits for it.
    if miss != 0 then
      let bytes := popcount miss * c.sectorBytes
      m := { m with counters := { m.counters with dramReadBytes := m.counters.dramReadBytes + bytes },
                    l2Fill := m.l2Fill.modify x.slice (·.insert x.line (pmask ||| miss, queuedFill)) }
      return match m.dramOf.get? (x.slice, x.line) with
        | some q => { m with dram := m.dram.modify q fun d => { d with mask := d.mask ||| miss,
                                                                       waiters := d.waiters.push (ready, ev) } }
        | none =>
          let after := if queued then 0 else pready
          -- A code line from DRAM (`Config.codeDramReads`): with that many of the SM's already
          -- reading, it is read once the first of them arrives, a DRAM read's time after it.
          if !x.code || c.codeDramReads == 0 then m.queueRead sLast y.sm x.slice x.line miss after (ready, ev) else
          let reading := ((m.codeDram.get? y.sm).getD #[]).filter (· > sLast)
          let after := if reading.size < c.codeDramReads then after else
            max after (reading.foldl min (reading[0]!) + c.dramExtra)
          let m := { m with codeDram := m.codeDram.insert y.sm (reading.push (max after (sLast + c.dramExtra))) }
          m.queueRead sLast y.sm x.slice x.line miss after (ready, ev)
    if x.sectors &&& pmask != 0 && queued then
      if let some q := m.dramOf.get? (x.slice, x.line) then
        return { m with dram := m.dram.modify q fun d => { d with waiters := d.waiters.push (ready, ev) } }
    return m.push ready ev
  return m.push ready (.ret id)

private def atomStage (m : L2Mem) (t id : Nat) : L2Mem :=
  let y := m.txns[id]!
  let (_, last, m) := m.take (.atom y.x.slice) t y.x.lanes.size
  m.push (last + m.cfg.atomCycles) (.ret id)

/-- A recorded fill has arrived: forget it, unless a later one for the line replaced it. -/
private def filledStage (m : L2Mem) (s line ready : Nat) : L2Mem :=
  match m.l2Fill[s]!.get? line with
  | some (_, r) => if r == ready then { m with l2Fill := m.l2Fill.modify s (·.erase line) } else m
  | none => m

/-- The answer leaves the slice at `t` for its SM. -/
private def retStage (m : L2Mem) (t id : Nat) : L2Mem := Id.run do
  let c := m.cfg
  let y := m.txns[id]!
  let x := y.x
  let mut m := { m with freeTxns := m.freeTxns.push id }
  let bytes := match x.req.op with
    | .ld => popcount x.sectors * c.sectorBytes
    | .atom .. => x.lanes.size * x.req.bytes
    | _ => 0
  let mut last := t
  if y.crosses then
    let (_, l, m') := m.take .farIn t bytes
    m := m'
    last := l
  -- When the line reaches its copy slice: before the GPC link, which is the reader's own.
  let atCopy := last + c.back[if y.crosses then 1 else 0]! - c.back[0]!
  -- Data back to an SM passes its GPC's link, which the GPC's SMs share.
  if bytes > 0 && c.gpcLink.units > 0 then
    if let some g := c.gpcOf[y.sm]? then
      let (_, l, m') := m.take (.gpc g) last bytes
      m := { m' with gpcBytes := m'.gpcBytes.insert g ((m'.gpcBytes.getD g 0) + bytes) }
      last := l
  -- Then its TPC's, which the TPC's two SMs share.
  if bytes > 0 && c.tpcLink.units > 0 && y.sm / 2 < c.tpcs then
    let (_, l, m') := m.take (.tpc (y.sm / 2)) last bytes
    m := m'
    last := l
  let answer := last + c.back[if y.crosses then 1 else 0]!
  -- A read forwarded from its copy slice leaves the line there on its way back, and the reads
  -- waiting there look again: answered as it is, not before.
  if let some cs := x.copy then
    if y.forwarded && x.req.op == .ld then
      m := m.fillL2 t cs x.line x.sectors false
      if let some (coming, leaders, waiting) := m.copyFill.get? (cs, x.line) then
        m := { m with copyFill := if leaders ≤ 1 then m.copyFill.erase (cs, x.line)
                                  else m.copyFill.insert (cs, x.line) (coming, leaders - 1, #[]) }
        for w in waiting do m := m.push atCopy (.slice w)
  -- Its words, while the request machine owes them, filled in as the quantum ends (`finish`).
  if let some n := y.answer then m := { m with pending := m.pending.push (m.outbox.size, n) }
  return m.send answer y.sm (.answer x.txn y.resp)

/-- Channel `ch`'s held requests go on in order while the first would not queue on it full. -/
private def resume (m : L2Mem) (t ch : Nat) : L2Mem := Id.run do
  let mut m := m
  for _ in [0:m.held[ch]!.toArray.size] do
    let some (id, rest) := m.held[ch]!.dequeue? | break
    if m.blocks m.txns[id]!.x then break
    m := { m with held := m.held.set! ch rest }.sliceStage t id true
  return m

private def step (m : L2Mem) (t : Nat) : L2Ev → L2Mem
  | .enter sm x => m.enterStage t sm x
  | .slice id => m.sliceStage t id
  | .atom id => m.atomStage t id
  | .filled s line ready => m.filledStage s line ready
  | .ret id => m.retStage t id
  | .chan ch => m.chanStage t ch
  | .wake ch => m.resume t ch

/-- Phase B's timing, first: the SMs' messages of the quantum taken, in stamp order. -/
def receive (m : L2Mem) (msgs : Array (Stamped Msg)) : Except String L2Mem := do
  let c := m.cfg
  let mut m := m
  for msg in msgs.qsort (·.before ·) do
    match msg.body with
    | .line x => m := m.push msg.stamp (.enter msg.sm x)
    | .peer x =>
      m := m.send (msg.stamp + if pairTensor x.req && c.pairOut > 0 then c.pairOut else c.dsmemOut) x.to (.peer x)
    | .peerAnswer key resp pair =>
      m := m.send (msg.stamp + if pair && c.pairBack > 0 then c.pairBack else c.dsmemBack) key.sm
        (.peerAnswer key resp pair)
    | .answer .. => throw "an answer sent to the L2"
  return m

/-- Then up to `budget` of its events before `stop`: whether none is left. -/
def runSome (m : L2Mem) (stop budget : Nat) : L2Mem × Bool := Id.run do
  let mut m := m
  for _ in [0:budget] do
    let some at_ := m.events.minKey? | return (m, true)
    if at_ ≥ stop then return (m, true)
    -- `m` itself the one without them, so the heap is not shared past the `return` (`SmMem.advance`).
    let (h, m0) := takeField m (·.events) (fun x => { x with events := {} })
    let e := h.min!
    m := { m0 with events := h.dropMin }.step at_ e
  return (m, m.events.minKey?.all (· ≥ stop))

/-- The request machine's work made since it was last taken. -/
def takeOps (m : L2Mem) : L2Mem × Array RmOp := ({ m with ops := #[] }, m.ops)

/-- The quantum's end, the request machine having done its work: `answers` its answers to the quantum's
performs, in order. Each answer sent gets its words, and each txn still on its way its own. The messages for
the SMs, stamped with their arrival. -/
def finish (m : L2Mem) (answers : Array (Array (Nat × Array UInt32))) : L2Mem × Array (Stamped Msg) :=
  let at_ (n : Nat) := answers[n - m.base]!
  let outbox := m.pending.foldl (init := m.outbox) fun o (i, n) => o.modify i fun s => match s.body with
    | .answer txn _ => { s with body := .answer txn (at_ n) }
    | _ => s
  let txns := m.performed.foldl (init := m.txns) fun ts (n, id) => ts.modify id fun y =>
    if y.answer == some n then { y with resp := at_ n, answer := none } else y
  ({ m with outbox := #[], pending := #[], performed := #[], base := m.performs, txns }, outbox)

end L2Mem

namespace Rm

@[inline] def takeFlat (m : Rm) : Rm × Flat := ({ m with flat := default }, m.flat)

def init (global : Store) (checked := true) : Rm := { flat := Flat.init global #[] 0, checked }

/-- CTA `cta` of `sm` starts with `bytes` of shared memory. -/
def addCta (m : Rm) (sm cta bytes : Nat) (init : Array (Nat × UInt32) := #[]) : Rm :=
  let (m, f) := m.takeFlat
  let (flat, i) := f.addCta bytes init
  { m with flat, ctas := m.ctas.insert (sm, cta) i }

/-- The request machine's slot for `a`, made on its first request. -/
private def slotOf (m : Rm) (a : Agent) : Rm × Nat :=
  match m.slots.get? a with
  | some s => (m, s)
  | none =>
    let (m, f) := m.takeFlat
    let (flat, s) := f.addSlot
    ({ m with flat, slots := m.slots.insert a s }, s)

/-- The agent's own CTA, which its issuer names. -/
private def ownCta : Agent → Nat × Nat
  | .warp sm _ cta => (sm, cta)
  | .async sm cta _ => (sm, cta)

/-- Replay one record of an SM's phase A. Without the request machine's checks of shared-memory requests
(`Config.checked`), such a request's issue is not replayed, nor any perform of a request not issued here. -/
private def replay (m : Rm) (e : Log) : Except String Rm := do
  match e with
  | .issue key a cta r =>
    if !m.checked && (r.space == .shared || r.space == .sharedCluster) then return m
    let (m, slot) := m.slotOf a
    let some own := m.ctas.get? (ownCta a) | throw s!"{repr a}: its CTA is unknown"
    let some ci := m.ctas.get? cta | throw s!"{repr key}: CTA {cta} is unknown"
    let (m, f) := m.takeFlat
    let (flat, id) ← f.issue { slot, tid := slot * 32, cta := own } r (cta := ci)
    return { m with flat, keys := m.keys.insert key (slot, id) }
  | .perform key reads =>
    let some (slot, id) := m.keys.get? key
      | if m.checked then throw s!"request {repr key} is not in flight" else return m
    let some (_, q) := m.flat.find slot id | throw s!"request {id} is not in flight"
    let lanes := reads.toList.map (·.1)
    let (m, f) := m.takeFlat
    -- Shared-memory lanes: their SM performed them on its CTA's shared memory, which the SM holds (the
    -- request machine keeps none); their checks and retirement here, the SM's bytes their reads
    -- (`Flat.deliverShared_spec`), together (`Flat.deliverSharedLanes_eq`).
    let m ← if q.req.space == .shared then do
        pure { m with flat := ← f.deliverSharedLanes slot id lanes }
      else do
        let (flat, got) ← f.deliverLanes slot id lanes
        for ((lane, read), read') in reads.toList.zip got do
          if read' != read then
            throw s!"{repr key} lane {lane}: the SM read {read}, the request machine {read'}"
        pure { m with flat }
    -- Forget the part once its last lane has performed.
    return if (m.flat.find slot id).isNone then { m with keys := m.keys.erase key } else m
  | .fence a =>
    let (m, slot) := m.slotOf a
    let (m, f) := m.takeFlat
    return { m with flat := ← f.fence slot }

/-- Lanes `lanes` of part `key` (`req`) performed (`Flat.deliverLanes`: one after another): their answers. -/
def perform (m : Rm) (key : Key) (lanes : Array Nat) (req : Req) :
    Except String (Rm × Array (Nat × Array UInt32)) := do
  let some (slot, rid) := m.keys.get? key | throw s!"request {repr key} is not in flight"
  let (m, f) := m.takeFlat
  let (flat, reads) ← f.deliverLanes slot rid lanes.toList
  -- Forget the part once its last lane has performed.
  let m := { m with flat, keys := if (flat.find slot rid).isNone then m.keys.erase key else m.keys }
  return (m, if req.op.returns then (lanes.zip reads.toArray).map fun (lane, read) => (lane, laneWords req read)
    else #[])

/-- `ops` done in order, each perform's answer after `answers`. -/
def run (m : Rm) (ops : Array RmOp) (answers : Array (Array (Nat × Array UInt32))) :
    Except String (Rm × Array (Array (Nat × Array UInt32))) := do
  let mut m := m
  let mut answers := answers
  for op in ops do
    match op with
    | .replay logs => for e in logs.qsort (·.before ·) do m ← m.replay e.body
    | .perform key lanes req =>
      let (m', a) ← m.perform key lanes req
      m := m'
      answers := answers.push a
  return (m, answers)

end Rm

namespace L2Mem

/-- Phase B of the quantum ending at `stop`, in one thread: the SMs' records replayed on the request machine,
their messages taken, the events before `stop` run, and the request machine's performs done in the order the
events made them. The messages for the SMs, stamped with their arrival. -/
def run (m : L2Mem) (rm : Rm) (logs : Array (Stamped Log)) (msgs : Array (Stamped Msg)) (stop : Nat) :
    Except String (L2Mem × Rm × Array (Stamped Msg)) := do
  let (rm, _) ← rm.run #[.replay logs] #[]
  -- Each event is taken once; the bound only guards a defect.
  let (m, _) := (← m.receive msgs).runSome stop 1000000000
  let (m, ops) := m.takeOps
  let (rm, answers) ← rm.run ops #[]
  let (m, out) := m.finish answers
  return (m, rm, out)

end L2Mem

end NV.Core.Memory
