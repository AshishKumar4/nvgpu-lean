import Std.Data.HashMap
import Std.Data.HashSet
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
every byte of global and shared memory. It runs in phase B of a quantum. Its timing is processes of
their own (`L2Sys`): each partition's slices, the memory's DRAM channels, and the crossbar's links,
each message between them a leg of the latency of the path it takes (`Config.leg`), so they run
apart a leg at a time; they take the SMs' messages, in stamp order, and run their events up to the
quantum's end. The request machine (`Rm`) replays what the SMs did to it in the quantum (`Log`),
checking that it gives every lane the bytes the SM gave it, then performs the lanes the slices
perform, in the order they perform them (`RmOp`), their answers' words filled in as the quantum
ends (`L2Sys.finish`). The answers reach the SMs at least a quantum later.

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
  /-- Its answer's words, which the request machine owes: its perform's name (the partition's process and its
  number there, `L2Mem.performs`); none without lanes performed. -/
  answer : Option (Nat × Nat) := none
  deriving Inhabited

/-- Whether a request crosses the partition link: a far line not served by its copy slice. -/
def L2Txn.crosses (x : L2Txn) : Bool := x.far && (x.x.copy.isNone || x.forwarded)

/-- What an answer's way back over the crossbar needs of its request (`retStage`, then `xretStage`). -/
structure RetX where
  sm : Nat
  /-- The SM's transaction. -/
  txn : Nat
  bytes : Nat
  crosses : Bool
  answer : Option (Nat × Nat)
  /-- A read forwarded from its copy slice: the copy slice, the line and the sectors it leaves there. -/
  copied : Option (Nat × Nat × Nat)
  deriving Inhabited

/-- A DRAM read's waiter: the partition's process it waits at, the cycle it is otherwise ready, and its request
there, which then goes on to its atomic unit (`atom`) or returns. -/
structure Waiter where
  lp : Nat
  ready : Nat
  txn : Nat
  atom : Bool
  deriving Inhabited

/-- A slice's DRAM read of sectors `mask` of `line`, for SM `sm`, leaving the slice at `left`: arriving at the
memory's process a leg later (`Config.leg`). `join`: the line's read the slice queued before, not yet started as
the slice knows (`L2Mem.pending`), which it joins rather than opening another. `after`: the arrival of the line's
sectors already on their way. -/
structure ReadReq where
  sm : Nat
  slice : Nat
  line : Nat
  mask : Nat
  after : Nat
  code : Bool
  left : Nat
  waiter : Waiter
  join : Bool
  deriving Inhabited

inductive L2Ev where
  /-- Crossbar: a far line request without a copy slice crossing the link to its home slice. -/
  | enter (sm : Nat) (x : LineReq)
  /-- Partition: a request reaching the slice that serves it (its copy slice, or its home slice). -/
  | arrive (y : L2Txn)
  /-- Crossbar: a read its copy slice lacks, sent on over the link to its home slice. -/
  | forward (y : L2Txn)
  | slice (txn : Nat)
  /-- An atomic reaching its slice's atomic unit, its line present. -/
  | atom (txn : Nat)
  /-- A DRAM fill of `line` in `slice` arriving at the cycle it was recorded with (partition; the memory's own). -/
  | filled (slice line ready : Nat)
  /-- Partition: the memory started the line's read the slice queued, its sectors `mask` arriving at `fill`. -/
  | started (slice line mask fill : Nat)
  /-- Partition: a write at the line's home slice drops its copy at `slice`. -/
  | invalidate (slice line sectors : Nat)
  /-- Partition: a forwarded read's line left at its copy slice `slice`, and the reads waiting there go on. -/
  | copied (slice line sectors : Nat)
  | ret (txn : Nat)
  /-- Crossbar: an answer's way back to its SM. -/
  | xret (r : RetX)
  /-- Memory: a slice's DRAM read. -/
  | read (r : ReadReq)
  /-- Memory: a dirty line evicted from a slice, `bytes` written back. -/
  | writeBack (line bytes : Nat)
  /-- Memory: DRAM channel `ch` free to start its next queued read (`chanStage`). -/
  | chan (ch : Nat)
  /-- Memory: channel `ch`'s held reads looking again: it has room (`Config.dramQueue`). -/
  | wake (ch : Nat)
  deriving Inhabited

/-- A read of a line's sectors from DRAM, held or queued for its channel: its reader, the requests waiting for it,
and the arrival of the line's sectors already on their way when it was queued (0: none). -/
structure DramRead where
  sm : Nat
  slice : Nat
  line : Nat
  mask : Nat
  after : Nat := 0
  /-- A code line (`Config.codeDramReads`), and the cycle it left its slice. -/
  code : Bool := false
  left : Nat := 0
  waiters : Array Waiter := #[]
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

/-- One of the L2 side's processes (`L2Sys`): the state of the part of it the process owns (`lp`), the rest unused;
its messages to the others (`outgoing`: process, cycle, event); and its work for the request machine (`ops`: its
cycle, its number among the process's performs, the op). -/
structure L2Mem where
  cfg : Config
  lp : Nat := 0
  outgoing : Array (Nat × Nat × L2Ev) := #[]
  ops : Array (Nat × Nat × RmOp) := #[]
  /-- The process's performs so far (the next one's number). -/
  performs : Nat := 0
  /-- The crossbar's answers in the outbox waiting for their words, each at its index there. -/
  pending : Array (Nat × (Nat × Nat)) := #[]
  ports : Array Port
  /-- Each port's rate (`L2Res.rates`), beside it by index. -/
  rates : Array Rate
  l2 : Array Tags
  /-- Per slice: line ↦ the sectors being filled from DRAM and the cycle they arrive. -/
  l2Fill : Array (Std.HashMap Nat (Nat × Nat))
  /-- Per `(slice, line)`: a DRAM read the slice queued that the memory has not started as the slice knows. -/
  queuedReads : Std.HashSet (Nat × Nat) := {}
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
  read, which later misses on the line join, and its started one's sectors and arrival. -/
  dram : Array DramRead := #[]
  freeDram : Array Nat := #[]
  dramOf : Std.HashMap (Nat × Nat) Nat := {}
  startedOf : Std.HashMap (Nat × Nat) (Nat × Nat) := {}
  /-- Per line, the last cycle of the latest write's data on the far link (`enterStage`). -/
  farWriteOut : Std.HashMap Nat Nat := {}
  /-- Per `(channel, SM)`, the SM's queued reads in order; per channel, the SMs with reads queued,
  in turn; whether the channel's next start is scheduled. -/
  chanQ : Std.HashMap (Nat × Nat) (Std.Queue Nat) := {}
  chanTurn : Array (Std.Queue Nat) := #[]
  chanArmed : Array Bool := #[]
  /-- Under `Config.dramQueue`: per channel, its reads waiting, and the reads for its lines held in arrival order. -/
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

/-- Process `lp` of the L2 side, the tags of the slices it owns holding `l2` from an earlier launch on the same
machine (empty tags if they do not fit this configuration); the other slices' tags hold nothing. -/
def init (c : Config) (lp : Nat) (l2 : Array Tags := #[]) : L2Mem :=
  { cfg := c, lp, ports := Array.replicate (L2Res.count c) {}, rates := L2Res.rates c,
    l2 := (Array.range c.slices).map fun s =>
      if c.partOf s != lp then Tags.empty 0 0
      else if l2.size == c.slices then l2[s]! else Tags.empty c.l2Sets c.l2Ways,
    l2Fill := Array.replicate c.slices {}, chanTurn := Array.replicate c.channels Std.Queue.empty,
    chanArmed := Array.replicate c.channels false, chanWaiting := Array.replicate c.channels 0,
    held := Array.replicate c.channels Std.Queue.empty, sliceSectors := Array.replicate c.slices 0 }

/-- The counters, the busiest slice's sectors and the busiest GPC link's bytes among them. -/
def countersNow (m : L2Mem) : Counters :=
  { m.counters with l2SliceMaxSectors := m.sliceSectors.foldl max 0,
                    gpcLinkMaxBytes := m.gpcBytes.fold (fun b _ v => max b v) 0 }

def next (m : L2Mem) : Option Nat := m.events.minKey?

/-- The last cycle any of the process's resources is busy with work already taken. -/
def busyUntil (m : L2Mem) : Nat := Id.run do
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

/-- Event `e` for process `lp` at `t`, a leg or more from now (`L2Sys.run`). -/
private def emit (m : L2Mem) (lp t : Nat) (e : L2Ev) : L2Mem := { m with outgoing := m.outgoing.push (lp, t, e) }

private def send (m : L2Mem) (t sm : Nat) (msg : Msg) : L2Mem :=
  { m with outbox := m.outbox.push { stamp := t, sm, seq := m.seq, body := msg }, seq := m.seq + 1 }

private def allocTxn (m : L2Mem) (x : L2Txn) : L2Mem × Nat :=
  match m.freeTxns.back? with
  | some i => ({ m with freeTxns := m.freeTxns.pop, txns := m.txns.set! i x }, i)
  | none => let i := m.txns.size; ({ m with txns := m.txns.push x }, i)

/-- The crossbar: a far line request without a copy slice crosses the link to its home slice. -/
private def enterStage (m : L2Mem) (t sm : Nat) (x : LineReq) : L2Mem :=
  let c := m.cfg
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
  m.emit (c.partOf x.slice) (last + c.out[1]!) (.arrive { sm, x, far := true })

/-- The crossbar: a read its copy slice lacks crosses the link to its home slice. -/
private def forwardStage (m : L2Mem) (t : Nat) (y : L2Txn) : L2Mem :=
  let c := m.cfg
  let (_, last, m) := m.take .farOut t y.x.bytes
  let m := { m with counters := { m.counters with l2FarSectors := m.counters.l2FarSectors + popcount y.x.sectors } }
  m.emit (c.partOf y.x.slice) (last + c.out[1]! - c.out[0]! - c.leg) (.arrive { y with forwarded := true })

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

/-- The memory: a dirty line evicted from a slice, written back on its channel. -/
private def writeBackStage (m : L2Mem) (t line bytes : Nat) : L2Mem :=
  let (_, _, m) := m.takeChan (channelOf m.cfg line) t bytes true
  { m with counters := { m.counters with dramWriteBytes := m.counters.dramWriteBytes + bytes } }

/-- The slices' tags out of `m`, which keeps an empty array (not inlined: see `NV.takeAt`). -/
@[noinline] private def detachTags (m : L2Mem) : Array Tags × L2Mem := (m.l2, { m with l2 := #[] })

/-- Fill sectors of a line in slice `s` (dirty for a write) at `t`, the dirty line it evicts going to the memory
a leg later. The slice's tags are taken out, so they are filled in place. -/
private def fillL2 (m : L2Mem) (t s line mask : Nat) (write : Bool) : L2Mem :=
  let (l2, m) := detachTags m
  let (tags, l2) := takeAt l2 s default
  let (tags, victim) := tags.fill line mask write
  let m := { m with l2 := l2.set! s tags }
  match victim with
  | some (v, dirty) =>
    if dirty == 0 then m else m.emit m.cfg.memLp (t + m.cfg.leg) (.writeBack v (popcount dirty * m.cfg.sectorBytes))
  | none => m

/-- The cycle a fill still queued for its channel arrives at: none yet. -/
private def queuedFill : Nat := 1000000000000000

/-- Start channel `ch`'s next queued read at `t` unless a start is already scheduled. -/
private def armChan (m : L2Mem) (ch t : Nat) : L2Mem :=
  if m.chanArmed.getD ch false then m
  else { m with chanArmed := m.chanArmed.modify ch (fun _ => true) }.push t (.chan ch)

/-- The memory: slice read `r`'s entry, which later reads of the line join until it starts (`dramOf`). -/
private def openRead (m : L2Mem) (r : ReadReq) : L2Mem × Nat :=
  let d : DramRead := { sm := r.sm, slice := r.slice, line := r.line, mask := r.mask, after := r.after, code := r.code,
                        left := r.left, waiters := #[r.waiter] }
  let (m, id) := match m.freeDram.back? with
    | some i => ({ m with freeDram := m.freeDram.pop, dram := m.dram.set! i d }, i)
    | none => ({ m with dram := m.dram.push d }, m.dram.size)
  ({ m with dramOf := m.dramOf.insert (r.slice, r.line) id }, id)

/-- The memory: read `id` queued on its line's channel at `t`, from its SM, after a code line's wait
(`Config.codeDramReads`: with that many of the SM's code lines already reading, it is read once the first of
them arrives, a DRAM read's time after it). -/
private def queueRead (m : L2Mem) (t id : Nat) : L2Mem :=
  let c := m.cfg
  let d := m.dram[id]!
  let m := if !d.code || c.codeDramReads == 0 then m else
    let reading := ((m.codeDram.get? d.sm).getD #[]).filter (· > d.left)
    let after := if reading.size < c.codeDramReads then d.after else
      max d.after (reading.foldl min (reading[0]!) + c.dramExtra)
    { m with codeDram := m.codeDram.insert d.sm (reading.push (max after (d.left + c.dramExtra))),
             dram := m.dram.modify id ({ · with after }) }
  let ch := channelOf c d.line
  let q := m.chanQ.getD (ch, d.sm) Std.Queue.empty
  let m := if q.isEmpty then { m with chanTurn := m.chanTurn.modify ch (·.enqueue d.sm) } else m
  let m := { m with chanQ := m.chanQ.insert (ch, d.sm) (q.enqueue id), chanWaiting := m.chanWaiting.modify ch (· + 1) }
  m.armChan ch t

/-- The memory: waiter `w` of a read arriving at `fill` goes on at its process. -/
private def release (m : L2Mem) (t fill : Nat) (w : Waiter) : L2Mem :=
  m.emit w.lp (max (t + m.cfg.leg) (max w.ready fill)) (if w.atom then .atom w.txn else .ret w.txn)

/-- The memory: a slice's read arriving at `t`. One for a line with a read not yet started (queued, or held) joins
it; one whose sectors a started read brings waits for it; else it opens a read, after the started one's arrival.
With `dramQueue` reads waiting for the line's channel (its own reads), a read that would queue another, and every
later one for its lines, is held in order until the channel starts one (`resume`). -/
private def readStage (m : L2Mem) (t : Nat) (r : ReadReq) : L2Mem :=
  let key := (r.slice, r.line)
  match m.dramOf.get? key with
  | some q => { m with dram := m.dram.modify q fun d => { d with mask := d.mask ||| r.mask, waiters := d.waiters.push r.waiter } }
  | none =>
    let started := (m.startedOf.get? key).filter (·.2 > t)
    match started with
    | some (mask, fill) =>
      if r.mask &&& mask == r.mask then m.release t fill r.waiter else openAndQueue m t { r with after := max r.after fill }
    | none => if r.join && r.mask == 0 then m.release t t r.waiter else openAndQueue m t r
where
  openAndQueue (m : L2Mem) (t : Nat) (r : ReadReq) : L2Mem :=
    let c := m.cfg
    let (m, id) := m.openRead r
    let ch := channelOf c r.line
    if c.dramQueue != 0 && (!m.held[ch]!.isEmpty || m.chanWaiting[ch]! ≥ c.dramQueue) then
      { m with held := m.held.modify ch (·.enqueue id) }
    else m.queueRead t id

/-- The memory: channel `ch` at `t`: once it is free, the next read in turn starts, one SM's at a time in turn,
each SM's in the order queued (the channel serves the SMs a burst of misses comes from alike); the line arrives
`dramExtra` after the transfer (a leg of it the way to its slice, `Config.leg`), and its waiters go on. -/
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
  let fill := max d.after (cLast + wait + c.dramExtra - c.leg)
  let lp := c.partOf d.slice
  m := { m with dramOf := m.dramOf.erase (d.slice, d.line), startedOf := m.startedOf.insert (d.slice, d.line) (d.mask, fill),
                freeDram := m.freeDram.push id }
  m := m.emit lp (t + c.leg) (.started d.slice d.line d.mask fill)
  m := m.emit lp fill (.filled d.slice d.line fill)
  m := m.push fill (.filled d.slice d.line fill)
  for w in d.waiters do m := m.release t fill w
  -- The channel has room: its held reads look again (`Config.dramQueue`).
  if !(m.held.getD ch Std.Queue.empty).isEmpty then m := m.push t (.wake ch)
  if !(m.chanTurn.getD ch Std.Queue.empty).isEmpty then m := m.armChan ch (max t (freeIn m))
  return m

/-- The memory: channel `ch`'s held reads go on in order while it has room. -/
private def resume (m : L2Mem) (t ch : Nat) : L2Mem := Id.run do
  let mut m := m
  -- Each held read goes on once; the bound only guards a defect.
  for _ in [0:1000000000] do
    if m.chanWaiting[ch]! ≥ m.cfg.dramQueue then break
    let some (id, rest) := m.held[ch]!.dequeue? | break
    m := { m with held := m.held.set! ch rest }.queueRead t id
  return m

/-- A recorded fill has arrived: forget it, unless a later one for the line replaced it (a slice's fills; the
memory's started reads). -/
private def filledStage (m : L2Mem) (s line ready : Nat) : L2Mem :=
  if m.lp == m.cfg.memLp then
    match m.startedOf.get? (s, line) with
    | some (_, r) => if r == ready then { m with startedOf := m.startedOf.erase (s, line) } else m
    | none => m
  else
  match m.l2Fill[s]!.get? line with
  | some (_, r) => if r == ready then { m with l2Fill := m.l2Fill.modify s (·.erase line) } else m
  | none => m

/-- A partition: the memory started the line's read the slice queued. -/
private def startedStage (m : L2Mem) (s line mask fill : Nat) : L2Mem :=
  { m with queuedReads := m.queuedReads.erase (s, line),
           l2Fill := m.l2Fill.modify s fun f => f.insert line (((f.get? line).map (·.1)).getD mask, fill) }

/-- A write at the home slice drops the line's copies in the other partitions, a leg later. -/
private def dropCopies (m : L2Mem) (t : Nat) (x : LineReq) : L2Mem := Id.run do
  let c := m.cfg
  if !c.farCopies then return m
  let home := c.partOf x.slice
  let mut m := m
  for q in [0:c.partitions] do
    if q != home then m := m.emit q (t + c.leg) (.invalidate (copySlice c x.line q) x.line x.sectors)
  return m

/-- The request's lanes performed here at `t`: the request machine's work (`RmOp.perform`), the answer it owes
the txn named by the process and its number there (none without lanes). -/
private def performLanes (m : L2Mem) (t id : Nat) : L2Mem :=
  let y := m.txns[id]!
  if y.x.lanes.isEmpty then { m with txns := m.txns.modify id ({ · with answer := none }) } else
  let k := m.performs
  { m with ops := m.ops.push (t, k, .perform y.x.key y.x.lanes y.x.req), performs := k + 1,
           txns := m.txns.modify id ({ · with answer := some (m.lp, k) }) }

/-- A far read at its copy slice: served there if every sector is present, held there if the
missing ones are on their way from reads forwarded before it, else sent on to the crossbar, a leg later, for the
link to its home slice. -/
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
    m := m.performLanes t id
    return m.push sLast (.ret id)
  m := { m with freeTxns := m.freeTxns.push id,
                copyFill := m.copyFill.insert key (coming ||| y.x.sectors, leaders + 1, waiting) }
  return m.emit c.xbarLp (sLast + c.leg) (.forward y)

private def sliceStage (m : L2Mem) (t id : Nat) : L2Mem := Id.run do
  let c := m.cfg
  let y := m.txns[id]!
  if let some cs := y.x.copy then
    if !y.forwarded then return m.copyStage t id cs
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
  let mut m := m.performLanes t id
  -- Sectors still arriving from DRAM.
  let (pmask, pready) := (m.l2Fill[x.slice]!.get? x.line).getD (0, 0)
  let (pmask, pready) := if pready ≤ t then (0, 0) else (pmask, pready)
  let mut ready := sLast
  match x.req.op with
  | .st =>
    m := { m with counters := { m.counters with l2WriteSectors := m.counters.l2WriteSectors + n },
                  sliceSectors := m.sliceSectors.modify x.slice (· + n) }
    m := (m.fillL2 sLast x.slice x.line x.sectors true).dropCopies t x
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
    let waiter : Waiter := { lp := m.lp, ready, txn := id, atom := write }
    if write then m := m.dropCopies t x
    -- A miss reads its sectors from DRAM through the line's channel (`chanStage`), a leg later at the memory,
    -- joining the line's read the slice queued there if there is one; a request needing sectors a queued read
    -- brings waits for it.
    let queuedHere := m.queuedReads.contains (x.slice, x.line)
    if miss != 0 then
      let bytes := popcount miss * c.sectorBytes
      m := { m with counters := { m.counters with dramReadBytes := m.counters.dramReadBytes + bytes },
                    l2Fill := m.l2Fill.modify x.slice (·.insert x.line (pmask ||| miss, queuedFill)),
                    queuedReads := m.queuedReads.insert (x.slice, x.line) }
      return m.emit c.memLp (sLast + c.leg)
        (.read { sm := y.sm, slice := x.slice, line := x.line, mask := miss, after := if queued then 0 else pready,
                 code := x.code, left := sLast, waiter, join := queuedHere })
    if x.sectors &&& pmask != 0 && queued && queuedHere then
      return m.emit c.memLp (sLast + c.leg)
        (.read { sm := y.sm, slice := x.slice, line := x.line, mask := 0, after := 0, code := x.code, left := sLast,
                 waiter, join := true })
    return m.push ready (if write then .atom id else .ret id)
  return m.push ready (.ret id)

private def atomStage (m : L2Mem) (t id : Nat) : L2Mem :=
  let y := m.txns[id]!
  let (_, last, m) := m.take (.atom y.x.slice) t y.x.lanes.size
  m.push (last + m.cfg.atomCycles) (.ret id)

/-- The answer leaves the slice at `t`, for the crossbar a leg later. -/
private def retStage (m : L2Mem) (t id : Nat) : L2Mem :=
  let c := m.cfg
  let y := m.txns[id]!
  let x := y.x
  let m := { m with freeTxns := m.freeTxns.push id }
  let bytes := match x.req.op with
    | .ld => popcount x.sectors * c.sectorBytes
    | .atom .. => x.lanes.size * x.req.bytes
    | _ => 0
  -- A read forwarded from its copy slice leaves the line there on its way back.
  let copied := match x.copy with
    | some cs => if y.forwarded && x.req.op == .ld then some (cs, x.line, x.sectors) else none
    | none => none
  m.emit c.xbarLp (t + c.leg) (.xret { sm := y.sm, txn := x.txn, bytes, crosses := y.crosses, answer := y.answer, copied })

/-- The crossbar: an answer's way back from its slice, the link between the partitions (crossing it) and its GPC's
and TPC's links, a leg less its latency there. -/
private def xretStage (m : L2Mem) (t : Nat) (r : RetX) : L2Mem := Id.run do
  let c := m.cfg
  let mut m := m
  let mut last := t
  if r.crosses then
    let (_, l, m') := m.take .farIn t r.bytes
    m := m'
    last := l
  -- When the line reaches its copy slice: before the GPC link, which is the reader's own.
  let atCopy := last + c.back[if r.crosses then 1 else 0]! - c.back[0]! - c.leg
  -- Data back to an SM passes its GPC's link, which the GPC's SMs share.
  if r.bytes > 0 && c.gpcLink.units > 0 then
    if let some g := c.gpcOf[r.sm]? then
      let (_, l, m') := m.take (.gpc g) last r.bytes
      m := { m' with gpcBytes := m'.gpcBytes.insert g ((m'.gpcBytes.getD g 0) + r.bytes) }
      last := l
  -- Then its TPC's, which the TPC's two SMs share.
  if r.bytes > 0 && c.tpcLink.units > 0 && r.sm / 2 < c.tpcs then
    let (_, l, m') := m.take (.tpc (r.sm / 2)) last r.bytes
    m := m'
    last := l
  let answer := last + c.back[if r.crosses then 1 else 0]! - c.leg
  if let some (cs, line, sectors) := r.copied then m := m.emit (c.partOf cs) atCopy (.copied cs line sectors)
  -- Its words, which the request machine owes, filled in as the quantum ends (`L2Sys.finish`).
  if let some a := r.answer then m := { m with pending := m.pending.push (m.outbox.size, a) }
  return m.send answer r.sm (.answer r.txn #[])

/-- A partition: a forwarded read's line left at its copy slice; the reads waiting there look again. -/
private def copiedStage (m : L2Mem) (t cs line sectors : Nat) : L2Mem := Id.run do
  let mut m := m.fillL2 t cs line sectors false
  if let some (coming, leaders, waiting) := m.copyFill.get? (cs, line) then
    m := { m with copyFill := if leaders ≤ 1 then m.copyFill.erase (cs, line)
                              else m.copyFill.insert (cs, line) (coming, leaders - 1, #[]) }
    for w in waiting do m := m.push t (.slice w)
  return m

private def step (m : L2Mem) (t : Nat) : L2Ev → L2Mem
  | .enter sm x => m.enterStage t sm x
  | .arrive y => let (m, id) := m.allocTxn y; m.sliceStage t id
  | .forward y => m.forwardStage t y
  | .slice id => m.sliceStage t id
  | .atom id => m.atomStage t id
  | .filled s line ready => m.filledStage s line ready
  | .started s line mask fill => m.startedStage s line mask fill
  | .invalidate s line sectors => { m with l2 := m.l2.modify s (·.invalidate line sectors) }
  | .copied s line sectors => m.copiedStage t s line sectors
  | .ret id => m.retStage t id
  | .xret r => m.xretStage t r
  | .read r => m.readStage t r
  | .writeBack line bytes => m.writeBackStage t line bytes
  | .chan ch => m.chanStage t ch
  | .wake ch => m.resume t ch

/-- The process's events before `stop`. -/
def runUntil (m : L2Mem) (stop : Nat) : L2Mem := Id.run do
  let mut m := m
  -- Each event is taken once; the bound only guards a defect.
  for _ in [0:1000000000] do
    let some at_ := m.events.minKey? | break
    if at_ ≥ stop then break
    -- `m` itself the one without them, so the heap is not shared past the `break` (`SmMem.advance`).
    let (h, m0) := takeField m (·.events) (fun x => { x with events := {} })
    let e := h.min!
    m := { m0 with events := h.dropMin }.step at_ e
  return m

/-- Its messages to the other processes, and its work for the request machine, taken out. -/
def takeOut (m : L2Mem) : L2Mem × Array (Nat × Nat × L2Ev) × Array (Nat × Nat × RmOp) :=
  ({ m with outgoing := #[], ops := #[] }, m.outgoing, m.ops)

/-- Event `e` at `t`, from another process. -/
def deliver (m : L2Mem) (t : Nat) (e : L2Ev) : L2Mem := m.push t e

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

/-- The L2 side: its processes (`Config.lps`: the partitions', the memory's and the crossbar's), which run apart a
leg at a time (`Config.leg`: every message between them takes at least one), their messages exchanged in between
in (cycle, process, order) order; the request machine's work from them in the same order (`order`: each perform's
name); and the answers it gave for performs whose answer has not been sent yet (`owed`). -/
structure L2Sys where
  cfg : Config
  lps : Array L2Mem
  order : Array (Nat × Nat) := #[]
  owed : Std.HashMap (Nat × Nat) (Array (Nat × Array UInt32)) := {}
  deriving Inhabited

namespace L2Sys

/-- The L2 side, its slices' tags holding `l2` from an earlier launch on the same machine (empty tags if they do
not fit this configuration). -/
def init (c : Config) (l2 : Array Tags := #[]) : L2Sys :=
  { cfg := c, lps := (Array.range c.lps).map (L2Mem.init c · l2) }

/-- Its slices' tags, each from the partition that owns it. -/
def tags (s : L2Sys) : Array Tags := (Array.range s.cfg.slices).map fun i => (s.lps[s.cfg.partOf i]?.bind (·.l2[i]?)).getD default

/-- `f` on slice `i`'s tags, in the partition that owns it. -/
def modifyTags (s : L2Sys) (i : Nat) (f : Tags → Tags) : L2Sys :=
  { s with lps := s.lps.modify (s.cfg.partOf i) fun m => { m with l2 := m.l2.modify i f } }

def countersNow (s : L2Sys) : Counters := s.lps.foldl (fun k m => k.add m.countersNow) {}

def next (s : L2Sys) : Option Nat :=
  s.lps.foldl (fun acc m => match acc, m.next with
    | some a, some b => some (min a b) | none, b => b | a, none => a) none

def busyUntil (s : L2Sys) : Nat := s.lps.foldl (fun b m => max b m.busyUntil) 0

/-- Phase B's start: the SMs' messages of the quantum taken, in stamp order, each to the process it reaches: a line
request to the partition of the slice that serves it (its copy slice, or its home slice), or, a far line without a
copy slice, to the crossbar's link; the SM-to-SM network's messages to their SMs. -/
def receive (s : L2Sys) (msgs : Array (Stamped Msg)) : Except String L2Sys := do
  let c := s.cfg
  let (lps, s) := takeField s (·.lps) (fun x => { x with lps := #[] })
  let mut lps := lps
  for msg in msgs.qsort (·.before ·) do
    match msg.body with
    | .line x =>
      let far := c.partOf x.slice != c.nearPartition[msg.sm]!
      if far && x.copy.isNone then lps := lps.modify c.xbarLp (·.deliver msg.stamp (.enter msg.sm x))
      else
        let lp := c.partOf (x.copy.getD x.slice)
        lps := lps.modify lp (·.deliver (msg.stamp + c.out[0]!) (.arrive { sm := msg.sm, x, far }))
    | .peer x =>
      lps := lps.modify c.xbarLp fun m => m.send
        (msg.stamp + if pairTensor x.req && c.pairOut > 0 then c.pairOut else c.dsmemOut) x.to (.peer x)
    | .peerAnswer key resp pair =>
      lps := lps.modify c.xbarLp fun m => m.send
        (msg.stamp + if pair && c.pairBack > 0 then c.pairBack else c.dsmemBack) key.sm (.peerAnswer key resp pair)
    | .answer .. => throw "an answer sent to the L2"
  return { s with lps }

/-- Each process's events before `stop`: in tasks of their own with `par`, else one after another (the same). -/
def window (s : L2Sys) (stop : Nat) (par : Bool) : L2Sys := Id.run do
  let (lps, s) := takeField s (·.lps) (fun x => { x with lps := #[] })
  if !par then return { s with lps := lps.map (·.runUntil stop) }
  -- Each process handed to its task whole, and taken back whole, so it is updated in place.
  let mut lps := lps
  let mut tasks : Array (Task L2Mem) := #[]
  for i in [0:lps.size] do
    let (m, rest) := takeAt lps i default
    lps := rest
    tasks := tasks.push (Task.spawn fun _ => m.runUntil stop)
  let mut out : Array L2Mem := #[]
  for i in [0:tasks.size] do
    let (t, rest) := takeAt tasks i default
    tasks := rest
    out := out.push t.get
  return { s with lps := out }

/-- The processes' messages to each other delivered, and their work for the request machine taken, both in
(cycle, process, order) order: the work, its performs' names recorded (`order`). -/
def exchange (s : L2Sys) : L2Sys × Array RmOp := Id.run do
  let (lps, s) := takeField s (·.lps) (fun x => { x with lps := #[] })
  let mut lps := lps
  let mut msgs : Array (Nat × Nat × Nat × Nat × L2Ev) := #[]
  let mut work : Array (Nat × Nat × Nat × RmOp) := #[]
  for i in [0:lps.size] do
    let (m, rest) := takeAt lps i default
    let (m, out, ops) := m.takeOut
    lps := rest.set! i m
    for j in [0:out.size] do
      let (lp, t, e) := out[j]!
      msgs := msgs.push (t, i, j, lp, e)
    for (t, k, op) in ops do work := work.push (t, i, k, op)
  let before (a b : Nat × Nat × Nat) : Bool := a.1 < b.1 || (a.1 == b.1 && (a.2.1 < b.2.1 || (a.2.1 == b.2.1 && a.2.2 < b.2.2)))
  for (t, _, _, lp, e) in msgs.qsort (fun a b => before (a.1, a.2.1, a.2.2.1) (b.1, b.2.1, b.2.2.1)) do
    lps := lps.modify lp (·.deliver t e)
  let sorted := work.qsort (fun a b => before (a.1, a.2.1, a.2.2.1) (b.1, b.2.1, b.2.2.1))
  return ({ s with lps, order := s.order ++ sorted.map fun (_, i, k, _) => (i, k) }, sorted.map (·.2.2.2))

/-- Phase B's end, the request machine having done the quantum's work: `answers` its answers to the quantum's
performs, in order (`order`). Each answer sent gets its words; those still owed are kept. The messages for the SMs,
stamped with their arrival. -/
def finish (s : L2Sys) (answers : Array (Array (Nat × Array UInt32))) : L2Sys × Array (Stamped Msg) := Id.run do
  let mut owed := s.owed
  for i in [0:s.order.size] do owed := owed.insert s.order[i]! answers[i]!
  let x := s.cfg.xbarLp
  let (lps, s) := takeField s (·.lps) (fun y => { y with lps := #[] })
  let (m, lps) := takeAt lps x default
  let mut outbox := m.outbox
  for (i, a) in m.pending do
    let words := (owed.get? a).getD #[]
    owed := owed.erase a
    outbox := outbox.modify i fun o => match o.body with
      | .answer txn _ => { o with body := .answer txn words }
      | _ => o
  return ({ s with lps := lps.set! x { m with outbox := #[], pending := #[] }, order := #[], owed }, outbox)

/-- Phase B of the quantum `[start, stop)` in one thread: the SMs' records replayed on the request machine, their
messages taken, the processes run a leg at a time to `stop`, and the request machine's performs done in the order
they made them. The messages for the SMs, stamped with their arrival. -/
def run (s : L2Sys) (rm : Rm) (logs : Array (Stamped Log)) (msgs : Array (Stamped Msg)) (start stop : Nat) :
    Except String (L2Sys × Rm × Array (Stamped Msg)) := do
  let (rm, _) ← rm.run #[.replay logs] #[]
  let mut sys ← s.receive msgs
  let mut rm := rm
  let mut answers := #[]
  let leg := sys.cfg.leg
  -- Each pass is one leg of the quantum; the bound only guards a defect.
  for i in [0:1000000000] do
    let w := start + i * leg
    if w ≥ stop then break
    let (sys', ops) := (sys.window (min (w + leg) stop) false).exchange
    sys := sys'
    let (rm', answers') ← rm.run ops answers
    rm := rm'
    answers := answers'
  let (done, out) := sys.finish answers
  return (done, rm, out)

end L2Sys

end NV.Core.Memory
