import NV.Audit.Shadow
import NV.Async.MBarrierWord
import NV.PTX.LazyGlobal

/-!
# Auditing a launch

`NV.Audit.run` runs a launch on the PTX interpreter (`NV.PTX.Interp`, the one evaluator) as SIMT warps,
round-robin (`Machine.runWarps`), with the machine recording the requests it performs (`Machine.logging`).
After each step it reads what was performed and keeps, beside the run:

* which values tensor data decides (`Taint`). A step that branches on one, or addresses memory with one,
  or names an mbarrier or a parity with one, is refused: what the audit certifies must hold for every
  tensor, and such a step would make the run one tensor's;
* what each warp has observed (`View`) and who touched each shared and tensor-memory word (`Shadow`). An
  arrive on an mbarrier releases its warp's view into the phase in progress, and a `complete_tx` an
  asynchronous operation's writes (its issuer's moment, through the async proxy: the copy's implicit proxy
  fence); a wait that sees a phase complete acquires that phase's releases; a CTA barrier joins its
  participants' views; `fence.proxy.async` carries a warp's generic view to its proxy view. An access an
  earlier conflicting one its warp has not observed is a race (`Race`).

The verdict: the run's end, or the first refusal, race, fault or deadlock, with its source line.
-/

namespace NV.Audit

open NV.PTX NV.PTX.Sem

/-- An mbarrier, by what has arrived on it: releases into the phase in progress, and per completed phase. -/
structure Barrier where
  cur : View
  done : Array View := #[]
  deriving Inhabited

/-- One launch to audit: the interpreter's launch, and the global byte ranges holding tensor data. -/
structure Input where
  launch : NV.PTX.Launch
  tensor : Array (UInt64 × UInt64)
  /-- Global memory known by pattern, laid out as the run touches it. -/
  lazy : NV.PTX.LazyGlobal := {}
  fuel : Nat := 100_000_000

structure Verdict where
  ok : Bool
  why : String := ""
  steps : Nat := 0
  deriving Repr

structure St where
  m : Machine
  taint : Taint
  view : Array View
  now : Array Nat
  shadow : Shadow := {}
  bars : Std.HashMap (Nat × UInt64) Barrier := {}
  /-- Per (CTA, barrier id), the views released by `bar.arrive`s of the instance in progress. -/
  barArrived : Std.HashMap (Nat × Nat) View := {}

namespace St

def warps (s : St) : Nat := s.view.size

/-- Warp `w`'s view with its own present moment. -/
def own (s : St) (w : Nat) : View :=
  let v := s.view[w]!
  let t := s.now[w]!
  { sync := v.sync.set! w t, proxy := v.proxy.set! w t, tmem := v.tmem.set! w t }

/-- Warp `w` released: its moment advances, so what it does next is not covered by the release. -/
def tick (s : St) (w : Nat) : St := { s with now := s.now.modify w (· + 1) }

def acquire (s : St) (w : Nat) (v : View) : St := { s with view := s.view.modify w (·.join v) }

end St

/-- The line of thread `k`'s current instruction, for a message. -/
def lineOf (m : Machine) (k : Nat) : Nat := ((m.threads[k]!.current? m.env).map (·.line)).getD 0

/-- The registers an instruction uses where tensor data may not decide anything: an address's base, a branch's
guard, an mbarrier's operands. -/
def controls (pi : PInstr) : Array RegRef :=
  let addrBases := pi.args.foldl (fun acc a => match a with | .addr (.reg r) _ => acc.push r | _ => acc) #[]
  let guard := match pi.i.op, pi.guard with
    | .bra, some (_, r) | .brxIdx, some (_, r) => #[r]
    | _, _ => #[]
  let mbar := match pi.i.op with
    | .mbarrierInit | .mbarrierArrive | .mbarrierArriveDrop | .mbarrierExpectTx | .mbarrierCompleteTx
    | .mbarrierTestWait | .mbarrierTryWait => (pi.args.extract 1 pi.args.size).foldl (fun acc a => acc ++ a.regs) #[]
    | .barSync | .barArrive | .barrierSync | .barrierArrive | .barRed | .barrierRed => pi.args.foldl (fun acc a => acc ++ a.regs) #[]
    | _ => #[]
  addrBases ++ guard ++ mbar

/-- Thread `k`'s guard holds for instruction `pi`. -/
def guardOn (t : Thread) (pi : PInstr) : Bool :=
  match pi.guard with
  | none => true
  | some (neg, r) => (t.slot r.slot &&& 1 == 1) != neg

/-- The audit's reading of what step of thread `k` running `pi` performed (`log`), updating `s`; an error for a
race or a refused use. -/
def observe (s : St) (k : Nat) (pi : PInstr) (srcUnknown : Bool) (log : Array Performed) : Except String St := do
  let mut s := s
  let w := s.m.warp k
  let line := pi.line
  let mut loadedUnknown := false
  let mut loadedAny := false
  for e in log do
    let ew := s.m.warp e.thread
    let stamp : Stamp := { warp := ew, time := s.now[ew]!, async := e.async }
    -- Global, shared and tensor memory: who touched each word.
    if e.space == 0 || e.space == 1 || e.space == 4 then
      let (write, atomic) := match e.req.op with
        | .ld => (false, false) | .st => (true, false) | .atom .. | .red .. => (true, true) | .mbar _ => (false, false)
      if !(e.req.op matches .mbar _) then
        let first := e.addr.toNat
        let last := first + e.req.bytes
        for w4 in [first / 4 : (last + 3) / 4] do
          let wd : Byte := (e.space, e.owner, (4 * w4).toUInt64)
          let lo := (max first (4 * w4)) - 4 * w4
          let hi := (min last (4 * w4 + 4)) - 4 * w4
          let (race, sh) := s.shadow.access wd lo hi s.view[ew]! stamp write atomic
          s := { s with shadow := sh }
          if let some r := race then
            throw s!"line {line}: a data race on {match e.space with | 0 => "global" | 1 => "shared" | _ => "tensor"} memory word {wd.2.2}{if e.space == 0 then "" else s!" of CTA {wd.2.1}"}: \
              warp {r.earlier.warp}'s {if r.earlierWrite then "write" else "read"} and warp {r.later.warp}'s \
              {if r.laterWrite then "write" else "read"}, neither ordered before the other"
    -- What it read or wrote, known or unknown.
    match e.req.op with
    | .ld | .atom .. =>
      loadedAny := true
      if s.taint.rangeUnknown e.space e.owner e.addr e.req.bytes then loadedUnknown := true
    | _ => pure ()
    match e.req.op with
    | .st | .atom .. | .red .. =>
      -- An asynchronous operation writes what it loaded; one that loaded nothing (a tensor copy's box outside
      -- its tensor, filled) writes what the tensor's bounds decide: unknown.
      let unknown := if e.async then loadedUnknown || !loadedAny else srcUnknown || loadedUnknown
      s := { s with taint := s.taint.writeRange e.space e.owner e.addr e.req.bytes unknown }
    | _ => pure ()
    -- mbarrier operations: releases into the phase in progress, phases completing.
    if let .mbar op := e.req.op then
      let key := (e.owner * 4 + e.space, e.addr)
      let old : UInt64 := (e.resp[0]?.getD 0).toUInt64 ||| ((e.resp[1]?.getD 0).toUInt64 <<< (32 : UInt64))
      match op with
      | .init .. => s := { s with bars := s.bars.insert key { cur := View.zero s.warps } }
      | .inval => s := { s with bars := s.bars.erase key }
      | _ =>
        let b := s.bars.getD key { cur := View.zero s.warps }
        -- A release: the arriving warp's view, or an asynchronous operation's writes (its issuer's moment in
        -- both views: the copy's implicit proxy fence).
        let rel := if e.async then
            let z := View.zero s.warps
            { z with sync := z.sync.set! ew stamp.time, proxy := z.proxy.set! ew stamp.time }
          else s.own ew
        let b := { b with cur := b.cur.join rel }
        let new := (Async.MBarrierWord.apply op old).toOption.getD old
        let flipped := Async.MBarrierWord.phaseParity new != Async.MBarrierWord.phaseParity old
        let b := if flipped then { cur := View.zero s.warps, done := b.done.push b.cur } else b
        s := { s with bars := s.bars.insert key b }
        if !e.async then s := s.tick ew
  -- The step's own registers.
  let t := s.m.threads[k]!
  -- A wait that saw its phase complete acquires that phase's releases.
  if pi.i.op == .mbarrierTryWait || pi.i.op == .mbarrierTestWait then
    if let some e := log.find? fun e => e.thread == k && e.req.op == .ld then
      let p : Bool := match (pi.args[0]? : Option Arg) with | some (.reg r) => t.slot r.slot &&& 1 == 1 | _ => false
      if p == true then
        let key := (e.owner * 4 + e.space, e.addr)
        let b := s.bars.getD key { cur := View.zero s.warps }
        let word : UInt64 := (e.resp[0]?.getD 0).toUInt64 ||| ((e.resp[1]?.getD 0).toUInt64 <<< (32 : UInt64))
        -- The phase seen complete: the latest of the waited parity (`.parity`), else the latest.
        let n := b.done.size
        let waited := if pi.i.has .parity then
            let parity := (Async.MBarrierWord.phaseParity word + 1) % 2
            if n ≥ 1 && (n - 1) % 2 == parity then n - 1 else n - 2
          else n - 1
        if h : waited < n then s := s.acquire w b.done[waited]
  -- `fence.proxy.async`: what the warp observed in the generic proxy is now observed across proxies.
  if pi.i.op == .fence && pi.i.quals.any (fun q => toString (repr q) |>.contains "proxy") then
    s := { s with view := s.view.modify w fun v => { v with proxy := v.proxy.join v.sync } }
  -- `bar.arrive`: the warp's release into the instance in progress.
  if pi.i.op == .barArrive || pi.i.op == .barrierArrive then
    let id : Nat := match (pi.args[0]? : Option Arg) with | some (.reg r) => (t.slot r.slot).toNat | some (.imm (.int n _)) => n | _ => 0
    let key := (s.m.cta k, id)
    s := { s with barArrived := s.barArrived.insert key ((s.barArrived.getD key (View.zero s.warps)).join (s.own w)) }
    s := s.tick w
  -- Destinations: unknown when a source or a loaded byte is.
  let dsts := pi.dsts
  if !dsts.isEmpty then
    s := { s with taint := (s.taint.setDepth k t.frames.size).writeRegs k dsts (srcUnknown || loadedUnknown) }
  else
    s := { s with taint := s.taint.setDepth k t.frames.size }
  return s

/-- The CTA and cluster barriers the machine's release just completed: each group of threads it moved from a barrier wait to
running joins its warps' views (and the `bar.arrive`s of that instance), and each of those warps advances. -/
def released (s : St) (before after : Machine) : St := Id.run do
  let mut groups : Std.HashMap (Nat × Nat) (Array Nat) := {}
  for k in [0:before.threads.size] do
    let key := match before.waits[k]! with
      | .bar c id _ _ => some (c, id)
      -- A cluster barrier: keyed past every CTA's.
      | .cluster id _ => some (before.shared.size + before.clusterOf k, id)
      | _ => none
    if let some key := key then
      if after.waits[k]! matches .run then
        groups := groups.insert key ((groups.getD key #[]).push (after.warp k))
  let mut s := s
  for ((c, id), ws) in groups.toList do
    let ws := ws.toList.eraseDups
    let joined := ws.foldl (fun v w => v.join (s.own w)) ((s.barArrived.getD (c, id) (View.zero s.warps)))
    for w in ws do
      s := { s with view := s.view.set! w joined }
      s := s.tick w
    s := { s with barArrived := s.barArrived.erase (c, id) }
  return s

/-- Audit one launch of `prog`. -/
def run (prog : Prog) (inp : Input) : Verdict := Id.run do
  let m₀ ← match Machine.init prog inp.launch with
    | .ok m => pure m
    | .error e => return { ok := false, why := s!"the launch: {e}" }
  let m₀ := { m₀ with logging := true }
  let warps := m₀.warp (m₀.threads.size - 1) + 1
  let mut s : St := { m := m₀, taint := Taint.init m₀.threads.size inp.tensor,
                      view := Array.replicate warps (View.zero warps), now := Array.replicate warps 1 }
  let mut cur := 0
  let mut lz := inp.lazy
  for _ in [0:inp.fuel] do
    let before := s.m
    match s.m.release with
    | .error e => return { ok := false, why := e, steps := s.m.steps }
    | .ok m' =>
      s := released { s with m := m' } before m'
    let rs := s.m.runnable
    match rs.find? (· ≥ cur) <|> rs.head? with
    | none =>
      if (List.range s.m.threads.size).all (s.m.waits[·]! matches .exited) then
        return { ok := true, steps := s.m.steps }
      return { ok := false, why := s!"deadlock: {String.intercalate "; " (s.m.stuck.take 4)}", steps := s.m.steps }
    | some k =>
      let g := s.m.together k
      let msk := g.foldl (fun a j => a ||| ((1 : UInt32) <<< (s.m.lane j).toUInt32)) 0
      for j in g do
        let t := s.m.threads[j]!
        let some pi := t.current? s.m.env | return { ok := false, why := s!"thread {j} left its function", steps := s.m.steps }
        let on := guardOn t pi
        -- A use tensor data would decide: refused.
        if on then
          if let some r := (controls pi).find? (s.taint.regUnknown j ·) then
            return { ok := false, steps := s.m.steps,
                     why := s!"line {pi.line}: tensor data decides {pi.i.op.spelling} (register slot {r.slot})" }
        else if let some (_, r) := pi.guard then
          if pi.i.op == .bra && s.taint.regUnknown j r then
            return { ok := false, steps := s.m.steps, why := s!"line {pi.line}: tensor data decides a branch" }
        let srcUnknown := on && pi.srcs.any (s.taint.regUnknown j ·)
        match lz.stepThread s.m j msk with
        | .error e => return { ok := false, why := e, steps := s.m.steps }
        | .ok (m', _, lz') =>
          lz := lz'
          let log := m'.log
          let st' := { s with m := { m' with log := #[] } }
          match (if on then observe st' j pi srcUnknown log else .ok st') with
          | .error e => return { ok := false, why := e, steps := s.m.steps }
          | .ok st'' => s := st''
      cur := (g.foldl max k) + 1
  return { ok := false, why := s!"no completion within {inp.fuel} steps", steps := s.m.steps }

end NV.Audit
