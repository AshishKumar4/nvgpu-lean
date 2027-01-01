import NV.Memory.Events

/-!
# The request machine

The operational memory of the simulator, and of the soundness theorem: one flat copy of each
state space, and the requests issued and not yet performed. An issued request is in flight; the
timing core decides when each lane of it is delivered, and delivery performs that lane on the
flat memory (reads, then writes, as one step). The machine refuses a delivery the ISA does not
allow, so a timing model that breaks the memory model is caught, not hidden:

* a thread's accesses to overlapping bytes perform in the order it issued them;
* a release performs only once every earlier request of its thread has;
* nothing of a thread performs while an earlier acquire of that thread is in flight.

Fences and barrier arrivals proceed only once the issuer has nothing in flight (`drained`).
Barriers are counted here too: an arrival joins the barrier's current instance, which completes
when the expected number of threads have arrived, and a wait passes once its instance has
completed.

Lane `l` of an issuer is memory-model thread `tid + l`. `Mem.sound` (`NV.Formal.Sound`) proves
that every sequence of steps this machine accepts performs a consistent execution.

Shared memory across the cluster (`shared::cluster`) and local memory are not modelled yet:
delivering them is an error.
-/

namespace NV

/-- Who issues: a thread (PTX) or a warp (SASS). `slot` names its in-flight queue. -/
structure Issuer where
  slot : Nat
  /-- Memory-model thread of lane 0. -/
  tid : Nat
  /-- The CTA whose shared memory `.shared` addresses name. -/
  cta : Nat
  deriving DecidableEq, Repr, Inhabited

structure InFlight where
  id : Nat
  who : Issuer
  /-- The CTA whose shared memory the request's `.shared` addresses name: the issuer's, or a peer's
  for a `shared::cluster` access the timing core resolved to it. -/
  cta : Nat
  req : Req
  /-- Active lanes not yet delivered. -/
  lanes : List Nat
  deriving Inhabited

/-- A barrier: its completed instances and the threads arrived in the current one. -/
structure Barrier where
  done : Nat := 0
  arrived : Nat := 0
  /-- Threads the current instance expects, set by its first arrival. -/
  expected : Nat := 0
  deriving Inhabited

structure Flat where
  global : Store
  /-- Shared memory, per CTA. -/
  shared : Array Store
  /-- In-flight requests, per issuer slot, oldest first. -/
  queues : Array (List InFlight)
  next : Nat := 0
  /-- Barriers, by the index the caller gives them (CTA barrier or cluster barrier). -/
  bars : Array Barrier := #[]
  deriving Inhabited

namespace Flat

def init (global : Store) (shared : Array Store) (slots : Nat) : Flat :=
  { global, shared, queues := Array.replicate slots [] }

/-- The location lane `lane` of `r` accesses, its shared addresses naming CTA `cta`. -/
def loc (cta : Nat) (r : Req) (lane : Nat) : Option Loc :=
  (r.addrs[lane]?).join.map fun a =>
    { space := r.space, owner := if r.space == .shared then cta else 0, addr := a.toNat }

def queue (m : Flat) (slot : Nat) : List InFlight := m.queues[slot]?.getD []

/-- Issue `r`, its shared addresses naming CTA `cta`; its active lanes are in flight. The
request's id. -/
def issue (m : Flat) (who : Issuer) (r : Req) (cta : Nat := who.cta) : Except String (Flat × Nat) :=
  if !(who.slot < m.queues.size) then .error s!"issuer slot {who.slot} outside the machine's {m.queues.size}"
  else if !([1, 2, 4, 8, 16].contains r.bytes) then .error s!"a {r.bytes}-byte access"
  else
    let lanes := (List.range r.addrs.size).filter fun l => (r.addrs[l]?).join.isSome
    let q : InFlight := { id := m.next, who, cta, req := r, lanes }
    .ok ({ m with queues := m.queues.modify who.slot (· ++ [q]), next := m.next + 1 }, m.next)

/-- The issuer has no request in flight. -/
def drained (m : Flat) (slot : Nat) : Bool := (m.queue slot).isEmpty

/-- Lane `lane` of `a` and of `b` touch overlapping bytes. -/
def overlap (a b : InFlight) (lane : Nat) : Bool :=
  match loc a.cta a.req lane, loc b.cta b.req lane with
  | some x, some y => x.space == y.space && x.owner == y.owner &&
      x.addr < y.addr + b.req.bytes && y.addr < x.addr + a.req.bytes
  | _, _ => false

/-- `overlap` without building either lane's `Loc` (`loc`): the timing core asks it for every pair of
an issuer's requests in flight, lane by lane; the two `Loc`s and their `Option`s a call allocated were
a twentieth of a run (`overlap_eq_overlapFast`). -/
def overlapFast (a b : InFlight) (lane : Nat) : Bool :=
  let ra := a.req; let rb := b.req
  match (if h : lane < ra.addrs.size then ra.addrs[lane] else none),
        (if h : lane < rb.addrs.size then rb.addrs[lane] else none) with
  | some x, some y =>
    ra.space == rb.space &&
      (if ra.space == .shared then a.cta else 0) == (if rb.space == .shared then b.cta else 0) &&
      x.toNat < y.toNat + rb.bytes && y.toNat < x.toNat + ra.bytes
  | _, _ => false

@[csimp] theorem overlap_eq_overlapFast : @overlap = @overlapFast := by
  funext a b lane
  simp only [overlap, overlapFast, loc]
  cases ha : (a.req.addrs[lane]?).join <;> cases hb : (b.req.addrs[lane]?).join <;>
    simp_all [getElem?_def, Option.join] <;> split at ha <;> split at hb <;> simp_all

/-- Why lane `lane` of request `q` may not perform while `p`, issued earlier by the same issuer,
is in flight; `none` when it may. -/
def blocker (p q : InFlight) (lane : Nat) : Option String :=
  if !p.lanes.contains lane then none
  else if overlap p q lane then some "an earlier access to the same bytes is in flight"
  else if q.req.releases then some "a release before its thread's earlier requests"
  else if p.req.acquires then some "an access before its thread's earlier acquire"
  else none

/-- The store of a space instance. -/
def store? (m : Flat) (l : Loc) : Option Store :=
  match l.space with
  | .global => if l.owner = 0 then some m.global else none
  | .shared => m.shared[l.owner]?
  | _ => none

def setStore (m : Flat) (l : Loc) (s : Store) : Flat :=
  match l.space with
  | .shared => { m with shared := m.shared.set! l.owner s }
  | _ => { m with global := s }

/-- `size` bytes at offset `off`. -/
def readBytes (s : Store) (off size : Nat) : List UInt8 :=
  (List.range size).map fun i => s.readByte (off + i)

/-- Bytes `[o, o + n)` of page `p`, built from the last back onto `acc`. -/
def pageBytes (p : ByteArray) (o : Nat) : Nat → List UInt8 → List UInt8
  | 0, acc => acc
  | n + 1, acc => pageBytes p o n (p.get! (o + n) :: acc)

/-- `readBytes` built from its last byte back (`readBytes_eq_readBytesFast`): the spec's `List.range`
was a list of its own for every lane's read. A read inside one page finds the page once (every byte
looked it up through the page table, a tenth of a timed launch's master). -/
def readBytesFast (s : Store) (off size : Nat) : List UInt8 :=
  if off % pageSize + size ≤ pageSize then
    match s.page (off >>> pageBits) with
    | some p => pageBytes p (off % pageSize) size []
    | none => List.replicate size 0
  else go size []
where
  go : Nat → List UInt8 → List UInt8
    | 0, acc => acc
    | n + 1, acc => go n (s.readByte (off + n) :: acc)

theorem readBytesFast_go (s : Store) (off : Nat) :
    ∀ n acc, readBytesFast.go s off n acc = (List.range n).map (fun i => s.readByte (off + i)) ++ acc
  | 0, acc => by simp [readBytesFast.go]
  | n + 1, acc => by
    rw [readBytesFast.go, readBytesFast_go s off n, List.range_succ, List.map_append]
    simp

theorem pageBytes_eq (p : ByteArray) (o : Nat) :
    ∀ n acc, pageBytes p o n acc = (List.range n).map (fun i => p.get! (o + i)) ++ acc
  | 0, acc => by simp [pageBytes]
  | n + 1, acc => by
    rw [pageBytes, pageBytes_eq p o n, List.range_succ, List.map_append]
    simp

/-- A byte of the page `off` is in, from that page's offset. -/
theorem readByte_inPage (s : Store) (off i : Nat) (h : off % pageSize + i < pageSize) :
    s.readByte (off + i) = match s.page (off >>> pageBits) with
      | some p => p.get! (off % pageSize + i)
      | none => 0 := by
  have hs : pageSize = 65536 := rfl
  rw [hs] at h
  have h1 : (off + i) >>> pageBits = off >>> pageBits := by
    simp only [Nat.shiftRight_eq_div_pow, pageBits]
    omega
  have h2 : (off + i) % pageSize = off % pageSize + i := by rw [hs]; omega
  simp only [Store.readByte, h1, h2]
  rfl

@[csimp] theorem readBytes_eq_readBytesFast : @readBytes = @readBytesFast := by
  funext s off size
  unfold readBytesFast
  split
  · rename_i h
    have hm : ∀ i ∈ List.range size, s.readByte (off + i) = match s.page (off >>> pageBits) with
        | some p => p.get! (off % pageSize + i)
        | none => 0 := fun i hi => readByte_inPage s off i (by simp at hi; omega)
    rw [readBytes, List.map_congr_left hm]
    split
    · simp [pageBytes_eq]
    · simp [List.map_const']
  · simp [readBytes, readBytesFast_go]

/-- Bytes `bs` at offset `off`. -/
def writeBytes (s : Store) (off : Nat) : List UInt8 → Store
  | [] => s
  | b :: bs => writeBytes (s.writeByte off b) (off + 1) bs

/-- Write pieces `ps` of lane `lane` of `r` at store offset `off`, its reads having returned `read`. -/
def performWrites (r : Req) (lane off : Nat) (read : List UInt8) : List Piece → Store →
    Except String Store
  | [], s => .ok s
  | p :: ps, s =>
    match r.written lane p read with
    | some v =>
      if v.length = p.size then performWrites r lane off read ps (writeBytes s (off + p.off) v)
      else .error s!"lane {lane}: {v.length} bytes of operands for a {p.size}-byte write"
    | none => .error s!"{repr r.op}: not supported yet"

/-- The bytes lane `lane`'s reads return from store `s` at offset `off`: all of the access's bytes
when it reads (its read pieces cover them). -/
def readPart (r : Req) (off : Nat) (s : Store) : List UInt8 :=
  if r.pieces.any (!·.write) then readBytes s off r.bytes else []

/-- Perform lane `lane` of `r` at location `l` on store `s`: its reads (which all come before its
writes), then its writes. The new store and the bytes the reads returned. -/
def perform (r : Req) (lane : Nat) (l : Loc) (s : Store) : Except String (Store × List UInt8) :=
  if !s.contains (UInt64.ofNat l.addr) r.bytes then
    .error s!"lane {lane}: {r.bytes}-byte access at {l.addr} outside {repr r.space}"
  else
    let off := l.addr - s.base.toNat
    let read := readPart r off s
    (performWrites r lane off read (r.pieces.filter (·.write)) s).map (·, read)

/-- The in-flight request `id` of issuer slot `slot`, and its index in the slot's queue. -/
def find (m : Flat) (slot id : Nat) : Option (Nat × InFlight) :=
  ((m.queue slot).findIdx? (·.id == id)).map fun i => (i, (m.queue slot)[i]!)

/-- Request `p` once lane `lane` of request `id` has performed. -/
def retireOne (id lane : Nat) (p : InFlight) : Option InFlight :=
  if p.id == id then
    if (p.lanes.erase lane).isEmpty then none else some { p with lanes := p.lanes.erase lane }
  else some p

/-- The queue once lane `lane` of request `id` has performed: the request without that lane, or
without the request when it was its last. -/
def retire (qs : List InFlight) (id lane : Nat) : List InFlight :=
  qs.filterMap (retireOne id lane)

/-- `qs.filterMap f` for an `f` that keeps every request but `id`'s as it is (`shareFrom_eq`), the queue past
`id`'s first request kept whole where it holds no other of `id`'s: only the requests up to it rebuilt, not
the whole queue for each lane a request retires. -/
def shareFrom (id : Nat) (f : InFlight → Option InFlight) : List InFlight → List InFlight
  | [] => []
  | p :: ps =>
    if p.id == id then
      let rest := if ps.all (·.id != id) then ps else ps.filterMap f
      match f p with
      | some p' => p' :: rest
      | none => rest
    else p :: shareFrom id f ps

theorem shareFrom_eq {id : Nat} {f : InFlight → Option InFlight} (hf : ∀ p : InFlight, p.id ≠ id → f p = some p) :
    ∀ qs, shareFrom id f qs = qs.filterMap f
  | [] => rfl
  | p :: ps => by
    have hrest : (if ps.all (·.id != id) then ps else ps.filterMap f) = ps.filterMap f := by
      split
      · next hall =>
        have hkeep : ∀ x ∈ ps, f x = some x := fun x hx =>
          hf x (by simpa using List.all_eq_true.1 hall x hx)
        have hc : ps.filterMap f = ps.filterMap some := by
          clear hall
          induction ps with
          | nil => rfl
          | cons y ys ih =>
            rw [List.filterMap_cons, List.filterMap_cons, hkeep y (by simp),
              ih fun x hx => hkeep x (by simp [hx])]
        rw [hc, List.filterMap_some]
      · rfl
    by_cases h : p.id = id
    · rw [shareFrom, if_pos (by simp [h])]
      try dsimp only
      rw [hrest, List.filterMap_cons]
      cases f p <;> rfl
    · simp only [shareFrom, beq_iff_eq, h, ↓reduceIte, if_false, List.filterMap_cons, hf p h, shareFrom_eq hf ps]

/-- `retire` sharing the queue past the request (`shareFrom`). -/
def retireFast (qs : List InFlight) (id lane : Nat) : List InFlight :=
  shareFrom id (retireOne id lane) qs

@[csimp] theorem retire_eq_retireFast : @retire = @retireFast := by
  funext qs id lane
  simp only [retire, retireFast, shareFrom_eq (id := id) (f := retireOne id lane) (fun p h => by simp [retireOne, h]) qs]

/-- Lane `lane` of `q` performs, with `q` at index `i` of the queue it belongs to. -/
def deliverAt (m : Flat) (slot i : Nat) (q : InFlight) (lane : Nat) :
    Except String (Flat × List UInt8) :=
  let qs := m.queue slot
  if !q.lanes.contains lane then .error s!"lane {lane} of request {q.id} is not in flight" else
  match (qs.take i).findSome? (blocker · q lane) with
  | some why =>
    -- Each with the lane's address and bytes and its hints (a cache operator, `.CONSTANT`), and the issuer: which
    -- instructions they were, to find in an issue trace (`NVGPU_LEAN_ISSUE_TRACE_SM`).
    let at_ (r : Req) : String :=
      s!"{((r.addrs[lane]?).join.map fun a => s!"{a}").getD "-"}+{r.bytes}{if r.hint.ops.isEmpty then "" else s!" {r.hint.ops}"}"
    let earlier := (qs.take i).filter (·.lanes.contains lane) |>.map fun p =>
      s!"{p.id} {repr p.req.op} {repr p.req.space} {repr p.req.sem} at {at_ p.req}"
    .error s!"request {q.id} ({repr q.req.op} {repr q.req.space} {repr q.req.sem} at {at_ q.req}) lane {lane} of issuer slot {q.who.slot} (thread {q.who.tid}, CTA {q.cta}): {why}; in flight before it: {earlier}"
  | none =>
    match loc q.cta q.req lane with
    | none => .error s!"lane {lane} of request {q.id} is inactive"
    | some l =>
      match m.store? l with
      | none => .error s!"{repr l.space} memory is not modelled yet"
      | some s =>
        -- Detach the store and the queue from the machine, so both are updated in place.
        let m := m.setStore l default
        let m := { m with queues := m.queues.set! slot [] }
        match perform q.req lane l s with
        | .error e => .error e
        | .ok (s', bytes) =>
          .ok ({ m.setStore l s' with queues := m.queues.set! slot (retire qs q.id lane) }, bytes)

/-- Deliver lane `lane` of request `id` from issuer slot `slot`: the bytes its reads returned
(`Req.laneResp` makes them response words). -/
def deliver (m : Flat) (slot id lane : Nat) : Except String (Flat × List UInt8) :=
  match find m slot id with
  | none => .error s!"request {id} is not in flight"
  | some (i, q) => deliverAt m slot i q lane

/-! ## Shared memory performed by its SM

The timing core performs a shared-memory lane on its CTA's SM, on the SM's own copy of the CTA's
shared memory, and hands the request machine the bytes the lane's reads returned. `deliverShared`
is `deliver` without the store: the same checks, the same retirement, and the SM's bytes. With the
CTA's shared memory as the SM holds it in place of the machine's own, it is `deliver`
(`NV.Flat.deliverShared_spec`), so the run is still a run of the request machine (`Mem.sound`)
and the machine need not keep, or perform on, a copy of shared memory. -/

/-- `deliverShared` with `q` at index `i` of the slot's queue. -/
def deliverSharedAt (m : Flat) (slot i : Nat) (q : InFlight) (lane : Nat) : Except String Flat :=
  let qs := m.queue slot
  if !q.lanes.contains lane then .error s!"lane {lane} of request {q.id} is not in flight" else
  match (qs.take i).findSome? (blocker · q lane) with
  | some why => .error s!"request {q.id} ({repr q.req.op} {repr q.req.space} {repr q.req.sem}) lane {lane}: {why}"
  | none =>
    match loc q.cta q.req lane with
    | none => .error s!"lane {lane} of request {q.id} is inactive"
    | some l =>
      if l.space != .shared then .error s!"request {q.id} is not a shared-memory access"
      else .ok { m with queues := m.queues.set! slot (retire qs q.id lane) }

/-- Lane `lane` of shared-memory request `id` of issuer slot `slot`, performed by its SM: the
checks of `deliver` and the lane's retirement, the store untouched. -/
def deliverShared (m : Flat) (slot id lane : Nat) : Except String Flat :=
  match find m slot id with
  | none => .error s!"request {id} is not in flight"
  | some (i, q) => deliverSharedAt m slot i q lane

/-! ## A request's lanes delivered together

The timing core delivers the lanes of a request part one after another (`deliverSeq`).
`deliverLanes` does the same at once: the request found once, the earlier requests that may hold
one of its lanes back picked once (`mayBlock`), and its issuer's queue rebuilt once at the end.
`NV.Memory.SoundLanes.deliverLanes_eq` proves it equal to `deliverSeq`, so a run that uses it is
still a sequence of `deliver` steps (`Mem.sound`). -/

/-- Lanes `ls` of request `id` of issuer slot `slot` delivered one after another (`deliver`): the
bytes each lane's reads returned, in order. -/
def deliverSeq (m : Flat) (slot id : Nat) : List Nat → Except String (Flat × List (List UInt8))
  | [] => .ok (m, [])
  | l :: ls => match m.deliver slot id l with
    | .error e => .error e
    | .ok (m', b) => match deliverSeq m' slot id ls with
      | .error e => .error e
      | .ok (m'', bs) => .ok (m'', b :: bs)

/-- Request `p` once lanes `ls` of request `id` have performed, one after another (`retireOne`). -/
def retireLanes (id : Nat) (ls : List Nat) (p : InFlight) : Option InFlight :=
  if p.id == id then ls.foldlM (fun p l => retireOne id l p) p else some p

/-- Whether `p`, issued before `q` by the same issuer, may hold back one of lanes `ls` of `q`
(`blocker`). -/
def mayBlock (ls : List Nat) (p q : InFlight) : Bool :=
  q.req.releases || p.req.acquires || ls.any fun l => p.lanes.contains l && overlap p q l

/-- `mayBlock` with each lane's overlap asked before its walk of `p`'s lanes (`mayBlock_eq_mayBlockFast`):
the overlap, two array reads, is false for most pairs. -/
def mayBlockFast (ls : List Nat) (p q : InFlight) : Bool :=
  q.req.releases || p.req.acquires || ls.any fun l => overlap p q l && p.lanes.contains l

@[csimp] theorem mayBlock_eq_mayBlockFast : @mayBlock = @mayBlockFast := by
  funext ls p q
  simp only [mayBlock, mayBlockFast, Bool.and_comm]

/-- Lane `lane` of `q` performed on `m`'s stores as `deliverAt` performs it, none of `cand` (the
requests before `q` that may hold one of its lanes back) holding it back; `none` where it would
not perform. -/
def performLane (m : Flat) (cand : List InFlight) (q : InFlight) (lane : Nat) :
    Option (Flat × List UInt8) :=
  if !q.lanes.contains lane then none else
  match cand.findSome? (blocker · q lane), loc q.cta q.req lane with
  | none, some l =>
    match m.store? l with
    | none => none
    | some s =>
      -- Detached from the machine, so the store is updated in place.
      let m := m.setStore l default
      match perform q.req lane l s with
      | .ok (s', bytes) => some (m.setStore l s', bytes)
      | .error _ => none
  | _, _ => none

/-- `m` once lanes `done` of request `id` of slot `slot`, whose queue was `qs`, have performed. -/
def withRetired (m : Flat) (slot id : Nat) (qs : List InFlight) (done : List Nat) : Flat :=
  if done.isEmpty then m else { m with queues := m.queues.set! slot (qs.filterMap (retireLanes id done)) }

/-- `withRetired` sharing the queue past the request (`shareFrom`). -/
def withRetiredFast (m : Flat) (slot id : Nat) (qs : List InFlight) (done : List Nat) : Flat :=
  if done.isEmpty then m else { m with queues := m.queues.set! slot (shareFrom id (retireLanes id done) qs) }

@[csimp] theorem withRetired_eq_withRetiredFast : @withRetired = @withRetiredFast := by
  funext m slot id qs done
  simp only [withRetired, withRetiredFast,
    shareFrom_eq (id := id) (f := retireLanes id done) (fun p h => by simp [retireLanes, h]) qs]

/-- `deliverLanes`' loop: `m` the machine with the stores the lanes `done` wrote and slot `slot`'s
queue still `qs`, `q` the request without those lanes, `acc` their bytes, latest first. -/
def deliverLanesGo (slot id : Nat) (qs cand : List InFlight) (m : Flat) (q : InFlight) (done : List Nat)
    (acc : List (List UInt8)) : List Nat → Except String (Flat × List (List UInt8))
  | [] => .ok (m.withRetired slot id qs done, acc.reverse)
  | l :: ls =>
    match m.performLane cand q l with
    | none => (deliverSeq (m.withRetired slot id qs done) slot id (l :: ls)).map
        fun (m, bs) => (m, acc.reverse ++ bs)
    | some (m', b) =>
      match retireOne id l q with
      | some q' => deliverLanesGo slot id qs cand m' q' (done ++ [l]) (b :: acc) ls
      | none => (deliverSeq (m'.withRetired slot id qs (done ++ [l])) slot id ls).map
          fun (m, bs) => (m, acc.reverse ++ b :: bs)

/-- Shared-memory lanes `ls` of request `id` of issuer slot `slot`, performed by its SM, one after
another (`deliverShared`). -/
def deliverSharedSeq (m : Flat) (slot id : Nat) : List Nat → Except String Flat
  | [] => .ok m
  | l :: ls => match m.deliverShared slot id l with
    | .error e => .error e
    | .ok m' => deliverSharedSeq m' slot id ls

/-- Whether `deliverSharedAt` accepts lane `lane` of `q`, none of `cand` (the requests before `q` that may
hold one of its lanes back) holding it back. -/
def sharedLaneOk (cand : List InFlight) (q : InFlight) (lane : Nat) : Bool :=
  q.lanes.contains lane && (cand.findSome? (blocker · q lane)).isNone &&
    match loc q.cta q.req lane with
    | some l => l.space == .shared
    | none => false

/-- `deliverSharedLanes`' loop: `q` the request without the lanes `done`, whose queue was `qs`. -/
def deliverSharedLanesGo (slot id : Nat) (qs cand : List InFlight) (m : Flat) (q : InFlight) (done : List Nat) :
    List Nat → Except String Flat
  | [] => .ok (m.withRetired slot id qs done)
  | l :: ls =>
    if sharedLaneOk cand q l then
      match retireOne id l q with
      | some q' => deliverSharedLanesGo slot id qs cand m q' (done ++ [l]) ls
      | none => deliverSharedSeq (m.withRetired slot id qs (done ++ [l])) slot id ls
    else deliverSharedSeq (m.withRetired slot id qs done) slot id (l :: ls)

/-- `deliverSharedSeq` at once, as `deliverLanes` is `deliverSeq`: the request found once, the requests
that may hold one of its lanes back picked once, and its issuer's queue rebuilt once at the end
(`NV.Flat.deliverSharedLanes_eq`). The replay of an SM's shared-memory accesses, a request part's lanes
together. -/
def deliverSharedLanes (m : Flat) (slot id : Nat) (lanes : List Nat) : Except String Flat :=
  match m.find slot id with
  | none => deliverSharedSeq m slot id lanes
  | some (i, q) =>
    let qs := m.queue slot
    deliverSharedLanesGo slot id qs ((qs.take i).filter (mayBlock lanes · q)) m q [] lanes

/-! ### Lanes delivered without keeping the machine

`deliverLanesGo` keeps `m` for the lane that would not perform (`deliverSeq` takes the rest from it), so
`m` is shared while `performLane` writes its store, and every byte written copied the store's chunk
index and the chunk it fell in (a timed B300 launch's global stores: half its time). `performLaneOr`
asks everything `performLane` asks before it detaches the store, whether `perform` would fail too
(`writesOk`), and hands the machine back whole for a lane that would not perform; `deliverLanesGoFast`
needs no other copy of it (`deliverLanesGo_eq_deliverLanesGoFast`). -/

/-- Whether `performWrites` writes every piece of `ps`: it fails only on a piece whose bytes the request
does not give (`written` none, or not the piece's size), whatever the store. -/
def writesOk (r : Req) (lane : Nat) (read : List UInt8) (ps : List Piece) : Bool :=
  ps.all fun p => match r.written lane p read with
    | some v => decide (v.length = p.size)
    | none => false

theorem performWrites_ok_iff (r : Req) (lane off : Nat) (read : List UInt8) :
    ∀ (ps : List Piece) (s : Store),
      (∃ s', performWrites r lane off read ps s = .ok s') ↔ writesOk r lane read ps = true
  | [], s => by simp [performWrites, writesOk]
  | p :: ps, s => by
    have ih := performWrites_ok_iff r lane off read ps
    cases hw : r.written lane p read with
    | none => simp [performWrites, writesOk, hw]
    | some v =>
      by_cases hv : v.length = p.size
      · rw [show performWrites r lane off read (p :: ps) s =
            performWrites r lane off read ps (writeBytes s (off + p.off) v) by simp [performWrites, hw, hv],
          ih (writeBytes s (off + p.off) v)]
        simp [writesOk, hw, hv]
      · simp [performWrites, writesOk, hw, hv]

/-- Whether `perform` performs lane `lane` of `r` at `l` on `s`, asked without writing `s`. -/
def performs (r : Req) (lane : Nat) (l : Loc) (s : Store) : Bool :=
  s.contains (UInt64.ofNat l.addr) r.bytes &&
    writesOk r lane (readPart r (l.addr - s.base.toNat) s) (r.pieces.filter (·.write))

theorem perform_ok_iff (r : Req) (lane : Nat) (l : Loc) (s : Store) :
    (∃ x, perform r lane l s = .ok x) ↔ performs r lane l s = true := by
  unfold perform performs
  by_cases hc : s.contains (UInt64.ofNat l.addr) r.bytes
  · have := performWrites_ok_iff r lane (l.addr - s.base.toNat) (readPart r (l.addr - s.base.toNat) s)
      (r.pieces.filter (·.write)) s
    simp only [hc, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.true_and]
    rw [← this]
    constructor
    · rintro ⟨x, hx⟩
      cases hp : performWrites r lane (l.addr - s.base.toNat) (readPart r (l.addr - s.base.toNat) s)
          (r.pieces.filter (·.write)) s with
      | error e => simp [hp, Except.map] at hx
      | ok s' => exact ⟨s', rfl⟩
    · rintro ⟨s', hs'⟩
      exact ⟨(s', readPart r (l.addr - s.base.toNat) s), by simp [hs', Except.map]⟩
  · simp [hc]

/-- `performLane`, the machine handed back whole where the lane would not perform
(`performLaneOr_eq`). -/
def performLaneOr (m : Flat) (cand : List InFlight) (q : InFlight) (lane : Nat) :
    Flat ⊕ (Flat × List UInt8) :=
  if !q.lanes.contains lane then .inl m else
  match cand.findSome? (blocker · q lane), loc q.cta q.req lane with
  | none, some l =>
    match m.store? l with
    | none => .inl m
    | some s =>
      if performs q.req lane l s then
        -- Detached from the machine, so the store is updated in place.
        let m := m.setStore l default
        match perform q.req lane l s with
        | .ok (s', bytes) => .inr (m.setStore l s', bytes)
        | .error _ => .inl m
      else .inl m
  | _, _ => .inl m

theorem performLaneOr_eq (m : Flat) (cand : List InFlight) (q : InFlight) (lane : Nat) :
    m.performLaneOr cand q lane = match m.performLane cand q lane with
      | none => .inl m
      | some r => .inr r := by
  unfold performLaneOr performLane
  by_cases hcon : q.lanes.contains lane
  · simp only [hcon, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    cases hb : cand.findSome? (blocker · q lane) <;> cases hl : loc q.cta q.req lane <;> try rfl
    rename_i l
    cases hst : m.store? l with
    | none => simp [hst]
    | some s =>
      cases hp : perform q.req lane l s with
      | error e =>
        have : performs q.req lane l s = false := by
          cases h : performs q.req lane l s
          · rfl
          · obtain ⟨x, hx⟩ := (perform_ok_iff q.req lane l s).2 h
            rw [hp] at hx
            cases hx
        simp [hst, hp, this]
      | ok x =>
        have : performs q.req lane l s = true := (perform_ok_iff q.req lane l s).1 ⟨x, hp⟩
        obtain ⟨s', bytes⟩ := x
        simp [hst, hp, this]
  · have : lane ∉ q.lanes := by simpa using hcon
    simp [this]

/-- `deliverLanesGo` with `performLaneOr`: the machine passed on, never kept. -/
def deliverLanesGoFast (slot id : Nat) (qs cand : List InFlight) (m : Flat) (q : InFlight) (done : List Nat)
    (acc : List (List UInt8)) : List Nat → Except String (Flat × List (List UInt8))
  | [] => .ok (m.withRetired slot id qs done, acc.reverse)
  | l :: ls =>
    match m.performLaneOr cand q l with
    | .inl m => (deliverSeq (m.withRetired slot id qs done) slot id (l :: ls)).map
        fun (m, bs) => (m, acc.reverse ++ bs)
    | .inr (m', b) =>
      match retireOne id l q with
      | some q' => deliverLanesGoFast slot id qs cand m' q' (done ++ [l]) (b :: acc) ls
      | none => (deliverSeq (m'.withRetired slot id qs (done ++ [l])) slot id ls).map
          fun (m, bs) => (m, acc.reverse ++ b :: bs)

theorem deliverLanesGo_eq_fast (slot id : Nat) (qs cand : List InFlight) :
    ∀ (ls : List Nat) (m : Flat) (q : InFlight) (done : List Nat) (acc : List (List UInt8)),
      deliverLanesGo slot id qs cand m q done acc ls = deliverLanesGoFast slot id qs cand m q done acc ls
  | [], m, q, done, acc => rfl
  | l :: ls, m, q, done, acc => by
    simp only [deliverLanesGo, deliverLanesGoFast]
    rw [performLaneOr_eq]
    cases m.performLane cand q l with
    | none => rfl
    | some r =>
      obtain ⟨m', b⟩ := r
      simp only
      cases retireOne id l q with
      | none => rfl
      | some q' => exact deliverLanesGo_eq_fast slot id qs cand ls m' q' (done ++ [l]) (b :: acc)

@[csimp] theorem deliverLanesGo_eq_deliverLanesGoFast : @deliverLanesGo = @deliverLanesGoFast := by
  funext slot id qs cand m q done acc ls
  exact deliverLanesGo_eq_fast slot id qs cand ls m q done acc

/-- `deliverSeq` at once (`deliverLanes_eq`); a lane that would not perform, or a request left with
no lanes, hands the rest to `deliverSeq`. -/
def deliverLanes (m : Flat) (slot id : Nat) (lanes : List Nat) : Except String (Flat × List (List UInt8)) :=
  match m.find slot id with
  | none => deliverSeq m slot id lanes
  | some (i, q) =>
    let qs := m.queue slot
    deliverLanesGo slot id qs ((qs.take i).filter (mayBlock lanes · q)) m q [] [] lanes

/-- A new issuer slot, with nothing in flight. (Its index is read first: read after the push, it
would keep the old array alive, and the push would copy every slot's queue.) -/
def addSlot (m : Flat) : Flat × Nat :=
  let i := m.queues.size
  ({ m with queues := m.queues.push [] }, i)

/-- A new CTA's shared memory: `size` zero bytes. -/
def addCta (m : Flat) (size : Nat) (init : Array (Nat × UInt32) := #[]) : Flat × Nat :=
  let s := init.foldl (fun s (off, w) => if off + 4 ≤ size then s.writeWord off w else s) (Store.empty 0 size)
  -- The index first, as `addSlot`'s: every CTA of a launch is added, so a copy here is quadratic.
  let i := m.shared.size
  ({ m with shared := m.shared.push s }, i)

/-- A fence: the issuer must have nothing in flight. -/
def fence (m : Flat) (slot : Nat) : Except String Flat :=
  if m.drained slot then .ok m else .error "a fence with requests in flight"

def bar (m : Flat) (b : Nat) : Barrier := m.bars[b]?.getD default

/-- `n` threads of a drained issuer arrive on barrier `b`, whose instance completes at `expected`
threads. The instance they joined. More arrivals than an instance expects, or arrivals expecting
different counts, are errors (PTX ISA §9.7.13.1 leaves them undefined). -/
def arrive (m : Flat) (slot b n expected : Nat) : Except String (Flat × Nat) :=
  if !m.drained slot then .error "a barrier arrival with requests in flight" else
  let x := m.bar b
  if x.arrived ≠ 0 ∧ x.expected ≠ expected then .error "barrier arrivals expecting different counts"
  else if x.arrived + n > expected then .error "more barrier arrivals than expected" else
  let x' : Barrier := if x.arrived + n = expected then { done := x.done + 1, arrived := 0, expected }
    else { done := x.done, arrived := x.arrived + n, expected }
  let bars := if b < m.bars.size then m.bars else m.bars ++ Array.replicate (b + 1 - m.bars.size) default
  .ok ({ m with bars := bars.set! b x' }, x.done)

/-- A wait on instance `inst` of barrier `b` passes once the instance has completed. -/
def passed (m : Flat) (b inst : Nat) : Bool := inst < (m.bar b).done

/-- A drained issuer's wait on instance `inst` of barrier `b`. -/
def wait (m : Flat) (slot b inst : Nat) : Except String Flat :=
  if !m.drained slot then .error "a barrier wait with requests in flight"
  else if m.passed b inst then .ok m
  else .error s!"barrier {b} instance {inst} has not completed"

end Flat

end NV
