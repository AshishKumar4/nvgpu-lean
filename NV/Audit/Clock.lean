import Std.Data.HashMap

/-!
# What each warp has observed

Races are decided by happens-before, never by the order a run took (`NV.Audit`): an access conflicts with
an earlier one unless its warp has observed that one, through synchronization. Each warp carries a vector
clock: per warp of the launch, the latest of that warp's moments it has observed. A warp's own entry is
its present moment, which advances at each release (an arrive, a barrier, a commit), so what it does
after a release is not covered by it.

Three views keep the memory proxies apart, as `NV.PTX.Memory.Model` does:

* `sync`: what ordinary synchronization (`bar.sync`, an mbarrier wait that sees a phase complete,
  `wait_group`) made visible to the generic proxy;
* `proxy`: what a `fence.proxy.async` made visible across the generic and async proxies (a TMA copy's
  reads of what generic stores wrote, a generic read of what a copy wrote once its barrier completed);
* `tmem`: what `tcgen05.fence::after_thread_sync` made visible to tensor-memory instructions.

An asynchronous operation acts as its issuer at the moment it issued (`Stamp`): what it writes is ordered
before whatever acquires the barrier its completion arrives on.
-/

namespace NV.Audit

/-- A vector clock over the launch's warps: entry `w`, the latest moment of warp `w` observed. -/
abbrev VC := Array Nat

namespace VC

def zero (warps : Nat) : VC := Array.replicate warps 0

def get (c : VC) (w : Nat) : Nat := c.getD w 0

/-- Pointwise maximum. -/
def join (a b : VC) : VC :=
  let n := max a.size b.size
  (Array.range n).map fun i => max (a.get i) (b.get i)

/-- Whether `c` has observed moment `t` of warp `w`. -/
def sees (c : VC) (w t : Nat) : Bool := t ≤ c.get w

end VC

/-- The views of what a warp has observed. -/
structure View where
  sync : VC
  proxy : VC
  tmem : VC
  deriving Inhabited, Repr

namespace View

def zero (warps : Nat) : View := { sync := VC.zero warps, proxy := VC.zero warps, tmem := VC.zero warps }

def join (a b : View) : View := { sync := a.sync.join b.sync, proxy := a.proxy.join b.proxy, tmem := a.tmem.join b.tmem }

end View

/-- Who did an access, and when: a warp's moment; `async` for an asynchronous operation acting at its
issuer's moment through the async proxy, `tmem` for a tensor-memory access. -/
structure Stamp where
  warp : Nat
  time : Nat
  async : Bool := false
  deriving Inhabited, Repr, BEq

/-- Whether a warp whose views are `v` has observed access `s`, for an access of its own in the async proxy
(`async`) or not. Generic with generic: the `sync` view. Across proxies: the `proxy` view (only a proxy fence
orders them). -/
def View.observes (v : View) (s : Stamp) (async : Bool) : Bool :=
  if s.async == async then v.sync.sees s.warp s.time else v.proxy.sees s.warp s.time

end NV.Audit
