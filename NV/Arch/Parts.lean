import NV.Arch.H100
import NV.Arch.A100
import NV.Arch.RTXPro6000
import NV.Arch.B200
import NV.Arch.GH200

/-!
# The parts

Every modelled GPU, by the key tools and documents use (`lake exe sim --gpu KEY`,
`docs/facts-KEY.md`). A part is one parameter set: the bounds and the simulator read it.
-/

namespace NV.Arch

open NV.Core

def parts : List (String × Params) :=
  [("h200", h200), ("gh200", gh200), ("h100", h100), ("h100-pcie", h100Pcie), ("h100-nvl", h100Nvl),
   ("a100-40", a100_40), ("a100-80", a100_80), ("rtxpro6000", rtxPro6000), ("b200", b200),
   ("b300", b300)]

/-- A sensitivity sweep's overrides of `p`, from the environment. They are not public knobs: a run under
one is no calibration, and each fact keeps the value its bench gives it. `lake exe calibrate` and the
emulated device both take them, so one build tries several values of a fact against its bench or a
held-out cell.
- `NVGPU_LEAN_TCGEN05_MIN`: `tensor.tcgen05MinCycles`.
- `NVGPU_LEAN_TMEM_LATENCY`: `tensor.tmemLatency`, a tensor-memory load's cycles to its data.
- `NVGPU_LEAN_UTCHMMA_ISSUE`: cycles a `UTCHMMA` holds its sub-partition's pipe, so one warp's MMAs issue
  that far apart.
- `NVGPU_LEAN_COMMIT`: `sync.commitCycles`, the cycles a `tcgen05.commit` puts before its warp's next request.
- `NVGPU_LEAN_TCGEN05_LATENCY`: `tensor.tcgen05Latency`, an MMA's cycles from its start to its result.
- `NVGPU_LEAN_TRYWAIT_WAKE`: `sync.tryWaitWake`, a held `try_wait`'s cycles from the barrier's change to
  its look again.
- `NVGPU_LEAN_GPC_LINK`, `NVGPU_LEAN_TPC_LINK`, `NVGPU_LEAN_L2_SLICE`: `mem.gpcLinkBytesPerCycle`,
  `mem.tpcLinkBytesPerCycle`, `mem.l2SliceBytesPerCycle`.
- `NVGPU_LEAN_PAIR_RT`: `tensor.pairRoundTrip`.
- `NVGPU_LEAN_TCGEN05_COPY`: `tensor.tcgen05CopyCycles`, a `tcgen05.cp`'s cycles on its path into tensor memory.
- `NVGPU_LEAN_DRAM_WRITE_BANK_PS`: `mem.dramWriteBankPs`, the picoseconds a write-back opening a row holds its bank.
- `NVGPU_LEAN_DRAM_LATENCY`, `NVGPU_LEAN_L2_FIXED`: `mem.dramLatency` (cycles) and
  `mem.l2LatencyFixedPermille` (the share of an L2 hit's latency that is time, not cycles): what part of a
  kernel's memory latency stays fixed in nanoseconds as its SM clock moves.
- `NVGPU_LEAN_L2_CLOCK`: the L2 and crossbar run at this many MHz instead of `mem.l2ClockRefMHz`, their rates
  (crossbar, GPC links, slices, the far partition's) scaled with it: what a locked SM clock that drags the
  L2 down with it would do, which no measurement here has settled. -/
def sweepOverrides (p : Params) : IO Params := do
  let nat (k : String) : IO (Option Nat) := return (← IO.getEnv k).bind String.toNat?
  let mut p := p
  if let some m := (← nat "NVGPU_LEAN_TCGEN05_MIN") then
    p := { p with tensor := { p.tensor with tcgen05MinCycles := { p.tensor.tcgen05MinCycles with value := m } } }
  if let some m := (← nat "NVGPU_LEAN_TMEM_LATENCY") then
    p := { p with tensor := { p.tensor with tmemLatency := { p.tensor.tmemLatency with value := m } } }
  for (key, opcode) in [("NVGPU_LEAN_UTCHMMA_ISSUE", "UTCHMMA")] do
    if let some c := (← nat key) then
      p := { p with ops := p.ops.map fun r => if r.opcode != opcode then r else
        { r with timing := { r.timing with value := { r.timing.value with interval := c } } } }
  if let some c := (← nat "NVGPU_LEAN_TCGEN05_LATENCY") then
    p := { p with tensor := { p.tensor with tcgen05Latency := { p.tensor.tcgen05Latency with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_COMMIT") then
    p := { p with sync := { p.sync with commitCycles := { p.sync.commitCycles with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_TRYWAIT_WAKE") then
    p := { p with sync := { p.sync with tryWaitWake := { p.sync.tryWaitWake with value := c } } }
  if let some b := (← nat "NVGPU_LEAN_GPC_LINK") then
    p := { p with mem := { p.mem with gpcLinkBytesPerCycle := { p.mem.gpcLinkBytesPerCycle with value := b } } }
  if let some b := (← nat "NVGPU_LEAN_TPC_LINK") then
    p := { p with mem := { p.mem with tpcLinkBytesPerCycle := { p.mem.tpcLinkBytesPerCycle with value := b } } }
  if let some b := (← nat "NVGPU_LEAN_L2_SLICE") then
    p := { p with mem := { p.mem with l2SliceBytesPerCycle := { p.mem.l2SliceBytesPerCycle with value := b } } }
  if let some c := (← nat "NVGPU_LEAN_TCGEN05_COPY") then
    p := { p with tensor := { p.tensor with tcgen05CopyCycles := { p.tensor.tcgen05CopyCycles with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_PAIR_RT") then
    p := { p with tensor := { p.tensor with pairRoundTrip := { p.tensor.pairRoundTrip with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_DRAM_TURNAROUND") then
    p := { p with mem := { p.mem with dramTurnaroundPs := { p.mem.dramTurnaroundPs with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_DRAM_REFRESH") then
    p := { p with mem := { p.mem with dramRefreshPermille := { p.mem.dramRefreshPermille with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_DRAM_BANKS") then
    p := { p with mem := { p.mem with dramBanks := { p.mem.dramBanks with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_DRAM_BANK_PS") then
    p := { p with mem := { p.mem with dramBankPs := { p.mem.dramBankPs with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_DRAM_WRITE_BANK_PS") then
    p := { p with mem := { p.mem with dramWriteBankPs := { p.mem.dramWriteBankPs with value := c } } }
  if let some c := (← nat "NVGPU_LEAN_DRAM_LATENCY") then
    p := { p with mem := { p.mem with dramLatency := { p.mem.dramLatency with value := c } } }
  if let some f := (← nat "NVGPU_LEAN_L2_FIXED") then
    p := { p with mem := { p.mem with l2LatencyFixedPermille := { p.mem.l2LatencyFixedPermille with value := f } } }
  if let some mhz := (← nat "NVGPU_LEAN_L2_CLOCK") then
    let ref := max p.mem.l2ClockRefMHz.value 1
    let at_ (f : Fact Nat) : Fact Nat := { f with value := f.value * mhz / ref }
    p := { p with mem := { p.mem with
      xbarBytesPerCycle := at_ p.mem.xbarBytesPerCycle, xbarWriteBytesPerCycle := at_ p.mem.xbarWriteBytesPerCycle,
      gpcLinkBytesPerCycle := at_ p.mem.gpcLinkBytesPerCycle, tpcLinkBytesPerCycle := at_ p.mem.tpcLinkBytesPerCycle,
      l2SliceBytesPerCycle := at_ p.mem.l2SliceBytesPerCycle,
      l2FarBytesPerCycle := at_ p.mem.l2FarBytesPerCycle } }
  return p

/-- The default part for a compiler target when a kernel names only its target (`Kernel.sm`). -/
def forSm : Nat → Option Params
  | 80 => some a100_40
  | 90 => some h200
  | 100 => some b200
  | 103 => some b300
  | 120 => some rtxPro6000
  | _ => none

end NV.Arch
