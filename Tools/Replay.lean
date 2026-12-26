import Device.Api

/-!
# `lake exe replay CAPTURE…`

Each capture (`NVGPU_LEAN_CAPTURE`, `Device.launchCapture`: one launch of a program's kernel, its module and
the device memory it read) run alone in the simulator, timed, on a fresh machine (cold caches, as a
profiler's flushed replay of the launch runs): one line a capture, the kernel, its shapes and its cycles
from launch to completion (the launch's gap before its first CTA, its CTAs' run and its end, as the
emulated device's clock counts them), and the host's wall time. The emulated device's other settings
from the environment as it takes them (`NVGPU_LEAN_CLOCK`, `NVGPU_LEAN_SMS`, `NVGPU_LEAN_WORKERS`,
`NVGPU_LEAN_UNTIL`, `NVGPU_LEAN_REPORT`, `NVGPU_LEAN_PROGRESS`, a sweep's overrides); the clock the
capture's unless `NVGPU_LEAN_CLOCK` names one.

`lake exe replay --chain CAPTURE…`: the captures in order on one machine, each launch starting from the machine
as the one before left it (caches, the far link, the clock), as a program's launches on one device run: a
launch whose fault needs the state its program's earlier launches left (a timed run's warm caches) found
again from captures of them all. Each capture's device memory and module are its own.

`lake exe replay --retime PART MHZ SRC DST`: a tsim recording (`NV.Core.Tsim`) rewritten for PART at MHZ, so that one
functional run's recordings are timed by `tools/tsim` each at the clock its kernel ran at.
-/

open NV NV.Device

/-- Capture `c`'s launch of kernel `k` of `d`: the device after it, or none where it failed. -/
def runCapture (path : String) (c : Capture) (d : Device) (k : Nat) : IO (Option Device) := do
  let n (x : Nat) : UInt32 := x.toUInt32
  let (gx, gy, gz) := c.grid
  let (bx, by_, bz) := c.block
  let (cx, cy, cz) := c.cluster
  let (t0, c0) := (← IO.monoMsNow, d.cycles)
  let (d, e) ← launchWith false d (n k) (n gx) (n gy) (n gz) (n bx) (n by_) (n bz) (n cx) (n cy) (n cz)
    (n c.dynShared) c.params 0
  let wall := (← IO.monoMsNow) - t0
  if e != "" then
    IO.eprintln s!"replay: {path}: {e}"
    return none
  IO.println s!"{c.kernel}, grid {gx} {gy} {gz}, block {bx} {by_} {bz}, cluster {cx} {cy} {cz}, \
    {c.dynShared} bytes of dynamic shared memory, on {c.part} at {d.p.clockMHz.value} MHz: \
    {d.cycles - c0} device cycles, {wall / 1000}.{toString (wall % 1000 + 1000) |>.drop 1} s host wall"
  return some d

def replay (path : String) : IO Bool := do
  let c ← IO.ofExcept (Capture.read (← IO.FS.readBinFile path))
  return (← runCapture path c (← c.device) 0).isSome

/-- `--chain`: the first capture's machine, then each capture's module opened on it (`Capture.device`'s, at the
next module and kernel) and its device memory put in place, its launch from the state the last one left. -/
def chain (paths : List String) : IO Bool := do
  let mut dev : Option Device := none
  for path in paths do
    let c ← IO.ofExcept (Capture.read (← IO.FS.readBinFile path))
    let mut d ← c.device
    if let some prev := dev then
      if prev.part != c.part || prev.global.base.toNat != c.base || prev.global.size != c.size then
        IO.eprintln s!"replay: {path}: another part or device memory range than the chain's"
        return false
      let (d', e) := moduleOpen prev c.sass c.elf c.dataBase.toUInt64
      if e != "" then throw (IO.userError e)
      let m := d'.modules.size - 1
      let (d', e) := moduleKernel { d' with modules := d'.modules.modify m ({ · with hash := c.hash }) } m.toUInt32 c.kernel
      if e != "" then throw (IO.userError e)
      d := { d' with global := d.global, paramAt := c.paramAt.toUInt64 }
    match ← runCapture path c d (d.kernels.size - 1) with
    | some after => dev := some after
    | none => return false
  return true

def main (args : List String) : IO UInt32 := do
  -- `--retime PART MHZ SRC DST`: the tsim recording SRC as PART at MHZ would have timed it (`NV.Core.Tsim.retime`).
  if let ["--retime", part, mhz, src, dst] := args then
    match mhz.toNat? with
    | some m =>
      NV.Core.Tsim.retime (← partAt part (some m)) src dst
      return 0
    | none =>
      IO.eprintln s!"replay: --retime: {mhz} is not a clock in MHz"
      return 2
  if let "--chain" :: paths := args then
    return if ← chain paths then 0 else 1
  if args.isEmpty then
    IO.eprintln "usage: lake exe replay CAPTURE… | lake exe replay --chain CAPTURE… | lake exe replay --retime PART MHZ SRC DST"
    return 2
  let mut ok := true
  for a in args do
    ok := (← replay a) && ok
  return if ok then 0 else 1
