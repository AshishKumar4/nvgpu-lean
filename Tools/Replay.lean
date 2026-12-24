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

`lake exe replay --retime PART MHZ SRC DST`: a tsim recording (`NV.Core.Tsim`) rewritten for PART at MHZ, so that one
functional run's recordings are timed by `tools/tsim` each at the clock its kernel ran at.
-/

open NV.Device

def replay (path : String) : IO Bool := do
  let c ← IO.ofExcept (Capture.read (← IO.FS.readBinFile path))
  let d ← c.device
  let n (x : Nat) : UInt32 := x.toUInt32
  let (gx, gy, gz) := c.grid
  let (bx, by_, bz) := c.block
  let (cx, cy, cz) := c.cluster
  let t0 ← IO.monoMsNow
  let (d, e) ← launchWith false d 0 (n gx) (n gy) (n gz) (n bx) (n by_) (n bz) (n cx) (n cy) (n cz)
    (n c.dynShared) c.params 0
  let wall := (← IO.monoMsNow) - t0
  if e != "" then
    IO.eprintln s!"replay: {path}: {e}"
    return false
  IO.println s!"{c.kernel}, grid {gx} {gy} {gz}, block {bx} {by_} {bz}, cluster {cx} {cy} {cz}, \
    {c.dynShared} bytes of dynamic shared memory, on {c.part} at {d.p.clockMHz.value} MHz: \
    {d.cycles} device cycles, {wall / 1000}.{toString (wall % 1000 + 1000) |>.drop 1} s host wall"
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
  if args.isEmpty then
    IO.eprintln "usage: lake exe replay CAPTURE… | lake exe replay --retime PART MHZ SRC DST"
    return 2
  let mut ok := true
  for a in args do
    ok := (← replay a) && ok
  return if ok then 0 else 1
