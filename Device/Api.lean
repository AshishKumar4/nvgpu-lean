import NV.Core.Engine
import NV.Core.TsimRun
import NV.Arch.Parts
import NV.SASS.Read
import NV.Async.TensorMap
import NV.Launch.Load
import NV.Launch.Report
import Device.Cache

/-!
# The emulated device's C ABI

What the CUDA driver shim (`tools/cudadev`, unproven C glue) calls (every argument owned, as
exported functions take them): a device is one part's parameters, its machine (caches carried
across launches), its global memory, the modules loaded into it and the kernels made from them.
Each call takes the device and returns the new one, so the C side holds one reference and the
engine updates it in place.

A module is a cubin read once (`SASS.Read.Module`): its data (`__device__` and `__constant__`
variables) are placed in device memory where the shim says when it is opened, and its kernels are
made by name when the program first asks for one (a library's cubin holds hundreds). Bank 3
(`__constant__` data) lives in device memory, so a host copy to a `__constant__` variable reaches
the next launch.

A call that changes the device returns it with an error message, empty on success; a failed one
returns the device as it was (but for a failed launch, which, as on a GPU, leaves the device
unusable: the shim then fails every call). Other errors are `IO` errors. The shim turns both into
CUDA error codes.
-/

namespace NV.Device

open NV NV.Core

structure Device where
  /-- The part's name in `NV.Arch.parts`, as the device was made (`create`). -/
  part : String := ""
  p : Params
  machine : Machine
  global : Store
  modules : Array SASS.Read.Module := #[]
  kernels : Array SASS.Kernel := #[]
  /-- Each kernel's module (an index into `modules`). -/
  kernelModule : Array Nat := #[]
  /-- Each module's listings and placement, digested (`Cache`'s key). -/
  moduleDigests : Array Cache.Digest := #[]
  /-- Each module's ELF listing and data base, as `moduleOpen` took them: what a capture writes for its
  module to be opened again (`launchCapture`). -/
  moduleSources : Array (String × UInt64) := #[]
  /-- Cycles the device has run, over every launch. -/
  cycles : Nat := 0
  /-- `reprStr p`, the part's whole configuration as the launch cache's key takes it, made once. -/
  paramsKey : String := ""
  /-- Where every launch's parameter block goes (`Launch.paramAt`): the first 4 KB boundary past the
  device's memory as made. Fixed, so the block, once covered, does not grow the store each launch
  (`NV.Core.paramAddrOf` places it past the store's current end). -/
  paramAt : UInt64 := 0
  /-- The texture and surface objects the driver has created (`cuTexObjectCreate`,
  `cuSurfObjectCreate`): object `i + 1` is entry `i` (`NV.Tex`), as every launch sees them. -/
  textures : Array NV.Tex.Texture := #[]

/-- The part `name` (`NV.Arch.parts`) at `mhz` (its own clock without one), a sweep's overrides applied. -/
def partAt (name : String) (mhz : Option Nat) : IO Params := do
  let some p := NV.Arch.parts.lookup name | throw (IO.userError s!"no part {name}")
  let p := match mhz with
    | some m => { p with clockMHz := { p.clockMHz with value := m } }
    | none => p
  NV.Arch.sweepOverrides p

/-- The part `name` (`NV.Arch.parts`), with `bytes` of global memory from address `base`. -/
@[export nvgpu_device_create]
def create (name : String) (base bytes : UInt64) : IO Device := do
  -- `NVGPU_LEAN_CLOCK`: the SM clock in MHz to run the part at (a measurement's clock).
  let p ← partAt name ((← IO.getEnv "NVGPU_LEAN_CLOCK").bind String.toNat?)
  -- `NVGPU_LEAN_SMS`: the part with its first N SMs (GPCs filled in order), the whole part's memory
  -- system kept, as `lake exe sim --sms` takes it: a kernel's per-SM behaviour (a persistent kernel's
  -- tiles one after another on a CTA pair, say) at a fraction of a full chip's simulation.
  let p := match (← IO.getEnv "NVGPU_LEAN_SMS").bind String.toNat? with
    | some n =>
      let g := (p.gpcSMs.value.foldl (fun (acc : List Nat × Nat) k =>
        (acc.1 ++ [min k acc.2], acc.2 - min k acc.2)) ([], n)).1.filter (· > 0)
      { p with sms := { p.sms with value := min n p.sms.value }, gpcSMs := { p.gpcSMs with value := g } }
    | none => p
  return { part := name, p, machine := Machine.fresh p, global := Store.empty base bytes.toNat, paramsKey := reprStr p,
           paramAt := ((base.toNat + bytes.toNat + 4095) / 4096 * 4096).toUInt64 }

/-- Numbers about the part the driver reports (`cuDeviceGetAttribute`): 0 SMs, 1 the clock in
MHz. -/
@[export nvgpu_device_info]
def info (d : Device) (what : UInt32) : UInt64 :=
  match what with
  | 0 => d.p.sms.value.toUInt64
  | 1 => d.p.clockMHz.value.toUInt64
  | _ => 0

/-- The part's target (`sm_90a`, …), whose cubins the device runs. -/
@[export nvgpu_device_target]
def target (d : Device) : String := d.p.target.value

/-- Why `n` bytes at `addr` cannot be accessed, or `none`. -/
def outside? (d : Device) (what : String) (addr : UInt64) (n : Nat) : Option String :=
  if d.global.contains addr n then none
  else some s!"{what} of {n} bytes at {addr} outside device memory"

/-- The L2's shape, for the host's accesses to device memory (`Machine.touched`). -/
def memCfg (d : Device) : Memory.Config := Memory.Config.ofParams d.p 0

@[export nvgpu_write]
def write (d : Device) (addr : UInt64) (data : ByteArray) : Device × String :=
  if let some e := outside? d "write" addr data.size then (d, e) else
  let (g, mc) := (d.global, d.machine)
  let d := { d with global := default, machine := default }  -- `g`, `mc` unshared, so updated in place
  ({ d with global := g.writeBytes (addr - g.base).toNat data,
            machine := mc.touched (memCfg d) addr.toNat data.size false }, "")

@[export nvgpu_read]
def read (d : Device) (addr : UInt64) (n : UInt64) : IO ByteArray := do
  if let some e := outside? d "read" addr n.toNat then throw (IO.userError e)
  return d.global.readBytes (addr - d.global.base).toNat n.toNat

/-- The global store's page table as it is now (`Store.chunks`), for the driver to hold across a launch the
simulator runs: held, the launch's writes copy each page they touch rather than write it in place, so the pages
the launch wrote are those that are other objects after it (`cudadev`'s `accelSimWrote`). Only those are then
sent to the accelerated mode's host GPU, where every page of the device's memory was. -/
@[export nvgpu_global_chunks]
def globalChunks (d : Device) : Array (Array (Option ByteArray)) := d.global.chunks

@[export nvgpu_memset]
def memset (d : Device) (addr : UInt64) (v : UInt8) (n : UInt64) : Device × String :=
  if let some e := outside? d "memset" addr n.toNat then (d, e) else
  let (g, mc) := (d.global, d.machine)
  let d := { d with global := default, machine := default }
  ({ d with global := g.fill (addr - g.base).toNat n.toNat v, machine := mc.touched (memCfg d) addr.toNat n.toNat false }, "")

/-- Freed device memory: its whole pages are given back (`Store.release`). -/
@[export nvgpu_release]
def release (d : Device) (addr n : UInt64) : Device :=
  if !d.global.contains addr n.toNat then d else
  let g := d.global
  let d := { d with global := default }
  { d with global := g.release (addr - g.base).toNat n.toNat }

/-- A copy within device memory (`cuMemcpyDtoD`); the ranges may overlap. -/
@[export nvgpu_copy]
def copy (d : Device) (dst src n : UInt64) : Device × String :=
  if let some e := outside? d "copy source" src n.toNat then (d, e) else
  if let some e := outside? d "copy destination" dst n.toNat then (d, e) else
  let (g, mc) := (d.global, d.machine)
  let d := { d with global := default, machine := default }
  let bytes := g.readBytes (src - g.base).toNat n.toNat
  let machine := (mc.touched (memCfg d) src.toNat n.toNat false).touched (memCfg d) dst.toNat n.toNat false
  ({ d with global := g.writeBytes (dst - g.base).toNat bytes, machine }, "")

/-- A module's data written to device memory where they were placed: an error for any outside it. -/
def writeModuleData (d : Device) (m : SASS.Read.Module) : Device × String := Id.run do
  for (a, bytes) in m.data.data do
    if let some e := outside? d "module data" a.toUInt64 bytes.size then return (d, e)
  let mut g := d.global
  let d := { d with global := default }
  for (a, bytes) in m.data.data do
    g := g.writeBytes (a - g.base.toNat) ⟨bytes⟩
  return ({ d with global := g }, "")

/-- Open a module from its cubin's `cuobjdump -sass` and `cuobjdump -elf` listings, its data placed
from `base` and written to device memory. Its index is the old module count. -/
@[export nvgpu_module_open]
def moduleOpen (d : Device) (sass elf : String) (base : UInt64) : Device × String :=
  let m := SASS.Read.Module.of sass elf base.toNat
  match writeModuleData d m with
  | (d, "") =>
    let md := (({} : Cache.Digest).str sass |>.str elf).nat base.toNat
    ({ d with modules := d.modules.push m, moduleDigests := d.moduleDigests.push md,
              moduleSources := d.moduleSources.push (elf, base) }, "")
  | failed => failed

/-- Module `m`'s data written again as its cubin holds them, where `moduleOpen` placed them: a module the
driver kept open past the program's unload of it, loaded again (`cuModuleLoadData` of the same image),
starts as a fresh load does, without its listings read again. -/
@[export nvgpu_module_reset]
def moduleReset (d : Device) (m : UInt32) : Device × String :=
  match d.modules[m.toNat]? with
  | none => (d, s!"no module {m}")
  | some md => writeModuleData d md

/-- The end of module `m`'s placed data (its base if it has none): where the next module's may
start. -/
@[export nvgpu_module_data_end]
def moduleDataEnd (d : Device) (m : UInt32) (base : UInt64) : UInt64 :=
  match d.modules[m.toNat]? with
  | none => base
  | some md => md.data.data.foldl (fun e (a, b) => max e (a + b.size).toUInt64) base

/-- Make module `m`'s kernel `name`; its index is the old kernel count. -/
@[export nvgpu_module_kernel]
def moduleKernel (d : Device) (m : UInt32) (name : String) : Device × String :=
  match d.modules[m.toNat]? with
  | none => (d, s!"no module {m}")
  | some md =>
    match md.kernelNamed name with
    | .error e => (d, e)
    | .ok #[k] =>
      -- The module's data are in device memory already (`moduleOpen`): a launch does not write
      -- them again over what the program has done to them since; `printf` still finds its
      -- format strings in them.
      ({ d with kernels := d.kernels.push { k with dataLoaded := true },
                kernelModule := d.kernelModule.push m.toNat }, "")
    | .ok _ => (d, s!"no kernel {name} in the module")

/-- Module `m`'s functions that `name` needs listed before it is made (`moduleListing`), where the
module was opened without its listing (`Module.of`): itself and the device functions it calls
(`Module.calleesOf`), those its listing lacks, one per line; none for a name its ELF does not hold,
whose making then finds no kernel (`cuModuleGetFunction`'s `CUDA_ERROR_NOT_FOUND`, where listing it
failed as an unreadable image). -/
@[export nvgpu_module_unlisted]
def moduleUnlisted (d : Device) (m : UInt32) (name : String) : String :=
  match d.modules[m.toNat]? with
  | none => ""
  | some md =>
    if !md.attrs.any (·.1 == name) then ""
    else "\n".intercalate ((#[name] ++ md.calleesOf name).filter (!md.spans.contains ·)).toList

/-- Module `m` with `sass`, a `cuobjdump -sass` listing of more of its functions, after its listing. -/
@[export nvgpu_module_listing]
def moduleListing (d : Device) (m : UInt32) (sass : String) : Device :=
  { d with modules := d.modules.modify m.toNat (·.withListing sass) }

/-- Function `name` of module `m`: the numbers `kernelInfo` (`what` below `2 ^ 31`) and `kernelAttr`
(`2 ^ 31 + what`) give for its kernel, from its ELF attributes alone, so a program's questions about a
function it never launches list nothing; `2 ^ 64 - 1` where they need its code (it calls the
module's device functions, whose registers count with its own) or the module has no such function.
(A parameter's numbers run past 1000: a Pallas kernel over many leaves takes 1661 parameters.) -/
@[export nvgpu_module_fn_info]
def moduleFnInfo (d : Device) (m : UInt32) (name : String) (what : UInt32) : UInt64 :=
  let unknown : UInt64 := 0 - 1
  match d.modules[m.toNat]? with
  | none => unknown
  | some md =>
    match md.attrs.lookup name with
    | none => unknown
    | some a =>
      if md.data.textRelas.any (·.1 == name) then unknown else
      let (params, paramBytes, shared, loc) := a.layout
      let prod : Option (Nat × Nat × Nat) → Nat := fun | some (x, y, z) => x * y * z | none => 0
      let (cx, cy, cz) := a.cluster.getD (0, 0, 0)
      let w := what.toNat
      let attr := 2 ^ 31
      let v : Nat := match w with
        | 0 => paramBytes | 1 => params.size | 2 => shared | 3 => a.regs | 4 => loc
        | _ =>
          if w ≥ attr then
            match w - attr with
            | 0 => prod (a.reqThreads <|> a.maxThreads) | 1 => cx | 2 => cy | 3 => cz | 4 => md.sm
            | _ => 0
          else
            match params[(w - 5) / 2]? with
            | some (off, size) => if (w - 5) % 2 == 0 then off else size
            | none => 0
      v.toUInt64

/-- Module `m`'s data symbol `name`: `what` 0 its address, 1 its bytes; 0 if it has none. -/
@[export nvgpu_module_global]
def moduleGlobal (d : Device) (m : UInt32) (name : String) (what : UInt32) : UInt64 :=
  match (d.modules[m.toNat]?).bind fun md => md.data.symbols.find? (·.1 == name) with
  | some (_, a, n) => (if what == 0 then a else n).toUInt64
  | none => 0

/-- Module `m` unloaded (`cuModuleUnload`): its listing, its kernels and the whole pages of its data
dropped, its index and its kernels' kept. A program that unloads every module it tried (XLA's
autotuner loads thousands) holds only those it keeps. -/
@[export nvgpu_module_unload]
def moduleUnload (d : Device) (m : UInt32) : Device := Id.run do
  let some md := d.modules[m.toNat]? | return d
  let mut g := d.global
  let mut ks := d.kernels
  let d := { d with global := default, kernels := #[] }
  for (a, bytes) in md.data.data do
    if g.contains a.toUInt64 bytes.size then g := g.release (a - g.base.toNat) bytes.size
  for k in [0:ks.size] do
    if d.kernelModule[k]? == some m.toNat then ks := ks.set! k default
  return { d with global := g, kernels := ks, modules := d.modules.set! m.toNat default,
                  moduleSources := d.moduleSources.set! m.toNat default }

/-- What the device holds, for `NVGPU_LEAN_MEMSTAT`: `what` 0 the pages of its memory written (each
`NV.pageSize` bytes), 1 its modules' listing bytes, 2 its kernels. -/
@[export nvgpu_device_held]
def deviceHeld (d : Device) (what : UInt32) : UInt64 :=
  match what with
  | 0 => (d.global.chunks.foldl (fun (n : Nat) (c : Array (Option ByteArray)) =>
      c.foldl (fun n p => if p.isSome then n + 1 else n) n) 0).toUInt64
  | 1 => (d.modules.foldl (fun (n : Nat) (m : SASS.Read.Module) => n + m.sass.utf8ByteSize) 0).toUInt64
  | _ => d.kernels.size.toUInt64

@[export nvgpu_kernel_count]
def kernelCount (d : Device) : UInt32 := d.kernels.size.toUInt32

@[export nvgpu_kernel_name]
def kernelName (d : Device) (k : UInt32) : String := (d.kernels[k.toNat]?.map (·.name)).getD ""

/-- A kernel's numbers: 0 parameter-block bytes, 1 parameters, 2 static shared bytes, 3 registers
per thread, 4 local bytes per thread; `5 + 2i`, `6 + 2i`: parameter `i`'s offset and size. -/
@[export nvgpu_kernel_info]
def kernelInfo (d : Device) (k what : UInt32) : UInt64 :=
  match d.kernels[k.toNat]? with
  | none => 0
  | some kn =>
    match what.toNat with
    | 0 => kn.paramBytes.toUInt64
    | 1 => kn.params.size.toUInt64
    | 2 => kn.sharedBytes.toUInt64
    | 3 => kn.regs.toUInt64
    | 4 => kn.localBytes.toUInt64
    | w =>
      let i := (w - 5) / 2
      match kn.params[i]? with
      | some (off, size) => (if (w - 5) % 2 == 0 then off else size).toUInt64
      | none => 0

/-- A kernel's declared shapes from its ELF attributes: 0 the most threads per block it allows
(`.maxntid` or `.reqntid`, as a product; 0 if it declares neither), 1–3 its required cluster shape
(0 if none), 4 its SM version, 5 whether it may wait on another device, 6 and 7 where its module placed its
bank 3 (`__constant__` data) in device memory and its bytes (0 for a kernel without one): what `current` reads
there at each launch. -/
@[export nvgpu_kernel_attr]
def kernelAttr (d : Device) (k what : UInt32) : UInt64 :=
  match d.kernels[k.toNat]?, d.kernelModule[k.toNat]? with
  | some kn, some m =>
    let a := ((d.modules[m]?).bind fun md => md.attrs.lookup kn.name).getD {}
    let prod : Option (Nat × Nat × Nat) → Nat := fun | some (x, y, z) => x * y * z | none => 0
    let (cx, cy, cz) := kn.cluster.getD (0, 0, 0)
    match what with
    | 0 => (prod (a.reqThreads <|> a.maxThreads)).toUInt64
    | 1 => cx.toUInt64
    | 2 => cy.toUInt64
    | 3 => cz.toUInt64
    | 4 => kn.sm.toUInt64
    -- Whether it may wait on another device: a load or atomic at system scope (`.SYS`), as a flag a peer stores
    -- to its memory is polled (`tools/cudadev` gathers its launches on the devices they reach into a gang).
    | 5 => if kn.code.any (fun i => i.mods.contains "SYS" && (i.opcode.startsWith "LD" || i.opcode.startsWith "ATOM"))
           then 1 else 0
    | 6 | 7 =>
      match (d.modules[m]?).bind (·.data.bank3), kn.banks.find? (·.1 == 3) with
      | some at_, some (_, ws) => if what.toNat == 6 then at_.toUInt64 else (4 * ws.size).toUInt64
      | _, _ => 0
    | _ => 0
  | _, _ => 0

/-- Kernel `k` as it runs now: bank 3 read from where its module placed it in device memory. -/
def current (d : Device) (k : Nat) : Option SASS.Kernel := do
  let kn ← d.kernels[k]?
  let md := (d.kernelModule[k]?).bind (d.modules[·]?)
  match md.bind (·.data.bank3), kn.banks.findIdx? (·.1 == 3) with
  | some a, some i =>
    let n := 4 * kn.banks[i]!.2.size
    let bytes := d.global.readBytes (a - d.global.base.toNat) n
    some { kn with banks := kn.banks.set! i (3, SASS.Elf.wordsOf bytes) }
  | _, _ => some kn

/-- Run kernel `k` on the device: its grid, block and cluster shapes, dynamic shared bytes and
parameter block; functional (untimed) or timed. The device's memory and machine after it. -/
def launchOf (d : Device) (k gx gy gz bx by_ bz cx cy cz smem : UInt32) (params : ByteArray)
    (functional : Bool) : Option Launch :=
  (current d k.toNat).map fun kernel =>
    { kernel, grid := (gx.toNat, gy.toNat, gz.toNat), block := (bx.toNat, by_.toNat, bz.toNat),
      params := params, global := d.global, dynShared := smem.toNat, textures := d.textures,
      cluster := (cx.toNat, cy.toNat, cz.toNat), functional, paramAt := some d.paramAt }

/-- The cycles from a launch to its first CTA issuing (the plain kernel gap less the PDL gap,
`Counters.startCycles`), which a launch allowed to overlap the kernel before it on its stream
(programmatic stream serialization, PDL) does not wait. -/
def launchStart (p : Params) : Nat :=
  (p.launch.kernelGapPs.value - p.launch.kernelGapPdlPs.value) * p.clockMHz.value / 1000000

/-- `launch`'s run; `cacheable`: its result may come from, and go to, the launch cache. `flags`: bit 0
a functional run, bit 1 a launch that may overlap the kernel before it (`launchStart`). The device's
clock advances by a timed launch's time from launch to completion visible to its dependents
(`Counters.startCycles + cycles + endCycles`), its start left out under bit 1; by a functional run's
counted steps alone. `peers`: a gang launch's other parts' parameter blocks (`Launch.peers`), placed one after
another past this launch's. -/
def launchWith (cacheable : Bool) (d : Device) (k gx gy gz bx by_ bz cx cy cz smem : UInt32) (params : ByteArray)
    (flags : UInt8) (peers : Array ByteArray := #[]) : IO (Device × String) := do
  let functional := flags &&& 1 != 0
  -- A functional run's counters count issue steps, not time: no gap around them.
  let start := if functional || flags &&& 2 != 0 then 0 else launchStart d.p
  let finish (c : Counters) : Nat := c.cycles + (if functional then 0 else c.endCycles)
  let some l := launchOf d k gx gy gz bx by_ bz cx cy cz smem params functional
    | return (d, s!"no kernel {k}")
  -- A gang's parameter blocks one after another from the device's place for its own, each in whole pages.
  let stride := ((peers.foldl (fun m b => max m b.size) params.size) + 128 + 4095) / 4096 * 4096
  let l := { l with peers := peers.mapIdx fun i b => (b, d.paramAt + ((i + 1) * stride).toUInt64) }
  -- `NVGPU_LEAN_ISSUE_TRACE`: every issued instruction to standard error (`Launch.trace`); with
  -- `NVGPU_LEAN_ISSUE_TRACE_SM`, that SM's alone (`Launch.traceSm`).
  let l := { l with trace := (← IO.getEnv "NVGPU_LEAN_ISSUE_TRACE").isSome,
                    traceSm := (← IO.getEnv "NVGPU_LEAN_ISSUE_TRACE_SM").bind String.toNat? }
  -- `NVGPU_LEAN_SPANS`: each CTA's span to standard error as it finishes (`Launch.spans`).
  let l := { l with spans := (← IO.getEnv "NVGPU_LEAN_SPANS").isSome }
  -- `NVGPU_LEAN_RACES`: the race check (`Launch.races`); its races and the timed mode's hazards
  -- (a read before its producer lands) to standard error, the kernel's name first.
  let checks := (← IO.getEnv "NVGPU_LEAN_RACES").isSome
  -- `NVGPU_LEAN_WORKERS`: the workers the SMs are dealt to (`Launch.workers`; 0, the default: 8).
  let workers := ((← IO.getEnv "NVGPU_LEAN_WORKERS").bind String.toNat?).getD 0
  -- `NVGPU_LEAN_UNTIL`: each launch stopped at that cycle (`Launch.untilCycle`), a sample of a launch
  -- too long to run whole; its memory then holds what the sample wrote, and later launches read that.
  let untilCycle := (← IO.getEnv "NVGPU_LEAN_UNTIL").bind String.toNat?
  -- `NVGPU_LEAN_REPORT` (or a stop): each launch's report to standard error, as `lake exe sim` prints it.
  let reported := (← IO.getEnv "NVGPU_LEAN_REPORT").isSome || untilCycle.isSome
  -- `NVGPU_LEAN_PROGRESS`: every that many seconds of a launch, the cycle it has reached and its CTAs
  -- done to standard error (`Launch.progressMs`).
  let progressMs := ((← IO.getEnv "NVGPU_LEAN_PROGRESS").bind String.toNat?).getD 0 * 1000
  -- `NVGPU_LEAN_UNCHECKED=1`: the request machine does not check the SMs' shared-memory requests
  -- (`Memory.Config.checked`): the same cycles and values, a long launch's L2 phase lighter.
  let checked := !((← IO.getEnv "NVGPU_LEAN_UNCHECKED").any (· != "0"))
  -- The device's clock at the launch's first CTA: a kernel's `%clock64` and `%globaltimer` run on from the launches
  -- before it and their gaps (`Launch.clockBase`).
  let l := { l with races := checks, workers, untilCycle, progressMs, checked, clockBase := d.cycles + start }
  let kernel := l.kernel
  -- A kernel that reads the clock or the global timer writes what the clock was: its recorded result is the one
  -- launched at the same clock.
  let readsTime := kernel.code.any fun i => i.operands.any fun o =>
    o == .name "SR_CLOCKLO" || o == .name "SR_CLOCKHI" || o == .name "SR_GLOBALTIMERLO" || o == .name "SR_GLOBALTIMERHI"
  -- `NVGPU_LEAN_LAUNCH_CACHE`: a launch whose result is recorded is not simulated (`Cache`); not
  -- with the trace, the spans or the race check, whose output a recorded result does not hold, nor
  -- with a stop, whose result is a sample's.
  let stores ← if !cacheable || l.trace || l.spans || checks || untilCycle.isSome then pure none
    else Cache.Stores.fromEnv
  let mut cacheKey : Option (String × Array UInt64) := none
  if let some st := stores then
    let mut key := ((← Cache.version).str d.paramsKey).nat k.toNat
    key := match d.kernelModule[k.toNat]?.bind (d.moduleDigests[·]?) with
      | some md => (key.nat md.a.toNat).nat md.b.toNat
      | none => key
    key := key.str kernel.name
    -- The texture and surface objects the kernel may name.
    if !d.textures.isEmpty then key := key.str (reprStr d.textures)
    for (b, ws) in kernel.banks do
      key := ws.foldl (fun key w => key.nat w.toNat) ((key.nat b).nat ws.size)
    let (gx, gy, gz) := l.grid
    let (bx, by_, bz) := l.block
    let (cx, cy, cz) := l.cluster
    key := [gx, gy, gz, bx, by_, bz, cx, cy, cz, l.dynShared, if l.functional then 1 else 0, workers].foldl
      Cache.Digest.nat key
    if readsTime then key := key.nat l.clockBase
    key := (key.add l.params).add (Cache.encodeMachine d.machine)
    -- `NVGPU_LEAN_LAUNCH_CACHE_PARTS`: each part of the key to standard error (why a launch missed).
    if (← IO.getEnv "NVGPU_LEAN_LAUNCH_CACHE_PARTS").isSome then
      let part (what : String) (x : Cache.Digest) := IO.eprintln s!"nvgpu-lean: {kernel.name}: key part {what} {x.hex}"
      part "version" (← Cache.version)
      part "params" (({} : Cache.Digest).str d.paramsKey)
      part "module" ((d.kernelModule[k.toNat]?.bind (d.moduleDigests[·]?)).getD {})
      part "banks" (kernel.banks.foldl (fun x (b, ws) => ws.foldl (fun x w => x.nat w.toNat) ((x.nat b).nat ws.size)) {})
      part "launch" ((({} : Cache.Digest).add l.params).nat l.dynShared)
      part "machine" (({} : Cache.Digest).add (Cache.encodeMachine d.machine))
      part "memory" (Cache.storeDigest {} d.global).1
    let (full, pages) := Cache.storeDigest key d.global
    let hex := full.hex
    cacheKey := some (hex, pages)
    if let some bytes ← st.get hex then
      match Cache.Entry.decode hex bytes with
      | .ok e =>
        if (← IO.getEnv "NVGPU_LEAN_VERBOSE").isSome then
          IO.eprintln s!"nvgpu-lean: {kernel.name}: launch cache hit {hex}"
        let g := d.global
        let d := { d with global := default }
        let global := Cache.applyPages g e.base e.size e.pages
        return ({ d with machine := e.machine, global, cycles := d.cycles + start + e.cycles }, "")
      | .error e => IO.eprintln s!"nvgpu-lean: {kernel.name}: launch cache entry {hex} unread: {e}"
  let d := { d with global := default }
  let t0 ← IO.monoMsNow
  -- `NVGPU_LEAN_TSIM=BIN`: a timed launch is recorded and timed by the tsim binary `BIN`
  -- (`NV.Core.TsimRun`: the engine's timing in C++, the same cycles).
  let tsim ← IO.getEnv "NVGPU_LEAN_TSIM"
  let res ← match tsim with
    -- A gang launch (`Launch.peers`) is the engine's alone: a tsim recording holds one part's launch.
    -- A launch stopped early (`NVGPU_LEAN_UNTIL`) too: its recording would hold the stopped warps' work as a whole
    -- launch's, which tsim's replay has no stop for.
    | some bin => if l.functional || !l.peers.isEmpty || untilCycle.isSome then runOnIO d.p d.machine l
                  else NV.Core.TsimRun.runTsim bin d.p d.machine l
    | none => runOnIO d.p d.machine l
  -- `NVGPU_LEAN_TSIM_CHECK=1` with `NVGPU_LEAN_TSIM`: the engine times the launch too, and the two reports are
  -- compared (`tsim check: identical`, or both reports), each run's wall time beside: the differential check
  -- on a real launch.
  if tsim.isSome && !l.functional && l.peers.isEmpty && untilCycle.isNone &&
      (← IO.getEnv "NVGPU_LEAN_TSIM_CHECK").any (· != "0") then
    let t1 ← IO.monoMsNow
    let lean ← runOnIO d.p d.machine l
    let t2 ← IO.monoMsNow
    match res, lean with
    | .ok (_, a), .ok (_, b) =>
      let ra := NV.Launch.Report.report 0 kernel.name a.counters ++ NV.Launch.Report.binding d.p a.counters
      let rb := NV.Launch.Report.report 0 kernel.name b.counters ++ NV.Launch.Report.binding d.p b.counters
      IO.eprintln s!"nvgpu-lean: {kernel.name}: tsim check: {if ra == rb then "identical" else "DIFFERS"}; tsim run {t1 - t0} ms, engine run {t2 - t1} ms"
      if ra != rb then IO.eprint s!"tsim:\n{ra}engine:\n{rb}"
    | _, _ => IO.eprintln s!"nvgpu-lean: {kernel.name}: tsim check: a run failed"
  if (← IO.getEnv "NVGPU_LEAN_VERBOSE").isSome then
    IO.eprintln s!"nvgpu-lean: {kernel.name}: the engine's run {(← IO.monoMsNow) - t0} ms"
  match res with
  | .ok (machine, r) =>
    if reported then
      let lines := (NV.Launch.Report.report 0 kernel.name r.counters).splitOn "\n" |>.drop 1
      IO.eprint (s!"nvgpu-lean: {kernel.name}: report\n" ++ "\n".intercalate lines ++
        NV.Launch.Report.binding d.p r.counters)
      for x in r.stoppedWarps do IO.eprintln s!"nvgpu-lean: {kernel.name}: stopped: {x}"
    if checks then
      for h in r.hazards do IO.eprintln s!"nvgpu-lean: {kernel.name}: hazard {h}"
      for x in r.races do IO.eprintln s!"nvgpu-lean: {kernel.name}: race {x}"
      if r.hazards.isEmpty && r.races.isEmpty then IO.eprintln s!"nvgpu-lean: {kernel.name}: no race, no hazard"
    if let (some st, some (hex, before)) := (stores, cacheKey) then
      let pages := Cache.changedPages before r.global
      let e : Cache.Entry := { cycles := finish r.counters, machine,
                               base := r.global.base.toNat, size := r.global.size, pages }
      try st.put hex (e.encode hex)
      catch err => IO.eprintln s!"nvgpu-lean: {kernel.name}: launch cache entry {hex} unwritten: {err}"
    return ({ d with machine, global := r.global, cycles := d.cycles + start + finish r.counters }, "")
  | .error e => return (d, s!"{kernel.name}: {e}")

@[export nvgpu_launch]
def launch (d : Device) (k gx gy gz bx by_ bz cx cy cz smem : UInt32) (params : ByteArray)
    (flags : UInt8) : IO (Device × String) :=
  launchWith true d k gx gy gz bx by_ bz cx cy cz smem params flags

/-- A launch on the devices `gs` of a mesh whose kernel may reach the other devices' memory (a peer's
pointer), part `i` on device `gs[i]` with parameters `params[i]`: the devices' memories, laid end to end in
their address order (`Store.concat`), are its global memory, and are given back to each device after it. The
parts run as one launch on the first device (`Launch.peers`), its SMs, L2 and DRAM timing them all, and each
other device's clock advances as far as the first's; the launch cache is not used. -/
def launchParts (ds : Array Device) (gs : Array Nat) (k gx gy gz bx by_ bz cx cy cz smem : UInt32)
    (params : Array ByteArray) (flags : UInt8) : IO (Array Device × String) := do
  let some g := gs[0]? | return (ds, "a launch on no device")
  let some d := ds[g]? | return (ds, s!"no device {g}")
  if params.size != gs.size || gs.any (· ≥ ds.size) then return (ds, s!"a gang of {gs.size} devices with {params.size} parameter blocks")
  let sizes := ds.map (·.global.size)
  let globals := ds.map (·.global)
  let ds := ds.map fun x => { x with global := default }
  let some merged := Store.concat globals
    | return (ds.zipWith (fun x s => { x with global := s }) globals, "the devices' memories are not laid end to end")
  -- The parameter blocks past the last device's memory (the merged store's end): device `g`'s own place
  -- is the next device's first page here.
  let paramAt := ds.foldl (fun a x => max a x.paramAt) 0
  let (d', msg) ← launchWith false { d with global := merged, paramAt } k gx gy gz bx by_ bz cx cy cz smem params[0]!
    flags (peers := params.extract 1 params.size)
  let back := d'.global.split sizes
  let ran := d'.cycles - d.cycles
  let ds := ds.set! g { d' with global := default }
  let ds := (gs.extract 1 gs.size).foldl (fun ds h => ds.modify h fun x => { x with cycles := x.cycles + ran }) ds
  return (ds.zipWith (fun x s => { x with global := s }) back, msg)

/-- `launchParts` on device `g` alone: a kernel that may reach the other devices' memory. -/
@[export nvgpu_launch_mesh]
def launchMesh (ds : Array Device) (g : UInt32) (k gx gy gz bx by_ bz cx cy cz smem : UInt32)
    (params : ByteArray) (flags : UInt8) : IO (Array Device × String) :=
  launchParts ds #[g.toNat] k gx gy gz bx by_ bz cx cy cz smem #[params] flags

/-- A gang launch (`launchParts`): the same kernel and shape launched on the devices `gs` (one byte each) at
once, device `gs[i]`'s with parameters `params[i]`, run together so that kernels waiting on each other's
stores to their memory make progress (`tools/cudadev`'s stream workers gather them). -/
@[export nvgpu_launch_gang]
def launchGang (ds : Array Device) (gs : ByteArray) (k gx gy gz bx by_ bz cx cy cz smem : UInt32)
    (params : Array ByteArray) (flags : UInt8) : IO (Array Device × String) :=
  launchParts ds (gs.data.map (·.toNat)) k gx gy gz bx by_ bz cx cy cz smem params flags

/-- The launch `launch` would run, exported for the accelerated backend into `dir`
(`Launch.exportLaunchFiles`: its constant bank 0, kernel and shapes, the device memory's segments
`extra`'s lines; the kernel's file only when `withKernel` is nonzero, the directory holding it
otherwise); the device is unchanged. An error message, empty on success. -/
@[export nvgpu_launch_export]
def launchExport (d : Device) (k gx gy gz bx by_ bz cx cy cz smem : UInt32) (params : ByteArray)
    (dir extra : String) (withKernel : UInt8) : IO String := do
  let some l := launchOf d k gx gy gz bx by_ bz cx cy cz smem params true | return s!"no kernel {k}"
  NV.Launch.exportLaunchFiles d.p dir l (extra.splitOn "\n" |>.filter (· != "")) (withKernel != 0)
  return ""

/-! ## Captures

A launch written whole to a file, to be timed alone elsewhere (`lake exe replay`): a program's one kernel
simulated without the program, its other launches or its framework, on any machine. -/

def captureMagic : ByteArray := "nvgpu-lean capture 1\n".toUTF8

/-- What `launchCapture` writes. -/
structure Capture where
  part : String
  clockMHz : Nat
  /-- The kernel's module: its listing, ELF listing, data base and hash (`Kernel.module`, where its code
  sits, `Launch.codeBase`). -/
  sass : String
  elf : String
  dataBase : Nat
  hash : UInt64
  kernel : String
  grid : Nat × Nat × Nat
  block : Nat × Nat × Nat
  cluster : Nat × Nat × Nat
  dynShared : Nat
  params : ByteArray
  paramAt : Nat
  /-- The device memory: its range and written pages. -/
  base : Nat
  size : Nat
  pages : Array (Nat × ByteArray)

/-- The launch `launch` would run, written to `path` (`Capture`): the part and its clock, the kernel's
module, the launch, and the device memory's written pages; the device is unchanged. An error message,
empty on success: a launch with texture or surface objects is not captured. -/
@[export nvgpu_launch_capture]
def launchCapture (d : Device) (k gx gy gz bx by_ bz cx cy cz smem : UInt32) (params : ByteArray)
    (path : String) : IO String := do
  if !d.textures.isEmpty then return "a capture holds no texture or surface objects"
  let some kn := d.kernels[k.toNat]? | return s!"no kernel {k}"
  let some m := d.kernelModule[k.toNat]? | return s!"no module of kernel {k}"
  let (some md, some (elf, dataBase)) := (d.modules[m]?, d.moduleSources[m]?) | return s!"no module {m}"
  let mut head := Cache.putBytes .empty captureMagic
  head := Cache.putBytes head d.part.toUTF8
  head := Cache.putNat head d.p.clockMHz.value
  head := Cache.putBytes (Cache.putBytes head md.sass.toUTF8) elf.toUTF8
  head := Cache.putNat (Cache.putNat head dataBase.toNat) md.hash.toNat
  head := Cache.putBytes head kn.name.toUTF8
  head := [gx, gy, gz, bx, by_, bz, cx, cy, cz, smem].foldl (fun b x => Cache.putNat b x.toNat) head
  head := Cache.putBytes head params
  let g := d.global
  head := Cache.putNat (Cache.putNat (Cache.putNat head d.paramAt.toNat) g.base.toNat) g.size
  let written := (Array.range g.npages).filter (g.page · |>.isSome)
  head := Cache.putNat head written.size
  IO.FS.withFile path .write fun h => do
    h.write head
    for i in written do
      h.write (Cache.putBytes (Cache.putNat .empty i) ((g.page i).getD .empty))
  return ""

/-- A capture read back. -/
def Capture.read (buf : ByteArray) : Except String Capture := do
  let go : Cache.Dec Capture := do
    if (← Cache.getBytes) != captureMagic then throw "not an nvgpu-lean capture"
    let str : Cache.Dec String := do
      let b ← Cache.getBytes
      match String.fromUTF8? b with | some s => pure s | none => throw "a capture's text is not UTF-8"
    let part ← str
    let clockMHz ← Cache.getNat
    let sass ← str
    let elf ← str
    let dataBase ← Cache.getNat
    let hash := (← Cache.getNat).toUInt64
    let kernel ← str
    let n3 : Cache.Dec (Nat × Nat × Nat) := do return (← Cache.getNat, ← Cache.getNat, ← Cache.getNat)
    let grid ← n3
    let block ← n3
    let cluster ← n3
    let dynShared ← Cache.getNat
    let params ← Cache.getBytes
    let paramAt ← Cache.getNat
    let base ← Cache.getNat
    let size ← Cache.getNat
    let n ← Cache.getNat
    let mut pages := #[]
    for _ in [0:n] do
      let i ← Cache.getNat
      pages := pages.push (i, ← Cache.getBytes)
    return { part, clockMHz, sass, elf, dataBase, hash, kernel, grid, block, cluster, dynShared, params,
             paramAt, base, size, pages }
  (go.run 0).run buf |>.map (·.1)

/-- The device a capture's launch runs on, its kernel kernel 0: the part (at the captured clock unless
`NVGPU_LEAN_CLOCK` names another), the module opened as it was, and the device memory as it was. -/
def Capture.device (c : Capture) : IO Device := do
  let d ← create c.part c.base.toUInt64 c.size.toUInt64
  let d := if (← IO.getEnv "NVGPU_LEAN_CLOCK").isSome then d
    else { d with p := { d.p with clockMHz := { d.p.clockMHz with value := c.clockMHz } } }
  let d := { d with paramsKey := reprStr d.p }
  let (d, e) := moduleOpen d c.sass c.elf c.dataBase.toUInt64
  if e != "" then throw (IO.userError e)
  let d := { d with modules := d.modules.modify 0 ({ · with hash := c.hash }) }
  let (d, e) := moduleKernel d 0 c.kernel
  if e != "" then throw (IO.userError e)
  let mut g := Store.empty c.base.toUInt64 c.size
  for (i, p) in c.pages do
    g := g.setPage i (some p)
  return { d with global := g, paramAt := c.paramAt.toUInt64 }

/-- The texture and surface objects, as the driver records them (`tools/cudadev/tex.h`): per
object 24 little-endian 64-bit words: texel (0, 0, 0)'s address, the dimensions addressed, width,
height, depth, the row and slice pitches, the channels and each one's bits (four words), the
channels' kind (0 unsigned, 1 signed, 2 float), integers read normalized, coordinates normalized,
the filter (0 point, 1 linear), the three coordinates' addressing modes (0 wrap, 1 clamp,
2 mirror, 3 border), a surface, the layers, a cubemap, a mipmapped array's levels (1 for any
other object), linear filtering between levels, the level bias and clamps (binary32), and a
block-compressed array's format (0 for any other object), sRGB texels, and the border colour
(binary32, four words), a view's layers a level holds and its first layer, and a block-compressed
view; 36 words an object, a freed object's all zero. -/
@[export nvgpu_set_textures]
def setTextures (d : Device) (table : ByteArray) : Device := Id.run do
  let word (i : Nat) : Nat := (List.range 8).foldl (fun a b => a + (table.get! (8 * i + b)).toNat * 256 ^ b) 0
  let mut ts := #[]
  for o in [0:table.size / 288] do
    let w (k : Nat) := word (36 * o + k)
    let n := w 7
    let addr (m : Nat) : NV.Tex.Address := match m with | 0 => .wrap | 2 => .mirror | 3 => .border | _ => .clamp
    ts := ts.push {
      base := (w 0).toUInt64, dims := w 1, width := w 2, height := w 3, depth := w 4, pitch := w 5,
      slice := w 6, chans := (Array.range (min n 4)).map (fun c => w (8 + c)),
      kind := match w 12 with | 1 => .signed | 2 => .float | _ => .unsigned,
      readNormalized := w 13 != 0, normalizedCoords := w 14 != 0,
      filter := if w 15 == 1 then .linear else .point, address := #[addr (w 16), addr (w 17), addr (w 18)],
      surface := w 19 != 0, layers := w 20, cube := w 21 != 0, levels := max 1 (w 22),
      mipLinear := w 23 != 0, lodBias := (w 24).toUInt32, lodMin := (w 25).toUInt32,
      lodMax := (w 26).toUInt32, bcFormat := w 27, srgb := w 28 != 0,
      border := #[(w 29).toUInt32, (w 30).toUInt32, (w 31).toUInt32, (w 32).toUInt32],
      levelLayers := w 33, firstLayer := w 34, bcView := w 35 != 0 }
  return { d with textures := ts }

@[export nvgpu_error_string]
def errorString (e : IO.Error) : String := toString e

@[export nvgpu_device_cycles]
def cycles (d : Device) : UInt64 := d.cycles.toUInt64

/-- The model a timed launch's cycles come from, as the launch cache's key takes it (`Cache.version`,
the libraries, and `paramsKey`, the part's whole configuration): what the accelerated mode's kept
times are keyed by, so another build's, part's, clock's or override's are not read as this one's. -/
@[export nvgpu_device_model]
def model (d : Device) : IO String := return ((← Cache.version).str d.paramsKey).hex

/-- `launchStart`: a timed launch's cycles before its first CTA, which a programmatic launch leaves out. -/
@[export nvgpu_device_launch_start]
def launchStartOf (d : Device) : UInt64 := (launchStart d.p).toUInt64

/-- A graph launch's cycles before its first node runs (`launch.emptyGraphPs`: an empty graph's launch,
measured end to end), which a timed graph launch adds to the device's clock once. -/
@[export nvgpu_device_graph_start]
def graphStartOf (d : Device) : UInt64 :=
  (d.p.launch.emptyGraphPs.value * d.p.clockMHz.value / 1000000).toUInt64

/-- The device idle until its `upTo`-th cycle (a collective's end, waited for on the device). -/
@[export nvgpu_device_wait]
def wait (d : Device) (upTo : UInt64) : Device := { d with cycles := max d.cycles upTo.toNat }

/-- A collective's time in nanoseconds on this part's links (`LinkParams`), its `ranks` GPUs each
reached at `peerGBps` one way (NVSwitch's full bandwidth to every GPU), in the form of NCCL's own
tuning model (NCCL `src/tuning/ring.cc`, `tuning_general.cc`): per protocol of the kind's own
(`LinkParams.kinds`) a latency, `baseNs` and `hopNs` for each step of the kind's algorithm, and the
bytes that cross a GPU's link one way at `busPermille` of `peerGBps`; the call takes the fastest
protocol, as NCCL chooses by its model. Where the per-step latency is unmeasured (0: two GPUs fix
none), a call on more GPUs takes the latency of two.
`kind`: 0 all-reduce, 1 broadcast, 2 reduce, 3 all-gather, 4 reduce-scatter, 5 all-to-all, 6 a
send to one peer; `bytes`: the call's buffer on one rank, its input (all-reduce, broadcast,
reduce, reduce-scatter, all-to-all, send) or its output (all-gather). -/
@[export nvgpu_collective_ns]
def collectiveNs (d : Device) (kind ranks bytes : UInt64) : UInt64 :=
  let n := ranks.toNat
  let b := bytes.toNat
  -- Bytes a GPU sends one way: a ring all-reduce sends each of its n chunks twice less its own,
  -- a gather or scatter every chunk but its own once, a pipelined broadcast or reduce the buffer.
  let wire := match kind with
    | 0 => 2 * (n - 1) * b / max n 1
    | 1 | 2 | 6 => b
    | _ => (n - 1) * b / max n 1
  -- The ring's steps (NCCL's `ncclTuningGetNsteps`); point-to-point calls take none.
  let steps := match kind with
    | 0 => 2 * (n - 1)
    | 3 | 4 => n - 1
    | 5 | 6 => 0
    | _ => n
  -- A reduce takes broadcast's protocols: its mirror, the same ring the other way (inferred, not
  -- measured).
  let protos := (d.p.link.kinds.value.lookup (if kind == 2 then 1 else kind.toNat)).getD []
  -- GB/s is bytes per ns; at `busPermille` of it, wire × 1000 / (GB/s × ‰) ns.
  let time (p : LinkProto) : Nat :=
    let rate := d.p.link.peerGBps.value * p.busPermille
    p.baseNs + steps * p.hopNs + (if rate == 0 then 0 else wire * 1000 / rate)
  if n ≤ 1 || protos.isEmpty then 0
  else ((protos.map time).foldl min (time protos[0]!)).toUInt64

/-! ## Tensor maps

`cuTensorMapEncodeTiled` and `cuTensorMapEncodeIm2col` write the model's own 128-byte encoding
(`NV.Async.TensorMap.encode`), which the TMA model decodes wherever a kernel finds it. The shim
passes the arguments packed little-endian (`tools/cudadev/tmap.h`): kind (0 tiled, 1 im2col),
data type, rank, interleave, swizzle, L2 promotion and fill as 32-bit words from byte 0; the
address at 32; five 64-bit dimensions at 40; four 64-bit strides at 80; five 32-bit box
dimensions at 112 and element strides at 132; for im2col, three signed 32-bit lower and upper
corners at 152 and 164, channels per pixel at 176 and pixels per column at 180. -/

def leNat (b : ByteArray) (off n : Nat) : Nat :=
  (List.range n).foldl (fun v j => v ||| ((b.get! (off + j)).toNat <<< (8 * j))) 0

def leInt32 (b : ByteArray) (off : Nat) : Int :=
  let v := leNat b off 4
  if v ≥ 2 ^ 31 then (v : Int) - 2 ^ 32 else v

/-- The enum value a driver number names, or why it names none. -/
def enumOf {α : Type} (all : List α) (what : String) (v : Nat) : Except String α :=
  match NV.Async.TensorMap.ofIndex? all v with
  | some x => pure x
  | none => throw s!"tensor map: {what} {v} is not one the driver defines"

open NV.Async in
/-- The map the packed arguments describe, or why the driver refuses them. -/
def tensorMapOf (b : ByteArray) : Except String TensorMap := do
  if b.size < 184 then throw "tensor map arguments: too short"
  let w (i : Nat) := leNat b (4 * i) 4
  let rank := w 2
  let im2col : Option Im2col :=
    if w 0 == 1 then
      some { lower := #v[leInt32 b 152, leInt32 b 156, leInt32 b 160],
             upper := #v[leInt32 b 164, leInt32 b 168, leInt32 b 172],
             channelsPerPixel := leNat b 176 4, pixelsPerColumn := leNat b 180 4 }
    else none
  let m : TensorMap :=
    { dtype := ← enumOf TmDType.all "data type" (w 1), rank, globalAddress := (leNat b 32 8).toUInt64
      globalDim := #v[leNat b 40 8, leNat b 48 8, leNat b 56 8, leNat b 64 8, leNat b 72 8]
      globalStrides := #v[leNat b 80 8, leNat b 88 8, leNat b 96 8, leNat b 104 8]
      boxDim := #v[leNat b 112 4, leNat b 116 4, leNat b 120 4, leNat b 124 4, leNat b 128 4]
      elementStrides := #v[leNat b 132 4, leNat b 136 4, leNat b 140 4, leNat b 144 4, leNat b 148 4]
      interleave := ← enumOf Interleave.all "interleave" (w 3), swizzle := ← enumOf Swizzle.all "swizzle" (w 4)
      l2Promotion := ← enumOf L2Promotion.all "L2 promotion" (w 5)
      oobFill := ← enumOf OobFill.all "out-of-bounds fill" (w 6), im2col }
  if let some e := m.invalid? then throw e
  return m

/-- The descriptor for the packed arguments, and an error (then the descriptor is empty). -/
@[export nvgpu_tensor_map]
def tensorMap (args : ByteArray) : ByteArray × String :=
  match tensorMapOf args with
  | .ok m => (m.encode, "")
  | .error e => (.empty, e)

/-- `cuTensorMapReplaceAddress`: the descriptor with its global address replaced (empty if the
128 bytes are not a descriptor). -/
@[export nvgpu_tensor_map_address]
def tensorMapAddress (map : ByteArray) (addr : UInt64) : ByteArray :=
  match NV.Async.TensorMap.decode map with
  | some m => ({ m with globalAddress := addr }).encode
  | none => .empty

end NV.Device
