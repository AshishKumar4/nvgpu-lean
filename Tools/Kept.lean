import NV.Core.Engine
import NV.Arch.Parts
import Lean.Data.Json

/-!
# `lake exe kept PART DIR [CYCLES]`

A launch the accelerated mode kept (`DIR`: its `kernel.jsonl`, `const0.bin`, `global.bin` and `meta.txt`, as
`NV.Launch.exportLaunch` writes them and a failed launch's directory keeps them) run again in the simulator's
functional mode on `PART`, stopped at `CYCLES` (100000 unless given), every issued instruction traced to
standard error under `NVGPU_LEAN_ISSUE_TRACE`: where a launch that never finishes loops. Prints how the run ended
and writes the global memory after it to `DIR/global.after.bin`, beside `global.bin`, to check what it wrote. Functional only: `kernel.jsonl` carries no control words, which a timed run's
scoreboards need.
-/

open Lean NV NV.SASS NV.Core

def regOf (j : Json) : Except String Reg := do
  let f ← j.getObjValAs? String "f"
  let file : RegFile ← match f with
    | "r" => pure .r | "ur" => pure .ur | "p" => pure .p | "up" => pure .up | "b" => pure .b
    | x => throw s!"register file {x}"
  return ⟨file, ← j.getObjValAs? Nat "i"⟩

def optReg (j : Json) (k : String) : Except String (Option Reg) :=
  match j.getObjVal? k with
  | .ok .null | .error _ => pure none
  | .ok r => some <$> regOf r

def strs (j : Json) (k : String) : Except String (Array String) := do
  (← (← j.getObjVal? k).getArr?).mapM (·.getStr?)

partial def operandOf (j : Json) : Except String Operand := do
  match ← j.getObjValAs? String "k" with
  | "reg" =>
    return .reg (← regOf (← j.getObjVal? "r"))
      { neg := ← j.getObjValAs? Bool "neg", abs := ← j.getObjValAs? Bool "abs", not := ← j.getObjValAs? Bool "not", reuse := false,
        suffix := ← strs j "sfx" }
  | "imm" => return .imm (← j.getObjValAs? Nat "v").toUInt64
  | "c" => return .cbank (← j.getObjValAs? Nat "bank") (← optReg j "base") (← j.getObjValAs? Int "off")
  | "mem" =>
    return .mem (← optReg j "base") (← j.getObjValAs? Bool "wide") (← optReg j "ureg") (← optReg j "desc")
      (← j.getObjValAs? Int "off")
  | "neg" => return .neg (← operandOf (← j.getObjVal? "o"))
  | "not" => return .not (← operandOf (← j.getObjVal? "o"))
  | "scaled" => return .scaled (← operandOf (← j.getObjVal? "m")) (← j.getObjValAs? Nat "scale")
  | "gdesc" => return .gdesc (← regOf (← j.getObjVal? "r")) (← strs j "mods")
  | "udesc" => return .udesc (← j.getObjValAs? String "kind") (← regOf (← j.getObjVal? "r")) (← j.getObjValAs? Int "off")
  | "target" => return .target (← j.getObjValAs? Nat "pc")
  | "name" => return .name (← j.getObjValAs? String "s")
  | k => throw s!"operand kind {k}"

def instrOf (j : Json) : Except String Instr := do
  let guard ← match j.getObjVal? "guard" with
    | .ok .null | .error _ => pure none
    | .ok g => pure (some (← regOf (← g.getObjVal? "r"), ← g.getObjValAs? Bool "not"))
  return { pc := ← j.getObjValAs? Nat "pc", guard, opcode := ← j.getObjValAs? String "op", mods := ← strs j "mods",
           operands := ← (← (← j.getObjVal? "ops").getArr?).mapM operandOf,
           ctrl := { stall := 1, yield := false, wbar := none, rbar := none, wait := 0, reuse := 0 } }

def kernelOf (lines : List String) : Except String Kernel := do
  let head :: rest := lines.filter (!·.isEmpty) | throw "an empty kernel.jsonl"
  let h ← Json.parse head
  let banks ← match h.getObjVal? "banks" with
    | .ok (.obj kvs) => kvs.toArray.mapM fun (k, v) => do
        pure (k.toNat!, ← (← v.getArr?).mapM fun w => do pure (← w.getNat?).toUInt32)
    | _ => pure #[]
  let cl ← (← h.getObjVal? "cluster").getArr?
  let n (i : Nat) : Except String Nat := (cl[i]?.getD (Json.num 1)).getNat?
  return { name := ← h.getObjValAs? String "kernel", sm := ← h.getObjValAs? Nat "sm", regs := ← h.getObjValAs? Nat "regs",
           sharedBytes := ← h.getObjValAs? Nat "sharedBytes", sharedReserved := ← h.getObjValAs? Nat "sharedReserved",
           localBytes := ← h.getObjValAs? Nat "localBytes", paramBase := ← h.getObjValAs? Nat "paramBase",
           paramBytes := ← h.getObjValAs? Nat "paramBytes", cluster := some (← n 0, ← n 1, ← n 2),
           codeOffset := (h.getObjValAs? Nat "codeOffset").toOption.getD 0, banks,
           code := ← rest.toArray.mapM fun l => do instrOf (← Json.parse l) }

def metaOf (text : String) : Std.HashMap String (List Nat) :=
  text.splitOn "\n" |>.foldl (fun m l => match l.splitOn " " with
    | k :: vs => m.insert k (vs.filterMap String.toNat?)
    | [] => m) {}

def main (args : List String) : IO UInt32 := do
  let part :: dir :: rest := args | IO.eprintln "usage: kept PART DIR [CYCLES]"; return 2
  let some (_, p) := NV.Arch.parts.find? (·.1 == part) | IO.eprintln s!"no part {part}"; return 2
  let cycles := (rest.head?.bind String.toNat?).getD 100000
  let k ← IO.ofExcept (kernelOf ((← IO.FS.readFile s!"{dir}/kernel.jsonl").splitOn "\n"))
  let m := metaOf (← IO.FS.readFile s!"{dir}/meta.txt")
  let three (key : String) : Nat × Nat × Nat := match m.getD key [] with
    | [x, y, z] => (x, y, z) | _ => (1, 1, 1)
  let c0 ← IO.FS.readBinFile s!"{dir}/const0.bin"
  let params := c0.extract k.paramBase (k.paramBase + k.paramBytes)
  let base := ((m.getD "globalBase" []).headD 0).toUInt64
  let g ← IO.FS.readBinFile s!"{dir}/global.bin"
  let global := (Store.empty base g.size).writeBytes 0 g
  -- `shared`: the CTA's whole window, the reserved bytes and the kernel's static ones included.
  let dyn := ((m.getD "shared" []).headD 0) - ((m.getD "reserved" []).headD 0) - k.sharedBytes
  let l : Launch := { kernel := k, grid := three "grid", block := three "block", cluster := three "cluster", params,
                      global, dynShared := dyn, functional := true, trace := (← IO.getEnv "NVGPU_LEAN_ISSUE_TRACE").isSome, untilCycle := some cycles, workers := 1 }
  match run p l with
  | .error e => IO.println s!"failed: {e}"; return 1
  | .ok r =>
    IO.println s!"ended at cycle {r.counters.cycles} (limit {cycles})"
    -- The global memory after it, as `global.bin` held it before: what the launch wrote, to check.
    IO.FS.writeBinFile s!"{dir}/global.after.bin" (ByteArray.mk ((List.range g.size).map fun i => (r.global.read (base + i.toUInt64) 1)[0]!.toUInt8).toArray)
    return 0
