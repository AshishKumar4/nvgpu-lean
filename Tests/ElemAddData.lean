import NV
import Examples.ElemAddData

/-!
`lake exe elemadd-data`: `Examples.ElemAddData`, the literals the elemadd refinement proof
(`Examples.ElemAdd`) unfolds, is what nvgpu-lean decodes from `tests/formal/elemadd`: the PTX
module's program, and the kernel of the cubin's `cuobjdump` listing and ELF dump.
-/

open NV

def fail (msg : String) : IO UInt32 := do
  IO.eprintln s!"elemadd-data: {msg}"
  return 1

def main : IO UInt32 := do
  let dir := "tests/formal/elemadd/"
  let src ← IO.FS.readFile (dir ++ "loops_add_f32.ptx")
  let sass ← IO.FS.readFile (dir ++ "loops_add_f32.cuobjdump.sass")
  let elf ← IO.FS.readFile (dir ++ "loops_add_f32.cuobjdump.elf")
  let m ← match PTX.read src with
    | .ok m => pure m
    | .error e => return ← fail s!"the PTX does not parse: {e}"
  let p ← match PTX.Sem.Prog.ofModule m with
    | .ok p => pure p
    | .error e => return ← fail s!"the PTX does not prepare: {e}"
  let k ← match SASS.Read.kernels sass elf with
    | .ok ks => match ks[0]? with
      | some k => pure k
      | none => return ← fail "the listing has no kernel"
    | .error e => return ← fail s!"the listing does not read: {e}"
  let q := Formal.ElemAdd.prog
  let same := (repr p.funcs).pretty == (repr q.funcs).pretty && (repr p.vars).pretty == (repr q.vars).pretty &&
    p.sm == q.sm && p.sharedBytes == q.sharedBytes && p.globalBase == q.globalBase &&
    p.globalBytes == q.globalBytes && p.constBytes == q.constBytes && p.localBytes == q.localBytes &&
    (repr k).pretty == (repr Formal.ElemAdd.kernel).pretty
  if !same then return ← fail "Examples.ElemAddData differs from the decoded fixture"
  IO.println "elemadd-data: Examples.ElemAddData is the decoded fixture"
  return 0
