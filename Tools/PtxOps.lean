import NV.PTX.Syntax.ScalarTypes

/-!
`lake exe ptx-ops FILE`: the operand and result types of each PTX instruction spelling in FILE
(one a line), as `NV.PTX.ScalarTypes.project` gives them, as a JSON array on standard output.
-/

open Lean NV.PTX

def main (args : List String) : IO UInt32 := do
  let [path] := args | IO.eprintln "usage: ptx-ops FILE"; return 2
  let spellings := ((← IO.FS.readFile path).splitOn "\n").map (·.toRawSubstring.trim.toString) |>.filter (· != "")
  let out := spellings.map ScalarTypes.project
  IO.println (Json.arr out.toArray).pretty
  return 0
