import NV.SASS.Rule
import Lean.Data.Json

/-! `lake exe lift-rules`: the rule table (`NV.SASS.Rule`) as the lifter's C, `tools/lift/rules.json`. -/

open Lean NV.SASS.Rule

def guardJson (g : Guard) : Json :=
  let o (k : String) (fs : List (String × Json)) : Json := Json.mkObj (("g", toJson k) :: fs)
  match g with
  | .preds f c => o "preds" [("from", toJson f), ("count", toJson c)]
  | .isPred n y => o "isPred" [("n", toJson n), ("yes", toJson y)]
  | .neg n y => o "neg" [("n", toJson n), ("yes", toJson y)]
  | .inv n y => o "inv" [("n", toJson n), ("yes", toJson y)]
  | .isReg n y => o "isReg" [("n", toJson n), ("yes", toJson y)]
  | .pt n neg => o "pt" [("n", toJson n), ("negated", toJson neg)]
  | .imm n v => o "imm" [("n", toJson n), ("v", toJson v)]
  | .operands n => o "operands" [("n", toJson n)]
  | .modAny ns => o "modAny" [("names", toJson ns)]
  | .mod0In ns => o "mod0In" [("names", toJson ns)]
  | .modAt k n => o "modAt" [("k", toJson k), ("name", toJson n)]
  | .noMods => o "noMods" []
  | .modsIn ns seq => o "modsIn" [("names", toJson ns), ("seq", toJson seq)]

def caseJson (c : Case) : Json := Id.run do
  let mut ws : Array Nat := #[]
  let mut lets : Array Json := #[]
  for e in c.lets do
    let w := e.widthIn ws
    lets := lets.push (Json.mkObj [("t", toJson (cType w)), ("e", toJson (e.toC ws))])
    ws := ws.push w
  let out (k : String) (d : Nat) (e : Ex) : Json :=
    Json.mkObj [("k", toJson k), ("o", toJson d), ("e", toJson (e.toC ws))]
  let outs := c.outs.map fun
    | .r d e => out "r" d e
    | .r64 d e => out "r64" d e
    | .p d e => out "p" d e
    | .preds m b => Json.mkObj [("k", toJson "preds"), ("m", toJson (m.toC ws)), ("e", toJson (b.toC ws))]
  return Json.mkObj [("need", toJson c.need), ("forbid", toJson c.forbid),
    ("guards", Json.arr (c.guards.map guardJson).toArray), ("lets", Json.arr lets), ("outs", Json.arr outs.toArray)]

def main : IO Unit :=
  IO.println <| (Json.arr <| rules.toArray.map fun r =>
    Json.mkObj [("op", toJson r.op), ("uniform", toJson r.uniform),
      ("cases", Json.arr (r.cases.map caseJson).toArray)]).pretty 120
