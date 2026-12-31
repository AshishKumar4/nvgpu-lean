import Lean.Data.Json
import NV.PTX.Syntax.Check

/-!
# Scalar instruction spellings' types

`ScalarTypes.project` reads one PTX instruction spelling (the opcode with its qualifiers and
types: `cvt.rn.bf16.f32`, `setp.lt.u32`) and gives its operands' and result's types as the PTX
checker types the instruction (`decode`, `Check.typesOk`, `Check.signature`), for a spelling the
checker types as a single-result scalar operation; any other spelling is unsupported, with the
reason. The checker is the one owner of these rules: nothing here restates them.
`lake exe ptx-ops` prints them as JSON for a file of spellings.
-/

namespace NV.PTX.ScalarTypes

open Lean

/-- A source slot's type, when it is one scalar register or immediate (a predicate's `.pred`). -/
def srcType : Slot → Option Ty
  | .src t => some t
  | .pred => some .pred
  | _ => none

/-- A destination slot's type, when it is one scalar register or predicate. -/
def dstType : Slot → Option Ty
  | .dst t => some t
  | .dpred => some .pred
  | _ => none

def basicName : Basic → String
  | .bits => "bits" | .unsigned => "unsigned" | .signed => "signed" | .float => "float"
  | .pred => "pred" | .format => "format" | .ref => "ref"

/-- A type as the checker has it: its name, width in bits (`Ty.bits`) and basic type (`Ty.basic`). -/
def typeJson (t : Ty) : Json :=
  Json.mkObj [("type", Json.str (Keyword.name t)), ("bits", toJson t.bits), ("basic", Json.str (basicName t.basic))]

/-- Spelling `s` as an instruction of `n` register operands named `r0`, `r1`, …. -/
def raw (s : String) (n : Nat) : RawInstr :=
  let parts := s.splitOn "."
  { op := parts.headD "", mods := parts.tail.toArray,
    args := (Array.range n).map fun k => .expr (.name s!"r{k}") }

/-- The spelling decoded with the operand count, two to six, for which the checker types it with
exactly that many slots, and its destination and source slots. -/
def typed (s : String) : Option (Instr × Slot × List Slot) :=
  (List.range 5).findSome? fun k =>
    match decode (raw s (k + 2)) with
    | .ok i =>
      match Check.typesOk i, Check.signature i with
      | some true, some { slots := d :: srcs, .. } =>
        if srcs.length == k + 1 then some (i, d, srcs) else none
      | _, _ => none
    | .error _ => none

def unsupported (s why : String) : Json :=
  Json.mkObj [("opcode", Json.str s), ("unsupported", Json.str why)]

/-- Spelling `s`'s operand and result types and its comparison (`setp`, `set`; null for others):
`{"opcode", "inputs", "result", "compare"}`, or `{"opcode", "unsupported"}` with the reason. -/
def project (s : String) : Json :=
  match decode (raw s 0) with
  | .error e => unsupported s e
  | .ok _ =>
    match typed s with
    | none => unsupported s "the checker types no form of it with two to six register operands"
    | some (i, d, srcs) =>
      match dstType d, srcs.mapM srcType with
      | some r, some ins =>
        Json.mkObj [("opcode", Json.str s), ("inputs", Json.arr (ins.map typeJson).toArray),
          ("result", typeJson r),
          ("compare", match i.cmp? with | some c => Json.str (Keyword.name c) | none => Json.null)]
      | none, _ => unsupported s "its first operand is not one destination register or predicate"
      | _, none => unsupported s "a source is not one scalar register (a vector, address or symbol)"

end NV.PTX.ScalarTypes
