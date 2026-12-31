import NV.Num.Arith

/-!
# Addition commutes outside binary64

`add_comm`: for every format but binary64, `add f r ftz a b = add f r ftz b a`, NaN operands
included, since those formats return the canonical NaN whatever the operands (`Format.nanOf`). A
compiler may so swap an `add`'s operands (ptxas's `FADD R9, R2, R5` for PTX's `add.f32 d, a, b`
with `a` loaded into R5): the result is the same on every input. Binary64 carries the first NaN
operand's payload, so its addition does not commute on two NaNs.
-/

namespace NV.Num

theorem addExact_comm (r : Rounding) (n1 : Bool) (m1 : Nat) (e1 : Int) (n2 : Bool) (m2 : Nat) (e2 : Int) :
    addExact r n1 m1 e1 n2 m2 e2 = addExact r n2 m2 e2 n1 m1 e1 := by
  unfold addExact
  rw [Int.min_comm e2 e1]
  cases n1 <;> cases n2 <;> simp [Int.add_comm]

theorem nanOf_comm {f : Format} (hf : f ≠ .f64) (a b : Nat) : f.nanOf [a, b] = f.nanOf [b, a] := by
  simp [Format.nanOf, hf]

theorem add_comm {f : Format} (hf : f ≠ .f64) (r : Rounding) (ftz : Bool) (a b : Nat) :
    add f r ftz a b = add f r ftz b a := by
  unfold add
  cases f.decodeIn ftz a <;> cases f.decodeIn ftz b <;> simp [nanOf_comm hf, addExact_comm, Bool.beq_comm]
  all_goals split <;> simp_all

end NV.Num
