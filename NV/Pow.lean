/-!
# Shifts and powers of two in compiled code

The runtime computes `m <<< n` (`Nat.shiftLeft`, `lean_nat_shiftl`) in GMP for every `m` but zero,
however small the result: a big number built, shifted and freed each time (Lean 4.35's
`lean_nat_shiftl` constructs an `mpz` before it looks at the sizes). It computes `b ^ n` (`Nat.pow`,
`lean_nat_pow`) in GMP likewise. The simulator shifts and takes `x % 2 ^ w` on every lane of every
field it reads, and a binary32 operation shifts its operands into place: the allocations, the
reallocations and the frees were a sixth of a short convolution's run.

Compiled code takes `Nat.shiftLeft` as `shiftLeftFast`, on the machine word when the result stays
below `2^63` (a small number), and `Nat.pow` as `powFast`, a shift for a power of two that small. Each
is proved equal to the definition it replaces (`@[csimp]`), so nothing a proof says changes. A
`@[csimp]` replaces the constant only where code names it: the notations `<<<` and `^` reach
`Nat.shiftLeft` and `Nat.pow` through their instances, which are replaced too. Every module of `NV`
imports this one (its modules without other `NV` imports name it), so all their code compiles so.
-/

namespace NV

/-- `m <<< n`, on the machine word when the result is below `2^63`. -/
@[inline] def shiftLeftFast (m n : Nat) : Nat :=
  if n < 63 ∧ m >>> (63 - n) = 0 then (m.toUInt64 <<< n.toUInt64).toNat else m * 2 ^ n

theorem shiftLeft_eq_shiftLeftFast : @Nat.shiftLeft = @shiftLeftFast := by
  funext m n
  unfold shiftLeftFast
  split
  · next h =>
    obtain ⟨hn, hm⟩ := h
    rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_zero_iff_lt (Nat.two_pow_pos _)] at hm
    have hlt : m * 2 ^ n < 2 ^ 64 := by
      calc m * 2 ^ n < 2 ^ (63 - n) * 2 ^ n := Nat.mul_lt_mul_of_pos_right hm (Nat.two_pow_pos _)
        _ = 2 ^ 63 := by rw [← Nat.pow_add]; congr 1; omega
        _ < 2 ^ 64 := by decide
    have hm64 : m < 2 ^ 64 := Nat.lt_of_lt_of_le hm (Nat.pow_le_pow_right (by decide) (by omega))
    rw [UInt64.toNat_shiftLeft, UInt64.toNat_ofNat', Nat.mod_eq_of_lt hm64]
    simp only [Nat.toUInt64, UInt64.toNat_ofNat']
    have hn' : n % 2 ^ 64 % 64 = n := by omega
    rw [hn', Nat.shiftLeft_eq, Nat.mod_eq_of_lt hlt]
    exact Nat.shiftLeft_eq m n
  · exact Nat.shiftLeft_eq m n

@[csimp] theorem shiftLeft_csimp : @Nat.shiftLeft = @shiftLeftFast := shiftLeft_eq_shiftLeftFast

/-- `Nat`'s `<<<` instance on `shiftLeftFast`. -/
@[instance_reducible] def instShiftLeftFast : ShiftLeft Nat := ⟨shiftLeftFast⟩

@[csimp] theorem instShiftLeft_csimp : @Nat.instShiftLeft = @instShiftLeftFast := by
  unfold Nat.instShiftLeft instShiftLeftFast
  rw [shiftLeft_eq_shiftLeftFast]

/-- `b ^ n`, shifting for `b = 2` below `2^63`. -/
@[inline] def powFast (b n : Nat) : Nat := if b = 2 ∧ n < 63 then 1 <<< n else Nat.pow b n

theorem pow_eq_powFast : @Nat.pow = @powFast := by
  funext b n
  unfold powFast
  split
  · next h =>
    obtain ⟨rfl, -⟩ := h
    rw [Nat.shiftLeft_eq, Nat.one_mul]
    rfl
  · rfl

@[csimp] theorem pow_csimp : @Nat.pow = @powFast := pow_eq_powFast

/-- `Nat`'s `^` instance on `powFast`. -/
@[instance_reducible] def instNatPowFast : NatPow Nat := ⟨powFast⟩

@[csimp] theorem instNatPow_csimp : @instNatPowNat = @instNatPowFast := by
  unfold instNatPowNat instNatPowFast
  rw [pow_eq_powFast]

end NV
