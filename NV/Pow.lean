/-!
# Powers of two in compiled code

The runtime computes `b ^ n` (`Nat.pow`, `lean_nat_pow`) in GMP for any `n` the compiler does not know,
however small the result: an allocation, a reallocation and a free each time. The simulator takes
`x % 2 ^ w` and `(2 ^ w - 1) <<< i` on every lane of every field it reads, and a binary32 rounding did
it on every operation (malloc, realloc and free were a sixth of a short convolution's run). Compiled
code takes `Nat.pow` as `powFast`, which shifts for a power of two that fits a machine word; the two
are equal (`pow_eq_powFast`), so nothing a proof says about `^` changes.
-/

namespace NV

/-- `b ^ n`, shifting for `b = 2` below `2^63`. -/
def powFast (b n : Nat) : Nat := if b = 2 ∧ n < 63 then 1 <<< n else Nat.pow b n

@[csimp] theorem pow_eq_powFast : @Nat.pow = @powFast := by
  funext b n
  unfold powFast
  split
  · next h =>
    obtain ⟨rfl, -⟩ := h
    rw [Nat.shiftLeft_eq, Nat.one_mul]
    rfl
  · rfl

end NV
