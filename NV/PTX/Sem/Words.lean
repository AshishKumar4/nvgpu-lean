import NV.PTX.Sem.Step
import NV.Formal.KernelRfl

/-!
# Words through the PTX semantics' byte packing

The PTX semantics moves values between registers and memory a byte at a time (`fromWords`,
`packWords`, `Float.lane`, `Float.pack`, `mask`), the general form for every element size. For a
32-bit element the packing is the identity, which these lemmas state: a word loaded into a `.b32`
register reads back as its value (`fromWords_four`, `lane_b32`), and an `.f32` result stored from
one is its word (`packWords_four_one`, `store_f32`). Each is proved bit by bit (`Nat.testBit`): the
kernel unrolls the loops on a symbolic word (`kernel_rfl`), and `simp` decides each bit.
-/

namespace NV.PTX.Sem

theorem testBit_mod_two_pow_32 (n j : Nat) :
    (n % 4294967296).testBit j = (decide (j < 32) && n.testBit j) :=
  Nat.testBit_mod_two_pow n 32 j

theorem testBit_mod_two_pow_64 (n j : Nat) :
    (n % 18446744073709551616).testBit j = (decide (j < 64) && n.testBit j) :=
  Nat.testBit_mod_two_pow n 64 j

theorem testBit_255 (j : Nat) : Nat.testBit 255 j = decide (j < 8) := Nat.testBit_two_pow_sub_one 8 j

theorem testBit_high {x : UInt32} {j : Nat} (hj : 32 ≤ j) : x.toNat.testBit j = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le x.toNat_lt (Nat.pow_le_pow_right (by decide) hj))

/-- `fromWords ws 4 0` with its loop unrolled, on word `x`. -/
def bytesLE (x : UInt32) : UInt64 :=
  ((((0 : UInt64) ||| ((x >>> 0) &&& 0xFF).toUInt64 <<< 0) ||| ((x >>> 8) &&& 0xFF).toUInt64 <<< 8)
    ||| ((x >>> 16) &&& 0xFF).toUInt64 <<< 16) ||| ((x >>> 24) &&& 0xFF).toUInt64 <<< 24

/-- `packWords 4 #[v]`'s word with its loop unrolled. -/
def packLE (v : UInt64) : UInt32 :=
  ((((0 : UInt32) ||| ((v >>> 0) &&& 0xFF).toUInt32 <<< 0) ||| ((v >>> 8) &&& 0xFF).toUInt32 <<< 8)
    ||| ((v >>> 16) &&& 0xFF).toUInt32 <<< 16) ||| ((v >>> 24) &&& 0xFF).toUInt32 <<< 24

kernel_rfl fromWords_four_unrolled : ∀ ws : Array UInt32, fromWords ws 4 0 = bytesLE (ws[0]?.getD 0)
kernel_rfl packWords_four_unrolled : ∀ v : UInt64, packWords 4 #[v] = #[packLE v]

theorem bytesLE_eq (x : UInt32) : bytesLE x = x.toUInt64 := by
  apply UInt64.toNat_inj.mp
  apply Nat.eq_of_testBit_eq; intro i
  rcases Nat.lt_or_ge i 64 with hi | hi
  · iterate 64 (rcases i with _ | i; · simp (config := { decide := true }) [bytesLE, testBit_high,
      testBit_mod_two_pow_32, testBit_mod_two_pow_64, testBit_255])
    omega
  · simp [bytesLE, testBit_mod_two_pow_32, testBit_mod_two_pow_64, testBit_255, Nat.not_lt.mpr hi,
      testBit_high (show 32 ≤ i by omega)]

theorem packLE_eq (v : UInt64) : packLE v = v.toUInt32 := by
  apply UInt32.toNat_inj.mp
  apply Nat.eq_of_testBit_eq; intro i
  rcases Nat.lt_or_ge i 32 with hi | hi
  · iterate 32 (rcases i with _ | i; · simp (config := { decide := true }) [packLE,
      testBit_mod_two_pow_32, testBit_mod_two_pow_64, testBit_255])
    omega
  · simp [packLE, testBit_mod_two_pow_32, testBit_mod_two_pow_64, testBit_255, Nat.not_lt.mpr hi]

/-- **A 4-byte element of response words is its word.** -/
theorem fromWords_four (ws : Array UInt32) : fromWords ws 4 0 = (ws[0]?.getD 0).toUInt64 := by
  rw [fromWords_four_unrolled, bytesLE_eq]

/-- **One 4-byte element packs into its word.** -/
theorem packWords_four_one (v : UInt64) : packWords 4 #[v] = #[v.toUInt32] := by
  rw [packWords_four_unrolled, packLE_eq]

/-- **A word in a `.b32` register reads back as an `.f32` lane of its value.** -/
theorem lane_b32 (x : UInt32) : Float.lane 32 0 (mask 32 (extendTo .b32 .b32 x.toUInt64)) = x.toNat := by
  have h32 : Ty.bits .b32 = 32 := rfl
  apply Nat.eq_of_testBit_eq; intro i
  rcases Nat.lt_or_ge i 64 with hi | hi
  · iterate 64 (rcases i with _ | i; · simp (config := { decide := true }) [Float.lane, mask, extendTo,
      h32, testBit_high, testBit_mod_two_pow_32, testBit_mod_two_pow_64, testBit_255])
    omega
  · simp [Float.lane, mask, extendTo, h32, testBit_mod_two_pow_32, testBit_mod_two_pow_64, testBit_255,
      Nat.not_lt.mpr hi, testBit_high (show 32 ≤ i by omega)]

/-- **An `.f32` result written to a `.b32` register stores as its word.** -/
theorem store_f32 (n : Nat) : (mask 32 (extendTo .f32 .b32 (Float.pack 32 [n]))).toUInt32 = n.toUInt32 := by
  have h32 : Ty.bits .b32 = 32 := rfl
  have hf : Ty.bits .f32 = 32 := rfl
  apply UInt32.toNat_inj.mp
  apply Nat.eq_of_testBit_eq; intro i
  rcases Nat.lt_or_ge i 32 with hi | hi
  · iterate 32 (rcases i with _ | i; · simp (config := { decide := true }) [mask, extendTo, h32, hf,
      Float.pack, List.zipIdx, testBit_mod_two_pow_32, testBit_mod_two_pow_64, testBit_255])
    omega
  · simp [mask, extendTo, h32, hf, Float.pack, List.zipIdx, testBit_mod_two_pow_32,
      testBit_mod_two_pow_64, testBit_255, Nat.not_lt.mpr hi]

end NV.PTX.Sem
