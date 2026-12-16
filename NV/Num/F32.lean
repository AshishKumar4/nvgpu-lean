import NV.Num.Arith

/-!
# Binary32 arithmetic on machine words

`add`, `mul` and `fma` of `NV.Num` (`Arith`) for binary32, specialised: operands decoded with
bit operations, exact intermediate values as small naturals (products of 24-bit significands;
sums aligned within 64 bits, the far smaller operand of a sum kept as a sticky stand-in that
rounds identically), and one rounding written out for binary32. The SASS fast path uses these
(`NV.SASS.Fast`); `NV.Num`'s general definitions stay the specification, and
`lake exe num-tests` checks the two agree on every edge-value combination and on random operands
of every class, under every rounding mode with and without `.ftz`.
-/

namespace NV.Num.F32

/-- A decoded binary32: `(-1)^neg · m · 2^e` when finite (`m < 2^24`; zero when `m = 0`). -/
inductive V where
  | nan
  | inf (neg : Bool)
  | fin (neg : Bool) (m : Nat) (e : Int)

@[inline] def decode (ftz : Bool) (x : UInt32) : V :=
  let neg := x >>> 31 == 1
  let ef := (x >>> 23) &&& 0xff
  let fr := x &&& 0x7fffff
  if ef == 0xff then (if fr == 0 then .inf neg else .nan)
  else if ef == 0 then (if ftz || fr == 0 then .fin neg 0 0 else .fin neg fr.toNat (-149 : Int))
  else .fin neg (fr ||| 0x800000).toNat ((ef.toNat : Int) - 150)

def nan : UInt32 := 0x7fffffff

@[inline] def inf (neg : Bool) : UInt32 := if neg then 0xff800000 else 0x7f800000

@[inline] def zero (neg : Bool) : UInt32 := if neg then 0x80000000 else 0

/-- `Nat.log2` of a natural below `2^64`, on the machine word (`Nat.log2` is the runtime's general
routine, a sixtieth of a convolution's run). -/
@[inline] def log2 (m : Nat) : Nat := m.toUInt64.log2.toNat

/-- `round`'s last step: the 24-bit significand `hi` (or below `2^23`, subnormal) at exponent `q`,
packed. -/
@[inline] def pack (r : Rounding) (ftz neg : Bool) (hi : Nat) (q : Int) : UInt32 :=
  if hi == 0 then zero neg else
  let ef : Nat := if hi < 0x800000 then 0 else (q + 150).toNat
  let frac := hi % 0x800000
  let s : UInt32 := if neg then 0x80000000 else 0
  if ef ≥ 255 then (if r.away neg then inf neg else s ||| 0x7f7fffff)
  else if ftz && ef == 0 then s
  else s ||| (ef.toUInt32 <<< 23) ||| frac.toUInt32

/-- `Format.round .f32 r .ieee neg m e sticky`, then the `.ftz` flush of a subnormal result. No tuple
is built on the way (each would be an allocation an operation). -/
def round (r : Rounding) (ftz : Bool) (neg : Bool) (m : Nat) (e : Int) (sticky : Bool) : UInt32 :=
  if m == 0 then zero neg else
  let q : Int := Max.max (e + (log2 m : Int) - 23) (-149)
  if q ≤ e then pack r ftz neg (m <<< (e - q).toNat) q else
  let k := (q - e).toNat
  -- `m` below `2^62` (`addExact`'s, a product's): a shift of 62 or more leaves nothing, and the
  -- remainder `m` is below half of `2^k`, as `1` is of `2^62`, so `up` decides alike with those
  -- (and `2^k` stays a small number).
  let small := k < 62
  let t := if small then m >>> k else 0
  let rem := if small then m % pow2 k else if m == 0 then 0 else 1
  let t := if r.up neg (t % 2 == 1) rem (if small then k else 62) sticky then t + 1 else t
  if t == 0x1000000 then pack r ftz neg 0x800000 (q + 1) else pack r ftz neg t q

/-- The sum of two finite values (`NV.Num.addExact`) in a frame of 62 bits: the operand whose leading
bit is higher has it at bit 61 (a binary32 significand or a product of two, at most 48 bits, so its
low 14 bits are clear), and the other is aligned to it, the bits it loses below bit 0 kept as one
sticky bit at bit 0. Only an operand at least 2^14 times smaller loses bits, so the sum's leading
bit stays at bit 60 or above and its rounding point at bit 37 or above, far above the sticky bit,
which then rounds exactly as the bits it stands for (and makes no exact zero, bit 0 of the other
being clear). Every value stays a small natural number, below 2^63. -/
/-- `addExact` with the operand whose leading bit (`t1`) is higher first. -/
@[inline] def addOrdered (r : Rounding) (k : Bool → Nat → Int → UInt32) (n1 : Bool) (m1 : Nat) (e1 t1 : Int)
    (n2 : Bool) (m2 : Nat) (e2 : Int) : UInt32 :=
  let base := t1 - 61
  let a := m1 <<< (e1 - base).toNat
  let o := e2 - base
  let b := if o ≥ 0 then m2 <<< o.toNat else
    let s := (-o).toNat
    if s ≥ 62 then 1 else (m2 >>> s) ||| (if m2 % pow2 s != 0 then 1 else 0)
  if n1 == n2 then k n1 (a + b) base
  else if a > b then k n1 (a - b) base
  else if b > a then k n2 (b - a) base
  else k (r == .rm) 0 base

@[inline] def addExact (r : Rounding) (n1 : Bool) (m1 : Nat) (e1 : Int) (n2 : Bool) (m2 : Nat) (e2 : Int)
    (k : Bool → Nat → Int → UInt32) : UInt32 :=
  -- The sum is handed to `k`, not returned: inlined into its callers with `k` their rounding, it
  -- builds no tuple.
  if m2 == 0 then (if m1 == 0 then k (if n1 == n2 then n1 else r == .rm) 0 e1 else k n1 m1 e1) else
  if m1 == 0 then k n2 m2 e2 else
  let t1 : Int := e1 + (log2 m1 : Int)
  let t2 : Int := e2 + (log2 m2 : Int)
  if t1 ≥ t2 then addOrdered r k n1 m1 e1 t1 n2 m2 e2 else addOrdered r k n2 m2 e2 t2 n1 m1 e1

def add (r : Rounding) (ftz : Bool) (a b : UInt32) : UInt32 :=
  match decode ftz a, decode ftz b with
  | .nan, _ | _, .nan => nan
  | .inf n1, .inf n2 => if n1 == n2 then inf n1 else nan
  | .inf n, .fin .. | .fin .., .inf n => inf n
  | .fin n1 m1 e1, .fin n2 m2 e2 =>
    addExact r n1 m1 e1 n2 m2 e2 fun n m e => round r ftz n m e false

def mul (r : Rounding) (ftz : Bool) (a b : UInt32) : UInt32 :=
  match decode ftz a, decode ftz b with
  | .nan, _ | _, .nan => nan
  | .inf n1, .inf n2 => inf (n1 != n2)
  | .inf n1, .fin n2 m _ | .fin n2 m _, .inf n1 => if m == 0 then nan else inf (n1 != n2)
  | .fin n1 m1 e1, .fin n2 m2 e2 => round r ftz (n1 != n2) (m1 * m2) (e1 + e2) false

def fma (r : Rounding) (ftz : Bool) (a b c : UInt32) : UInt32 :=
  let addInf (n : Bool) : V → UInt32
    | .inf n3 => if n == n3 then inf n else nan
    | _ => inf n
  match decode ftz a, decode ftz b, decode ftz c with
  | .nan, _, _ | _, .nan, _ | _, _, .nan => nan
  | .inf n1, .inf n2, c' => addInf (n1 != n2) c'
  | .inf n1, .fin n2 m _, c' | .fin n2 m _, .inf n1, c' =>
    if m == 0 then nan else addInf (n1 != n2) c'
  | .fin _ _ _, .fin _ _ _, .inf n => inf n
  | .fin n1 m1 e1, .fin n2 m2 e2, .fin n3 m3 e3 =>
    addExact r (n1 != n2) (m1 * m2) (e1 + e2) n3 m3 e3 fun n m e => round r ftz n m e false

/-- `NV.Num.minMax` for binary32 without `.xorsign.abs`: a NaN operand loses unless `nanProp`; two
NaNs give the canonical NaN; `-0 < +0`. -/
def minMax (isMax ftz nanProp : Bool) (a b : UInt32) : UInt32 :=
  let flush (x : UInt32) : UInt32 :=
    if ftz && (x >>> 23) &&& 0xff == 0 && x &&& 0x7fffff != 0 then x &&& 0x80000000 else x
  let a := flush a
  let b := flush b
  let isNaN (x : UInt32) : Bool := (x >>> 23) &&& 0xff == 0xff && x &&& 0x7fffff != 0
  if nanProp && (isNaN a || isNaN b) then nan else
  if isNaN a && isNaN b then nan else
  if isNaN a then b else if isNaN b then a else
  -- The magnitude negated below `-0`'s key for negatives: an order on the encodings.
  let key (x : UInt32) : Int :=
    let m : Int := (x &&& 0x7fffffff).toNat
    if x >>> 31 == 1 then -m - 1 else m
  if (key a < key b) != isMax then a else b

end NV.Num.F32
