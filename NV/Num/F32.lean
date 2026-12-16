import NV.Num.Arith

/-!
# Binary32 arithmetic on machine words

`add`, `mul` and `fma` of `NV.Num` (`Arith`) for binary32, specialised: operands decoded with
bit operations, exact intermediate values as small naturals (products of 24-bit significands;
sums aligned in a 62-bit frame, a smaller operand's lost bits kept as one sticky bit that rounds
identically), and one rounding written out for binary32. The SASS fast path uses these
(`NV.SASS.Fast`); `NV.Num`'s general definitions stay the specification, and
`lake exe num-tests` checks the two agree on every edge-value combination and on random operands
of every class, under every rounding mode with and without `.ftz`.
-/

namespace NV.Num.F32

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

/-- The sum of two finite values (`NV.Num.addExact`) in a frame of 62 bits: the operand whose leading
bit is higher has it at bit 61 (a binary32 significand or a product of two, at most 48 bits, so its
low 14 bits are clear), and the other is aligned to it, the bits it loses below bit 0 kept as one
sticky bit at bit 0. Only an operand at least 2^14 times smaller loses bits, so the sum's leading
bit stays at bit 60 or above and its rounding point at bit 37 or above, far above the sticky bit,
which then rounds exactly as the bits it stands for (and makes no exact zero, bit 0 of the other
being clear). Every value stays a small natural number, below 2^63. -/
@[inline] def addExact (r : Rounding) (n1 : Bool) (m1 : Nat) (e1 : Int) (n2 : Bool) (m2 : Nat) (e2 : Int)
    (k : Bool → Nat → Int → UInt32) : UInt32 :=
  -- The sum is handed to `k`, not returned: inlined into its callers with `k` their rounding, it
  -- builds no tuple.
  if m2 == 0 then (if m1 == 0 then k (if n1 == n2 then n1 else r == .rm) 0 e1 else k n1 m1 e1) else
  if m1 == 0 then k n2 m2 e2 else
  let t1 : Int := e1 + (log2 m1 : Int)
  let t2 : Int := e2 + (log2 m2 : Int)
  if t1 ≥ t2 then addOrdered r k n1 m1 e1 t1 n2 m2 e2 else addOrdered r k n2 m2 e2 t2 n1 m1 e1

/-! The operations read their operands' fields with bit tests on the word, so no decoded value is
built an operand: a finite one is `(-1)^sign · sig · 2^ex`, zero when `sig = 0`. -/

@[inline] def isNaN (x : UInt32) : Bool := (x &&& 0x7fffffff) > 0x7f800000
@[inline] def isInf (x : UInt32) : Bool := (x &&& 0x7fffffff) == 0x7f800000
@[inline] def sign (x : UInt32) : Bool := x >>> 31 == 1

/-- A finite operand's significand (0 for a zero, and for a subnormal under `.ftz`). -/
@[inline] def sig (ftz : Bool) (x : UInt32) : Nat :=
  let ef := (x >>> 23) &&& 0xff
  let fr := x &&& 0x7fffff
  if ef == 0 then (if ftz then 0 else fr.toNat) else (fr ||| 0x800000).toNat

/-- A finite operand's exponent (0 for a zero, flushed or not). -/
@[inline] def ex (ftz : Bool) (x : UInt32) : Int :=
  let ef := (x >>> 23) &&& 0xff
  if ef == 0 then (if ftz || x &&& 0x7fffff == 0 then 0 else -149) else (ef.toNat : Int) - 150

def add (r : Rounding) (ftz : Bool) (a b : UInt32) : UInt32 :=
  if isNaN a || isNaN b then nan
  else if isInf a then (if isInf b && sign a != sign b then nan else inf (sign a))
  else if isInf b then inf (sign b)
  else addExact r (sign a) (sig ftz a) (ex ftz a) (sign b) (sig ftz b) (ex ftz b) fun n m e => round r ftz n m e false

def mul (r : Rounding) (ftz : Bool) (a b : UInt32) : UInt32 :=
  if isNaN a || isNaN b then nan
  else if isInf a || isInf b then
    -- Infinity times zero is NaN; otherwise infinite.
    if (isInf a && !isInf b && sig ftz b == 0) || (isInf b && !isInf a && sig ftz a == 0) then nan
    else inf (sign a != sign b)
  else round r ftz (sign a != sign b) (sig ftz a * sig ftz b) (ex ftz a + ex ftz b) false

def fma (r : Rounding) (ftz : Bool) (a b c : UInt32) : UInt32 :=
  if isNaN a || isNaN b || isNaN c then nan else
  let pn := sign a != sign b
  if isInf a || isInf b then
    if (isInf a && !isInf b && sig ftz b == 0) || (isInf b && !isInf a && sig ftz a == 0) then nan
    else if isInf c then (if pn == sign c then inf pn else nan) else inf pn
  else if isInf c then inf (sign c)
  else addExact r pn (sig ftz a * sig ftz b) (ex ftz a + ex ftz b) (sign c) (sig ftz c) (ex ftz c)
    fun n m e => round r ftz n m e false

/-- `NV.Num.cmp .f32` on the words: magnitudes (a subnormal's 0 under `.ftz`) keyed in order around
`2^31`, the key `orderKey`'s plus `2^31`, so `-0` and `+0` meet. -/
def cmp (op : CmpOp) (ftz : Bool) (a b : UInt32) : Bool :=
  let mag (x : UInt32) : UInt32 := let m := x &&& 0x7fffffff; if ftz && m < 0x800000 then 0 else m
  let key (x m : UInt32) : UInt32 := if x >>> 31 == 1 then 0x80000000 - m else 0x80000000 + m
  let (ma, mb) := (mag a, mag b)
  let un := ma > 0x7f800000 || mb > 0x7f800000
  let (x, y) := (key a ma, key b mb)
  match op with
  | .eq => !un && x == y
  | .ne => !un && x != y
  | .lt => !un && x < y
  | .le => !un && x ≤ y
  | .gt => !un && x > y
  | .ge => !un && x ≥ y
  | .equ => un || x == y
  | .neu => un || x != y
  | .ltu => un || x < y
  | .leu => un || x ≤ y
  | .gtu => un || x > y
  | .geu => un || x ≥ y
  | .num => !un
  | .nan => un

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
