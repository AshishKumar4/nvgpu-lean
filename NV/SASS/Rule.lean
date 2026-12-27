import NV.SASS.Exec

/-!
# Integer forms as data

The integer, logic and compare forms, and the binary32 forms exact on their words (select, minimum
and maximum, compare), as one table (`rules`): per opcode, cases chosen by the
instruction's modifiers and operand shapes, each a few results computed by expressions (`Ex`) over
the instruction's operands. The simulator evaluates them (`NV.SASS.Sem`'s `decodeInt`, and
`NV.SASS.Fast` compiled at decode); `lake exe lift-rules` prints the same cases as C for the lifter
(`tools/lift/rules.json`), so a lifted kernel computes what the simulator does from one definition.

An expression is a natural number, exact: no operation wraps unless it says so (`low`), so every
C rendering is exact in the type its value's width bounds (`Ex.width`: 32, 64 or 128 bits).
-/

namespace NV.SASS.Rule

open NV Exec

/-- An operand read for one lane. -/
inductive Src where
  /-- `Exec.src`: the operand's 32-bit value, its modifiers applied. -/
  | s (n : Nat)
  /-- `Exec.srcN`: a carry term below 2^33, `-x` as `2^32 - x`. -/
  | t (n : Nat)
  /-- `Exec.srcHi`: the high word of the operand's pair. -/
  | hi (n : Nat)
  /-- `Exec.src64`: the operand's 64-bit pair, its modifiers applied to the pair. -/
  | pair (n : Nat)
  /-- `pair`, but an immediate taken whole, as written (`MOV.64`'s and `SEL.64`'s). -/
  | wide (n : Nat)
  /-- `Exec.pred`: a predicate operand, 0 or 1. -/
  | p (n : Nat)
  /-- The lane's predicates P0–P6 as bits 0–6 (a uniform form's UP0–UP6). -/
  | pr
  /-- `Exec.srcLow` of `w` bits (8, 16, 32): the byte or half the operand selects (`.B1`–`.B3`, `.H1`) in the low bits,
  or the operand's word, nothing above cleared; of 64, the word and the next register's above it (`Exec.srcHi`). -/
  | lowW (n w : Nat)
  /-- `Float.src` with `0x80000000`: a binary32 word, its sign modifiers (`-`, `|…|`) on the sign bit. -/
  | f (n : Nat)
  /-- `Float.src` with `0x80008000` and `Float.halves`: a packed pair of 16-bit floats, high half above, its
  sign modifiers on each half and its `.H0_H0`/`.H1_H1`/`.H1` selection applied. -/
  | h2 (n : Nat)
  /-- `Float.src64`: a binary64 word (a register pair, an immediate's pattern, a constant pair), its sign modifiers
  on bit 63. -/
  | d (n : Nat)
  deriving Repr, BEq, Inhabited

/-- An expression's value: a natural number (`Ex.eval`). -/
inductive Ex where
  | src (s : Src)
  | lit (v : Nat)
  /-- 1 when the instruction has any of the modifiers, else 0 (fixed at decode). -/
  | mod (names : List String)
  /-- 1 when the instruction's first modifier is `name` (a comparison's), else 0. -/
  | mod0 (name : String)
  /-- The value of the case's `k`th binding (`Case.lets`). -/
  | var (k : Nat)
  | add (a b : Ex)
  | mul (a b : Ex)
  | and (a b : Ex)
  | or (a b : Ex)
  | xor (a b : Ex)
  /-- `a - b`, where `a ≥ b`. -/
  | sub (a b : Ex)
  /-- `a / 2^k`. -/
  | shr (a : Ex) (k : Nat)
  /-- `a / 2^b`, `b` a runtime amount below 64. -/
  | shrBy (a b : Ex)
  /-- `a % 2^k`. -/
  | low (a : Ex) (k : Nat)
  /-- `(a << b) % 2^k`: 0 once `b ≥ k`. -/
  | shlLow (a b : Ex) (k : Nat)
  /-- 1 when `a < b`, else 0. -/
  | lt (a b : Ex)
  /-- 1 when `a = b`, else 0. -/
  | eq (a b : Ex)
  /-- `a` when `c ≠ 0`, else `b`. -/
  | ite (c a b : Ex)
  /-- `Exec.lop3 a b c lut`. -/
  | lop3 (a b c lut : Ex)
  /-- `Exec.prmt a b sel`. -/
  | prmt (a b sel : Ex)
  /-- `Exec.shf` with its flags (each 0 or 1) on 32-bit words. -/
  | shf (left signed wide wrap hi lo hiw s : Ex)
  /-- The number of set bits of a 32-bit word. -/
  | popc (a : Ex)
  /-- A 32-bit word's bits reversed. -/
  | brev (a : Ex)
  /-- The index of a 32-bit word's highest set bit; 2^32 - 1 when it is 0. -/
  | msb (a : Ex)
  deriving Repr, BEq, Inhabited

/-- A result. -/
inductive Out where
  /-- Operand `dst`'s register takes the low 32 bits of `e`. -/
  | r (dst : Nat) (e : Ex)
  /-- The register pair at operand `dst` takes the low 64 bits of `e`. -/
  | r64 (dst : Nat) (e : Ex)
  /-- The predicate at operand `dst` holds when `e ≠ 0`. -/
  | p (dst : Nat) (e : Ex)
  /-- The predicates P0–P6 whose bits `mask` holds take bits 0–6 of `bits`. -/
  | preds (mask bits : Ex)
  deriving Repr, BEq, Inhabited

/-- What a case needs of the instruction beyond its modifiers: operand shapes, and modifiers by kind. -/
inductive Guard where
  /-- Exactly `count` predicate operands from operand `from_` on (`IADD3`'s carry outs). -/
  | preds (from_ count : Nat)
  /-- Operand `n` is a predicate (`yes`) or not. -/
  | isPred (n : Nat) (yes : Bool)
  /-- Operand `n` is negated (`-R`, `-c[…]`, not `~-R`) or not. -/
  | neg (n : Nat) (yes : Bool)
  /-- Operand `n` is complemented (`~R`, `~c[…]`) or not. -/
  | inv (n : Nat) (yes : Bool)
  /-- Operand `n` is a register (`yes`) or not. -/
  | isReg (n : Nat) (yes : Bool)
  /-- Operand `n` is `PT` (or with `negated`, `!PT`). -/
  | pt (n : Nat) (negated : Bool)
  /-- Operand `n` is the immediate `v`. -/
  | imm (n : Nat) (v : Nat)
  /-- The instruction has exactly `n` operands. -/
  | operands (n : Nat)
  /-- The instruction has one of the modifiers. -/
  | modAny (names : List String)
  /-- The instruction's first modifier is one of these. -/
  | mod0In (names : List String)
  /-- The instruction's modifier at position `k` is `name`. -/
  | modAt (k : Nat) (name : String)
  /-- The instruction has no modifiers. -/
  | noMods
  /-- The instruction's modifiers among `names`, in order, are `seq`. -/
  | modsIn (names seq : List String)
  deriving Repr, BEq, Inhabited

/-- One form: the modifiers it needs and those it refuses, its operand shapes, its bindings (each
may use the earlier ones) and its results. -/
structure Case where
  need : List String := []
  forbid : List String := []
  guards : List Guard := []
  lets : List Ex := []
  outs : List Out
  deriving Repr, Inhabited

/-- An opcode's rule: its vector opcode (`U` + it, where `uniform`, its uniform-datapath form) and
its cases, the first that fits deciding. -/
structure Rule where
  op : String
  uniform : Bool
  cases : List Case
  deriving Repr, Inhabited

/-! ## Building expressions -/

namespace Ex

instance : Add Ex := ⟨Ex.add⟩
instance : Mul Ex := ⟨Ex.mul⟩
instance (n : Nat) : OfNat Ex n := ⟨Ex.lit n⟩

def s (n : Nat) : Ex := .src (.s n)
def t (n : Nat) : Ex := .src (.t n)
def hi (n : Nat) : Ex := .src (.hi n)
def pair (n : Nat) : Ex := .src (.pair n)
def wide (n : Nat) : Ex := .src (.wide n)
def p (n : Nat) : Ex := .src (.p n)

def not1 (a : Ex) : Ex := .xor a 1
def ne (a b : Ex) : Ex := not1 (.eq a b)

/-- A 32-bit word's two's complement value as a `w`-bit word (`w > 32`). -/
def sx (w : Nat) (a : Ex) : Ex := .ite (.lt 0x7fffffff a) (a + .lit (2 ^ w - 2 ^ 32)) a

/-- `a < b` as signed 32-bit words: unsigned order with the sign bits flipped (`Exec.cmp`). -/
def slt (a b : Ex) : Ex := .lt (.xor a 0x80000000) (.xor b 0x80000000)

/-- `a < b`, signed when `signed` is 1. -/
def lt32 (signed a b : Ex) : Ex := .ite signed (slt a b) (.lt a b)

/-- `a < b` of 64-bit words, signed when `signed` is 1 (the sign bits flipped). -/
def lt64 (signed a b : Ex) : Ex :=
  .ite signed (.lt (.xor a (.lit (2 ^ 63))) (.xor b (.lit (2 ^ 63)))) (.lt a b)

/-- A `w`-bit word (`w < 32`) sign-extended to 32 bits. -/
def sxTo32 (w : Nat) (a : Ex) : Ex := .low (.ite (.lt (.lit (2 ^ (w - 1) - 1)) a) (a + .lit (2 ^ 32 - 2 ^ w)) a) 32

/-- The comparison the instruction's first modifier names, of `lt` (`Exec.cmp`). -/
def icmpBy (lt : Ex → Ex → Ex) (a b : Ex) : Ex :=
  let lt' := lt a b
  let gt := lt b a
  let eq := Ex.eq a b
  .ite (.mod0 "LT") lt' <| .ite (.mod0 "LE") (not1 gt) <| .ite (.mod0 "GT") gt <|
  .ite (.mod0 "GE") (not1 lt') <| .ite (.mod0 "EQ") eq <| .ite (.mod0 "NE") (not1 eq) <|
  .ite (.mod0 "T") 1 0

/-- `Exec.cmp signed op a b` for the instruction's first modifier `op`. -/
def icmp (signed a b : Ex) : Ex := icmpBy (lt32 signed) a b

/-- The predicate combination the instruction's `AND`, `OR` or `XOR` names (`Exec.boolOp`). -/
def pbop (a b : Ex) : Ex :=
  .ite (.mod ["AND"]) (.and a b) <| .ite (.mod ["OR"]) (.or a b) (.xor a b)

/-! Float words as naturals (`NV.Num` on binary32, binary16 and bfloat16): exact, so the lifter's C is too. -/

/-- A float format's word: `w` bits, `e` of them the exponent. -/
structure FW where
  w : Nat
  e : Nat

def f32w : FW := ⟨32, 8⟩
def f16w : FW := ⟨16, 5⟩
def bf16w : FW := ⟨16, 8⟩
def f64w : FW := ⟨64, 11⟩

/-- The sign bit, the magnitude's bits (and the canonical NaN, `Format.nan`), and the exponent's bits. -/
def FW.sign (f : FW) : Nat := 2 ^ (f.w - 1)
def FW.mag (f : FW) : Nat := 2 ^ (f.w - 1) - 1
def FW.expMask (f : FW) : Nat := 2 ^ (f.w - 1) - 2 ^ (f.w - 1 - f.e)

def fsrc (n : Nat) : Ex := .src (.f n)
def h2 (n : Nat) : Ex := .src (.h2 n)

/-- `Format.flush` when `ftz` is 1: a subnormal (exponent 0) to its signed zero. -/
def flushF (f : FW) (ftz a : Ex) : Ex :=
  .ite (.and ftz (.eq (.and a (.lit f.expMask)) 0)) (.and a (.lit f.sign)) a

/-- 1 when the word is a NaN. -/
def nanF (f : FW) (a : Ex) : Ex := .lt (.lit f.expMask) (.and a (.lit f.mag))

/-- `Format.orderKey` of a non-NaN word plus the sign bit: its order by value, `-0` below `+0` when
`signedZero`. -/
def keyF (f : FW) (signedZero : Bool) (a : Ex) : Ex :=
  let m := Ex.and a (.lit f.mag)
  .ite (.lt (.lit f.mag) a) (.sub (.lit (if signedZero then f.sign - 1 else f.sign)) m) (m + .lit f.sign)

/-- `NV.Num.min` (`isMin` 1) or `max` of flushed words: a NaN loses to a number unless `nanProp` (then, as two
NaNs, the canonical NaN); `-0 < +0`. -/
def fmnmxF (f : FW) (isMin nanProp a b : Ex) : Ex :=
  .ite (.and nanProp (.or (nanF f a) (nanF f b))) (.lit f.mag) <|
  .ite (.and (nanF f a) (nanF f b)) (.lit f.mag) <|
  .ite (nanF f a) b <| .ite (nanF f b) a <|
  .ite (.eq isMin (.lt (keyF f true a) (keyF f true b))) a b

/-- `NV.Num.cmp` for the comparison the instruction names (`Float.cmpOp`'s names, `test` saying which; `T`
true, `F` false), of `un` (either operand a NaN) and the operands' keys `x` and `y` (`keyF _ false`). -/
def fcmpBy (test : String → Ex) (un x y : Ex) : Ex :=
  let ord (r : Ex) : Ex := .and (not1 un) r
  let uno (r : Ex) : Ex := .or un r
  let same := Ex.eq x y
  let below := Ex.lt x y
  let above := Ex.lt y x
  [("EQ", ord same), ("NE", ord (not1 same)), ("LT", ord below), ("LE", ord (not1 above)), ("GT", ord above),
   ("GE", ord (not1 below)), ("EQU", uno same), ("NEU", uno (not1 same)), ("LTU", uno below),
   ("LEU", uno (not1 above)), ("GTU", uno above), ("GEU", uno (not1 below)), ("NUM", not1 un), ("NAN", un),
   ("T", 1)].foldr (fun (n, r) acc => .ite (test n) r acc) 0

/-- The comparisons' names (`Float.cmpOp`'s), without `T` and `F`. -/
def cmpNames : List String :=
  ["EQ", "NE", "LT", "LE", "GT", "GE", "EQU", "NEU", "LTU", "LEU", "GTU", "GEU", "NUM", "NAN"]

/-- The comparison the instruction names of flushed words `a` and `b`: the bindings from `k` on (NaN either,
the two keys, the result), the result `.var (k + 3)`. -/
def fcmpLets (f : FW) (test : String → Ex) (k : Nat) (a b : Ex) : List Ex :=
  [.or (nanF f a) (nanF f b), keyF f false a, keyF f false b, fcmpBy test (.var k) (.var (k + 1)) (.var (k + 2))]

/-- The index of a 64-bit word's highest set bit (the word not 0). -/
def msb64 (a : Ex) : Ex := .ite (.lt 0xffffffff a) (.msb (.shr a 32) + 32) (.msb (.low a 32))

/-- `NV.Num.ofInt`'s rounding of an integer, of sign `neg` (1 negative) and magnitude `m` (below 2^64), to a float of
`man` fraction bits, exponent bias `bias` and largest exponent `emax`, its word `w` bits (`Format.round`): to nearest
even (`mode` 0), toward zero (1), down (2) or up (3); past `emax`, infinity or the largest finite as the rounding
goes; 0 to `+0`. The bindings from `k` on, the word the last, `.var (k + 11)`. -/
def ofIntLets (k man bias emax w : Nat) (mode neg m : Ex) : List Ex :=
  let v (i : Nat) : Ex := .var (k + i)
  [ msb64 m,                                                                    -- 0 e
    .ite (.lt (v 0) (.lit man)) 0 (.sub (v 0) (.lit man)),                       -- 1 s: bits shifted out
    .ite (.lt (v 0) (.lit man)) (.shlLow m (.sub (.lit man) (v 0)) 64) (.shrBy m (v 1)), -- 2 q: man + 1 bits
    .ite (.lt (v 0) (.lit man)) 0 (.sub m (.shlLow (v 2) (v 1) 64)),             -- 3 rem
    .ite (.eq (v 1) 0) 0 (.shlLow 1 (.sub (v 1) 1) 64),                          -- 4 half
    .ite (.eq mode 0) (.and (.lt 0 (v 3)) (.or (.lt (v 4) (v 3)) (.and (.eq (v 3) (v 4)) (.and (v 2) 1))))
      (.ite (.eq mode 1) 0 (.and (.lt 0 (v 3)) (.ite (.eq mode 2) neg (not1 neg)))),  -- 5 up
    v 2 + v 5,                                                                   -- 6 q'
    .eq (v 6) (.lit (2 ^ (man + 1))),                                            -- 7 carry
    v 0 + v 7,                                                                   -- 8 E
    .ite (v 7) 0 (.sub (v 6) (.lit (2 ^ man))),                                  -- 9 fraction
    -- 10 the magnitude's bits: past emax, infinity unless the rounding goes toward zero
    .ite (.lt (.lit emax) (v 8))
      (.ite (.ite (.eq mode 0) 1 (.ite (.eq mode 1) 0 (.ite (.eq mode 2) neg (not1 neg))))
        (.lit ((2 ^ (w - 1 - man) - 1) * 2 ^ man)) (.lit ((2 ^ (w - 1 - man) - 2) * 2 ^ man + 2 ^ man - 1)))
      (.mul (v 8 + .lit bias) (.lit (2 ^ man)) + v 9),
    .ite (.eq m 0) 0 (v 10 + .mul neg (.lit (2 ^ (w - 1))))]                    -- 11 the word

/-- `NV.Num.toInt`: a float word `a` (`man` fraction bits, `ebits` exponent bits, `w` bits; its subnormals zero
when `ftz`) rounded to an integer (to nearest even, `mode` 0; toward zero 1; down 2; up 3) and clamped to the
`width`-bit type, signed or not; NaN to 0, or (`nanHigh`) to 2^(width-1). A signed result narrower than 32 bits
sign-extended to 32. The bindings from `k` on, the result the last, `.var (k + 17)`. -/
def toIntLets (k man ebits w width : Nat) (signed nanHigh : Bool) (mode ftz a : Ex) : List Ex :=
  let v (i : Nat) : Ex := .var (k + i)
  let bias := 2 ^ (ebits - 1) - 1
  let emax := 2 ^ ebits - 1
  let lo : Nat := if signed then 2 ^ (width - 1) else 0
  let hi : Nat := if signed then 2 ^ (width - 1) - 1 else 2 ^ width - 1
  [ .shr a (w - 1),                                                               -- 0 n
    .low (.shr a man) ebits,                                                      -- 1 E
    .low a man,                                                                   -- 2 F
    .and (.eq (v 1) (.lit emax)) (.lt 0 (v 2)),                                   -- 3 NaN
    .and (.eq (v 1) (.lit emax)) (.eq (v 2) 0),                                   -- 4 infinity
    .ite (.eq (v 1) 0) (.ite ftz 0 (v 2)) (v 2 + .lit (2 ^ man)),                 -- 5 m
    .ite (.eq (v 1) 0) 1 (v 1),                                                   -- 6 E, a subnormal's 1
    not1 (.lt (v 6) (.lit (bias + man))),                                         -- 7 an integer already
    .ite (v 7) (.sub (v 6) (.lit (bias + man))) 0,                                -- 8 left shift
    .ite (v 7) 0 (.ite (.lt 64 (.sub (.lit (bias + man)) (v 6))) 64 (.sub (.lit (bias + man)) (v 6))), -- 9 right
    .and (v 7) (.lt 63 (v 8)),                                                    -- 10 past 2^64
    .ite (v 7) (.shlLow (v 5) (.ite (v 10) 0 (v 8)) 128) (.shrBy (v 5) (v 9)),    -- 11 q
    .ite (v 7) 0 (.sub (v 5) (.shlLow (v 11) (v 9) 128)),                         -- 12 rem
    .ite (.eq (v 9) 0) 0 (.shlLow 1 (.sub (v 9) 1) 128),                          -- 13 half
    .ite (.eq mode 0) (.and (.lt 0 (v 12)) (.or (.lt (v 13) (v 12)) (.and (.eq (v 12) (v 13)) (.and (v 11) 1))))
      (.ite (.eq mode 1) 0 (.and (.lt 0 (v 12)) (.ite (.eq mode 2) (v 0) (not1 (v 0))))),  -- 14 up
    v 11 + v 14,                                                                  -- 15 magnitude
    .ite (v 3) (.lit (if nanHigh then 2 ^ (width - 1) else 0)) <|                 -- 16 the clamped integer
      .ite (.or (v 4) (v 10)) (.ite (v 0) (.lit lo) (.lit hi)) <|
      .ite (v 0)
        (if signed then .ite (.lt (.lit (2 ^ (width - 1))) (v 15)) (.lit lo) (.low (.sub (.lit (2 ^ width)) (v 15)) width)
         else 0)
        (.ite (.lt (.lit hi) (v 15)) (.lit hi) (v 15)),
    if signed && width < 32 then .ite (.lt (.lit (2 ^ (width - 1) - 1)) (v 16)) (v 16 + .lit (2 ^ 32 - 2 ^ width)) (v 16)
    else v 16]                                                                    -- 17

/-- A packed pair's halves, and a pair from them. -/
def hiH (v : Ex) : Ex := .shr v 16
def loH (v : Ex) : Ex := .low v 16
def packH (hi lo : Ex) : Ex := .add (.mul hi (.lit (2 ^ 16))) lo

end Ex

open Ex

/-! ## The table -/

/-- The carry outs of `t` above bit 32 into the predicate operands `1..n` (`IADD3`'s: the first when
the carry is at least 1, the second when 2). -/
def carries (n : Nat) (t : Ex) : List Out :=
  (List.range n).map fun k => .p (1 + k) (.lt (.lit k) (.shr t 32))

/-- `[V]IMNMX`'s 32-bit forms, with or without the two leading predicate operands. -/
def mnmxCases : List Case :=
  [(false, 0), (true, 2)].map fun (preds, k) =>
    { forbid := ["S64", "U64", "U8x4", "S8x4", "U16x2", "S16x2"],
      guards := if preds then [.pt 1 false, .pt 2 false] else [.isPred 1 false],
      lets := [.ite (.eq (p (3 + k)) (lt32 (not1 (.mod ["U32"])) (s (1 + k)) (s (2 + k)))) (s (1 + k)) (s (2 + k))],
      outs := [.r 0 (.ite (.and (.mod ["RELU"]) (.lt 0x7fffffff (.var 0))) 0 (.var 0))] }

/-- `[V]IMNMX`'s packed forms (`.U8x4`, `.S8x4`, `.U16x2`, `.S16x2`, from sm_120a), with or without the two
leading predicate operands: lane by lane, `w` bits each, the minimum when P holds, else the maximum; `.RELU` (PTX
`min.relu`/`max.relu`) clamps a signed lane's result at zero. -/
def packedMnmxCases : List Case :=
  [("U8x4", 8, false), ("S8x4", 8, true), ("U16x2", 16, false), ("S16x2", 16, true)].flatMap fun (m, w, sgn) =>
  [(false, 0), (true, 2)].map fun (preds, k) =>
    let bias : Nat := 2 ^ (w - 1)
    let lt (x y : Ex) : Ex := if sgn then .lt (.xor x (.lit bias)) (.xor y (.lit bias)) else .lt x y
    let pick (j : Nat) : Ex :=
      let x := Ex.low (.shr (s (1 + k)) (w * j)) w
      let y := Ex.low (.shr (s (2 + k)) (w * j)) w
      let r := Ex.ite (.eq (p (3 + k)) (lt x y)) x y
      if sgn then .ite (.and (.mod ["RELU"]) (.lt (.lit (bias - 1)) r)) 0 r else r
    { need := [m], forbid := ["S64", "U64"],
      guards := if preds then [.pt 1 false, .pt 2 false] else [.isPred 1 false],
      outs := [.r 0 ((List.range (32 / w)).tail.foldl (fun acc j => acc + .mul (pick j) (.lit (2 ^ (w * j)))) (pick 0))] }

/-- `IDP.4A.{S8|U8}.{S8|U8} Rd, a, b, c` and `IDP.2A.{LO|HI}.{S16|U16}.{S8|U8} Rd, a, b, c` (PTX `dp4a`, `dp2a`,
§9.7.1.24–25): c plus the products of a's lanes (bytes, or halves) and b's bytes (for `.2A`, the low two or, `.HI`,
the high two), each lane extended by its type's sign, modulo 2^32. -/
def idpCases : List Case :=
  let lane (v : Ex) (w : Nat) (sg : Bool) (j : Nat) : Ex :=
    let x := Ex.low (.shr v (w * j)) w
    if sg then sxTo32 w x else x
  let dot (terms : List (Ex × Ex)) : Ex := .low (terms.foldl (fun acc (x, y) => acc + .low (x * y) 32) (s 3)) 32
  ([("S8", true), ("U8", false)].flatMap fun (ta, sa) => [("S8", true), ("U8", false)].map fun (tb, sb) =>
    { need := ["4A"], guards := [.modAt 1 ta, .modAt 2 tb],
      outs := [.r 0 (dot ((List.range 4).map fun j => (lane (s 1) 8 sa j, lane (s 2) 8 sb j)))] }) ++
  ([("LO", 0), ("HI", 2)].flatMap fun (half, sel) => [("S16", true), ("U16", false)].flatMap fun (ta, sa) =>
    [("S8", true), ("U8", false)].map fun (tb, sb) =>
    { need := ["2A"], guards := [.modAt 1 half, .modAt 2 ta, .modAt 3 tb],
      outs := [.r 0 (dot ((List.range 2).map fun j => (lane (s 1) 16 sa j, lane (s 2) 8 sb (sel + j))))] })

/-- `F2I[.FTZ][.F64][.type][.TRUNC|.FLOOR|.CEIL] Rd, Ra` (PTX `cvt.r?i`): binary32 (or binary64, a pair) rounded and
clamped to the integer type (S32 unless named), to nearest even unless named; 64 bits to the pair. -/
def f2iCases : List Case :=
  let ints : List (Option String × Bool × Nat) :=
    [(some "S8", true, 8), (some "U8", false, 8), (some "S16", true, 16), (some "U16", false, 16),
     (some "U32", false, 32), (some "S64", true, 64), (some "U64", false, 64), (none, true, 32)]
  let intNames := ["S8", "U8", "S16", "U16", "U32", "S64", "U64"]
  let mode : Ex := .ite (.mod ["RZ", "TRUNC"]) 1 (.ite (.mod ["RM", "FLOOR"]) 2 (.ite (.mod ["RP", "CEIL"]) 3 0))
  [true, false].flatMap fun f64 => ints.map fun (it, signed, width) =>
    let (man, ebits, w, a, ftz) : Nat × Nat × Nat × Ex × Ex :=
      if f64 then (52, 11, 64, .src (.d 1), 0) else (23, 8, 32, fsrc 1, .mod ["FTZ"])
    { need := (if f64 then ["F64"] else []) ++ it.toList,
      forbid := (if f64 then [] else ["F64"]) ++ (if it.isSome then [] else intNames),
      lets := toIntLets 0 man ebits w width signed (f64 || width == 64) mode ftz a,
      outs := [if width == 64 then .r64 0 (.var 17) else .r 0 (.var 17)] }

/-- `FRND[.TRUNC|.FLOOR|.CEIL][.FTZ][.F64] Rd, a` (PTX `cvt.rXi.f32.f32`, `NV.Num.roundInt`): a rounded to an integral
value, to nearest even unless named; a NaN to the canonical one (binary64: a quieted), an infinity or an integral
value as it is, a result of 0 with a's sign: its magnitude as `toIntLets`', back to the float as `ofIntLets`'. -/
def frndCases : List Case :=
  let mode : Ex := .ite (.mod ["RZ", "TRUNC"]) 1 (.ite (.mod ["RM", "FLOOR"]) 2 (.ite (.mod ["RP", "CEIL"]) 3 0))
  [true, false].map fun f64 =>
    let (man, ebits, w, a, ftz) : Nat × Nat × Nat × Ex × Ex :=
      if f64 then (52, 11, 64, .src (.d 1), 0) else (23, 8, 32, fsrc 1, .mod ["FTZ"])
    let bias := 2 ^ (ebits - 1) - 1
    -- Binding 0 the word, 1–18 `toIntLets`' (1 the sign, 4 NaN, 5 infinity, 8 integral already, 16 the
    -- magnitude), 19–30 `ofIntLets`' (30 the float).
    let v (i : Nat) : Ex := .var i
    let nan : Ex := if f64 then .or (v 0) (.lit (2 ^ 51)) else .lit (2 ^ 31 - 1)
    let r : Ex := .ite (v 4) nan <| .ite (v 5) (v 0) <| .ite (v 8) (v 0) <|
      .ite (.eq (v 16) 0) (.mul (v 1) (.lit (2 ^ (w - 1)))) (v 30)
    { need := if f64 then ["F64"] else [], forbid := if f64 then [] else ["F64"],
      lets := [a] ++ toIntLets 1 man ebits w 64 false false mode ftz (v 0) ++ ofIntLets 19 man bias bias w 1 (v 1) (v 16),
      outs := [if f64 then .r64 0 r else .r 0 r] }

/-- `NV.Num.cvt` between IEEE formats (`man` fraction bits, `ebits` exponent bits, `w` bits each) of the word `a`:
NaN to the destination's canonical NaN (between binary32 and binary64, `nanAcross`: sign and payload kept,
quieted); infinity to infinity; a finite value rounded (`mode` as `ofIntLets`'), to the destination's subnormals
and past its largest exponent to infinity or its largest finite as the rounding goes. `ftzIn` flushes a subnormal
source to its signed zero, `ftzOut` a subnormal result. The bindings from `k` on, the word the last,
`.var (k + 23)`. -/
def cvtLets (k sman sebits sw dman debits dw : Nat) (mode ftzIn ftzOut a : Ex) : List Ex :=
  let v (i : Nat) : Ex := .var (k + i)
  let (sbias, dbias) := (2 ^ (sebits - 1) - 1, 2 ^ (debits - 1) - 1)
  let (semax, demax) := (2 ^ sebits - 1, 2 ^ debits - 1)
  let K := 4096
  let sign : Ex := .mul (v 0) (.lit (2 ^ (dw - 1)))
  let nanAcross := (sw, dw) == (32, 64) || (sw, dw) == (64, 32)
  let nan : Ex := if nanAcross then
      sign + .lit (demax * 2 ^ dman) +
        .or (if dman ≥ sman then .mul (v 2) (.lit (2 ^ (dman - sman))) else .shr (v 2) (sman - dman)) (.lit (2 ^ (dman - 1)))
      else .lit (2 ^ (dw - 1) - 1)
  [ .shr a (sw - 1),                                                              -- 0 n
    .low (.shr a sman) sebits,                                                    -- 1 E
    .low a sman,                                                                  -- 2 F
    .and (.eq (v 1) (.lit semax)) (.lt 0 (v 2)),                                  -- 3 NaN
    .and (.eq (v 1) (.lit semax)) (.eq (v 2) 0),                                  -- 4 infinity
    .ite (.eq (v 1) 0) (.ite ftzIn 0 (v 2)) (v 2 + .lit (2 ^ sman)),              -- 5 m
    .ite (.eq (v 1) 0) 1 (v 1),                                                   -- 6 E, a subnormal's 1
    .ite (.eq (v 5) 0) 0 (msb64 (v 5)),                                           -- 7 m's top bit
    .sub (v 7 + v 6 + .lit (dbias + K)) (.lit (sbias + sman)),                    -- 8 the result's exponent + K
    .ite (.lt (.lit K) (v 8)) 0 (.sub (.lit (K + 1)) (v 8)),                      -- 9 below the normals
    v 7 + v 9,                                                                    -- 10 bits above the fraction
    not1 (.lt (v 10) (.lit dman)),                                                -- 11 shifted right
    .ite (v 11) (.ite (.lt 64 (.sub (v 10) (.lit dman))) 64 (.sub (v 10) (.lit dman))) 0,  -- 12 right shift
    .ite (v 11) (.shrBy (v 5) (v 12)) (.shlLow (v 5) (.sub (.lit dman) (v 10)) 128),  -- 13 q
    .ite (v 11) (.sub (v 5) (.shlLow (v 13) (v 12) 128)) 0,                       -- 14 rem
    .ite (.eq (v 12) 0) 0 (.shlLow 1 (.sub (v 12) 1) 128),                        -- 15 half
    .ite (.eq mode 0) (.and (.lt 0 (v 14)) (.or (.lt (v 15) (v 14)) (.and (.eq (v 14) (v 15)) (.and (v 13) 1))))
      (.ite (.eq mode 1) 0 (.and (.lt 0 (v 14)) (.ite (.eq mode 2) (v 0) (not1 (v 0))))),  -- 16 up
    .mul (.ite (.lt (.lit K) (v 8)) (.sub (v 8) (.lit (K + 1))) 0) (.lit (2 ^ dman)) + v 13 + v 16,  -- 17 bits
    -- 18 past the largest finite: infinity unless the rounding goes toward zero
    .ite (not1 (.lt (v 17) (.lit (demax * 2 ^ dman))))
      (.ite (.ite (.eq mode 0) 1 (.ite (.eq mode 1) 0 (.ite (.eq mode 2) (v 0) (not1 (v 0)))))
        (.lit (demax * 2 ^ dman)) (.lit (demax * 2 ^ dman - 1)))
      (v 17),
    .ite (.and ftzOut (.lt (v 18) (.lit (2 ^ dman)))) 0 (v 18),                   -- 19 a subnormal result flushed
    .ite (.eq (v 5) 0) 0 (v 19),                                                  -- 20 zero
    v 20 + sign,                                                                  -- 21 finite, signed
    sign + .lit (demax * 2 ^ dman),                                               -- 22 infinity
    .ite (v 3) nan (.ite (v 4) (v 22) (v 21))]                                    -- 23

/-- `F2F[.FTZ].dst.src[.RZ|.RM|.RP] Rd, Ra` (PTX `cvt`): between binary64 (a pair), binary32, binary16 and bfloat16
(16-bit ones the low half Ra selects, and written to the low half), rounded (`cvtLets`); `.FTZ` flushes a
binary32 source's and result's subnormals. Other formats are `NV.SASS.Sem`'s. -/
def f2fCases : List Case :=
  let fmts : List (String × Nat × Nat × Nat) := [("F64", 52, 11, 64), ("F32", 23, 8, 32), ("F16", 10, 5, 16), ("BF16", 7, 8, 16)]
  let names := ["F32", "F64", "F16", "BF16", "TF32", "E4M3", "E5M2", "E2M1"]
  let mode : Ex := .ite (.mod ["RZ", "TRUNC"]) 1 (.ite (.mod ["RM", "FLOOR"]) 2 (.ite (.mod ["RP", "CEIL"]) 3 0))
  fmts.flatMap fun (dn, dman, debits, dw) => (fmts.filter (·.1 != dn)).map fun (sn, sman, sebits, sw) =>
    let a : Ex := if sw == 64 then .src (.d 1) else if sw == 32 then fsrc 1 else .low (h2 1) 16
    let ftz : Ex := .mod ["FTZ"]
    { guards := [.modsIn names [dn, sn]],
      lets := [a] ++ cvtLets 1 sman sebits sw dman debits dw mode (if sw == 32 then ftz else 0)
        (if dw == 32 then ftz else 0) (.var 0),
      outs := [if dw == 64 then .r64 0 (.var 24) else .r 0 (.var 24)] }

/-- `I2F`'s and `I2FP`'s cases: per destination format and integer type (`Float.format`, `Float.intType`). -/
def i2fCases : List Case :=
  let fmts : List (Option String × Nat × Nat × Nat × Nat) :=
    [(some "F64", 52, 1023, 1023, 64), (some "F16", 10, 15, 15, 16), (some "BF16", 7, 127, 127, 16),
     (none, 23, 127, 127, 32)]
  let ints : List (Option String × Bool × Nat) :=
    [(some "S8", true, 8), (some "U8", false, 8), (some "S16", true, 16), (some "U16", false, 16),
     (some "U32", false, 32), (some "S64", true, 64), (some "U64", false, 64), (none, true, 32)]
  let fmtNames := ["F64", "F16", "BF16"]
  let intNames := ["S8", "U8", "S16", "U16", "U32", "S64", "U64"]
  let mode : Ex := .add (.mod ["RZ"]) (.add (.mul (.mod ["RM"]) 2) (.mul (.mod ["RP"]) 3))
  fmts.flatMap fun (fmt, man, bias, emax, w) => ints.map fun (it, signed, iw) =>
    let v : Ex := .low (.src (.lowW 1 iw)) iw
    let neg : Ex := if signed then .and (.shr v (iw - 1)) 1 else 0
    let m : Ex := if signed then .ite (.var 0) (.sub (.lit (2 ^ iw)) v) v else v
    { need := fmt.toList ++ it.toList,
      forbid := (if fmt.isSome then [] else fmtNames) ++ (if it.isSome then [] else intNames),
      lets := [neg, m] ++ ofIntLets 2 man bias emax w mode (.var 0) (.var 1),
      outs := [if w == 64 then .r64 0 (.var 13) else .r 0 (.var 13)] }

/-- A 32-bit integer, signed (`signed`) or not, clamped to the `w`-bit type (signed `ds` or not), as the low `w`
bits of its two's complement (`.SAT` conversions): biased by 2^31 to compare as naturals. -/
def clampTo (signed ds : Bool) (w : Nat) (a : Ex) : Ex :=
  let b : Ex := if signed then .xor a 0x80000000 else a + .lit (2 ^ 31)
  let lo : Nat := if ds then 2 ^ 31 - 2 ^ (w - 1) else 2 ^ 31
  let hi : Nat := if ds then 2 ^ 31 + 2 ^ (w - 1) - 1 else 2 ^ 31 + 2 ^ w - 1
  .low (.ite (.lt b (.lit lo)) (.lit lo) (.ite (.lt (.lit hi) b) (.lit hi) b) + .lit (2 ^ 31)) w

/-- The narrow integer types by modifier. -/
def narrowTypes : List (String × Bool × Nat) :=
  [("S8", true, 8), ("U8", false, 8), ("S16", true, 16), ("U16", false, 16), ("S32", true, 32), ("U32", false, 32)]

/-- `P2R`'s and `UP2UR`'s case: the byte `.B1`–`.B3` selects (shift 8, 16, 24). -/
def p2rCases : List Case :=
  let sh : Ex := .add (.mul (.mod ["B1"]) 8) (.add (.mul (.mod ["B2"]) 16) (.mul (.mod ["B3"]) 24))
  [{ lets := [.shlLow (s 3) sh 32],
     outs := [.r 0 (.or (.and (s 2) (.xor (.var 0) 0xffffffff)) (.and (.shlLow (.src .pr) sh 32) (.var 0)))] }]

def rules : List Rule := [
  { op := "MOV", uniform := true, cases := [
      -- `MOV Rd, a[, 0xf]`: the lane mask operand, when written, is all lanes'.
      { forbid := ["64"], guards := [.operands 2], outs := [.r 0 (s 1)] },
      { forbid := ["64"], guards := [.operands 3, .imm 2 0xf], outs := [.r 0 (s 1)] },
      -- `MOV.64 Rd, a[, 0xf]` (sm_100 on): a register pair, or a 64-bit immediate as written.
      { need := ["64"], guards := [.operands 2], outs := [.r64 0 (wide 1)] },
      { need := ["64"], guards := [.operands 3, .imm 2 0xf], outs := [.r64 0 (wide 1)] }] },
  { op := "IMAD", uniform := true, cases :=
      -- `IMAD.WIDE[.U32][.X] Rd, [Pc,] a, b, c[, Pin]`: the 64-bit a·b + c (+ carry in) to the pair,
      -- the carry out of bit 63 to Pc.
      ((List.range 2).map fun n =>
        let prod : Ex := .ite (.mod ["U32"]) (s (1 + n) * s (2 + n))
          (.low (sx 64 (s (1 + n)) * sx 64 (s (2 + n))) 64)
        let cin : Ex := .ite (.mod ["X"]) (p (4 + n)) 0
        { need := ["WIDE"], guards := [.preds 1 n],
          lets := [prod + (s (3 + n) + .mul (hi (3 + n)) (.lit (2 ^ 32))) + cin],
          outs := .r64 0 (.var 0) :: (if n == 1 then [.p 1 (.shr (.var 0) 64)] else []) }) ++
      -- `IMAD.HI[.U32][.X] Rd, [Pc,] a, b, c[, Pin]`: the high word of the product plus the register
      -- pair `c:c+1` (a constant or immediate c is the low word alone), plus the carry in at bit 32;
      -- the carry out of the high word to Pc.
      ((List.range 2).flatMap fun n => [true, false].map fun reg =>
        let prod : Ex := .ite (.mod ["U32"]) (s (1 + n) * s (2 + n))
          (.low (sx 64 (s (1 + n)) * sx 64 (s (2 + n))) 64)
        let c : Ex := if reg then pair (3 + n) else s (3 + n)
        let cin : Ex := .ite (.mod ["X"]) (.mul (p (4 + n)) (.lit (2 ^ 32))) 0
        { need := ["HI"], guards := [.preds 1 n, .isReg (3 + n) reg],
          lets := [prod + c + cin],
          outs := .r 0 (.shr (.var 0) 32) :: (if n == 1 then [.p 1 (.shr (.var 0) 64)] else []) }) ++
      [-- `IMAD.X Rd, a, b, c, Pin`: the high-word step of a 64-bit multiply-add.
       { need := ["X"], outs := [.r 0 (s 1 * s 2 + s 3 + p 4)] },
       { outs := [.r 0 (s 1 * s 2 + s 3)] }] },
  { op := "VIADD", uniform := false, cases := [
      -- `VIADD.S32.ISAT`: the signed sum clamped to the 32-bit range.
      { need := ["S32", "ISAT"],
        -- the operands biased by 2^31 (`a xor 2^31`): their sum is the signed sum plus 2^32
        lets := [.xor (s 1) 0x80000000 + .xor (s 2) 0x80000000],
        outs := [.r 0 (.ite (.lt (.var 0) (.lit (2 ^ 31))) 0x80000000
          (.ite (.lt (.lit (2 ^ 32 + 2 ^ 31 - 1)) (.var 0)) 0x7fffffff (.low (.var 0) 32)))] },
      { forbid := ["ISAT"], outs := [.r 0 (s 1 + s 2)] }] },
  { op := "IADD3", uniform := true, cases :=
      -- `UIADD3.64 URd, a, b, c`: register pairs; carry predicates not written.
      ((List.range 3).map fun n =>
        { need := ["64"], guards := [.preds 1 n], outs := [.r64 0 (pair (1 + n) + pair (2 + n) + pair (3 + n))] }) ++
      -- `IADD3[.X] Rd, [Pc0, [Pc1,]] a, b, c[, Pin0, Pin1]`: the sum's carry out of the low word (0 to 2)
      -- as two predicates of weight one each; `.X` adds Pin0 + Pin1.
      ((List.range 3).map fun n =>
        let cin : Ex := .ite (.mod ["X"]) (p (4 + n) + p (5 + n)) 0
        { forbid := ["64"], guards := [.preds 1 n],
          lets := [t (1 + n) + t (2 + n) + t (3 + n) + cin],
          outs := .r 0 (.var 0) :: carries n (.var 0) }) },
  { op := "LEA", uniform := true, cases :=
      -- `LEA.HI[.X][.SX32] Rd, [Pc,] a, b, c, s[, Pin]`: b plus the high word of (c:a) << s, `.SX32` taking
      -- a's sign extension for c; `~a` inverts the pair; the carry out to Pc.
      ((List.range 2).flatMap fun n => [(true, false), (false, true), (false, false)].map fun (sx32, inv) =>
        let a := s (1 + n)
        let c : Ex := if sx32 then .ite (.lt 0x7fffffff a) 0xffffffff 0
          else if inv then .xor (s (3 + n)) 0xffffffff else s (3 + n)
        let sh := s (if sx32 then 3 + n else 4 + n)
        let cin : Ex := .ite (.mod ["X"]) (p (if sx32 then 4 + n else 5 + n)) 0
        { need := ["HI"] ++ (if sx32 then ["SX32"] else []), forbid := if sx32 then [] else ["SX32"],
          guards := [.preds 1 n] ++ (if sx32 then [] else [.inv (1 + n) inv]),
          lets := [s (2 + n) + .shf 1 0 1 0 1 a c sh + cin],
          outs := .r 0 (.var 0) :: carries n (.var 0) }) ++
      -- `LEA[.X] Rd, [Pc,] a, b, s[, Pin]`: (a << s) + b with the carry out; `-a` is negated after the
      -- shift (`Exec.srcN`), so a shifted 0 carries out.
      ((List.range 2).flatMap fun n => [true, false].map fun neg =>
        let shifted := Ex.shlLow (t (1 + n)) (s (3 + n)) 32
        let cin : Ex := .ite (.mod ["X"]) (p (4 + n)) 0
        { forbid := ["HI"], guards := [.preds 1 n, .neg (1 + n) neg],
          lets := [(if neg then .ite (.eq shifted 0) (.lit (2 ^ 32)) shifted else shifted) + t (2 + n) + cin],
          outs := .r 0 (.var 0) :: carries n (.var 0) }) },
  { op := "SHF", uniform := true, cases := [
      -- `SHF.{L|R}[.W][.HI].{U32|S32|U64|S64} Rd, lo, s, hi` (`Exec.shf`).
      { outs := [.r 0 (.shf (.mod ["L"]) (.mod ["S32", "S64"]) (.mod ["U64", "S64"]) (.mod ["W"]) (.mod ["HI"])
          (s 1) (s 3) (s 2))] }] },
  { op := "LOP3", uniform := true, cases := [
      -- `LOP3.LUT Pd, Rd, a, b, c, lut, Pq`: `.PAND` combines the result ≠ 0 with Pq by and, `.POR` and no modifier by
      -- or (the listings' Pq is `!PT`, or's identity, but for a wide comparison's chain: nvcc's 128-bit test of a
      -- conversion's carry, `LOP3.LUT P4, RZ, R53, R52, RZ, 0xfc, P4`, whose Pq dropped doubled the lifted I2F).
      { guards := [.isPred 0 true, .operands 7],
        lets := [.lop3 (s 2) (s 3) (s 4) (s 5)],
        outs := [.p 0 (.ite (.mod ["PAND"]) (.and (ne (.var 0) 0) (p 6)) (.or (ne (.var 0) 0) (p 6))),
                 .r 1 (.var 0)] },
      { guards := [.isPred 0 true],
        lets := [.lop3 (s 2) (s 3) (s 4) (s 5)],
        outs := [.p 0 (.ite (.mod ["PAND"]) (.and (ne (.var 0) 0) (p 6))
                   (.ite (.mod ["POR"]) (.or (ne (.var 0) 0) (p 6)) (ne (.var 0) 0))),
                 .r 1 (.var 0)] },
      { guards := [.isPred 0 false], outs := [.r 0 (.lop3 (s 1) (s 2) (s 3) (s 4))] }] },
  { op := "PLOP3", uniform := true, cases := [
      -- `PLOP3.LUT Pd, Pq, a, b, c, lut, lut'`: Pd = lut(a, b, c), Pq = lut'(a, b, c).
      { outs := [.p 0 (.low (.lop3 (p 2) (p 3) (p 4) (s 5)) 1), .p 1 (.low (.lop3 (p 2) (p 3) (p 4) (s 6)) 1)] }] },
  { op := "PRMT", uniform := true, cases := [
      { guards := [.noMods], outs := [.r 0 (.prmt (s 1) (s 3) (s 2))] }] },
  { op := "SEL", uniform := true, cases := [
      { forbid := ["64"], outs := [.r 0 (.ite (p 3) (s 1) (s 2))] },
      -- `SEL.64` (sm_100 on): of register pairs, or 64-bit immediates as written.
      { need := ["64"], outs := [.r64 0 (.ite (p 3) (wide 1) (wide 2))] }] },
  { op := "ISETP", uniform := true, cases := [
      -- `ISETP.cmp[.U32].bop.EX Pd, Pq, a, b, Pc, Plow`: the high-word step of a 64-bit comparison whose
      -- low words' result is Plow: lt ∨ eq ∧ low for LT and LE, gt ∨ eq ∧ low for GT and GE.
      { need := ["EX"], forbid := ["U64", "S64"],
        guards := [.mod0In ["LT", "LE", "GT", "GE", "EQ", "NE"], .modAny ["AND", "OR", "XOR"]],
        lets := [lt32 (not1 (.mod ["U32"])) (s 2) (s 3), .eq (s 2) (s 3), lt32 (not1 (.mod ["U32"])) (s 3) (s 2)],
        outs :=
          let low := p 5
          let r : Ex := .ite (.mod0 "LT") (.or (.var 0) (.and (.var 1) low)) <|
            .ite (.mod0 "LE") (.or (.var 0) (.and (.var 1) low)) <|
            .ite (.mod0 "GT") (.or (.var 2) (.and (.var 1) low)) <|
            .ite (.mod0 "GE") (.or (.var 2) (.and (.var 1) low)) <|
            .ite (.mod0 "EQ") (.and (.var 1) low) (.or (not1 (.var 1)) low)
          [.p 0 (pbop r (p 4)), .p 1 (pbop (not1 r) (p 4))] },
      -- `ISETP.cmp[.U32].bop Pd, Pq, a, b, Pc`: Pd = (a cmp b) bop Pc, Pq = ¬(a cmp b) bop Pc.
      { forbid := ["EX", "U64", "S64"],
        guards := [.mod0In ["LT", "LE", "GT", "GE", "EQ", "NE", "T", "F"], .modAny ["AND", "OR", "XOR"]],
        lets := [icmp (not1 (.mod ["U32"])) (s 2) (s 3)],
        outs := [.p 0 (pbop (.var 0) (p 4)), .p 1 (pbop (not1 (.var 0)) (p 4))] },
      -- `ISETP.cmp.{U64|S64}.bop Pd, Pq, a, b, Pc` (sm_100 on): one comparison of register pairs.
      { guards := [.modAny ["U64", "S64"], .mod0In ["LT", "LE", "GT", "GE", "EQ", "NE"], .modAny ["AND", "OR", "XOR"]],
        lets := [icmpBy (lt64 (.mod ["S64"])) (pair 2) (pair 3)],
        outs := [.p 0 (pbop (.var 0) (p 4)), .p 1 (pbop (not1 (.var 0)) (p 4))] }] },
  { op := "VIMNMX3", uniform := false, cases := [
      -- `VIMNMX3[.U32] Rd, a, b, c, P`: the minimum of a, b and c when P holds, else the maximum.
      { lets := [.ite (.eq (p 4) (lt32 (not1 (.mod ["U32"])) (s 1) (s 2))) (s 1) (s 2)],
        outs := [.r 0 (.ite (.eq (p 4) (lt32 (not1 (.mod ["U32"])) (.var 0) (s 3))) (.var 0) (s 3))] }] },
  { op := "VIADDMNMX", uniform := false, cases := [
      -- `VIADDMNMX[.U32] Rd, a, b, c, P`: of a + b and c, the minimum when P holds, else the maximum.
      { lets := [.low (s 1 + s 2) 32, .ite (.eq (p 4) (lt32 (not1 (.mod ["U32"])) (.var 0) (s 3))) (.var 0) (s 3)],
        -- `.RELU` clamps a negative result at 0
        outs := [.r 0 (.ite (.and (.mod ["RELU"]) (.lt 0x7fffffff (.var 1))) 0 (.var 1))] }] },
  -- `[V]IMNMX[.U32][.RELU] Rd, [PT, PT,] a, b, P`: the minimum when P holds, else the maximum; `.RELU` clamps
  -- at 0. sm_100a's two predicate operands are PT in every listing seen; what they mean otherwise is unknown,
  -- so other forms fault. The packed forms are `packedMnmxCases`.
  { op := "IMNMX", uniform := false, cases := mnmxCases ++ packedMnmxCases ++ [
      -- `IMNMX.{S64|U64} Pu, Pv, Rd, a, b, P, Q` (sm_100 on): of register pairs, the minimum when P holds. Pu, Pv
      -- and Q are PT and !PT in every listing seen; what they mean otherwise is unknown, so other forms fault.
      { guards := [.modAny ["S64", "U64"], .pt 0 false, .pt 1 false, .pt 6 true],
        outs := [.r64 2 (.ite (.eq (p 5) (lt64 (.mod ["S64"]) (pair 3) (pair 4))) (pair 3) (pair 4))] }] },
  { op := "VIMNMX", uniform := false, cases := mnmxCases ++ packedMnmxCases },
  { op := "IDP", uniform := false, cases := idpCases },
  { op := "SGXT", uniform := true, cases := [
      -- `SGXT[.U32] Rd, a, n`: the low n bits of a (n the low byte of the operand), sign- (or zero-)
      -- extended; n ≥ 32 keeps a.
      { lets := [.low (s 2) 8, .shlLow 1 (.var 0) 33, .and (s 1) (.sub (.var 1) 1)],
        outs := [.r 0 (.ite (.lt 31 (.var 0)) (s 1)
          (.ite (.and (.and (not1 (.mod ["U32"])) (.lt 0 (.var 0)))
                  (.and (.shrBy (.var 2) (.ite (.lt 0 (.var 0)) (.sub (.var 0) 1) 0)) 1))
            (.var 2 + .sub (.lit (2 ^ 32)) (.var 1)) (.var 2)))] }] },
  { op := "IADD", uniform := false, cases := [
      -- `IADD.64 Rd, a, b` (sm_100 on): the 64-bit sum of register pairs, or a pair and a sign-extended immediate.
      { need := ["64"], outs := [.r64 0 (pair 1 + pair 2)] }] },
  { op := "BMSK", uniform := true, cases := [
      -- `BMSK[.W] Rd, pos, width` (PTX `bmsk`): `width` ones from bit `pos`; `.W` wraps both to 0-31,
      -- otherwise they clamp at 32.
      { lets := [.ite (.mod ["W"]) (.low (s 1) 5) (.ite (.lt 32 (s 1)) 32 (s 1)),
                 .ite (.mod ["W"]) (.low (s 2) 5) (.ite (.lt 32 (s 2)) 32 (s 2)),
                 .ite (.lt 32 (.var 0 + .var 1)) 32 (.var 0 + .var 1)],
        outs := [.r 0 (.low (.sub (.shlLow 1 (.var 2) 33) (.shlLow 1 (.var 0) 33)) 32)] }] },
  { op := "VABSDIFF", uniform := false, cases := [
      -- `VABSDIFF.{U32|S32} Rd, a, b, c`: |a − b| + c (PTX `sad`); signed, the operands biased by 2^31.
      { lets := [.ite (.mod ["S32"]) (.xor (s 1) 0x80000000) (s 1), .ite (.mod ["S32"]) (.xor (s 2) 0x80000000) (s 2)],
        outs := [.r 0 (.ite (.lt (.var 0) (.var 1)) (.sub (.var 1) (.var 0)) (.sub (.var 0) (.var 1)) + s 3)] }] },
  { op := "VABSDIFF4", uniform := false, cases := [
      -- `VABSDIFF4.U8[.ACC] Rd, a, b, c`: per byte |a − b| (PTX `vabsdiff4`, every byte selected); `.ACC`, the
      -- four summed and added to c (inferred, checked by tests/diff misc).
      { need := ["U8"],
        lets := (List.range 4).map fun k =>
          let x := Ex.low (.shr (s 1) (8 * k)) 8; let y := Ex.low (.shr (s 2) (8 * k)) 8
          .ite (.lt x y) (.sub y x) (.sub x y),
        outs := [.r 0 (.ite (.mod ["ACC"]) (s 3 + .var 0 + .var 1 + .var 2 + .var 3)
          (.var 0 + .mul (.var 1) (.lit (2 ^ 8)) + .mul (.var 2) (.lit (2 ^ 16)) + .mul (.var 3) (.lit (2 ^ 24))))] }] },
  { op := "I2I", uniform := false, cases :=
      -- `I2I.{S8|U8|S16|U16}.{S32|U32}.SAT Rd, a` (PTX `cvt.sat`): a clamped to the narrow type, then extended
      -- to 32 bits by its sign.
      narrowTypes.flatMap fun (d, ds, dw) => [("S32", true), ("U32", false)].map fun (sty, ss) =>
        { need := ["SAT"], guards := [.modAt 0 d, .modAt 1 sty],
          lets := [clampTo ss ds dw (s 1)],
          outs := [.r 0 (if ds then .ite (.lt (.lit (2 ^ (dw - 1) - 1)) (.var 0)) (.var 0 + .lit (2 ^ 32 - 2 ^ dw)) (.var 0)
                         else .var 0)] } },
  { op := "I2IP", uniform := false, cases :=
      -- `I2IP.{S8|U8|S16|U16}.S32.SAT Rd, a, b, c` (PTX `cvt.pack.sat`): a and b clamped to the narrow type, b in
      -- the low bits and a above it, the rest of the word c's low bits (no c for 16-bit types).
      (narrowTypes.filter (·.2.2 ≤ 16)).map fun (d, ds, dw) =>
        { need := ["SAT"], guards := [.modAt 0 d],
          outs := [.r 0 (.low (clampTo true ds dw (s 2) + .mul (clampTo true ds dw (s 1)) (.lit (2 ^ dw)) +
            (if dw == 16 then 0 else .mul (s 3) (.lit (2 ^ (2 * dw))))) 32)] } },
  -- `P2R Rd, PR, Ra, mask`: Rd = (Ra & ~mask) | (P0–P6 as bits & mask); `UP2UR URd, UPR, URa, mask` (sm_100a):
  -- UP0–UP6. `.B1`–`.B3` place the predicates and the mask in that byte of Rd instead.
  { op := "P2R", uniform := false, cases := p2rCases },
  { op := "UP2UR", uniform := false, cases := p2rCases },
  { op := "R2P", uniform := false, cases := [
      -- `R2P PR, Ra, mask`: P0–P6 under the mask take Ra's bits (`Ra.B1`–`.B3`, that byte's).
      { outs := [.preds (s 2) (.src (.lowW 1 8))] }] },
  { op := "FSEL", uniform := false, cases := [
      -- `FSEL Rd, a, b, P`: a when P holds, else b, the words as the sign modifiers leave them.
      { outs := [.r 0 (.ite (p 3) (fsrc 1) (fsrc 2))] }] },
  { op := "FMNMX", uniform := false, cases := [
      -- `FMNMX[.FTZ][.NAN] Rd, a, b, P`: the minimum when P holds, else the maximum (`fmnmxF`), the inputs
      -- flushed under `.FTZ`.
      { lets := [flushF f32w (.mod ["FTZ"]) (fsrc 1), flushF f32w (.mod ["FTZ"]) (fsrc 2)],
        outs := [.r 0 (fmnmxF f32w (p 3) (.mod ["NAN"]) (.var 0) (.var 1))] }] },
  { op := "FMNMX3", uniform := false, cases := [
      -- `FMNMX3[.FTZ][.NAN] Rd, a, b, c, P` (sm_100a): FMNMX of a and b, then of that and c (inferred;
      -- tests/sass diff-cube).
      { lets := [flushF f32w (.mod ["FTZ"]) (fsrc 1), flushF f32w (.mod ["FTZ"]) (fsrc 2),
                 flushF f32w (.mod ["FTZ"]) (fsrc 3), fmnmxF f32w (p 4) (.mod ["NAN"]) (.var 0) (.var 1)],
        outs := [.r 0 (fmnmxF f32w (p 4) (.mod ["NAN"]) (.var 3) (.var 2))] }] },
  { op := "FSETP", uniform := false, cases := [
      -- `FSETP.cmp.bop[.FTZ] Pd, Pq, a, b, Pc`: Pd = (a cmp b) bop Pc, Pq = ¬(a cmp b) bop Pc, the operands
      -- flushed under `.FTZ` (as `ISETP`'s).
      { guards := [.mod0In (cmpNames ++ ["T", "F"]), .modAny ["AND", "OR", "XOR"]],
        lets := [flushF f32w (.mod ["FTZ"]) (fsrc 2), flushF f32w (.mod ["FTZ"]) (fsrc 3)] ++
          fcmpLets f32w (fun n => .mod0 n) 2 (.var 0) (.var 1),
        outs := [.p 0 (pbop (.var 5) (p 4)), .p 1 (pbop (not1 (.var 5)) (p 4))] }] },
  { op := "FCHK", uniform := false, cases := [
      -- `FCHK Pd, a, b`: whether a fast division a / b may be inexact. NVIDIA does not document the condition; this
      -- is a conservative one (inferred): the fast path only for normal (or zero) a and normal b whose exponents
      -- (biased, `e - 127` within ±100: 27…227) and their difference stay within 100. The differential tests check
      -- the quotients, which are exact either way.
      let normal (e : Ex) : Ex := .and (not1 (.eq e 0)) (not1 (.eq e 255))
      let inRange (e : Ex) : Ex := .and (not1 (.lt e 27)) (not1 (.lt 227 e))
      let (ea, eb) : Ex × Ex := (.var 2, .var 3)
      { lets := [fsrc 1, fsrc 2, .and (.shr (.var 0) 23) 255, .and (.shr (.var 1) 23) 255],
        outs := [.p 0 (not1 (.and (normal eb) (.or (.eq (.and (.var 0) 0x7fffffff) 0)
          (.and (normal ea) (.and (inRange ea) (.and (inRange eb)
            (.and (not1 (.lt (eb + 100) ea)) (not1 (.lt (ea + 100) eb)))))))))] }] },
  { op := "DSETP", uniform := false, cases := [
      -- `DSETP.cmp.bop Pd, Pq, a, b, Pc`: FSETP's on binary64, nothing flushed.
      { guards := [.mod0In (cmpNames ++ ["T", "F"]), .modAny ["AND", "OR", "XOR"]],
        lets := [.src (.d 2), .src (.d 3)] ++ fcmpLets f64w (fun n => .mod0 n) 2 (.var 0) (.var 1),
        outs := [.p 0 (pbop (.var 5) (p 4)), .p 1 (pbop (not1 (.var 5)) (p 4))] }] ++
      -- `DSETP.MIN|MAX.AND Pd, Pq, a, b, PT` (`min`/`max.f64` before sm_100): Pd selects a (a NaN loses to a number;
      -- of equals, max takes a unless it is -0, min only when it is), Pq that both are NaN (tests/diff f64ops).
      [("MAX", true), ("MIN", false)].map fun (m, isMax) =>
        let neg : Ex := .lt (.lit (2 ^ 63 - 1)) (.var 0)
        { guards := [.mod0In [m]],
          lets := [.src (.d 2), .src (.d 3), keyF f64w false (.var 0), keyF f64w false (.var 1)],
          outs := [.p 0 (.ite (nanF f64w (.var 1)) 1 <| .ite (nanF f64w (.var 0)) 0 <|
                          .ite (.eq (.var 2) (.var 3)) (if isMax then not1 neg else neg)
                            (if isMax then .lt (.var 3) (.var 2) else .lt (.var 2) (.var 3))),
                   .p 1 (.and (nanF f64w (.var 0)) (nanF f64w (.var 1)))] } },
  { op := "FSET", uniform := false, cases := [
      -- `FSET[.BF].cmp.bop[.FTZ] Rd, a, b, Pc` (PTX `set.cmp.f32`): (a cmp b) bop Pc as 1.0 with `.BF`, as all
      -- ones without; 0 otherwise.
      { guards := [.modAny (cmpNames ++ ["T", "F"]), .modAny ["AND", "OR", "XOR"]],
        lets := [flushF f32w (.mod ["FTZ"]) (fsrc 1), flushF f32w (.mod ["FTZ"]) (fsrc 2)] ++
          fcmpLets f32w (fun n => .mod [n]) 2 (.var 0) (.var 1),
        outs := [.r 0 (.ite (pbop (.var 5) (p 3)) (.ite (.mod ["BF"]) 0x3F800000 0xFFFFFFFF) 0)] }] },
  -- `HMNMX2[.BF16_V2][.NAN] Rd, a, b, P` and `VHMNMX[.BF16_V2][.NAN] Rd, a, b, c, P` (sm_90's three-input
  -- `min`/`max.{f16x2|bf16x2}`): per half, the minimum (of the two, or of the three, pairwise) when P holds,
  -- else the maximum; a NaN propagates with `.NAN`, else loses to a number.
  { op := "HMNMX2", uniform := false, cases := [(bf16w, true), (f16w, false)].map fun (f, bf) =>
      let m (a b : Ex) : Ex := fmnmxF f (p 3) (.mod ["NAN"]) a b
      { need := if bf then ["BF16_V2"] else [], forbid := if bf then [] else ["BF16_V2"],
        lets := [h2 1, h2 2],
        outs := [.r 0 (packH (m (hiH (.var 0)) (hiH (.var 1))) (m (loH (.var 0)) (loH (.var 1))))] } },
  { op := "VHMNMX", uniform := false, cases := [(bf16w, true), (f16w, false)].map fun (f, bf) =>
      let m (a b : Ex) : Ex := fmnmxF f (p 4) (.mod ["NAN"]) a b
      { need := if bf then ["BF16_V2"] else [], forbid := if bf then [] else ["BF16_V2"],
        lets := [h2 1, h2 2, h2 3, m (hiH (.var 0)) (hiH (.var 1)), m (loH (.var 0)) (loH (.var 1))],
        outs := [.r 0 (packH (m (.var 3) (hiH (.var 2))) (m (.var 4) (loH (.var 2))))] } },
  -- `HSETP2[.BF16_V2].cmp[.FTZ].bop Pd, Pq, a, b, Pc` (PTX `setp.{f16x2,bf16x2} p|q`): Pd from the low halves,
  -- Pq from the high halves, each combined with Pc. `HSET2[.BF][.BF16_V2].cmp[.FTZ].bop Rd, a, b, Pc` (PTX
  -- `set.cmp.{u32|f16x2}.f16x2`): per half the comparison combined with Pc, as all ones, or with `.BF` as 1.0
  -- of the halves' format, or 0. `.FTZ` flushes subnormal halves first.
  { op := "HSETP2", uniform := false, cases := [(bf16w, true), (f16w, false)].map fun (f, bf) =>
      let fl (v : Ex) : Ex := flushF f (.mod ["FTZ"]) v
      { need := if bf then ["BF16_V2"] else [], forbid := ["H_AND"] ++ (if bf then [] else ["BF16_V2"]),
        guards := [.modAny cmpNames, .modAny ["AND", "OR", "XOR"]],
        lets := [h2 2, h2 3, fl (loH (.var 0)), fl (loH (.var 1)), fl (hiH (.var 0)), fl (hiH (.var 1))] ++
          fcmpLets f (fun n => .mod [n]) 6 (.var 2) (.var 3) ++ fcmpLets f (fun n => .mod [n]) 10 (.var 4) (.var 5),
        outs := [.p 0 (pbop (.var 9) (p 4)), .p 1 (pbop (.var 13) (p 4))] } },
  { op := "HSET2", uniform := false, cases := [(bf16w, true), (f16w, false)].map fun (f, bf) =>
      let fl (v : Ex) : Ex := flushF f (.mod ["FTZ"]) v
      let one : Ex := .ite (.mod ["BF"]) (.lit (if bf then 0x3f80 else 0x3c00)) 0xffff
      { need := if bf then ["BF16_V2"] else [], forbid := if bf then [] else ["BF16_V2"],
        guards := [.modAny cmpNames, .modAny ["AND", "OR", "XOR"]],
        lets := [h2 1, h2 2, fl (loH (.var 0)), fl (loH (.var 1)), fl (hiH (.var 0)), fl (hiH (.var 1))] ++
          fcmpLets f (fun n => .mod [n]) 6 (.var 2) (.var 3) ++ fcmpLets f (fun n => .mod [n]) 10 (.var 4) (.var 5),
        outs := [.r 0 (packH (.ite (pbop (.var 13) (p 3)) one 0) (.ite (pbop (.var 9) (p 3)) one 0))] } },
  -- `I2F[.F16|.BF16|.F64][.type][.RZ|.RM|.RP] Rd, Ra` and `I2FP.F32.{S32|U32}[…]` (PTX `cvt.rn.f*.s*`): an integer
  -- (binary32 and S32 unless named; 8 and 16 bits the byte or half Ra selects, 64 the pair) rounded to the float
  -- (`NV.Num.ofInt`), to nearest even unless named; binary16 and bfloat16 in the low half, binary64 in the pair.
  { op := "I2F", uniform := false, cases := i2fCases },
  { op := "F2I", uniform := false, cases := f2iCases },
  { op := "FRND", uniform := false, cases := frndCases },
  { op := "F2F", uniform := false, cases := f2fCases },
  { op := "I2FP", uniform := false, cases := i2fCases },
  { op := "POPC", uniform := true, cases := [{ outs := [.r 0 (.popc (s 1))] }] },
  { op := "BREV", uniform := true, cases := [{ outs := [.r 0 (.brev (s 1))] }] },
  { op := "FLO", uniform := true, cases := [
      -- `FLO.U32[.SH]`: the index of the highest set bit, or (`.SH`) its distance from bit 31; all ones
      -- when there is none.
      { forbid := ["S32"], lets := [.msb (s 1)],
        outs := [.r 0 (.ite (.eq (.var 0) 0xffffffff) 0xffffffff
          (.ite (.mod ["SH"]) (.xor (.var 0) 31) (.var 0)))] }] },
  { op := "IABS", uniform := false, cases := [
      { outs := [.r 0 (.ite (.lt 0x7fffffff (s 1)) (.low (.add (.xor (s 1) 0xffffffff) 1) 32) (s 1))] }] }]

/-! ## Choosing a case -/

/-- Whether the instruction meets the guard. -/
def Guard.holds (i : Instr) : Guard → Bool
  | .preds from_ count => ((i.operands.toList.drop from_).takeWhile Exec.isPred).length == count
  | .isPred n yes => (i.operands[n]?.map Exec.isPred).getD false == yes
  | .neg n yes =>
    (match i.operands[n]? with | some (.reg _ m) => m.neg && !m.not | some (.neg _) => true | _ => false) == yes
  | .inv n yes =>
    (match i.operands[n]? with | some (.reg _ m) => m.not | some (.not _) => true | _ => false) == yes
  | .isReg n yes =>
    (match i.operands[n]? with | some (.reg ⟨.r, _⟩ _) | some (.reg ⟨.ur, _⟩ _) => true | _ => false) == yes
  | .pt n negated =>
    match i.operands[n]? with
    | some (.reg ⟨.p, 7⟩ m) | some (.reg ⟨.up, 7⟩ m) => m.not == negated
    | _ => false
  | .imm n v => i.operands[n]? == some (.imm v.toUInt64)
  | .operands n => i.operands.size == n
  | .modAny names => names.any i.hasMod
  | .mod0In names => names.contains (i.mods[0]?.getD "")
  | .modAt k name => i.mods[k]? == some name
  | .noMods => i.mods.isEmpty
  | .modsIn names seq => (i.mods.toList.filter names.contains) == seq

def Case.fits (c : Case) (i : Instr) : Bool :=
  c.need.all i.hasMod && !c.forbid.any i.hasMod && c.guards.all (·.holds i)

/-- The rule of the instruction's opcode (a `U` opcode, its vector form's where that has one). -/
def ruleOf (opcode : String) : Option Rule :=
  match rules.find? (·.op == opcode) with
  | some r => some r
  | none => if opcode.startsWith "U" then
      (rules.find? (·.op == (opcode.drop 1).toString)).filter (·.uniform) else none

/-- The case that decides the instruction, if a rule covers it. -/
def caseOf (i : Instr) : Option Case := do
  (← ruleOf i.opcode).cases.find? (·.fits i)

/-! ## Evaluation -/

/-- An operand read for one lane. -/
abbrev Reader := Src → Option Nat

def popc32 (v : Nat) : Nat := (List.range 32).countP fun b => (v >>> b) % 2 == 1
def brev32 (v : Nat) : Nat := (List.range 32).foldl (fun acc b => if (v >>> b) % 2 == 1 then acc ||| (1 <<< (31 - b)) else acc) 0
def msb32 (v : Nat) : Nat := ((List.range 32).reverse.find? fun b => (v >>> b) % 2 == 1).getD (2 ^ 32 - 1)

/-- Two compiled values combined. -/
def bin2 (op : Nat → Nat → Nat) (fa fb : Reader → Array Nat → Option Nat) : Reader → Array Nat → Option Nat :=
  fun rd vs => do pure (op (← fa rd vs) (← fb rd vs))

/-- An expression compiled for the instruction (its modifier tests fixed): from the lane's reader and
the case's earlier bindings to the value. -/
def Ex.compile (i : Instr) : Ex → (Reader → Array Nat → Option Nat)
  | .src s => fun rd _ => rd s
  | .lit v => fun _ _ => some v
  | .mod ns => let v := if ns.any i.hasMod then 1 else 0; fun _ _ => some v
  | .mod0 n => let v := if i.mods[0]? == some n then 1 else 0; fun _ _ => some v
  | .var k => fun _ vs => vs[k]?
  | .add a b => bin2 (· + ·) (a.compile i) (b.compile i)
  | .mul a b => bin2 (· * ·) (a.compile i) (b.compile i)
  | .sub a b => bin2 (· - ·) (a.compile i) (b.compile i)
  | .and a b => bin2 (· &&& ·) (a.compile i) (b.compile i)
  | .or a b => bin2 (· ||| ·) (a.compile i) (b.compile i)
  | .xor a b => bin2 (· ^^^ ·) (a.compile i) (b.compile i)
  | .shr a k => let f := a.compile i; fun rd vs => (f rd vs).map (· >>> k)
  | .shrBy a b => bin2 (fun x y => if y ≥ 64 then 0 else x >>> y) (a.compile i) (b.compile i)
  | .low a k => let f := a.compile i; fun rd vs => (f rd vs).map (· % 2 ^ k)
  | .shlLow a b k => bin2 (fun x y => if y ≥ k then 0 else (x <<< y) % 2 ^ k) (a.compile i) (b.compile i)
  | .lt a b => bin2 (fun x y => if x < y then 1 else 0) (a.compile i) (b.compile i)
  | .eq a b => bin2 (fun x y => if x == y then 1 else 0) (a.compile i) (b.compile i)
  | .ite c a b =>
    let fc := c.compile i; let fa := a.compile i; let fb := b.compile i
    fun rd vs => do if (← fc rd vs) != 0 then fa rd vs else fb rd vs
  | .lop3 a b c lut =>
    let fa := a.compile i; let fb := b.compile i; let fc := c.compile i; let fl := lut.compile i
    fun rd vs => do
      pure (Exec.lop3 (← fa rd vs).toUInt32 (← fb rd vs).toUInt32 (← fc rd vs).toUInt32 (← fl rd vs).toUInt32).toNat
  | .prmt a b sel =>
    let fa := a.compile i; let fb := b.compile i; let fs := sel.compile i
    fun rd vs => do pure (Exec.prmt (← fa rd vs).toUInt32 (← fb rd vs).toUInt32 (← fs rd vs).toUInt32).toNat
  | .shf left signed wide wrap hi lo hiw sh =>
    let flag (f : Reader → Array Nat → Option Nat) : Bool := (f (fun _ => none) #[]).getD 0 != 0
    let (l, sg, w, wp, h) := (flag (left.compile i), flag (signed.compile i), flag (wide.compile i),
      flag (wrap.compile i), flag (hi.compile i))
    let fa := lo.compile i; let fb := hiw.compile i; let fs := sh.compile i
    fun rd vs => do pure (Exec.shf l sg w wp h (← fa rd vs).toUInt32 (← fb rd vs).toUInt32 (← fs rd vs).toUInt32).toNat
  | .popc a => let f := a.compile i; fun rd vs => (f rd vs).map popc32
  | .brev a => let f := a.compile i; fun rd vs => (f rd vs).map brev32
  | .msb a => let f := a.compile i; fun rd vs => (f rd vs).map msb32

/-- A case compiled for the instruction: from the lane's reader to its writes. -/
def Case.compile (c : Case) (i : Instr) : Nat → Reader → Option (List Write) :=
  let lets := c.lets.map (·.compile i)
  let outs : List (Nat → Reader → Array Nat → Option (List Write)) := c.outs.map fun
    | .r d e => let f := e.compile i; fun l rd vs => do Exec.wr (whole i d) l ((← f rd vs) % 2 ^ 32).toUInt32
    | .r64 d e => let f := e.compile i; fun l rd vs => do Exec.wr64 (whole i d) l ((← f rd vs) % 2 ^ 64).toUInt64
    | .p d e => let f := e.compile i; fun l rd vs => do Exec.wrP (whole i d) l ((← f rd vs) != 0)
    | .preds m b =>
      let fm := m.compile i; let fb := b.compile i
      fun l rd vs => do
        let mask ← fm rd vs; let bits ← fb rd vs
        pure ((List.range 7).filterMap fun k =>
          if (mask >>> k) % 2 == 1 then some (Write.p k (lane32 l) ((bits >>> k) % 2 == 1)) else none)
  fun l rd => do
    let mut vs : Array Nat := #[]
    for f in lets do vs := vs.push (← f rd vs)
    let mut ws : List Write := []
    for f in outs do ws := ws ++ (← f l rd vs)
    return ws

/-! ## The lifter's C -/

/-- The bits an expression's value needs at most, its case's bindings of the widths `ws`. -/
def Ex.widthIn (ws : Array Nat) : Ex → Nat
  | .src (.s _) | .src (.hi _) => 32
  | .src (.t _) => 33
  | .src (.pair _) | .src (.wide _) => 64
  | .src (.p _) | .mod _ | .mod0 _ | .lt _ _ | .eq _ _ => 1
  | .src .pr => 7
  | .src (.f _) | .src (.h2 _) => 32
  | .src (.d _) => 64
  | .src (.lowW _ w) => if w == 64 then 64 else 32
  | .lit v => max 1 (Nat.log2 v + 1)
  | .var k => ws.getD k 128
  | .add a b => max (a.widthIn ws) (b.widthIn ws) + 1
  | .mul a b => (a.widthIn ws) + (b.widthIn ws)
  | .sub a _ => (a.widthIn ws)
  | .and a b => min (a.widthIn ws) (b.widthIn ws)
  | .or a b | .xor a b => max (a.widthIn ws) (b.widthIn ws)
  | .shr a k => (a.widthIn ws) - min k ((a.widthIn ws) - 1)
  | .shrBy a _ => (a.widthIn ws)
  | .low a k => min (a.widthIn ws) k
  | .shlLow _ _ k => k
  | .ite _ a b => max (a.widthIn ws) (b.widthIn ws)
  | .lop3 .. | .prmt .. | .shf .. | .brev _ | .msb _ => 32
  | .popc _ => 6

/-- The C type of a value of `w` bits. -/
def cType (w : Nat) : String :=
  if w ≤ 32 then "uint32_t" else if w ≤ 64 then "uint64_t" else "unsigned __int128"

def cLit (v : Nat) : String :=
  if v < 2 ^ 32 then s!"{v}u" else if v < 2 ^ 64 then s!"{v}ull"
  else s!"((unsigned __int128){v / 2 ^ 64}ull << 64 | {v % 2 ^ 64}ull)"

/-- A binary operation as C, in the type of its value's width `w`. -/
def cBin (w : Nat) (op a b : String) : String :=
  s!"(({cType w}){a} {op} ({cType w}){b})"

/-- The expression as C, its value in `cType` of its width (bindings `_v0`… of the widths `ws`): operands
are `{s:N}`, `{t:N}`, `{hi:N}`, `{pair:N}`, `{wide:N}`, `{p:N}` and modifier tests `{mod:A,B}`, `{mod0:A}`, which the
lifter fills (`tools/lift/lift.py`'s `rule_c`). -/
def Ex.toC (ws : Array Nat) : Ex → String
  | .src (.s n) => s!"\{s:{n}}" | .src (.t n) => s!"\{t:{n}}" | .src (.hi n) => s!"\{hi:{n}}"
  | .src (.pair n) => s!"\{pair:{n}}" | .src (.wide n) => s!"\{wide:{n}}"
  | .src (.p n) => s!"(\{p:{n}} ? 1u : 0u)"
  | .src .pr => "{pr:}" | .src (.lowW n w) => s!"\{low:{n}:{w}}" | .src (.f n) => s!"\{f:{n}}"
  | .src (.h2 n) => s!"\{h2:{n}}" | .src (.d n) => s!"\{d:{n}}"
  | .lit v => cLit v
  | .mod ns => s!"(\{mod:{",".intercalate ns}} ? 1u : 0u)"
  | .mod0 n => s!"(\{mod0:{n}} ? 1u : 0u)"
  | .var k => s!"_v{k}"
  | e@(.add a b) => cBin (e.widthIn ws) "+" (a.toC ws) (b.toC ws)
  | e@(.mul a b) => cBin (e.widthIn ws) "*" (a.toC ws) (b.toC ws)
  | e@(.sub a b) => cBin (e.widthIn ws) "-" (a.toC ws) (b.toC ws)
  | e@(.and a b) => cBin (e.widthIn ws) "&" (a.toC ws) (b.toC ws)
  | e@(.or a b) => cBin (e.widthIn ws) "|" (a.toC ws) (b.toC ws)
  | e@(.xor a b) => cBin (e.widthIn ws) "^" (a.toC ws) (b.toC ws)
  -- A shift past the operand's width is 0 (its value is below 2 ^ width), never C's shift by its type's width or more,
  -- which is undefined: a 32-bit operand's `>> 32` (`msb64`'s high word, I2FP.F32.U32's) kept the operand on the GPU,
  -- and the lifted conversion of 1 gave 2.0.
  | e@(.shr a k) =>
    if k ≥ a.widthIn ws then s!"(({cType (e.widthIn ws)})0u)"
    else s!"(({cType (e.widthIn ws)})({a.toC ws} >> {k}))"
  | .shrBy a b =>
    let t := cType (a.widthIn ws)
    let lim := if a.widthIn ws ≤ 32 then 32 else 64
    s!"(({b.toC ws}) >= {lim}u ? ({t})0 : ({t})({a.toC ws} >> ({b.toC ws})))"
  | e@(.low a k) => s!"(({cType (e.widthIn ws)})({a.toC ws} & {cLit (2 ^ k - 1)}))"
  | .shlLow a b k =>
      let t := cType (k + 64)
      s!"({b.toC ws} >= {k}u ? ({cType k})0 : ({cType k})((({t}){a.toC ws} << {b.toC ws}) & {cLit (2 ^ k - 1)}))"
  | .lt a b =>
    let t := cType (max (a.widthIn ws) (b.widthIn ws))
    s!"(({t}){a.toC ws} < ({t}){b.toC ws} ? 1u : 0u)"
  | .eq a b =>
    let t := cType (max (a.widthIn ws) (b.widthIn ws))
    s!"(({t}){a.toC ws} == ({t}){b.toC ws} ? 1u : 0u)"
  | e@(.ite c a b) =>
    let t := cType (e.widthIn ws)
    s!"({c.toC ws} ? ({t}){a.toC ws} : ({t}){b.toC ws})"
  | .lop3 a b c l => s!"lop3((uint32_t){a.toC ws}, (uint32_t){b.toC ws}, (uint32_t){c.toC ws}, (uint32_t){l.toC ws})"
  | .prmt a b sel => s!"prmt((uint32_t){a.toC ws}, (uint32_t){b.toC ws}, (uint32_t){sel.toC ws})"
  | .shf l sg w wr h lo hiw sh =>
    s!"shf({l.toC ws} != 0u, {sg.toC ws} != 0u, {w.toC ws} != 0u, {wr.toC ws} != 0u, {h.toC ws} != 0u, " ++
      s!"(uint32_t){lo.toC ws}, (uint32_t){hiw.toC ws}, (uint32_t){sh.toC ws})"
  | .popc a => s!"(uint32_t)__popc((uint32_t){a.toC ws})"
  | .brev a => s!"__brev((uint32_t){a.toC ws})"
  | .msb a => s!"(((uint32_t){a.toC ws}) == 0u ? 0xffffffffu : 31u - (uint32_t)__clz((uint32_t){a.toC ws}))"

end NV.SASS.Rule
