import NV.Pow

/-!
# Taking a part out of a value

To change a part of a value in place (an array's element, a structure's field), the program takes it
out, leaving a placeholder, and puts the changed one back: while the value still holds it, a change
copies it and everything it holds. Written as `let x := a[i]!` then `a := a.set! i default` (or
`s := { s with f := default }`), the compiler moves the placeholder's write into the branch that
next reads the value, past the change when the change is a call whose result is matched (`←`,
`let some … | …`). `takeAt` and `takeField` are not inlined, so what follows sees their results
only: the part out, and the value without it.
-/

namespace NV

/-- Element `i` of `a`, and `a` with `v` in its place. -/
@[noinline] def takeAt {α : Type} (a : Array α) (i : Nat) (v : α) : α × Array α := a.swapAt! i v

/-- A part of `s`, `get s`, and `s` with that part emptied, `clear s`. -/
@[noinline] def takeField {σ α : Type} (s : σ) (get : σ → α) (clear : σ → σ) : α × σ := (get s, clear s)

end NV
