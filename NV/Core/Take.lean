/-!
# Taking an element out of an array

To change an element of an array in place, the program takes it out (leaving a placeholder) and puts
the changed one back: while the array still holds it, a change copies it and everything it holds.
Written as `let x := a[i]!` then `a := a.set! i default`, the compiler may move the `set!` past the
change, since nothing the change reads depends on it. `takeAt` is not inlined, so what follows sees
its result only: the element out, and the array without it.
-/

namespace NV

/-- Element `i` of `a`, and `a` with `v` in its place. -/
@[noinline] def takeAt {α : Type} (a : Array α) (i : Nat) (v : α) : α × Array α := a.swapAt! i v

end NV
