import Lean

/-!
# Definitional equalities the kernel checks

`kernel_rfl name : ∀ xs, lhs = rhs` declares the theorem with proof `fun xs => rfl`, type-checked by
the kernel alone. The kernel unfolds definitions by well-founded recursion, which the elaborator's
definitional unfolding keeps sealed, so an instruction's semantics on a state whose loaded values are
variables reduces there and not in `rfl` or `decide` (`decide +kernel` needs a closed statement).
The theorem is an ordinary one: its proof is `rfl`, and it depends on no axiom the kernel did not
check.
-/

open Lean Elab Command Meta in
elab "kernel_rfl " id:ident " : " t:term : command => do
  liftTermElabM do
    let ty ← Term.elabType t
    Term.synthesizeSyntheticMVarsNoPostponing
    let ty ← instantiateMVars ty
    let pf ← forallTelescope ty fun xs body => do
      let some (_, _, rhs) := body.eq? | throwError "kernel_rfl: not an equality"
      mkLambdaFVars xs (← mkEqRefl rhs)
    addDecl (Declaration.thmDecl { name := (← getCurrNamespace) ++ id.getId, levelParams := [], type := ty, value := pf })
