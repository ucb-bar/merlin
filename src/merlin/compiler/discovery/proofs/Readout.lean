import MerlinEqSat
import LeanMLIR.Transforms.Rewrite.Rewrite

namespace Merlin.EqSat.SSA

inductive Word where
  | finite
  deriving DecidableEq

structure Unary where
  lo : Int
  hi : Int
  stage : ReadoutStage
  deriving DecidableEq

abbrev D : Dialect where
  Op := Unary
  Ty := Word

instance : DialectSignature D where
  signature _ := .mk [.finite] [] [.finite]

instance : TyDenote D.Ty where
  toType _ := Int

instance (t : D.Ty) : Inhabited (TyDenote.toType t) := inferInstanceAs (Inhabited Int)

instance : DialectDenote D where
  denote op
    | .cons x .nil, .nil => .cons (evalStage op.lo op.hi x op.stage) .nil

def unary {Γ : Ctxt D.Ty} (v : Γ.Var .finite) (lo hi : Int) (s : ReadoutStage) :
    Expr D Γ .pure [.finite] :=
  .mk ⟨lo, hi, s⟩ rfl (EffectKind.le_refl _) (.cons v .nil) .nil

def program {Γ : Ctxt D.Ty} (lo hi : Int) (v : Γ.Var .finite)
    (ss : List ReadoutStage) : Com D Γ .pure [.finite] :=
  match ss with
  | [] => .rets (.cons v .nil)
  | s :: tail =>
    .var (unary v lo hi s) (program lo hi (Ctxt.Var.last Γ .finite) tail)

theorem program_semantics {Γ : Ctxt D.Ty} (lo hi : Int) (v : Γ.Var .finite)
    (ss : List ReadoutStage) (σ : Γ.Valuation) :
    (program lo hi v ss).denote σ = .cons (evalReadout lo hi ss (σ v)) .nil := by
  induction ss generalizing Γ with
  | nil => rfl
  | cons s tail ih =>
    simp only [program, Com.denote_var]
    change (program lo hi (Ctxt.Var.last Γ Word.finite) tail).denote _ = _
    rw [ih]
    rfl

def readoutRewrite (lo hi : Int) (xs ys : List ReadoutStage) (bounds : lo ≤ hi)
    (path : xs.Perm ys) : PeepholeRewrite D [.finite] [.finite] where
  lhs := program lo hi (Ctxt.Var.last ∅ Word.finite) xs
  rhs := program lo hi (Ctxt.Var.last ∅ Word.finite) ys
  correct := by
    funext σ
    rw [program_semantics, program_semantics, evalReadout_perm bounds path]

theorem readout_at {Γ : Ctxt D.Ty} {eff : EffectKind} {ts : List D.Ty}
    (lo hi : Int) (xs ys : List ReadoutStage) (bounds : lo ≤ hi) (path : xs.Perm ys)
    (pos : Nat) (target : Com D Γ eff ts) :
    (rewritePeepholeAt (readoutRewrite lo hi xs ys bounds path) pos target).denote =
      target.denote :=
  denote_rewritePeepholeAt _ _ _

end Merlin.EqSat.SSA
