import LeanMLIR.Transforms.Rewrite.Rewrite
import MerlinEqSat

namespace Merlin.EqSat.TileRows

structure Config where
  k : Nat
  n : Nat
  operandBits : Nat
  resultBits : Nat
  step : BitVec resultBits → BitVec operandBits → BitVec operandBits → BitVec resultBits
  zero : BitVec resultBits

inductive Lane where | input | output deriving DecidableEq
inductive Ty (p : Config) where
  | rows (kind : Lane) (m : Nat)
  | weights
  deriving DecidableEq

def rowType (p : Config) : Lane → Type
  | .input => Fin p.k → BitVec p.operandBits
  | .output => Fin p.n → BitVec p.resultBits

instance (p : Config) : TyDenote (Ty p) where
  toType
    | .rows t m => Fin m → rowType p t
    | .weights => Fin p.n → Fin p.k → BitVec p.operandBits

inductive Op (p : Config) where
  | dot (m : Nat)
  | slice (t : Lane) (m offset count : Nat) (fits : offset + count ≤ m)
  | concat (t : Lane) (a b : Nat)
  deriving DecidableEq

abbrev dialect (p : Config) : Dialect := ⟨Op p, Ty p, Id⟩

instance (p : Config) : DialectSignature (dialect p) where
  signature
    | .dot m => Signature.mk [.rows .input m, .weights] [] [.rows .output m]
    | .slice t m _ c _ => Signature.mk [.rows t m] [] [.rows t c]
    | .concat t a b => Signature.mk [.rows t a, .rows t b] [] [.rows t (a+b)]

instance (p : Config) : DialectDenote (dialect p) where
  denote
    | .dot _, .cons a (.cons w .nil), .nil =>
        .cons (orderedMatrix p.step (List.finRange p.k) p.zero a w) .nil
    | .slice _ _ off c h, .cons a .nil, .nil => .cons (sliceRows a off c h) .nil
    | .concat _ _ _, .cons a (.cons b .nil), .nil => .cons (concatRows a b) .nil

variable {p : Config}

def dot {Γ : Ctxt (Ty p)} {m}
    (a : Γ.Var (.rows .input m)) (w : Γ.Var .weights) :
    Expr (dialect p) Γ .pure [.rows .output m] :=
  .mk (.dot m) rfl (EffectKind.le_refl _) (.cons a (.cons w .nil)) .nil

def slice {Γ : Ctxt (Ty p)} {t m} (off c : Nat) (h : off + c ≤ m)
    (x : Γ.Var (.rows t m)) : Expr (dialect p) Γ .pure [.rows t c] :=
  .mk (.slice t m off c h) rfl (EffectKind.le_refl _) (.cons x .nil) .nil

def concat {Γ : Ctxt (Ty p)} {t a b}
    (x : Γ.Var (.rows t a)) (y : Γ.Var (.rows t b)) :
    Expr (dialect p) Γ .pure [.rows t (a+b)] :=
  .mk (.concat t a b) rfl (EffectKind.le_refl _) (.cons x (.cons y .nil)) .nil

abbrev Args (p : Config) (a b : Nat) : List (Ty p) := [.rows .input a, .rows .input b, .weights]

def before (p : Config) {a b} (offA countA offB countB : Nat)
    (hA : offA + countA ≤ a) (hB : offB + countB ≤ b) :
    Com (dialect p) (.ofList (Args p a b)) .pure [.rows .output (countA + countB)] :=
  .var (dot ⟨0,rfl⟩ ⟨2,rfl⟩) <|
  .var (dot ⟨2,rfl⟩ ⟨3,rfl⟩) <|
  .var (slice offA countA hA ⟨1,rfl⟩) <|
  .var (slice offB countB hB ⟨1,rfl⟩) <|
  .var (concat ⟨1,rfl⟩ ⟨0,rfl⟩) <| .ret ⟨0,rfl⟩

def after (p : Config) {a b} (offA countA offB countB : Nat)
    (hA : offA + countA ≤ a) (hB : offB + countB ≤ b) :
    Com (dialect p) (.ofList (Args p a b)) .pure [.rows .output (countA + countB)] :=
  .var (slice offA countA hA ⟨0,rfl⟩) <|
  .var (slice offB countB hB ⟨2,rfl⟩) <|
  .var (concat ⟨1,rfl⟩ ⟨0,rfl⟩) <|
  .var (dot ⟨0,rfl⟩ ⟨5,rfl⟩) <| .ret ⟨0,rfl⟩

def rowsRewrite (p : Config) {a b} (offA countA offB countB : Nat)
    (hA : offA + countA ≤ a) (hB : offB + countB ≤ b) :
    PeepholeRewrite (dialect p) (Args p a b) [.rows .output (countA+countB)] where
  lhs := before p offA countA offB countB hA hB
  rhs := after p offA countA offB countB hA hB
  correct := by
    funext V
    let a' := V (t := Ty.rows .input a) ⟨0, rfl⟩
    let b' := V (t := Ty.rows .input b) ⟨1, rfl⟩
    let w := V (t := Ty.weights) ⟨2, rfl⟩
    exact congrArg (fun f => HVector.cons f HVector.nil)
      (orderedDotRows p.step (List.finRange p.k) p.zero a' b' w offA countA offB countB hA hB)
instance (p : Config) : (t : Ty p) → Inhabited (TyDenote.toType t)
  | .weights => inferInstanceAs (Inhabited (Fin p.n → Fin p.k → BitVec p.operandBits))
  | .rows .input m => inferInstanceAs (Inhabited (Fin m → Fin p.k → BitVec p.operandBits))
  | .rows .output m => inferInstanceAs (Inhabited (Fin m → Fin p.n → BitVec p.resultBits))

/-- The upstream contextual theorem lifts this local equality through a verified SSA program. -/
theorem rowsRewriteAt (p : Config) {a b} (offA countA offB countB : Nat)
    (hA : offA + countA ≤ a) (hB : offB + countB ≤ b)
    {Γ : Ctxt (Ty p)} {eff ts} (pos : Nat) (program : Com (dialect p) Γ eff ts) :
    (rewritePeepholeAt (rowsRewrite p offA countA offB countB hA hB) pos program).denote =
      program.denote :=
  denote_rewritePeepholeAt _ pos program

end Merlin.EqSat.TileRows
