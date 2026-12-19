import MerlinLib.KernelIR.Semantics

/-!
`hoist_config` from `merlin.compiler.schedule.kernel_ir.primitives`: lift a configuration call out
of the loop that encloses it. The model follows the Python's checks and rebuild; failure messages
are abbreviated and there is no differential test yet.

The semantics reads the IR's own configuration vocabulary (`IR.effect`): a call that only `sets`
integer configuration is a pure write, which is exactly what `hoist_config` requires of the call
it moves; any other call is an ordered call that reads its `assumes` and writes its `sets`.
Under that semantics the primitive does not preserve behaviour: its clash check looks only at
calls directly in the loop body, and it ignores statements that run before the hoisted call.
-/
namespace Merlin.KernelIR.Primitives
open Merlin.KernelIR

inductive Failure where
  | notApplicable (message : String)
  | primitive (message : String)
deriving Repr

abbrev Rewrite := Except Failure

def isLoop (var : String) : Stmt → Bool
  | .loop v .. => v == var
  | .call _ => false

def loopBody : Stmt → List Stmt
  | .loop _ _ body .. => body
  | .call _ => []

/-- `_one_loop`: the single loop named `var` at this level. -/
def oneLoop (here : List Stmt) (var : String) : Rewrite (List Stmt) :=
  match here.filter (isLoop var) with
  | [s] => pure (loopBody s)
  | [] => throw (.notApplicable s!"no loop {var} at this level")
  | _ => throw (.primitive s!"sibling loops at this level are named {var}")

def withBody (s : Stmt) (body : List Stmt) : Stmt :=
  match s with
  | .loop v n _ ia ys rs => .loop v n body ia ys rs
  | .call c => .call c

/-- `_rebuild`: `body` with the sub-body at `path` replaced. -/
def rebuild : List Stmt → List String → List Stmt → Rewrite (List Stmt)
  | _, [], inner => pure inner
  | body, v :: rest, inner => do
    let _ ← oneLoop body v
    body.mapM fun s => if isLoop v s then return withBody s (← rebuild (loopBody s) rest inner) else pure s

/-- `_insert_before_loop`. -/
def insertBeforeLoop : List Stmt → List String → Stmt → List Stmt
  | body, [], _ => body
  | body, [v], stmt => body.flatMap fun s => if isLoop v s then [stmt, s] else [s]
  | body, v :: rest, stmt =>
    body.map fun s => if isLoop v s then withBody s (insertBeforeLoop (loopBody s) rest stmt) else s

def hoistConfig (k : Kernel) (loops : List String) (index : Option Nat) : Rewrite Kernel := do
  if loops.isEmpty then throw (.notApplicable "hoist_config needs a cursor inside a loop")
  let body ← loops.foldlM oneLoop k.body
  let some i := index | throw (.notApplicable "hoist_config needs a statement index, not a loop")
  let some target := body[i]? | throw (.notApplicable s!"statement {i} does not exist")
  let .call t := target | throw (.notApplicable "hoist_config applies to a call, not to a loop")
  if t.sets.isEmpty then throw (.notApplicable s!"{t.instr} sets no configuration")
  if !t.args.isEmpty || !t.stages.isEmpty || t.producesToken.isSome || !t.awaits.isEmpty || !t.assumes.isEmpty then
    throw (.notApplicable s!"{t.instr} does more than configure")
  let var := loops.getLast!
  if t.sets.any (fun (_, v) => match v with | .expr e => var ∈ e.vars | _ => false) then
    throw (.notApplicable s!"{t.instr} sets a value that varies with {var}")
  let keys := t.sets.map (·.1)
  let inner := body.eraseIdx i
  if inner.any (fun s => match s with | .call o => o.sets.any (·.1 ∈ keys) | _ => false) then
    throw (.notApplicable s!"another call also sets {keys} inside {var}")
  if inner.isEmpty then throw (.notApplicable s!"{t.instr} is the only statement in {var}")
  let lifted ← rebuild k.body loops inner
  return { k with body := insertBeforeLoop lifted loops (.call t) }

namespace IR

def intPairs (env : Env) (ps : List (String × Value)) : Option (List (String × Int)) :=
  ps.mapM fun (k, v) => match v with
    | .expr e => (e.eval env).map (k, ·)
    | _ => none

/-- The IR's `sets`/`assumes` as configuration effects. -/
def effect (c : Call) (env : Env) : Option StateEffect := do
  let writes ← intPairs env c.sets
  let reads ← intPairs env c.assumes
  let pure := !writes.isEmpty && c.args.isEmpty && c.stages.isEmpty && c.producesToken.isNone && c.awaits.isEmpty &&
    reads.isEmpty
  return { reads, writes, ordered := true, pureWrite := pure }

end IR

/-- A rewrite preserves observable behaviour under the IR's configuration semantics. -/
def Preserves (rewrite : Kernel → Rewrite Kernel) : Prop :=
  ∀ k k', rewrite k = .ok k' →
    ∀ (H : Type) (W : World H) (σ : Config) (hidden : H), k'.observe W IR.effect σ hidden = k.observe W IR.effect σ hidden

namespace Counterexample

def setS (instr : String) (v : Int) : Stmt := .call { instr, sets := [("s", .expr (.const v))] }
def useS (v : Int) : Stmt := .call { instr := "mm", assumes := [("s", .expr (.const v))] }
def loopOf (var : String) (n : Int) (body : List Stmt) : Stmt := .loop var n body [] [] []
def kernel (body : List Stmt) : Kernel := { name := "k", args := [], body }

def world : World Unit := ⟨fun _ _ _ h => h, fun _ _ _ _ _ => 0, fun _ _ _ h => (fun _ => 0, h)⟩

/-- The value of `s` each `mm` instance issues under, from an all-zero start. -/
def seen (k : Kernel) : List Int := (k.observe world IR.effect (fun _ => 0) ()).events.map (·.config "s")

theorem refute (loops : List String) (index : Nat) (k k' : Kernel)
    (h : hoistConfig k loops (some index) = .ok k') (differ : seen k' ≠ seen k) :
    ¬ Preserves (fun k => hoistConfig k loops (some index)) :=
  fun hp => differ (congrArg (fun m => m.events.map (·.config "s")) (hp k k' h Unit world (fun _ => 0) ()))

/-- `for i in 0..2: config_a sets s=1; mm needs s=1; for j in 0..1: config_b sets s=2` -/
def nested : Kernel := kernel [loopOf "i" 2 [setS "config_a" 1, useS 1, loopOf "j" 1 [setS "config_b" 2]]]
def nestedHoisted : Kernel := kernel [setS "config_a" 1, loopOf "i" 2 [useS 1, loopOf "j" 1 [setS "config_b" 2]]]

/-- `config_0 sets s=0; for i in 0..1: mm needs s=0; config_a sets s=1` -/
def earlier : Kernel := kernel [setS "config_0" 0, loopOf "i" 1 [useS 0, setS "config_a" 1]]
def earlierHoisted : Kernel := kernel [setS "config_0" 0, setS "config_a" 1, loopOf "i" 1 [useS 0]]

/-- The model agrees with the Python tests: it lifts a loop-invariant setter ... -/
theorem lifts : hoistConfig (kernel [loopOf "i" 4 [setS "config_ld" 64, useS 64]]) ["i"] (some 0) =
    .ok (kernel [setS "config_ld" 64, loopOf "i" 4 [useS 64]]) := rfl

/-- ... and refuses when another call directly in the loop sets the same key. -/
theorem refuses_direct_clash :
    (hoistConfig (kernel [loopOf "i" 4 [setS "config_a" 64, setS "config_b" 32, useS 32]]) ["i"] (some 0)).isOk = false := by
  decide

end Counterexample

open Counterexample in
/-- A setter of the same key inside a nested loop is not seen by the clash check: after hoisting,
the second iteration's `mm` runs with `s=2` instead of `s=1`. -/
theorem hoist_config_misses_nested_setters : ¬ Preserves (fun k => hoistConfig k ["i"] (some 0)) :=
  refute ["i"] 0 nested nestedHoisted rfl (by decide)

open Counterexample in
/-- A use before the hoisted call saw the value from before the loop on the first iteration; after
hoisting it sees the hoisted value. -/
theorem hoist_config_moves_past_earlier_uses : ¬ Preserves (fun k => hoistConfig k ["i"] (some 1)) :=
  refute ["i"] 1 earlier earlierHoisted rfl (by decide)

end Merlin.KernelIR.Primitives
