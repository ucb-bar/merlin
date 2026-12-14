import Std

namespace Merlin.TileSchedule

inductive Step where
  | start
  | load (isWeight : Bool) (buffer row : Nat)
  | preload (weight result : Nat)
  | product (activation : Nat)
  | store (result buffer : Nat)
  | fence
  deriving DecidableEq, Repr

structure Geometry where
  tile : Nat
  scratchRows : Nat
  accumulatorRows : Nat
  inputs : Nat
  outputs : Nat

structure State where
  scratch : List (Nat × Nat) := []
  pending : Option (Nat × Nat) := none
  accumulator : Option (Nat × Nat × Nat) := none
  storePending : Bool := false
  weightLoads : Nat := 0
  results : List (Nat × Nat × Nat) := []

def overlaps (size a b : Nat) : Bool := a < b + size && b < a + size

def execute (g : Geometry) (state : State) : Step → Option State
  | .start => none
  | .load isWeight buffer row => do
      guard (!state.storePending && state.pending.isNone && state.accumulator.isNone &&
             buffer < g.inputs && row + g.tile ≤ g.scratchRows)
      let scratch := state.scratch.filter (fun entry => !overlaps g.tile row entry.1)
      return {state with scratch := (row, buffer) :: scratch,
                         weightLoads := state.weightLoads + if isWeight then 1 else 0}
  | .preload row result => do
      guard (!state.storePending && state.pending.isNone && state.accumulator.isNone &&
             result + g.tile ≤ g.accumulatorRows)
      let weight ← state.scratch.lookup row
      return {state with pending := some (weight, result)}
  | .product row => do
      let (weight, result) ← state.pending
      let activation ← state.scratch.lookup row
      return {state with pending := none, accumulator := some (result, activation, weight)}
  | .store row buffer => do
      let (result, activation, weight) ← state.accumulator
      guard (row == result && g.inputs ≤ buffer && buffer < g.inputs + g.outputs &&
             !(state.results.any (fun result => result.1 == buffer)))
      let results := state.results ++ [(buffer, activation, weight)]
      return {state with accumulator := none, storePending := true, results := results}
  | .fence => do
      guard state.storePending
      return {state with storePending := false}

/-- Project the actual ordered commands to the products visible in caller-owned outputs. -/
def observe (g : Geometry) : List Step → Option (List (Nat × Nat × Nat) × Nat)
  | .start :: rest => do
      let state ← rest.foldlM (execute g) ({} : State)
      guard (state.pending.isNone && state.accumulator.isNone && !state.storePending &&
             state.results.length == g.outputs)
      return (state.results, state.weightLoads)
  | _ => none

/-- Each output evaluates the modeled dot on the original caller's arguments. -/
def values (dot : A → A → B) (argument : Nat → A) (results : List (Nat × Nat × Nat)) :=
  results.map (fun (out, lhs, rhs) => (out, dot (argument lhs) (argument rhs)))

theorem outputRefinement (g : Geometry) (commands : List Step) (expected : List (Nat × Nat × Nat))
    (weightLoads : Nat) (checked : observe g commands = some (expected, weightLoads))
    (dot : A → A → B) (argument : Nat → A) :
    (observe g commands).map (fun pair => values dot argument pair.1) = some (values dot argument expected) := by
  rw [checked]
  rfl

end Merlin.TileSchedule
