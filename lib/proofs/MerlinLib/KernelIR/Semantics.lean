import MerlinLib.KernelIR.Syntax

/-!
An executable semantics of kernels over a persistent configuration state.

The interpreter runs a kernel's dynamic instances in program order against a device whose
configuration is a total map from field names to integers, plus a hidden state of any type
(memory, queues, timers). What a call does is split in two:

* its configuration effect, decoded from the call by an effect model (`ConfigurationEffects`:
  reads, writes, clobbers, ordering, pure write), and
* everything else, which a `World` supplies and which is left abstract: the action of an
  ordered call on the hidden state, the values clobbered fields take, and the whole effect of
  a call whose effects are unknown or unordered.

The observable behaviour of a run is the ordered list of events of every call that is not a pure
configuration write, each paired with the configuration in force when it issued, together with
the final configuration and hidden state. A pure write is not an event: by its declaration its
only effect is the configuration that later events and the final state see.
-/
namespace Merlin.KernelIR

/-- `ConfigurationEffects`: integer configuration fields, in instruction order. -/
structure StateEffect where
  reads : List (String × Int) := []
  writes : List (String × Int) := []
  clobbers : List String := []
  ordered : Bool := false
  pureWrite : Bool := false
deriving DecidableEq, Repr, Inhabited

/-- What `ConfigurationEffects.__post_init__` admits. -/
def StateEffect.wellFormed (e : StateEffect) : Bool :=
  let keys (ps : List (String × Int)) := ps.map (·.1)
  (keys e.reads).all (· ≠ "") && (keys e.reads).eraseDups.length == e.reads.length &&
  (keys e.writes).all (· ≠ "") && (keys e.writes).eraseDups.length == e.writes.length &&
  e.clobbers.all (· ≠ "") && e.clobbers.eraseDups.length == e.clobbers.length &&
  !(e.pureWrite && (e.writes.isEmpty || !e.reads.isEmpty || !e.clobbers.isEmpty || !e.ordered))

def StateEffect.WellFormed (e : StateEffect) : Prop := e.wellFormed = true

/-- A pure write is ordered and touches nothing but its writes. -/
theorem StateEffect.WellFormed.pure {e : StateEffect} (h : e.WellFormed) (p : e.pureWrite = true) :
    e.ordered = true ∧ e.reads = [] ∧ e.clobbers = [] := by
  obtain ⟨r, w, c, o, pw⟩ := e
  simp only at p; subst p
  cases o <;> cases r <;> cases c <;> simp_all [WellFormed, wellFormed]

abbrev Config := String → Int

/-- The parts of a call's behaviour that the configuration effect model does not describe. -/
structure World (H : Type) where
  /-- The non-configuration action of an ordered call that is not a pure write. -/
  act : Call → Env → Config → H → H
  /-- The value a clobbered field takes. -/
  clobber : Call → Env → Config → H → String → Int
  /-- The whole effect of a call whose effects are unknown or unordered. -/
  havoc : Call → Env → Config → H → Config × H

structure Event where
  call : Call
  env : Env
  config : Config

structure Machine (H : Type) where
  events : List Event
  config : Config
  hidden : H

def writeAll (ws : List (String × Int)) (σ : Config) : Config :=
  ws.foldl (fun σ (k, v) => fun x => if x = k then v else σ x) σ

def clobberAll (ks : List String) (value : String → Int) (σ : Config) : Config :=
  fun x => if x ∈ ks then value x else σ x

/-- The configuration after an ordered effect: clobbers, then writes in order. -/
def StateEffect.apply (e : StateEffect) (value : String → Int) (σ : Config) : Config :=
  writeAll e.writes (clobberAll e.clobbers value σ)

/-- One dynamic instance. `effect` is the effect model (a `ConfigurationAdapter` projection). -/
def step {H : Type} (W : World H) (effect : Call → Env → Option StateEffect) (m : Machine H)
    (inst : Call × Env) : Machine H :=
  let (c, env) := inst
  let unknown : Machine H :=
    let (σ, h) := W.havoc c env m.config m.hidden
    ⟨m.events ++ [⟨c, env, m.config⟩], σ, h⟩
  match effect c env with
  | none => unknown
  | some e =>
    if e.ordered then
      let σ := e.apply (W.clobber c env m.config m.hidden) m.config
      if e.pureWrite then ⟨m.events, σ, m.hidden⟩
      else ⟨m.events ++ [⟨c, env, m.config⟩], σ, W.act c env m.config m.hidden⟩
    else unknown

def run {H : Type} (W : World H) (effect : Call → Env → Option StateEffect) (insts : List (Call × Env))
    (m : Machine H) : Machine H :=
  insts.foldl (step W effect) m

/-- The observable behaviour of a kernel from configuration `σ` and hidden state `h`. -/
def Kernel.observe {H : Type} (W : World H) (effect : Call → Env → Option StateEffect) (σ : Config) (h : H)
    (k : Kernel) : Machine H :=
  run W effect k.instances ⟨[], σ, h⟩

theorem instances_calls (cs : List Call) (env : Env) :
    Stmt.instancesList env (cs.map .call) = cs.map (·, env) := by
  induction cs with
  | nil => rfl
  | cons c cs ih => simp [Stmt.instancesList, Stmt.instances, ih]

/-- A straight-line kernel's instances are its calls, in order, with no loop variables. -/
theorem Kernel.instances_straight (k : Kernel) (cs : List Call) (h : k.body = cs.map .call) :
    k.instances = cs.map (·, []) := by
  simp [Kernel.instances, h, instances_calls]

end Merlin.KernelIR
