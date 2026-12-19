import MerlinLib.KernelIR.Semantics

/-!
`lib/transformations/target/common/loops/configuration.py`: removal of redundant pure
configuration writes from a straight-line kernel, its rewrite checker and its state checker.

Each definition mirrors one Python function, in the same evaluation order and with the same
failure cases and messages. `Except` replaces exceptions: `ErrorKind.value` is `ValueError`,
`unavailable` is `ConfigurationUnavailable`, `kernel` is the `KernelError` that printing a kernel
for its digest raises, and `unsupported` marks inputs outside the model (carried completion
events, whose lexical rules are not modelled). Digests themselves are not modelled.
-/
namespace Merlin.Lib.Configuration
open Merlin.KernelIR

inductive ErrorKind where
  | value
  | unavailable
  | kernel
  | unsupported
deriving DecidableEq, Repr

structure Error where
  kind : ErrorKind
  message : String
deriving Repr

abbrev Result := Except Error

def fail {α : Type} (kind : ErrorKind) (message : String) : Result α := .error ⟨kind, message⟩

/-- `ConfigurationAdapter.project`: decoded effects of a call, `none` when unknown. -/
structure Adapter where
  project : Call → Option StateEffect

/-- Every effect the adapter returns is a valid `ConfigurationEffects`. -/
def Adapter.WellFormed (a : Adapter) : Prop := ∀ c e, a.project c = some e → e.WellFormed

/-- The adapter as an effect model of the kernel semantics. -/
def Adapter.effect (a : Adapter) : Call → Env → Option StateEffect := fun c _ => a.project c

/-! ### Known state (a Python dict of field values) -/

abbrev Known := List (String × Int)

def Known.get : Known → String → Option Int
  | [], _ => none
  | (k, v) :: rest, x => if k = x then some v else Known.get rest x

def Known.erase (K : Known) (k : String) : Known := K.filter (·.1 ≠ k)

def Known.set (K : Known) (k : String) (v : Int) : Known := (k, v) :: K.erase k

/-- Dict equality. -/
def Known.same (a b : Known) : Bool :=
  a.all (fun p => b.get p.1 == a.get p.1) && b.all (fun p => a.get p.1 == b.get p.1)

def Known.sorted (K : Known) : List (String × Int) := K.mergeSort (fun a b => decide (a.1 ≤ b.1))

/-! ### `_advance` -/

def checkReads (live : Known) : List (String × Int) → Result Unit
  | [] => pure ()
  | (k, v) :: rest =>
    match live.get k with
    | some cur =>
      if cur = v then checkReads live rest
      else fail .unavailable s!"configuration use requires {k}={v}, but current state is {cur}"
    | none => checkReads live rest

def writeKnown (ws : List (String × Int)) (K : Known) : Known := ws.foldl (fun K (k, v) => K.set k v) K

def advance (live : Known) : Option StateEffect → Result Known
  | none => pure []
  | some e =>
    if e.ordered then do
      checkReads live e.reads
      pure (writeKnown e.writes (e.clobbers.foldl Known.erase live))
    else pure []

/-! ### `_effects` and `_decode_effects` -/

def straight : List Stmt → Option (List Call)
  | [] => some []
  | .call c :: rest => (straight rest).map (c :: ·)
  | .loop .. :: _ => none

def addFields (fields keys : List String) : List String :=
  keys.foldl (fun acc k => if k ∈ acc then acc else acc ++ [k]) fields

def effectFields (e : StateEffect) : List String :=
  e.reads.map (·.1) ++ e.writes.map (·.1) ++ e.clobbers

/-- A pure write may not produce, await or stage. -/
def dependent (c : Call) : Bool := c.producesToken.isSome || !c.awaits.isEmpty || !c.stages.isEmpty

def decode (a : Adapter) (maxFields : Int) : List String → List Call → Result (List (Call × Option StateEffect))
  | _, [] => pure []
  | fields, c :: rest =>
    match a.project c with
    | none => do
      let tail ← decode a maxFields fields rest
      pure ((c, none) :: tail)
    | some e =>
      let fields := addFields fields (effectFields e)
      if (fields.length : Int) > maxFields then
        fail .unavailable "configuration field budget exceeded; retain original setup"
      else if e.pureWrite && dependent c then
        fail .value "pure configuration update carries execution or memory dependencies"
      else do
        let tail ← decode a maxFields fields rest
        pure ((c, some e) :: tail)

def effects (k : Kernel) (a : Adapter) (maxCalls maxFields : Int) : Result (List (Call × Option StateEffect)) :=
  if Stmt.carriedList k.body then fail .unsupported "carried completion events are outside the model"
  else if !k.structureOk then fail .value "configuration cleanup requires structurally valid schedule IR"
  else if maxCalls ≤ 0 || maxFields ≤ 0 then
    fail .value "configuration cleanup requires a typed adapter and bounded work"
  else
    match straight k.body with
    | some cs =>
      if (cs.length : Int) > maxCalls then
        fail .unavailable "configuration cleanup supports bounded straight-line calls; retain loop lowering"
      else decode a maxFields [] cs
    | none => fail .unavailable "configuration cleanup supports bounded straight-line calls; retain loop lowering"

/-! ### `eliminate_redundant_configuration` -/

def redundant (live : Known) : Option StateEffect → Bool
  | some e => e.pureWrite && e.writes.all (fun (k, v) => live.get k == some v)
  | none => false

/-- The retained calls: drop a pure write whose every field already holds its value. -/
def plan (enabled : Bool) : Known → List (Call × Option StateEffect) → Result (List Call)
  | _, [] => pure []
  | live, (c, e) :: rest => do
    let next ← advance live e
    let kept ← plan enabled next rest
    pure (if enabled && redundant live e then kept else c :: kept)

structure Report where
  sourceCalls : Nat
  actualCalls : Nat
  removedCalls : Nat
  barriers : Nat
deriving Repr, DecidableEq

/-! ### `verify_configuration_rewrite` -/

def matchHead (c : Call) : List (Call × Option StateEffect) → Option (Option StateEffect × List (Call × Option StateEffect))
  | (c', a) :: rest => if c = c' then some (a, rest) else none
  | [] => none

def omitted (output : Known) : Option StateEffect → Result Unit
  | some e =>
    if e.pureWrite && e.ordered then
      if e.writes.all (fun (k, v) => output.get k == some v) then pure ()
      else fail .value "configuration conformance: omitted write changes live state"
    else fail .value "configuration conformance: omitted instruction has unknown or nonconfiguration effects"
  | none => fail .value "configuration conformance: omitted instruction has unknown or nonconfiguration effects"

/-- The checker's loop: `rest` is the actual output from the cursor on. -/
def replay : List (Call × Option StateEffect) → List (Call × Option StateEffect) → Known → Known → Nat → Result Nat
  | [], rest, _, _, removed =>
    if rest.isEmpty then pure removed
    else fail .value "configuration conformance: inserted or changed instructions in actual output"
  | (c, e) :: orig, rest, source, output, removed =>
    match matchHead c rest with
    | some (a, rest') => do
      if a ≠ e then fail .value "configuration conformance: decoder changed effects for a retained instruction"
      let source ← advance source e
      let output ← advance output a
      if Known.same source output then replay orig rest' source output removed
      else fail .value "configuration conformance: retained calls observe changed persistent state"
    | none => do
      omitted output e
      let source ← advance source e
      if Known.same source output then replay orig rest source output (removed + 1)
      else fail .value "configuration conformance: retained calls observe changed persistent state"

def sameInterface (k kk : Kernel) : Bool := k.name = kk.name && k.args = kk.args && k.attrs = kk.attrs

def printable (k : Kernel) : Result Unit :=
  match k.textError with
  | some m => fail .kernel m
  | none => pure ()

def barrier : Option StateEffect → Bool
  | some e => !e.ordered
  | none => true

def verify (original modified : Kernel) (a : Adapter) (maxCalls maxFields : Int) : Result Report := do
  let before ← effects original a maxCalls maxFields
  let after ← effects modified a maxCalls maxFields
  if !sameInterface original modified then fail .value "configuration conformance: kernel interface or metadata changed"
  let removed ← replay before after [] [] 0
  printable original
  printable modified
  pure ⟨before.length, after.length, removed, before.countP (barrier ·.2)⟩

def eliminate (k : Kernel) (a : Adapter) (enabled : Bool) (maxCalls maxFields : Int) : Result (Kernel × Report) := do
  let effs ← effects k a maxCalls maxFields
  let kept ← plan enabled [] effs
  let out := { k with body := kept.map .call }
  let report ← verify k out a maxCalls maxFields
  pure (out, report)

/-! ### `verify_configuration_state` -/

def requireReads (live : Known) : List (String × Int) → Result Unit
  | [] => pure ()
  | (k, v) :: rest =>
    if live.get k = some v then requireReads live rest
    else fail .unavailable s!"configuration use lacks an established {k}={v}"

def stateLoop : Known → Nat → List (Call × Option StateEffect) → Result (Known × Nat)
  | live, n, [] => pure (live, n)
  | live, n, (_, e) :: rest => do
    let n ← match e with
      | some e => do requireReads live e.reads; pure (n + e.reads.length)
      | none => pure n
    let live ← advance live e
    stateLoop live n rest

structure StateReport where
  checkedReads : Nat
  finalState : Known
deriving Repr

def verifyState (k : Kernel) (a : Adapter) (maxCalls maxFields : Int) : Result StateReport := do
  let effs ← effects k a maxCalls maxFields
  let (live, n) ← stateLoop [] 0 effs
  printable k
  pure ⟨n, live.sorted⟩

/-! ## Proofs

The kernels' meaning is `Kernel.observe` with the adapter as effect model (`Adapter.effect`).
One invariant carries every proof: each field the pass or checker believes known holds that
value in the actual configuration (`Agrees`). The four results are `eliminate_correct`,
`verify_sound`, `eliminate_accepted` and `verify_state_sound`; the last section shows the
correctness property fails for three wrong variants of the pass. -/

theorem bind_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

/-! ### Known state -/

theorem Known.get_mem : ∀ {K : Known} {k : String} {v : Int}, K.get k = some v → (k, v) ∈ K
  | [], _, _, h => by cases h
  | (k', v') :: rest, k, v, h => by
    unfold Known.get at h
    split at h
    · cases h; subst_vars; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (Known.get_mem h)

/-- Every known field holds its value in the actual configuration. -/
def Agrees (K : Known) (σ : Config) : Prop := ∀ p ∈ K, σ p.1 = p.2

theorem Agrees.get {K : Known} {σ : Config} (h : Agrees K σ) {k : String} {v : Int} (hk : K.get k = some v) :
    σ k = v := h _ (Known.get_mem hk)

theorem agrees_nil (σ : Config) : Agrees [] σ := by intro p hp; cases hp

theorem agrees_set {K : Known} {σ : Config} (h : Agrees K σ) (k : String) (v : Int) :
    Agrees (K.set k v) (fun x => if x = k then v else σ x) := by
  intro p hp
  simp only [Known.set, Known.erase, List.mem_cons, List.mem_filter] at hp
  rcases hp with rfl | ⟨hp, hne⟩
  · simp
  · simp only [decide_eq_true_eq] at hne
    simp [hne, h p hp]

theorem agrees_writeKnown : ∀ (ws : List (String × Int)) {K : Known} {σ : Config}, Agrees K σ →
    Agrees (writeKnown ws K) (writeAll ws σ)
  | [], _, _, h => h
  | (k, v) :: ws, _, _, h => agrees_writeKnown ws (agrees_set h k v)

theorem mem_eraseAll : ∀ (ks : List String) (K : Known) (p : String × Int),
    p ∈ ks.foldl Known.erase K → p ∈ K ∧ p.1 ∉ ks
  | [], _, _, h => ⟨h, by simp⟩
  | k :: ks, K, p, h => by
    have ⟨h1, h2⟩ := mem_eraseAll ks (K.erase k) p h
    simp only [Known.erase, List.mem_filter, decide_eq_true_eq] at h1
    exact ⟨h1.1, by simp [h1.2, h2]⟩

theorem agrees_eraseAll (ks : List String) {K : Known} {σ : Config} (f : String → Int) (h : Agrees K σ) :
    Agrees (ks.foldl Known.erase K) (clobberAll ks f σ) := by
  intro p hp
  have ⟨h1, h2⟩ := mem_eraseAll ks K p hp
  simp [clobberAll, h2, h p h1]

theorem agrees_apply (e : StateEffect) {K : Known} {σ : Config} (f : String → Int) (h : Agrees K σ) :
    Agrees (writeKnown e.writes (e.clobbers.foldl Known.erase K)) (e.apply f σ) :=
  agrees_writeKnown e.writes (agrees_eraseAll e.clobbers f h)

/-! ### One step -/

/-- What `advance` leaves when it succeeds. -/
def advanced (K : Known) : Option StateEffect → Known
  | some e => if e.ordered then writeKnown e.writes (e.clobbers.foldl Known.erase K) else []
  | none => []

theorem advance_ok {K K' : Known} {e : Option StateEffect} (h : advance K e = .ok K') : K' = advanced K e := by
  cases e with
  | none => cases h; rfl
  | some e =>
    by_cases ho : e.ordered
    · simp only [advance, advanced, ho, ite_true] at h ⊢
      obtain ⟨_, _, h⟩ := bind_ok h
      cases h; rfl
    · simp only [advance, advanced, ho] at h ⊢
      cases h; rfl

/-- `advance` keeps the known state true of the machine across one call. -/
theorem advance_step {H : Type} (W : World H) (a : Adapter) (m : Machine H) (c : Call) (env : Env)
    {K K' : Known} (h : advance K (a.project c) = .ok K') (hK : Agrees K m.config) :
    Agrees K' (step W a.effect m (c, env)).config := by
  rw [advance_ok h]
  simp only [step, Adapter.effect]
  cases a.project c with
  | none => exact agrees_nil _
  | some e =>
    by_cases ho : e.ordered
    · simp only [advanced, ho, ite_true]
      split <;> exact agrees_apply e _ hK
    · simp only [advanced, ho]
      exact agrees_nil _

theorem writeAll_same : ∀ (ws : List (String × Int)) (σ : Config), (∀ p ∈ ws, σ p.1 = p.2) → writeAll ws σ = σ
  | [], _, _ => rfl
  | (k, v) :: ws, σ, h => by
    have hk : (fun x => if x = k then v else σ x) = σ := by
      funext x; by_cases hx : x = k
      · subst hx; simp [h (x, v) List.mem_cons_self]
      · simp [hx]
    simp only [writeAll, List.foldl_cons] at *
    rw [hk]
    exact writeAll_same ws σ (fun p hp => h p (List.mem_cons_of_mem _ hp))

/-- A pure write whose every field already holds its value does nothing observable. -/
theorem step_redundant {H : Type} (W : World H) (a : Adapter) (wf : a.WellFormed) (m : Machine H) (c : Call)
    (env : Env) (e : StateEffect) (hp : a.project c = some e) (pure : e.pureWrite = true)
    (held : ∀ p ∈ e.writes, m.config p.1 = p.2) :
    step W a.effect m (c, env) = m := by
  obtain ⟨ho, _, hc⟩ := (wf c e hp).pure pure
  have hσ : e.apply (W.clobber c env m.config m.hidden) m.config = m.config := by
    simp only [StateEffect.apply, hc]
    have : clobberAll [] (W.clobber c env m.config m.hidden) m.config = m.config := by
      funext x; simp [clobberAll]
    rw [this]
    exact writeAll_same _ _ held
  simp [step, Adapter.effect, hp, ho, pure, hσ]

theorem run_cons {H : Type} (W : World H) (eff : Call → Env → Option StateEffect) (i : Call × Env)
    (rest : List (Call × Env)) (m : Machine H) : run W eff (i :: rest) m = run W eff rest (step W eff m i) := rfl

/-! ### Decoding -/

theorem straight_some : ∀ {body : List Stmt} {cs : List Call}, straight body = some cs → body = cs.map .call
  | [], cs, h => by simp only [straight, Option.some.injEq] at h; subst h; rfl
  | .call c :: rest, cs, h => by
    simp only [straight] at h
    cases hr : straight rest with
    | none => simp [hr] at h
    | some cs' =>
      simp only [hr, Option.map_some, Option.some.injEq] at h
      subst h
      simp [straight_some hr]
  | .loop .. :: _, _, h => by simp [straight] at h

/-- The calls an adapter sees, each with its decoded effects. -/
def decoded (a : Adapter) (cs : List Call) : List (Call × Option StateEffect) := cs.map fun c => (c, a.project c)

theorem decode_ok (a : Adapter) (mf : Int) :
    ∀ (fields : List String) (cs : List Call) (effs : List (Call × Option StateEffect)),
      decode a mf fields cs = .ok effs → effs = decoded a cs
  | _, [], effs, h => by cases h; rfl
  | fields, c :: rest, effs, h => by
    unfold decode at h
    cases hp : a.project c with
    | none =>
      simp only [hp] at h
      obtain ⟨tail, h1, h2⟩ := bind_ok h
      cases h2
      simp [decoded, decode_ok a mf _ rest tail h1, hp]
    | some e =>
      simp only [hp] at h
      split at h
      · cases h
      split at h
      · cases h
      obtain ⟨tail, h1, h2⟩ := bind_ok h
      cases h2
      simp [decoded, decode_ok a mf _ rest tail h1, hp]

/-- Decoding succeeds only on a straight-line kernel, and yields each call's projection. -/
theorem effects_ok {k : Kernel} {a : Adapter} {mc mf : Int} {effs : List (Call × Option StateEffect)}
    (h : effects k a mc mf = .ok effs) : ∃ cs, k.body = cs.map .call ∧ effs = decoded a cs := by
  unfold effects at h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · rename_i cs hs
    split at h
    · cases h
    exact ⟨cs, straight_some hs, decode_ok a mf [] cs effs h⟩
  · cases h

/-! ### The pass -/

theorem plan_run {H : Type} (W : World H) (a : Adapter) (wf : a.WellFormed) (enabled : Bool) :
    ∀ (cs : List Call) (K : Known) (kept : List Call) (m : Machine H),
      plan enabled K (decoded a cs) = .ok kept → Agrees K m.config →
      run W a.effect (kept.map (·, [])) m = run W a.effect (cs.map (·, [])) m
  | [], K, kept, m, h, _ => by cases h; rfl
  | c :: cs, K, kept, m, h, hK => by
    simp only [decoded, List.map_cons, plan] at h
    obtain ⟨next, hn, h⟩ := bind_ok h
    obtain ⟨kept', hk, h⟩ := bind_ok h
    cases h
    have ih := plan_run W a wf enabled cs next kept' (step W a.effect m (c, [])) hk (advance_step W a m c [] hn hK)
    split
    · rename_i hr
      simp only [Bool.and_eq_true] at hr
      obtain ⟨_, hr⟩ := hr
      cases hp : a.project c with
      | none => simp [redundant, hp] at hr
      | some e =>
        simp only [redundant, hp, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hr
        have hs := step_redundant W a wf m c [] e hp hr.1 (fun p hp' => hK.get (hr.2 p hp'))
        rw [List.map_cons, run_cons, hs]
        rw [hs] at ih
        exact ih
    · simp only [List.map_cons, run_cons]
      exact ih

/-- **Correctness of `eliminate_redundant_configuration`.** For an adapter whose effects are valid
`ConfigurationEffects`, whenever the pass returns a kernel, that kernel has the same observable
behaviour as its input in every world, from every configuration and hidden state. -/
theorem eliminate_correct {a : Adapter} (wf : a.WellFormed) {k k' : Kernel} {enabled : Bool}
    {maxCalls maxFields : Int} {report : Report} (h : eliminate k a enabled maxCalls maxFields = .ok (k', report))
    {H : Type} (W : World H) (σ : Config) (hidden : H) :
    k'.observe W a.effect σ hidden = k.observe W a.effect σ hidden := by
  unfold eliminate at h
  obtain ⟨effs, he, h⟩ := bind_ok h
  obtain ⟨kept, hp, h⟩ := bind_ok h
  obtain ⟨r, _, h⟩ := bind_ok h
  cases h
  obtain ⟨cs, hb, rfl⟩ := effects_ok he
  simp only [Kernel.observe, Kernel.instances_straight _ _ hb,
    Kernel.instances_straight { k with body := kept.map .call } kept rfl]
  exact plan_run W a wf enabled cs [] kept _ hp (agrees_nil _)

/-! ### The checker -/

theorem replay_run {H : Type} (W : World H) (a : Adapter) (wf : a.WellFormed) :
    ∀ (orig rest : List Call) (src out : Known) (n r : Nat) (m : Machine H),
      replay (decoded a orig) (decoded a rest) src out n = .ok r → Agrees out m.config →
      run W a.effect (rest.map (·, [])) m = run W a.effect (orig.map (·, [])) m
  | [], rest, src, out, n, r, m, h, _ => by
    simp only [decoded, List.map_nil, replay] at h
    split at h
    · rename_i he
      cases rest with
      | nil => rfl
      | cons => simp at he
    · cases h
  | c :: orig, rest, src, out, n, r, m, h, hK => by
    simp only [decoded, List.map_cons, replay] at h
    split at h
    · rename_i av rest' hm
      cases rest with
      | nil => simp [matchHead] at hm
      | cons c' rest =>
        simp only [List.map_cons, matchHead] at hm
        split at hm
        · rename_i hc
          subst hc
          simp only [Option.some.injEq, Prod.mk.injEq] at hm
          obtain ⟨rfl, rfl⟩ := hm
          rw [ite_eq_right (by simp)] at h
          obtain ⟨src', _, h⟩ := bind_ok h
          obtain ⟨out', ho, h⟩ := bind_ok h
          split at h
          · simp only [List.map_cons, run_cons]
            exact replay_run W a wf orig rest src' out' n r _ h (advance_step W a m c [] ho hK)
          · cases h
        · cases hm
    · obtain ⟨_, hom, h⟩ := bind_ok h
      obtain ⟨src', _, h⟩ := bind_ok h
      split at h
      · have ih := replay_run W a wf orig rest src' out (n + 1) r m h hK
        cases hp : a.project c with
        | none => simp [omitted, hp, fail] at hom
        | some e =>
          simp only [omitted, hp] at hom
          split at hom
          · rename_i hpo
            split at hom
            · rename_i hw
              simp only [Bool.and_eq_true] at hpo
              simp only [List.all_eq_true, beq_iff_eq] at hw
              have hs := step_redundant W a wf m c [] e hp hpo.1 (fun p hp' => hK.get (hw p hp'))
              rw [List.map_cons, run_cons, hs]
              exact ih
            · cases hom
          · cases hom
      · cases h

/-- **Soundness of `verify_configuration_rewrite`.** If the checker accepts `modified` as a rewrite
of `original`, the two have the same observable behaviour in every world, from every
configuration and hidden state. Proved once, for every pair of kernels. -/
theorem verify_sound {a : Adapter} (wf : a.WellFormed) {original modified : Kernel} {maxCalls maxFields : Int}
    {report : Report} (h : verify original modified a maxCalls maxFields = .ok report)
    {H : Type} (W : World H) (σ : Config) (hidden : H) :
    modified.observe W a.effect σ hidden = original.observe W a.effect σ hidden := by
  unfold verify at h
  obtain ⟨before, hb, h⟩ := bind_ok h
  obtain ⟨after, ha, h⟩ := bind_ok h
  obtain ⟨cs, hcs, rfl⟩ := effects_ok hb
  obtain ⟨cs', hcs', rfl⟩ := effects_ok ha
  split at h
  · cases h
  obtain ⟨removed, hr, _⟩ := bind_ok h
  simp only [Kernel.observe, Kernel.instances_straight _ _ hcs, Kernel.instances_straight _ _ hcs']
  exact replay_run W a wf cs cs' [] [] 0 removed _ hr (agrees_nil _)

/-! ### The state checker -/

/-- Every read that an event's decoded effects declare holds in the configuration it issued under. -/
def ReadsHold (a : Adapter) (ev : Event) : Prop :=
  ∀ e, a.project ev.call = some e → ∀ p ∈ e.reads, ev.config p.1 = p.2

theorem requireReads_ok : ∀ {K : Known} {rs : List (String × Int)}, requireReads K rs = .ok () →
    ∀ p ∈ rs, K.get p.1 = some p.2
  | _, [], _, p, hp => by cases hp
  | K, (k, v) :: rs, h, p, hp => by
    simp only [requireReads] at h
    split at h
    · rename_i hk
      rcases List.mem_cons.mp hp with rfl | hp
      · exact hk
      · exact requireReads_ok h p hp
    · cases h

theorem step_events {H : Type} (W : World H) (eff : Call → Env → Option StateEffect) (m : Machine H)
    (c : Call) (env : Env) {ev : Event} (h : ev ∈ (step W eff m (c, env)).events) :
    ev ∈ m.events ∨ ev = ⟨c, env, m.config⟩ := by
  simp only [step] at h
  split at h
  · simpa using h
  · split at h
    · split at h
      · exact .inl h
      · simpa using h
    · simpa using h

theorem stateLoop_run {H : Type} (W : World H) (a : Adapter) :
    ∀ (cs : List Call) (K : Known) (n : Nat) (K' : Known) (n' : Nat) (m : Machine H),
      stateLoop K n (decoded a cs) = .ok (K', n') → Agrees K m.config →
      (∀ ev ∈ (run W a.effect (cs.map (·, [])) m).events, ev ∈ m.events ∨ ReadsHold a ev) ∧
      Agrees K' (run W a.effect (cs.map (·, [])) m).config
  | [], K, n, K', n', m, h, hK => by
    cases h
    exact ⟨fun ev hev => .inl hev, hK⟩
  | c :: cs, K, n, K', n', m, h, hK => by
    simp only [decoded, List.map_cons, stateLoop] at h
    have ⟨reads, n1, K1, hK1, h⟩ : (∀ e, a.project c = some e → ∀ p ∈ e.reads, m.config p.1 = p.2) ∧
        ∃ n1 K1, advance K (a.project c) = .ok K1 ∧ stateLoop K1 n1 (decoded a cs) = .ok (K', n') := by
      cases hp : a.project c with
      | none =>
        simp only [hp] at h
        obtain ⟨n1, _, h⟩ := bind_ok h
        obtain ⟨K1, hK1, h⟩ := bind_ok h
        exact ⟨by simp, n1, K1, hK1, h⟩
      | some e =>
        simp only [hp] at h
        obtain ⟨_, hr, h⟩ := bind_ok h
        obtain ⟨n1, _, h⟩ := bind_ok h
        obtain ⟨K1, hK1, h⟩ := bind_ok h
        refine ⟨fun e' he' p hp' => ?_, n1, K1, hK1, h⟩
        cases he'
        exact hK.get (requireReads_ok hr p hp')
    have ih := stateLoop_run W a cs K1 n1 K' n' (step W a.effect m (c, [])) h (advance_step W a m c [] hK1 hK)
    simp only [List.map_cons, run_cons]
    refine ⟨fun ev hev => ?_, ih.2⟩
    rcases ih.1 ev hev with hev | hev
    · rcases step_events W a.effect m c [] hev with hev | rfl
      · exact .inl hev
      · exact .inr reads
    · exact .inr hev

/-- **Soundness of `verify_configuration_state`.** If the state checker accepts a kernel, then in
every world and from every configuration and hidden state, every event issues with each
configuration read its decoded effects declare already in force, and every field of the
reported known final state holds its value at the end. -/
theorem verify_state_sound {a : Adapter} {k : Kernel} {maxCalls maxFields : Int} {report : StateReport}
    (h : verifyState k a maxCalls maxFields = .ok report) {H : Type} (W : World H) (σ : Config) (hidden : H) :
    (∀ ev ∈ (k.observe W a.effect σ hidden).events, ReadsHold a ev) ∧
    (∀ p ∈ report.finalState, (k.observe W a.effect σ hidden).config p.1 = p.2) := by
  unfold verifyState at h
  obtain ⟨effs, he, h⟩ := bind_ok h
  obtain ⟨⟨K, n⟩, hs, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  cases h
  obtain ⟨cs, hb, rfl⟩ := effects_ok he
  have := stateLoop_run W a cs [] 0 K n ⟨[], σ, hidden⟩ hs (agrees_nil _)
  simp only [Kernel.observe, Kernel.instances_straight _ _ hb]
  refine ⟨fun ev hev => ?_, fun p hp => this.2 p (List.mem_mergeSort.mp hp)⟩
  rcases this.1 ev hev with hev | hev
  · cases hev
  · exact hev

/-! ### The checker accepts the pass's own output -/

/-- `ys` is `xs` with some elements satisfying `P` removed. -/
inductive Thinned (P : Call → Prop) : List Call → List Call → Prop
  | nil : Thinned P [] []
  | keep (c : Call) {xs ys : List Call} : Thinned P xs ys → Thinned P (c :: xs) (c :: ys)
  | drop (c : Call) {xs ys : List Call} : P c → Thinned P xs ys → Thinned P (c :: xs) ys

theorem Thinned.sublist {P : Call → Prop} : ∀ {xs ys : List Call}, Thinned P xs ys → ys.Sublist xs
  | _, _, .nil => .slnil
  | _, _, .keep c h => h.sublist.cons_cons c
  | _, _, .drop c _ h => h.sublist.cons c

theorem Thinned.weaken {P Q : Call → Prop} : ∀ {xs ys : List Call}, Thinned P xs ys → (∀ x ∈ xs, P x → Q x) →
    Thinned Q xs ys
  | _, _, .nil, _ => .nil
  | _, _, .keep c h, hq => .keep c (h.weaken fun x hx => hq x (List.mem_cons_of_mem _ hx))
  | _, _, .drop c hp h, hq => .drop c (hq c List.mem_cons_self hp) (h.weaken fun x hx => hq x (List.mem_cons_of_mem _ hx))

theorem plan_thinned (a : Adapter) (enabled : Bool) : ∀ (cs : List Call) (L : Known) (kept : List Call),
    plan enabled L (decoded a cs) = .ok kept → Thinned (fun c => ∃ e, a.project c = some e ∧ e.pureWrite = true) cs kept
  | [], _, kept, h => by cases h; exact .nil
  | c :: cs, L, kept, h => by
    simp only [decoded, List.map_cons, plan] at h
    obtain ⟨next, _, h⟩ := bind_ok h
    obtain ⟨kept', hk, h⟩ := bind_ok h
    cases h
    have ih := plan_thinned a enabled cs next kept' hk
    split
    · rename_i hr
      simp only [Bool.and_eq_true] at hr
      cases hp : a.project c with
      | none => simp [redundant, hp] at hr
      | some e =>
        simp only [redundant, hp, Bool.and_eq_true] at hr
        exact .drop c ⟨e, hp, hr.2.1⟩ ih
    · exact .keep c ih

theorem decode_pure (a : Adapter) (mf : Int) : ∀ (F : List String) (cs : List Call) (effs : List (Call × Option StateEffect)),
    decode a mf F cs = .ok effs → ∀ c ∈ cs, ∀ e, a.project c = some e → e.pureWrite = true → dependent c = false
  | _, [], _, _, _, hc, _, _, _ => by cases hc
  | F, d :: rest, effs, h, c, hc, e, he, hpure => by
    unfold decode at h
    cases hp : a.project d with
    | none =>
      simp only [hp] at h
      obtain ⟨tail, h1, _⟩ := bind_ok h
      rcases List.mem_cons.mp hc with rfl | hc
      · rw [hp] at he; cases he
      · exact decode_pure a mf _ rest tail h1 c hc e he hpure
    | some e' =>
      simp only [hp] at h
      split at h
      · cases h
      split at h
      · cases h
      rename_i hdep
      obtain ⟨tail, h1, _⟩ := bind_ok h
      rcases List.mem_cons.mp hc with rfl | hc
      · rw [hp] at he; cases he
        simpa [hpure] using hdep
      · exact decode_pure a mf _ rest tail h1 c hc e he hpure

theorem mem_addFields : ∀ (ks F : List String) (x : String), x ∈ addFields F ks ↔ x ∈ F ∨ x ∈ ks
  | [], F, x => by simp [addFields]
  | k :: ks, F, x => by
    have ih := mem_addFields ks
    simp only [addFields, List.foldl_cons] at ih ⊢
    rw [ih]
    split <;> simp_all <;> grind

theorem nodup_addFields : ∀ (ks F : List String), F.Nodup → (addFields F ks).Nodup
  | [], F, h => h
  | k :: ks, F, h => by
    simp only [addFields, List.foldl_cons]
    apply nodup_addFields ks
    split
    · exact h
    · rename_i hk
      exact List.nodup_append.mpr ⟨h, by simp, by intro a ha b hb; simp at hb; subst hb; intro e; subst e; exact hk ha⟩

theorem length_le_of_subset : ∀ {xs ys : List String}, xs.Nodup → xs ⊆ ys → xs.length ≤ ys.length
  | [], _, _, _ => by simp
  | x :: xs, ys, hn, hs => by
    have hx : x ∈ ys := hs List.mem_cons_self
    have hn' := List.nodup_cons.mp hn
    have : xs ⊆ ys.erase x := by
      intro y hy
      have hne : y ≠ x := fun e => hn'.1 (e ▸ hy)
      exact (List.mem_erase_of_ne hne).mpr (hs (List.mem_cons_of_mem _ hy))
    have := length_le_of_subset hn'.2 this
    rw [List.length_erase_of_mem hx] at this
    have : 0 < ys.length := List.length_pos_of_mem hx
    simp only [List.length_cons]
    omega

theorem decode_thinned {P : Call → Prop} (a : Adapter) (mf : Int) :
    ∀ {cs kept : List Call} (Fc Fk : List String) (effs : List (Call × Option StateEffect)),
      Thinned P cs kept → Fk.Nodup → Fk ⊆ Fc → decode a mf Fc cs = .ok effs →
      ∃ effs', decode a mf Fk kept = .ok effs'
  | _, _, _, Fk, _, .nil, _, _, _ => ⟨[], rfl⟩
  | _, _, Fc, Fk, effs, .keep c ht, hn, hs, h => by
    unfold decode at h ⊢
    cases hp : a.project c with
    | none =>
      simp only [hp] at h ⊢
      obtain ⟨tail, h1, _⟩ := bind_ok h
      obtain ⟨t, ht'⟩ := decode_thinned a mf Fc Fk tail ht hn hs h1
      exact ⟨_, by rw [ht']; rfl⟩
    | some e =>
      simp only [hp] at h ⊢
      split at h
      · cases h
      rename_i hbudget
      split at h
      · cases h
      rename_i hdep
      obtain ⟨tail, h1, _⟩ := bind_ok h
      have hs' : addFields Fk (effectFields e) ⊆ addFields Fc (effectFields e) := by
        intro x hx
        rcases (mem_addFields _ _ x).mp hx with hx | hx
        · exact (mem_addFields _ _ x).mpr (.inl (hs hx))
        · exact (mem_addFields _ _ x).mpr (.inr hx)
      have hn' := nodup_addFields (effectFields e) Fk hn
      have hle := length_le_of_subset hn' hs'
      obtain ⟨t, ht'⟩ := decode_thinned a mf _ _ tail ht hn' hs' h1
      rw [ite_eq_right (by omega), ite_eq_right hdep, ht']
      exact ⟨_, rfl⟩
  | _, _, Fc, Fk, effs, .drop c _ ht, hn, hs, h => by
    unfold decode at h
    cases hp : a.project c with
    | none =>
      simp only [hp] at h
      obtain ⟨tail, h1, _⟩ := bind_ok h
      exact decode_thinned a mf Fc Fk tail ht hn hs h1
    | some e =>
      simp only [hp] at h
      split at h
      · cases h
      split at h
      · cases h
      obtain ⟨tail, h1, _⟩ := bind_ok h
      exact decode_thinned a mf _ Fk tail ht hn
        (fun x hx => (mem_addFields _ _ x).mpr (.inl (hs hx))) h1

/-- Equal as dicts. -/
def Equiv (K₁ K₂ : Known) : Prop := ∀ x, K₁.get x = K₂.get x

theorem Equiv.symm {K₁ K₂ : Known} (h : Equiv K₁ K₂) : Equiv K₂ K₁ := fun x => (h x).symm
theorem Equiv.trans {K₁ K₂ K₃ : Known} (h : Equiv K₁ K₂) (h' : Equiv K₂ K₃) : Equiv K₁ K₃ :=
  fun x => (h x).trans (h' x)

theorem get_erase : ∀ (K : Known) (k x : String), (K.erase k).get x = if k = x then none else K.get x
  | [], k, x => by simp [Known.erase, Known.get]
  | (k', v) :: K, k, x => by
    have ih := get_erase K k x
    simp only [Known.erase] at ih ⊢
    by_cases h1 : k' = k
    · subst h1
      simp only [List.filter_cons, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ite_false]
      rw [ih]
      by_cases h2 : k' = x <;> simp [Known.get, h2]
    · simp only [List.filter_cons, ne_eq, h1, not_false_eq_true, decide_true, ite_true, Known.get]
      rw [ih]
      by_cases h2 : k' = x
      · subst h2; simp [Ne.symm h1]
      · simp [h2]

theorem get_set (K : Known) (k x : String) (v : Int) : (K.set k v).get x = if k = x then some v else K.get x := by
  simp only [Known.set, Known.get, get_erase]
  by_cases h : k = x <;> simp [h]

theorem Equiv.set {K₁ K₂ : Known} (h : Equiv K₁ K₂) (k : String) (v : Int) : Equiv (K₁.set k v) (K₂.set k v) := by
  intro x; simp only [get_set, h x]

theorem Equiv.erase {K₁ K₂ : Known} (h : Equiv K₁ K₂) (k : String) : Equiv (K₁.erase k) (K₂.erase k) := by
  intro x; simp only [get_erase, h x]

theorem Equiv.writeKnown : ∀ (ws : List (String × Int)) {K₁ K₂ : Known}, Equiv K₁ K₂ →
    Equiv (Configuration.writeKnown ws K₁) (Configuration.writeKnown ws K₂)
  | [], _, _, h => h
  | (k, v) :: ws, _, _, h => Equiv.writeKnown ws (h.set k v)

theorem Equiv.eraseAll : ∀ (ks : List String) {K₁ K₂ : Known}, Equiv K₁ K₂ →
    Equiv (ks.foldl Known.erase K₁) (ks.foldl Known.erase K₂)
  | [], _, _, h => h
  | k :: ks, _, _, h => Equiv.eraseAll ks (h.erase k)

theorem checkReads_congr {K₁ K₂ : Known} (h : Equiv K₁ K₂) :
    ∀ rs : List (String × Int), checkReads K₁ rs = checkReads K₂ rs
  | [] => rfl
  | (k, v) :: rs => by simp only [checkReads, h k, checkReads_congr h rs]

theorem advance_congr {K₁ K₂ K₁' : Known} {e : Option StateEffect} (h : Equiv K₁ K₂) (h1 : advance K₁ e = .ok K₁') :
    advance K₂ e = .ok (advanced K₂ e) ∧ Equiv K₁' (advanced K₂ e) := by
  rw [advance_ok h1]
  cases e with
  | none => exact ⟨rfl, fun _ => rfl⟩
  | some e =>
    by_cases ho : e.ordered
    · simp only [advance, ho, ite_true] at h1
      obtain ⟨_, hr, _⟩ := bind_ok h1
      rw [checkReads_congr h] at hr
      simp only [advance, advanced, ho, ite_true, hr]
      exact ⟨rfl, (h.eraseAll e.clobbers).writeKnown e.writes⟩
    · simp only [advance, advanced, ho]
      exact ⟨rfl, fun _ => rfl⟩

theorem writeKnown_held : ∀ (ws : List (String × Int)) (K : Known), (∀ p ∈ ws, K.get p.1 = some p.2) →
    Equiv (writeKnown ws K) K
  | [], _, _ => fun _ => rfl
  | (k, v) :: ws, K, h => by
    have hk : Equiv (K.set k v) K := by
      intro x; rw [get_set]
      by_cases hx : k = x
      · subst hx; simp [h (k, v) List.mem_cons_self]
      · simp [hx]
    have ih := writeKnown_held ws (K.set k v) (fun p hp => (hk p.1).trans (h p (List.mem_cons_of_mem _ hp)))
    exact ih.trans hk

/-- Advancing over a redundant pure write leaves the same dict. -/
theorem advanced_redundant {a : Adapter} (wf : a.WellFormed) {c : Call} {e : StateEffect} {L : Known}
    (hp : a.project c = some e) (hr : redundant L (some e) = true) : Equiv (advanced L (some e)) L := by
  simp only [redundant, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hr
  obtain ⟨ho, _, hc⟩ := (wf c e hp).pure hr.1
  simp only [advanced, ho, ite_true, hc, List.foldl_nil]
  exact writeKnown_held _ _ hr.2

theorem redundant_congr {K₁ K₂ : Known} (h : Equiv K₁ K₂) (e : Option StateEffect) :
    redundant K₁ e = redundant K₂ e := by
  cases e <;> simp only [redundant, h _]

theorem same_of_equiv {K₁ K₂ : Known} (h : Equiv K₁ K₂) : Known.same K₁ K₂ = true := by
  simp [Known.same, List.all_eq_true, h _]

/-- The checker's greedy cursor never mistakes a dropped write for the next retained call: the
pass would have dropped that call too. -/
theorem plan_head {a : Adapter} (wf : a.WellFormed) : ∀ (cs : List Call) (L : Known) (kept : List Call) (c : Call),
    plan true L (decoded a cs) = .ok kept → redundant L (a.project c) = true → kept.head? ≠ some c
  | [], _, kept, _, h, _ => by cases h; simp
  | d :: ds, L, kept, c, h, hr => by
    simp only [decoded, List.map_cons, plan] at h
    obtain ⟨next, hn, h⟩ := bind_ok h
    obtain ⟨kept', hk, h⟩ := bind_ok h
    cases h
    split
    · rename_i hd
      simp only [Bool.true_and] at hd
      cases hp : a.project d with
      | none => rw [hp] at hd; simp [redundant] at hd
      | some e =>
        rw [hp] at hd hn
        have heq : Equiv next L := (advance_ok hn) ▸ advanced_redundant wf hp hd
        exact plan_head wf ds next kept' c hk (by rw [redundant_congr heq]; exact hr)
    · rename_i hd
      simp only [List.head?_cons, ne_eq, Option.some.injEq]
      intro hdc
      subst hdc
      exact hd (by simp [hr])

theorem replay_accepts {a : Adapter} (wf : a.WellFormed) (enabled : Bool) :
    ∀ (cs : List Call) (L src out : Known) (kept : List Call) (n : Nat),
      plan enabled L (decoded a cs) = .ok kept → Equiv src L → Equiv out L →
      ∃ r, replay (decoded a cs) (decoded a kept) src out n = .ok r
  | [], _, _, _, kept, n, h, _, _ => by cases h; exact ⟨n, rfl⟩
  | c :: cs, L, src, out, kept, n, h, hs, ho => by
    simp only [decoded, List.map_cons, plan] at h
    obtain ⟨next, hn, h⟩ := bind_ok h
    obtain ⟨kept', hk, h⟩ := bind_ok h
    cases h
    have ⟨hs1, hs2⟩ := advance_congr hs.symm hn
    have ⟨ho1, ho2⟩ := advance_congr ho.symm hn
    split
    · rename_i hd
      simp only [Bool.and_eq_true] at hd
      obtain ⟨rfl, hd⟩ := hd
      cases hp : a.project c with
      | none => rw [hp] at hd; simp [redundant] at hd
      | some e =>
        rw [hp] at hd hn hs1 hs2
        have heq : Equiv next L := (advance_ok hn) ▸ advanced_redundant wf hp hd
        have hm : matchHead c (kept'.map fun c => (c, a.project c)) = none := by
          cases kept' with
          | nil => rfl
          | cons c' ks =>
            have := plan_head wf cs next (c' :: ks) c hk (by rw [redundant_congr heq, hp]; exact hd)
            simp only [List.head?_cons, ne_eq, Option.some.injEq] at this
            simp [matchHead, Ne.symm this]
        have hom : omitted out (some e) = .ok () := by
          have hd' := hd
          simp only [redundant, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hd'
          obtain ⟨ho', _, _⟩ := (wf c e hp).pure hd'.1
          simp only [omitted, hd'.1, ho', Bool.and_self, ite_true, List.all_eq_true, beq_iff_eq]
          rw [ite_eq_left (fun p hp' => (ho p.1).trans (hd'.2 p hp'))]
          rfl
        have hsame : Known.same (advanced src (some e)) out = true :=
          same_of_equiv ((hs2.symm.trans heq).trans ho.symm)
        obtain ⟨r, hr⟩ := replay_accepts wf true cs next (advanced src (some e)) out kept' (n + 1) hk
          hs2.symm (ho.trans heq.symm)
        refine ⟨r, ?_⟩
        simp only [decoded, List.map_cons, replay, hp]
        rw [hm]
        simp only [hom, hs1, hsame, bind, Except.bind, ite_true]
        exact hr
    · obtain ⟨r, hr⟩ := replay_accepts wf enabled cs next (advanced src (a.project c)) (advanced out (a.project c))
        kept' n hk hs2.symm ho2.symm
      refine ⟨r, ?_⟩
      simp only [decoded, List.map_cons, replay, matchHead, ite_true, ne_eq, not_true_eq_false, ite_false]
      simp only [hs1, ho1, same_of_equiv (hs2.symm.trans ho2), bind, Except.bind, ite_true]
      exact hr

theorem carried_calls : ∀ cs : List Call, Stmt.carriedList (cs.map .call) = false
  | [] => rfl
  | c :: cs => by simp [Stmt.carriedList, Stmt.carried, carried_calls cs]

theorem straight_calls : ∀ cs : List Call, straight (cs.map .call) = some cs
  | [] => rfl
  | c :: cs => by simp [straight, straight_calls cs]

theorem okList_calls (names bound : List String) :
    ∀ cs : List Call, Stmt.okList names bound (cs.map .call) = cs.all (·.operandsOk names bound)
  | [] => rfl
  | c :: cs => by simp [Stmt.okList, Stmt.ok, okList_calls names bound cs]

theorem tokens_thinned : ∀ {xs ys : List Call} (p : List String), Thinned (fun c => dependent c = false) xs ys →
    Stmt.tokensList p (ys.map .call) = Stmt.tokensList p (xs.map .call)
  | _, _, _, .nil => rfl
  | _, _, _, .keep c h => by
    have ih := fun p => tokens_thinned p h
    simp only [List.map_cons, Stmt.tokensList, ih]
  | _, _, p, .drop c hc h => by
    simp only [dependent, Bool.or_eq_false_iff, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none,
      Bool.not_eq_false', List.isEmpty_iff] at hc
    obtain ⟨⟨hpt, haw⟩, _⟩ := hc
    simp only [List.map_cons, Stmt.tokensList, Stmt.tokens, hpt, haw, List.all_nil, Bool.true_and,
      tokens_thinned p h]

theorem effects_thinned {k : Kernel} {a : Adapter} {mc mf : Int} {cs kept : List Call}
    (he : effects k a mc mf = .ok (decoded a cs)) (hb : k.body = cs.map .call)
    (ht : Thinned (fun c => ∃ e, a.project c = some e ∧ e.pureWrite = true) cs kept) :
    effects { k with body := kept.map .call } a mc mf = .ok (decoded a kept) := by
  simp only [effects, Kernel.structureOk, hb, carried_calls, straight_calls, Bool.false_eq_true, ite_false] at he ⊢
  split at he
  · cases he
  rename_i hst
  split at he
  · cases he
  rename_i hbd
  split at he
  · cases he
  rename_i hlen
  have hdep := decode_pure a mf [] cs _ he
  have ht' := ht.weaken (fun c hc ⟨e, he', hpw⟩ => hdep c hc e he' hpw)
  obtain ⟨effs', hd⟩ := decode_thinned a mf [] [] _ ht List.nodup_nil (fun _ h => h) he
  have := decode_ok a mf [] kept effs' hd
  subst this
  have hst' : (argsOk k.args && Stmt.okList (k.args.map (·.name)) [] (kept.map .call) &&
      (Stmt.tokensList [] (kept.map .call)).1) = true := by
    simp only [Bool.not_eq_true', Bool.not_eq_false] at hst
    simp only [Bool.and_eq_true, okList_calls, List.all_eq_true] at hst ⊢
    refine ⟨⟨hst.1.1, fun c hc => hst.1.2 c (ht.sublist.subset hc)⟩, ?_⟩
    rw [tokens_thinned [] ht']
    exact hst.2
  have hlen' : ¬ ((kept.length : Int) > mc) := by
    have := ht.sublist.length_le
    omega
  simp only [hst', Bool.not_true, Bool.false_eq_true, ite_false, hbd, hlen', hd]

/-- **The checker accepts the pass's own output.** Once the pass has decoded the kernel and planned
its omissions, its built-in `verify_configuration_rewrite` call never rejects the result; only an
unprintable kernel can still fail. -/
theorem eliminate_accepted {a : Adapter} (wf : a.WellFormed) {k : Kernel} {enabled : Bool} {maxCalls maxFields : Int}
    {effs : List (Call × Option StateEffect)} {kept : List Call}
    (he : effects k a maxCalls maxFields = .ok effs) (hp : plan enabled [] effs = .ok kept)
    (hprint : k.textError = none) :
    ∃ report, eliminate k a enabled maxCalls maxFields = .ok ({ k with body := kept.map .call }, report) := by
  obtain ⟨cs, hb, rfl⟩ := effects_ok he
  have he' := effects_thinned he hb (plan_thinned a enabled cs [] kept hp)
  obtain ⟨r, hr⟩ := replay_accepts wf enabled cs [] [] [] kept 0 hp (fun _ => rfl) (fun _ => rfl)
  have hsi : sameInterface k { k with body := kept.map .call } = true := by simp [sameInterface]
  have hpr : printable k = .ok () := by simp [printable, hprint]; rfl
  have hpr' : printable { k with body := kept.map .call } = .ok () := hpr
  refine ⟨⟨(decoded a cs).length, (decoded a kept).length, r, (decoded a cs).countP (barrier ·.2)⟩, ?_⟩
  simp only [eliminate, verify, he, hp, he', hsi, hr, hpr, hpr', bind, Except.bind, Bool.not_true,
    Bool.false_eq_true, ite_false]
  rfl

/-! ### The statement is not vacuous

`Preserves pass` is the property of `eliminate_correct`, for a pass given as a function. It holds
for the planning loop of the real pass on its own, without the check it runs afterwards, and
fails for each of three plausible mistakes. -/

/-- A pass preserves observable behaviour. -/
def Preserves (pass : Adapter → Kernel → Result Kernel) : Prop :=
  ∀ (a : Adapter), a.WellFormed → ∀ (k k' : Kernel), pass a k = .ok k' →
    ∀ (H : Type) (W : World H) (σ : Config) (hidden : H), k'.observe W a.effect σ hidden = k.observe W a.effect σ hidden

/-- Decode, then drop what `p` drops; no rewrite check. -/
def planPass (p : Known → List (Call × Option StateEffect) → Result (List Call)) (a : Adapter) (k : Kernel) :
    Result Kernel := do
  let effs ← effects k a 4096 256
  let kept ← p [] effs
  pure { k with body := kept.map .call }

theorem plan_preserves : Preserves (planPass (plan true)) := by
  intro a wf k k' h H W σ hidden
  unfold planPass at h
  obtain ⟨effs, he, h⟩ := bind_ok h
  obtain ⟨kept, hp, h⟩ := bind_ok h
  cases h
  obtain ⟨cs, hb, rfl⟩ := effects_ok he
  simp only [Kernel.observe, Kernel.instances_straight _ _ hb,
    Kernel.instances_straight { k with body := kept.map .call } kept rfl]
  exact plan_run W a wf true cs [] kept _ hp (agrees_nil _)

/-- Mistake: known state survives a call with unknown or unordered effects. -/
def planAcrossBarriers : Known → List (Call × Option StateEffect) → Result (List Call)
  | _, [] => pure []
  | live, (c, e) :: rest => do
    let next ← match e with
      | some e => if e.ordered then advance live (some e) else pure live
      | none => pure live
    let kept ← planAcrossBarriers next rest
    pure (if redundant live e then kept else c :: kept)

/-- Mistake: a write is redundant when its field is known, whatever its value. -/
def planKnownField : Known → List (Call × Option StateEffect) → Result (List Call)
  | _, [] => pure []
  | live, (c, e) :: rest => do
    let next ← advance live e
    let kept ← planKnownField next rest
    let known := match e with
      | some e => e.pureWrite && e.writes.all (fun (k, _) => (live.get k).isSome)
      | none => false
    pure (if known then kept else c :: kept)

/-- Mistake: clobbered fields stay known. -/
def planKeepClobbered : Known → List (Call × Option StateEffect) → Result (List Call)
  | _, [] => pure []
  | live, (c, e) :: rest => do
    let next ← match e with
      | some e => if e.ordered then pure (writeKnown e.writes live) else pure []
      | none => pure []
    let kept ← planKeepClobbered next rest
    pure (if redundant live e then kept else c :: kept)

namespace Counterexample

def call (instr : String) : Call := { instr }

def adapter : Adapter := ⟨fun c =>
  if c.instr = "one" then some { writes := [("cfg", 1)], ordered := true, pureWrite := true }
  else if c.instr = "two" then some { writes := [("cfg", 2)], ordered := true, pureWrite := true }
  else if c.instr = "reset" then some { clobbers := ["cfg"], ordered := true }
  else if c.instr = "use" then some { ordered := true }
  else none⟩

theorem adapter_wf : adapter.WellFormed := by
  intro c e h
  simp only [adapter] at h
  split at h
  · cases h; rfl
  split at h
  · cases h; rfl
  split at h
  · cases h; rfl
  split at h
  · cases h; rfl
  · cases h

/-- Unknown calls reset the configuration to zero; clobbered fields become zero. -/
def world : World Unit := ⟨fun _ _ _ h => h, fun _ _ _ _ _ => 0, fun _ _ _ h => (fun _ => 0, h)⟩

def kernel (instrs : List String) : Kernel := { name := "k", args := [], body := instrs.map (.call ∘ call) }

/-- The configuration each event of `k` sees, from an all-zero start. -/
def seen (k : Kernel) : List Int := (k.observe world adapter.effect (fun _ => 0) ()).events.map (·.config "cfg")

theorem refute (pass : Adapter → Kernel → Result Kernel) (instrs out : List String)
    (h : pass adapter (kernel instrs) = .ok (kernel out)) (differ : seen (kernel out) ≠ seen (kernel instrs)) :
    ¬ Preserves pass :=
  fun hp => differ (congrArg (fun m => m.events.map (·.config "cfg"))
    (hp adapter adapter_wf _ _ h Unit world (fun _ => 0) ()))

/-- The pass does remove something, and its checker accepts that. -/
theorem removes : (eliminate (kernel ["one", "use", "one", "use"]) adapter true 4096 256).toOption.map (·.1.body.length) = some 3 := by
  decide

theorem rejects_across_barriers :
    (verify (kernel ["one", "opaque", "one", "use"]) (kernel ["one", "opaque", "use"]) adapter 4096 256).isOk = false := by
  decide

theorem rejects_known_field :
    (verify (kernel ["one", "two", "use"]) (kernel ["one", "use"]) adapter 4096 256).isOk = false := by decide

theorem rejects_keep_clobbered :
    (verify (kernel ["one", "reset", "one", "use"]) (kernel ["one", "reset", "use"]) adapter 4096 256).isOk = false := by
  decide

end Counterexample

open Counterexample in
theorem across_barriers_wrong : ¬ Preserves (planPass planAcrossBarriers) :=
  refute _ ["one", "opaque", "one", "use"] ["one", "opaque", "use"] rfl (by decide)

open Counterexample in
theorem known_field_wrong : ¬ Preserves (planPass planKnownField) :=
  refute _ ["one", "two", "use"] ["one", "use"] rfl (by decide)

open Counterexample in
theorem keep_clobbered_wrong : ¬ Preserves (planPass planKeepClobbered) :=
  refute _ ["one", "reset", "one", "use"] ["one", "reset", "use"] rfl (by decide)

end Merlin.Lib.Configuration
