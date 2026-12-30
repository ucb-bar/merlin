import target.common.loops.configuration

/-!
`lib/transformations/target/common/loops/configuration_loops.py`: hoisting of a loop's leading
pure configuration writes to just before the loop (`hoist_loop_configuration`), and its rewrite
checker (`verify_loop_configuration_rewrite`).

The definitions follow the Python in evaluation order, failure cases and messages, with the
conventions of `Configuration.lean`. Not modelled: the operand-expression part of `_bounded`
(nesting deeper than 64 or more than `max_calls * 1024` operand values), the checks that compare
an adapter's answers for two equal calls (always equal here, where the adapter is a function of
the call), digests, and the counted cleanup (`eliminate_counted_configuration`).
-/
namespace Merlin.Lib.ConfigurationLoops
open Merlin.KernelIR
open Merlin.Lib.Configuration

/-! ### `_bounded` and `_effects` -/

mutual
def nodes : Stmt → Nat
  | .call _ => 1
  | .loop _ _ body _ _ _ => 1 + nodesList body
def nodesList : List Stmt → Nat
  | [] => 0
  | s :: rest => nodes s + nodesList rest
end

mutual
/-- How deep below this statement the deepest statement of its subtree sits. -/
def deepest : Stmt → Nat
  | .call _ => 0
  | .loop _ _ body _ _ _ => match deepestList body with
    | some d => d + 1
    | none => 0
/-- The deepest statement of a list, relative to the list; `none` when it is empty. -/
def deepestList : List Stmt → Option Nat
  | [] => none
  | s :: rest => some (max (deepest s) ((deepestList rest).getD 0))
end

def bounded (k : Kernel) (maxCalls maxFields maxDepth : Int) : Result Unit :=
  if maxCalls ≤ 0 || maxFields ≤ 0 || maxDepth ≤ 0 then
    fail .value "configuration hoisting requires a typed kernel and positive explicit static budgets"
  else if (nodesList k.body : Int) > maxCalls || ((deepestList k.body).getD 0 : Int) > min maxDepth 64 then
    fail .unavailable "configuration loop source/nesting exceeds its explicit budget"
  else pure ()

def effects (k : Kernel) (a : Adapter) (maxCalls maxFields maxDepth : Int) : Result Unit := do
  bounded k maxCalls maxFields maxDepth
  if Stmt.carriedList k.body then fail .unsupported "carried completion events are outside the model"
  if !k.structureOk then
    fail .value "configuration hoisting requires checked loop IR and an explicit qualified effect adapter"
  match decode a maxFields [] (Stmt.callsList k.body) with
  | .error ⟨.unavailable, _⟩ => fail .unavailable "configuration loop field budget exceeded"
  | .error e => .error e
  | .ok _ => pure ()

/-! ### `_pure`, `_mentions`, `_invariants`, `_movable` -/

def isExpr : Value → Bool
  | .expr _ => true
  | _ => false

def pure (a : Adapter) (c : Call) : Bool :=
  match a.project c with
  | some e => e.ordered && e.pureWrite && c.args.all (isExpr ·.2)
  | none => false

def mentions (var : String) (c : Call) : Bool :=
  (c.args ++ c.sets ++ c.assumes).any fun (_, v) => match v with
    | .expr e => var ∈ e.vars
    | _ => false

/-- One write of `_invariants`: a fact survives a write of its own value only. -/
def keepWrite (K : Known) (w : String × Int) : Known :=
  match K.get w.1 with
  | some cur => if w.2 = cur then K else K.erase w.1
  | none => K

def keep (e : StateEffect) (K : Known) : Known := e.writes.foldl keepWrite (e.clobbers.foldl Known.erase K)

mutual
/-- `_invariants`. An unknown or unordered effect empties the facts, which stay empty. -/
def invStmt (a : Adapter) (K : Known) : Stmt → Known
  | .call c => match a.project c with
    | some e => if e.ordered then keep e K else []
    | none => []
  | .loop _ _ body _ _ _ => invList a K body
def invList (a : Adapter) (K : Known) : List Stmt → Known
  | [] => K
  | s :: rest => invList a (invStmt a K s) rest
end

/-- The writes of a run of pure configuration calls, in order. -/
def prefixWrites (a : Adapter) (P : List Call) : List (String × Int) :=
  P.flatMap fun c => match a.project c with
    | some e => e.writes
    | none => []

def established (a : Adapter) (P : List Call) : Known := writeKnown (prefixWrites a P) []

def movable (a : Adapter) (var : String) (extent : Int) (P : List Call) (rest : List Stmt) : Bool :=
  0 < extent && !P.isEmpty && P.all (pure a) && !P.any (mentions var) &&
    Known.same (invList a (established a P) rest) (established a P)

/-! ### `verify_loop_configuration_rewrite` -/

/-- The leading calls of a list and what follows them. -/
def spanCalls : List Stmt → List Call × List Stmt
  | .call c :: rest => let (p, r) := spanCalls rest; (c :: p, r)
  | l => ([], l)

/-- `P` is, call for call, the start of `body`. -/
def prefixOf (P : List Call) (body : List Stmt) : Bool :=
  P.length ≤ body.length && (P.zip body).all fun (c, s) => match s with
    | .call c' => decide (c' = c)
    | .loop .. => false

structure Report where
  hoisted : Nat
  removed : Nat
deriving Repr, DecidableEq

def Report.add (r s : Report) : Report := ⟨r.hoisted + s.hoisted, r.removed + s.removed⟩

mutual
/-- One original statement against the actual output from the cursor on: the output that is left. -/
def cmpStmt (a : Adapter) (mult : Nat) : Stmt → List Stmt → Result (List Stmt × Report)
  | .call _, [] => fail .value "configuration hoisting dropped an original instruction or loop"
  | .call c, .call c' :: rest =>
    if c' = c then .ok (rest, ⟨0, 0⟩) else fail .value "configuration hoisting changed a retained instruction"
  | .call _, .loop .. :: _ => fail .value "configuration hoisting changed a retained instruction"
  | .loop _ _ _ _ _ _, [] => fail .value "configuration hoisting dropped an original instruction or loop"
  | .loop v n body ia ys rs, after@(_ :: _) =>
    match spanCalls after with
    | (pre, .loop v' n' body' ia' ys' rs' :: rest) =>
      if !(v' = v && n' = n && ia' = ia && ys' = ys && rs' = rs) then
        fail .value "configuration hoisting changed a loop domain"
      else if !pre.isEmpty && !(prefixOf pre body && movable a v n pre (body.drop pre.length)) then
        fail .value "actual configuration prefix is not loop invariant or crosses unknown state"
      else
        match cmpList a (mult * n.toNat) pre.length body body' with
        | .ok r => .ok (rest, Report.add ⟨pre.length, mult * (n.toNat - 1) * pre.length⟩ r)
        | .error e => .error e
    | _ => fail .value "configuration prefix has no matching original loop"
/-- `compare(body[skip:], after)`. -/
def cmpList (a : Adapter) (mult : Nat) (skip : Nat) : List Stmt → List Stmt → Result Report
  | [], after => if after.isEmpty then .ok ⟨0, 0⟩ else fail .value "configuration hoisting introduced extra instructions"
  | s :: rest, after =>
    match skip with
    | k + 1 => cmpList a mult k rest after
    | 0 => match cmpStmt a mult s after with
      | .ok (after', r) => match cmpList a mult 0 rest after' with
        | .ok r' => .ok (r.add r')
        | .error e => .error e
      | .error e => .error e
end

def verify (original actual : Kernel) (a : Adapter) (maxCalls maxFields maxDepth : Int) : Result Report := do
  effects original a maxCalls maxFields maxDepth
  effects actual a maxCalls maxFields maxDepth
  if !sameInterface original actual then fail .value "configuration hoisting changed the invocation boundary"
  else cmpList a 1 0 original.body actual.body

/-! ### `hoist_loop_configuration` -/

def leadingPure (a : Adapter) : List Stmt → List Call
  | .call c :: rest => if pure a c then c :: leadingPure a rest else []
  | _ => []

mutual
def rwStmt (a : Adapter) (enabled : Bool) : Stmt → List Stmt
  | .call c => [.call c]
  | .loop v n body ia ys rs =>
    let pre := if enabled then leadingPure a body else []
    if movable a v n pre (body.drop pre.length) then
      pre.map .call ++ [.loop v n (rwList a enabled pre.length body) ia ys rs]
    else [.loop v n (rwList a enabled 0 body) ia ys rs]
/-- `rewrite(body[skip:])`. -/
def rwList (a : Adapter) (enabled : Bool) (skip : Nat) : List Stmt → List Stmt
  | [] => []
  | s :: rest => match skip with
    | k + 1 => rwList a enabled k rest
    | 0 => rwStmt a enabled s ++ rwList a enabled 0 rest
end

def hoist (k : Kernel) (a : Adapter) (enabled : Bool) (maxCalls maxFields maxDepth : Int) : Result (Kernel × Report) := do
  bounded k maxCalls maxFields maxDepth
  printable k
  effects k a maxCalls maxFields maxDepth
  let out := { k with body := rwList a enabled 0 k.body }
  let report ← verify k out a maxCalls maxFields maxDepth
  printable out
  return (out, report)

/-! ## Proofs

The kernels' meaning is `Kernel.observe` with the adapter as effect model, as in
`Configuration.lean`. A moved prefix of pure writes updates the configuration by a fixed,
idempotent function, and the facts it establishes survive every remaining instance of the loop
body, nested loops included: so it may run once, before the loop, instead of on every iteration
(`run_hoist`). `verify_sound` follows the checker's recursion over the original kernel. -/

/-- Every fact holds in the configuration, reading the facts as a dict. -/
def Holds (K : Known) (σ : Config) : Prop := ∀ x v, K.get x = some v → σ x = v

/-! ### Writes -/

/-- The value the last write to `x` leaves, if any. -/
def lastWrite (x : String) (o : Option Int) (w : String × Int) : Option Int := if w.1 = x then some w.2 else o

theorem get_writeKnown : ∀ (ws : List (String × Int)) (K : Known) (x : String),
    (writeKnown ws K).get x = ws.foldl (lastWrite x) (K.get x)
  | [], _, _ => rfl
  | (k, v) :: ws, K, x => by
    show (writeKnown ws (K.set k v)).get x = ws.foldl (lastWrite x) (lastWrite x (K.get x) (k, v))
    rw [get_writeKnown ws (K.set k v) x, get_set]
    rfl

theorem writeAll_apply : ∀ (ws : List (String × Int)) (σ : Config) (x : String),
    some (writeAll ws σ x) = ws.foldl (lastWrite x) (some (σ x))
  | [], _, _ => rfl
  | (k, v) :: ws, σ, x => by
    show some (writeAll ws (fun y => if y = k then v else σ y) x) =
      ws.foldl (lastWrite x) (lastWrite x (some (σ x)) (k, v))
    rw [writeAll_apply ws _ x]
    by_cases h : x = k
    · subst h; simp [lastWrite]
    · have h' : ¬ k = x := fun e => h e.symm
      simp [lastWrite, h, h']

theorem foldl_lastWrite (x : String) : ∀ (ws : List (String × Int)) (init : Option Int),
    ws.foldl (lastWrite x) init = (ws.foldl (lastWrite x) none).or init
  | [], _ => rfl
  | w :: ws, init => by
    simp only [List.foldl_cons]
    rw [foldl_lastWrite x ws (lastWrite x init w), foldl_lastWrite x ws (lastWrite x none w)]
    cases ws.foldl (lastWrite x) none with
    | some _ => rfl
    | none =>
      simp only [lastWrite]
      split <;> rfl

/-- Writes whose last values already hold change nothing. -/
theorem writeAll_fix (ws : List (String × Int)) (σ : Config) (h : Holds (writeKnown ws []) σ) :
    writeAll ws σ = σ := by
  funext x
  have h1 := writeAll_apply ws σ x
  rw [foldl_lastWrite] at h1
  have h2 := get_writeKnown ws [] x
  cases hw : ws.foldl (lastWrite x) none with
  | none =>
    rw [hw] at h1
    exact Option.some.inj h1
  | some v =>
    rw [hw] at h1
    have hv := h x v (by rw [h2]; exact hw)
    rw [hv]
    exact Option.some.inj h1

theorem holds_writeAll (ws : List (String × Int)) (σ : Config) : Holds (writeKnown ws []) (writeAll ws σ) :=
  fun _ _ h => (agrees_writeKnown ws (agrees_nil σ)).get h

/-- A field keeps its value through writes that write it only that value. -/
theorem writeAll_keeps {x : String} {v : Int} : ∀ (ws : List (String × Int)) (σ : Config), σ x = v →
    (∀ w ∈ ws, w.1 = x → w.2 = v) → writeAll ws σ x = v
  | [], _, h, _ => h
  | (k, w) :: ws, σ, h, hw =>
    writeAll_keeps (σ := fun y => if y = k then w else σ y) ws
      (by
        by_cases hx : x = k
        · subst hx; simpa using hw (x, w) List.mem_cons_self rfl
        · simp [hx, h])
      (fun p hp => hw p (List.mem_cons_of_mem _ hp))

/-! ### `_invariants` -/

theorem get_eraseAll : ∀ (cs : List String) (K : Known) (x : String) (v : Int),
    (cs.foldl Known.erase K).get x = some v → K.get x = some v ∧ x ∉ cs
  | [], _, _, _, h => ⟨h, by simp⟩
  | c :: cs, K, x, v, h => by
    have ⟨h1, h2⟩ := get_eraseAll cs (K.erase c) x v h
    rw [get_erase] at h1
    split at h1
    · cases h1
    · rename_i hc
      refine ⟨h1, ?_⟩
      simp only [List.mem_cons, not_or]
      exact ⟨fun e => hc e.symm, h2⟩

theorem get_keepWrites : ∀ (ws : List (String × Int)) (K : Known) (x : String) (v : Int),
    (ws.foldl keepWrite K).get x = some v → K.get x = some v ∧ ∀ w ∈ ws, w.1 = x → w.2 = v
  | [], _, _, _, h => ⟨h, by simp⟩
  | w :: ws, K, x, v, h => by
    have ⟨h1, h2⟩ := get_keepWrites ws (keepWrite K w) x v h
    have hw : K.get x = some v ∧ (w.1 = x → w.2 = v) := by
      unfold keepWrite at h1
      split at h1
      · rename_i cur hcur
        split at h1
        · rename_i hwc
          refine ⟨h1, fun hx => ?_⟩
          subst hx
          rw [hcur] at h1
          cases h1
          exact hwc
        · rw [get_erase] at h1
          split at h1
          · cases h1
          · rename_i hne
            exact ⟨h1, fun hx => absurd hx hne⟩
      · rename_i hnone
        refine ⟨h1, fun hx => ?_⟩
        subst hx
        rw [hnone] at h1
        cases h1
    refine ⟨hw.1, fun w' hw' => ?_⟩
    rcases List.mem_cons.mp hw' with rfl | hw'
    · exact hw.2
    · exact h2 w' hw'

theorem get_keep (e : StateEffect) (K : Known) (x : String) (v : Int) (h : (keep e K).get x = some v) :
    K.get x = some v ∧ x ∉ e.clobbers ∧ ∀ w ∈ e.writes, w.1 = x → w.2 = v :=
  let ⟨h1, h2⟩ := get_keepWrites _ _ x v h
  let ⟨h3, h4⟩ := get_eraseAll _ _ x v h1
  ⟨h3, h4, h2⟩

theorem get_nil (x : String) (v : Int) (h : Known.get [] x = some v) : False := by
  simp [Known.get] at h

mutual
theorem invStmt_mono (a : Adapter) : ∀ (s : Stmt) (K : Known) (x : String) (v : Int),
    (invStmt a K s).get x = some v → K.get x = some v
  | .call c, K, x, v, h => by
    simp only [invStmt] at h
    split at h
    · split at h
      · exact (get_keep _ _ x v h).1
      · exact (get_nil x v h).elim
    · exact (get_nil x v h).elim
  | .loop _ _ body _ _ _, K, x, v, h => invList_mono a body K x v h
theorem invList_mono (a : Adapter) : ∀ (body : List Stmt) (K : Known) (x : String) (v : Int),
    (invList a K body).get x = some v → K.get x = some v
  | [], _, _, _, h => h
  | s :: rest, K, x, v, h => invStmt_mono a s K x v (invList_mono a rest _ x v h)
end

theorem step_keeps {H : Type} (W : World H) (a : Adapter) (m : Machine H) (c : Call) (env : Env)
    (e : StateEffect) (hp : a.project c = some e) (ho : e.ordered = true) {x : String} {v : Int}
    (hx : x ∉ e.clobbers) (hw : ∀ w ∈ e.writes, w.1 = x → w.2 = v) (hm : m.config x = v) :
    (step W a.effect m (c, env)).config x = v := by
  have hap : (e.apply (W.clobber c env m.config m.hidden) m.config) x = v :=
    writeAll_keeps _ _ (by simp [clobberAll, hx, hm]) hw
  simp only [step, Adapter.effect, hp, ho, ite_true]
  split <;> exact hap

mutual
/-- A fact `_invariants` keeps survives every instance of the statement. -/
theorem invStmt_keeps {H : Type} (W : World H) (a : Adapter) : ∀ (s : Stmt) (K : Known) (x : String) (v : Int),
    (invStmt a K s).get x = some v → ∀ (env : Env) (m : Machine H), m.config x = v →
      (run W a.effect (s.instances env) m).config x = v
  | .call c, K, x, v, h, env, m, hm => by
    simp only [invStmt] at h
    cases hp : a.project c with
    | none => simp only [hp] at h; exact (get_nil x v h).elim
    | some e =>
      simp only [hp] at h
      split at h
      · rename_i ho
        have ⟨_, hx, hw⟩ := get_keep _ _ x v h
        exact step_keeps W a m c env e hp ho hx hw hm
      · exact (get_nil x v h).elim
  | .loop w _ body _ _ _, K, x, v, h, env, m, hm => by
    rw [instances_loop]
    have each := invList_keeps W a body K x v h
    have key : ∀ (is : List Nat) (m : Machine H), m.config x = v →
        (run W a.effect (is.flatMap fun (i : Nat) => Stmt.instancesList ((w, (i : Int)) :: env) body) m).config x = v := by
      intro is
      induction is with
      | nil => intro m hm; exact hm
      | cons i is ih =>
        intro m hm
        rw [List.flatMap_cons, run_append]
        exact ih _ (each _ m hm)
    exact key _ m hm
theorem invList_keeps {H : Type} (W : World H) (a : Adapter) : ∀ (body : List Stmt) (K : Known) (x : String)
    (v : Int), (invList a K body).get x = some v → ∀ (env : Env) (m : Machine H), m.config x = v →
      (run W a.effect (Stmt.instancesList env body) m).config x = v
  | [], _, _, _, _, _, _, hm => hm
  | s :: rest, K, x, v, h, env, m, hm => by
    rw [instancesList_cons, run_append]
    exact invList_keeps W a rest _ x v h env _ (invStmt_keeps W a s K x v (invList_mono a rest _ x v h) env m hm)
end

theorem same_get {K₁ K₂ : Known} (h : Known.same K₁ K₂ = true) {x : String} {v : Int} (hx : K₂.get x = some v) :
    K₁.get x = some v := by
  simp only [Known.same, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at h
  rw [h.2 _ (Known.get_mem hx)]
  exact hx

/-! ### The moved prefix -/

theorem run_pure {H : Type} (W : World H) (a : Adapter) (wf : a.WellFormed) :
    ∀ (P : List Call) (env : Env) (m : Machine H), P.all (pure a) = true →
      run W a.effect (P.map (·, env)) m = { m with config := writeAll (prefixWrites a P) m.config }
  | [], _, _, _ => rfl
  | c :: P, env, m, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨hc, hP⟩ := h
    cases hp : a.project c with
    | none => simp [pure, hp] at hc
    | some e =>
      simp only [pure, hp, Bool.and_eq_true] at hc
      obtain ⟨⟨ho, hpw⟩, _⟩ := hc
      have ⟨_, _, hcl⟩ := (wf c e hp).pure hpw
      have hs : step W a.effect m (c, env) = { m with config := writeAll e.writes m.config } := by
        have : clobberAll e.clobbers (W.clobber c env m.config m.hidden) m.config = m.config := by
          funext y; simp [clobberAll, hcl]
        simp only [step, Adapter.effect, hp, ho, hpw, ite_true, StateEffect.apply, this]
      simp only [List.map_cons, run_cons, hs]
      rw [run_pure W a wf P env _ hP]
      simp only [prefixWrites, List.flatMap_cons, hp, writeAll, List.foldl_append]

theorem prefixOf_split : ∀ (P : List Call) (body : List Stmt), prefixOf P body = true →
    body = P.map .call ++ body.drop P.length
  | [], body, _ => by simp
  | _ :: _, [], h => by simp [prefixOf] at h
  | c :: P, s :: body, h => by
    simp only [prefixOf, List.length_cons, List.zip_cons_cons, List.all_cons, Bool.and_eq_true,
      decide_eq_true_eq] at h
    obtain ⟨hl, hs, hz⟩ := h
    cases s with
    | loop => simp at hs
    | call c' =>
      simp only [decide_eq_true_eq] at hs
      subst hs
      simp only [List.map_cons, List.cons_append, List.length_cons, List.drop_succ_cons, List.cons.injEq, true_and]
      exact prefixOf_split P body (by simp only [prefixOf, Bool.and_eq_true, decide_eq_true_eq]; exact ⟨by omega, hz⟩)

theorem spanCalls_eq : ∀ l : List Stmt, l = (spanCalls l).1.map .call ++ (spanCalls l).2
  | [] => rfl
  | .call c :: rest => by
    simp only [spanCalls, List.map_cons, List.cons_append, List.cons.injEq, true_and]
    exact spanCalls_eq rest
  | .loop .. :: _ => rfl

/-- **One hoist.** Running a movable prefix once before the loop runs the same as running it in
every iteration. -/
theorem run_hoist_loop {H : Type} (W : World H) (a : Adapter) (wf : a.WellFormed) (v : String) (n : Int)
    (P : List Call) (R body' : List Stmt) (hm : movable a v n P R = true)
    (hb : ∀ env (m : Machine H), run W a.effect (Stmt.instancesList env body') m = run W a.effect (Stmt.instancesList env R) m)
    (env : Env) (m : Machine H) :
    run W a.effect (P.map (·, env) ++ (List.range n.toNat).flatMap fun (i : Nat) =>
        Stmt.instancesList ((v, (i : Int)) :: env) body') m =
      run W a.effect ((List.range n.toNat).flatMap fun (i : Nat) =>
        Stmt.instancesList ((v, (i : Int)) :: env) (P.map .call ++ R)) m := by
  simp only [movable, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at hm
  obtain ⟨⟨⟨⟨hn, _⟩, hpure⟩, _⟩, hsame⟩ := hm
  simp only [instancesList_append, instances_calls]
  have hne : List.range n.toNat ≠ [] := by
    simp only [ne_eq, List.range_eq_nil]
    omega
  exact run_hoist W a.effect (Holds (established a P)) (writeAll (prefixWrites a P)) (holds_writeAll _)
    (writeAll_fix _) _ (fun m => run_pure W a wf P env m hpure)
    (fun i => P.map (·, ((v, (i : Int)) :: env)))
    (fun i => Stmt.instancesList ((v, (i : Int)) :: env) R)
    (fun i => Stmt.instancesList ((v, (i : Int)) :: env) body') _ hne
    (fun i _ m => run_pure W a wf P _ m hpure) (fun i _ m => hb _ m)
    (fun i _ m hm x val hx => invList_keeps W a R _ x val (same_get hsame hx) _ m (hm x val hx)) m

/-! ### The checker -/

mutual
theorem cmpStmt_sound {H : Type} (W : World H) (a : Adapter) (wf : a.WellFormed) :
    ∀ (s : Stmt) (mult : Nat) (after rest : List Stmt) (r : Report), cmpStmt a mult s after = .ok (rest, r) →
      ∃ pre : List Stmt, after = pre ++ rest ∧
        ∀ env (m : Machine H), run W a.effect (Stmt.instancesList env pre) m = run W a.effect (s.instances env) m
  | .call c, mult, after, rest, r, h => by
    cases after with
    | nil => simp [cmpStmt, fail] at h
    | cons b bs =>
      cases b with
      | loop => simp [cmpStmt, fail] at h
      | call c' =>
        simp only [cmpStmt] at h
        split at h
        · rename_i hc
          cases h
          subst hc
          exact ⟨[.call c'], rfl, fun env m => rfl⟩
        · cases h
  | .loop v n body ia ys rs, mult, after, rest, r, h => by
    cases after with
    | nil => simp [cmpStmt, fail] at h
    | cons b bs =>
      simp only [cmpStmt] at h
      have hsplit := spanCalls_eq (b :: bs)
      split at h
      · rename_i pre v' n' body' ia' ys' rs' rest' hsp
        rw [hsp] at hsplit
        split at h
        · cases h
        rename_i hmeta
        simp only [Bool.not_eq_true', Bool.not_eq_false, Bool.and_eq_true, decide_eq_true_eq] at hmeta
        obtain ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩ := hmeta
        subst v' n' ia' ys' rs'
        split at h
        · cases h
        rename_i hpre
        split at h
        · rename_i r' hr
          cases h
          have ih := cmpList_sound W a wf body _ pre.length body' r' hr
          refine ⟨pre.map .call ++ [.loop v n body' ia ys rs], by simpa using hsplit, fun env m => ?_⟩
          rw [instancesList_append, instances_calls]
          simp only [Stmt.instancesList, List.append_nil, instances_loop]
          cases pre with
          | nil =>
            simp only [List.map_nil, List.nil_append, List.length_nil, List.drop_zero] at ih ⊢
            exact run_flatMap_congr W a.effect _ _ _ (fun i _ m => ih _ m) m
          | cons c pre =>
            simp only [List.isEmpty_cons, Bool.not_false, Bool.true_and, Bool.not_eq_true', Bool.and_eq_false_iff] at hpre
            have hp : prefixOf (c :: pre) body = true ∧ movable a v n (c :: pre) (body.drop (c :: pre).length) = true := by
              simpa [Bool.and_eq_true] using hpre
            conv => rhs; rw [prefixOf_split _ _ hp.1]
            exact run_hoist_loop W a wf v n (c :: pre) _ body' hp.2 ih env m
        · cases h
      · cases h
termination_by s => sizeOf s
theorem cmpList_sound {H : Type} (W : World H) (a : Adapter) (wf : a.WellFormed) :
    ∀ (body : List Stmt) (mult skip : Nat) (after : List Stmt) (r : Report), cmpList a mult skip body after = .ok r →
      ∀ env (m : Machine H), run W a.effect (Stmt.instancesList env after) m =
        run W a.effect (Stmt.instancesList env (body.drop skip)) m
  | [], mult, skip, after, r, h => by
    simp only [cmpList] at h
    split at h
    · rename_i he
      cases after with
      | nil => intro env m; simp
      | cons => simp at he
    · cases h
  | s :: rest, mult, skip, after, r, h => by
    match skip, h with
    | k + 1, h =>
      simp only [cmpList] at h
      simpa using cmpList_sound W a wf rest mult k after r h
    | 0, h =>
      simp only [cmpList] at h
      split at h
      · rename_i after' r1 h1
        split at h
        · rename_i r2 h2
          obtain ⟨pre, rfl, hpre⟩ := cmpStmt_sound W a wf s mult after after' r1 h1
          intro env m
          rw [instancesList_append, run_append, hpre, List.drop_zero, instancesList_cons, run_append]
          simpa using cmpList_sound W a wf rest mult 0 after' r2 h2 env _
        · cases h
      · cases h
termination_by body => sizeOf body
end

/-- **Soundness of `verify_loop_configuration_rewrite`.** If the checker accepts `actual` as a
rewrite of `original`, the two have the same observable behaviour in every world, from every
configuration and hidden state. Proved once, for every pair of kernels with loops. -/
theorem verify_sound {a : Adapter} (wf : a.WellFormed) {original actual : Kernel}
    {maxCalls maxFields maxDepth : Int} {report : Report}
    (h : verify original actual a maxCalls maxFields maxDepth = .ok report)
    {H : Type} (W : World H) (σ : Config) (hidden : H) :
    actual.observe W a.effect σ hidden = original.observe W a.effect σ hidden := by
  unfold verify at h
  obtain ⟨_, _, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  split at h
  · cases h
  simpa [Kernel.observe, Kernel.instances] using cmpList_sound W a wf original.body 1 0 actual.body report h [] ⟨[], σ, hidden⟩

/-- **Correctness of `hoist_loop_configuration`.** Whenever the pass returns a kernel, it runs the
same as its input. -/
theorem hoist_correct {a : Adapter} (wf : a.WellFormed) {k k' : Kernel} {enabled : Bool}
    {maxCalls maxFields maxDepth : Int} {report : Report}
    (h : hoist k a enabled maxCalls maxFields maxDepth = .ok (k', report))
    {H : Type} (W : World H) (σ : Config) (hidden : H) :
    k'.observe W a.effect σ hidden = k.observe W a.effect σ hidden := by
  unfold hoist at h
  obtain ⟨_, _, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  obtain ⟨r, hv, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  cases h
  exact verify_sound wf hv W σ hidden

/-! ### The statement is not vacuous

The pass hoists, and its checker accepts that. The two kernels on which the old `hoist_config`
primitive broke a working configuration (`commands/primitives.lean`), and a moved
prefix longer than the loop body it came from, change what the kernel does; the pass does not
produce them and the checker rejects each. -/

namespace Counterexample

def setup (v : Int) : Call := { instr := "setup", args := [("value", .expr (.const v))] }
def use : Call := { instr := "compute" }
def reset : Call := { instr := "reset" }

def adapter : Adapter := ⟨fun c =>
  if c.instr = "setup" then
    match c.args with
    | [("value", .expr (.const v))] => some { writes := [("mode", v)], ordered := true, pureWrite := true }
    | _ => none
  else if c.instr = "compute" then some { reads := [("mode", 7)], ordered := true }
  else if c.instr = "reset" then some { clobbers := ["mode"], ordered := true }
  else none⟩

theorem adapter_wf : adapter.WellFormed := by
  intro c e h
  simp only [adapter] at h
  split at h
  · split at h
    · cases h
      rfl
    · cases h
  split at h
  · cases h; rfl
  split at h
  · cases h; rfl
  · cases h

/-- Unknown calls reset the configuration to zero; clobbered fields become zero. -/
def world : World Unit := ⟨fun _ _ _ h => h, fun _ _ _ _ _ => 0, fun _ _ _ h => (fun _ => 0, h)⟩

def loopOf (var : String) (n : Int) (body : List Stmt) : Stmt := .loop var n body [] [] []
def kernel (body : List Stmt) : Kernel := { name := "k", args := [], body }

/-- The configuration each event sees, and the final one, from an all-zero start. -/
def seen (k : Kernel) : List Int × Int :=
  let m := k.observe world adapter.effect (fun _ => 0) ()
  (m.events.map (·.config "mode"), m.config "mode")

/-- The pass lifts the setup out of a four-iteration loop: one call moved, three issues saved. -/
theorem hoists :
    (hoist (kernel [loopOf "i" 4 [.call (setup 7), .call use]]) adapter true 4096 256 64).toOption.map (·.2) =
      some ⟨1, 3⟩ := by
  decide

/-- `for i in 0..2: setup 7; compute; for j in 0..1: setup 9` -/
def nested : Kernel := kernel [loopOf "i" 2 [.call (setup 7), .call use, loopOf "j" 1 [.call (setup 9)]]]
def nestedLifted : Kernel := kernel [.call (setup 7), loopOf "i" 2 [.call use, loopOf "j" 1 [.call (setup 9)]]]

/-- `setup 9; for i in 0..1: compute; setup 7` -/
def earlier : Kernel := kernel [.call (setup 9), loopOf "i" 1 [.call use, .call (setup 7)]]
def earlierLifted : Kernel := kernel [.call (setup 9), .call (setup 7), loopOf "i" 1 [.call use]]

/-- `for i in 0..3: setup 7`, and the same with `setup 7; reset` claimed as its moved prefix. -/
def short : Kernel := kernel [loopOf "i" 3 [.call (setup 7)]]
def padded : Kernel := kernel [.call (setup 7), .call reset, loopOf "i" 3 []]

theorem nested_lift_differs : seen nestedLifted ≠ seen nested := by decide
theorem earlier_lift_differs : seen earlierLifted ≠ seen earlier := by decide
theorem padded_differs : seen padded ≠ seen short := by decide

/-- The pass keeps the nested setter's loop's setup in place: it moves only the inner one. -/
theorem keeps_nested :
    (hoist nested adapter true 4096 256 64).toOption.map (·.2) = some ⟨1, 0⟩ := by decide

theorem keeps_earlier : (hoist earlier adapter true 4096 256 64).toOption.map (·.2) = some ⟨0, 0⟩ := by decide

theorem rejects_nested : (verify nested nestedLifted adapter 4096 256 64).isOk = false := by decide
theorem rejects_earlier : (verify earlier earlierLifted adapter 4096 256 64).isOk = false := by decide
theorem rejects_long_prefix : (verify short padded adapter 4096 256 64).isOk = false := by decide

end Counterexample

end Merlin.Lib.ConfigurationLoops
