/-!
Reordering commands that do not touch each other's data changes nothing, and neither does dropping a repeated one.

A command is known only by what it may read and write; what it computes stays open. Three facts follow,
for every command set, every meaning the commands may have and every starting state:

* `reordered_sound`: if `reordered` accepts two command lists, they leave the machine in the same state;
* `rewritten_sound`: the same for `rewritten`, which also lets a command go whose effect is still in place;
* `any_order`: commands that run at the same time, in any interleaving of their parts, leave the state
  that running them one after another does, when no two of them conflict.
-/
namespace Merlin.Reorder

/-- One indivisible action on a memory that maps places `L` to values `V`. It writes only the places in
`writes`, and what it writes depends only on the places in `reads`. -/
structure Step (L V : Type) where
  reads : L → Prop
  writes : L → Prop
  run : (L → V) → L → V
  frame : ∀ s l, ¬ writes l → run s l = s l
  depends : ∀ s t, (∀ l, reads l → s l = t l) → ∀ l, writes l → run s l = run t l

variable {L V : Type}

/-- Neither action writes a place the other one reads or writes. -/
def Independent (a b : Step L V) : Prop :=
  (∀ l, a.writes l → ¬ b.reads l ∧ ¬ b.writes l) ∧ ∀ l, b.writes l → ¬ a.reads l

/-- Run actions in order. -/
def run : List (Step L V) → (L → V) → L → V
  | [], s => s
  | a :: rest, s => run rest (a.run s)

theorem run_append (xs ys : List (Step L V)) (s : L → V) : run (xs ++ ys) s = run ys (run xs s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih => exact ih _

theorem commute {a b : Step L V} (h : Independent a b) (s : L → V) : b.run (a.run s) = a.run (b.run s) := by
  funext l
  by_cases ha : a.writes l
  · rw [b.frame _ _ (h.1 l ha).2]
    exact a.depends _ _ (fun r hr => (b.frame _ _ (fun hb => h.2 r hb hr)).symm) l ha
  · rw [a.frame _ _ ha]
    by_cases hb : b.writes l
    · exact b.depends _ _ (fun r hr => a.frame _ _ (fun hw => (h.1 r hw).1 hr)) l hb
    · rw [b.frame _ _ hb, b.frame _ _ hb, a.frame _ _ ha]

/-- An action may move in front of a list it is independent of. -/
theorem run_front (x : Step L V) (pre rest : List (Step L V)) (h : ∀ a ∈ pre, Independent a x) (s : L → V) :
    run (x :: (pre ++ rest)) s = run (pre ++ x :: rest) s := by
  induction pre generalizing s with
  | nil => rfl
  | cons a pre ih =>
    have := ih (fun b hb => h b (List.mem_cons_of_mem _ hb)) (a.run s)
    simp only [List.cons_append, run] at this ⊢
    rw [← this, commute (h a List.mem_cons_self) s]

/-! ### Commands that run at the same time -/

/-- `Merge threads trace`: `trace` runs every action once and keeps the order inside each thread. -/
inductive Merge {α : Type} : List (List α) → List α → Prop
  | done {threads} : (∀ t ∈ threads, t = []) → Merge threads []
  | step {pre post t x trace} : Merge (pre ++ t :: post) trace → Merge (pre ++ (x :: t) :: post) (x :: trace)

theorem any_order {threads : List (List (Step L V))} {trace : List (Step L V)} (m : Merge threads trace)
    (free : threads.Pairwise fun a b => ∀ x ∈ a, ∀ y ∈ b, Independent x y) (s : L → V) :
    run trace s = run threads.flatten s := by
  induction m generalizing s with
  | done h => rw [List.flatten_eq_nil_iff.mpr h]
  | @step pre post t x trace _ ih =>
    have parts := List.pairwise_append.mp free
    have smaller : (pre ++ t :: post).Pairwise fun a b => ∀ x ∈ a, ∀ y ∈ b, Independent x y := by
      have tail := List.pairwise_cons.mp parts.2.1
      refine List.pairwise_append.mpr ⟨parts.1, List.pairwise_cons.mpr
        ⟨fun b hb y hy => tail.1 b hb y (List.mem_cons_of_mem _ hy), tail.2⟩, fun a ha b hb => ?_⟩
      rcases List.mem_cons.mp hb with rfl | hb
      · exact fun u hu y hy => parts.2.2 a ha _ List.mem_cons_self u hu y (List.mem_cons_of_mem _ hy)
      · exact parts.2.2 a ha b (List.mem_cons_of_mem _ hb)
    have before : ∀ a ∈ pre.flatten, Independent a x := by
      intro a ha
      obtain ⟨u, hu, hau⟩ := List.mem_flatten.mp ha
      exact parts.2.2 u hu _ List.mem_cons_self a hau x List.mem_cons_self
    have moved := run_front x pre.flatten (t ++ post.flatten) before s
    simp only [List.flatten_append, List.flatten_cons, List.cons_append] at ih ⊢
    rw [← moved]
    exact ih smaller _

/-! ### The checker -/

/-- `count` consecutive places of a named memory, field or completion event. -/
structure Range where
  place : String
  first : Int
  count : Int
deriving DecidableEq, Repr, Inhabited

def Range.has (r : Range) (l : String × Int) : Prop := l.1 = r.place ∧ r.first ≤ l.2 ∧ l.2 < r.first + r.count

def Range.apart (a b : Range) : Bool :=
  a.place != b.place || decide (a.first + a.count ≤ b.first) || decide (b.first + b.count ≤ a.first)

/-- One dynamic command: its text, with every operand evaluated, and what it may touch. -/
structure Command where
  text : String
  reads : List Range
  writes : List Range
deriving DecidableEq, Repr, Inhabited

def Command.free (a b : Command) : Bool :=
  a.writes.all (fun w => b.reads.all w.apart && b.writes.all w.apart) && b.writes.all fun w => a.reads.all w.apart

/-- Remove the first `c`, if `c` may move in front of everything before it. -/
def takeOut (c : Command) : List Command → Option (List Command)
  | [] => none
  | b :: rest => if b = c then some rest else if b.free c then (takeOut c rest).map (b :: ·) else none

/-- Whether `after` is `before` with only independent commands reordered: none lost, added or changed. -/
def reordered : List Command → List Command → Bool
  | before, [] => before.isEmpty
  | before, c :: after => match takeOut c before with
    | none => false
    | some rest => reordered rest after

/-- Any meaning for the commands that touches no more than they declare. -/
structure Meaning (V : Type) where
  step : Command → Step (String × Int) V
  reads : ∀ c l, (step c).reads l → ∃ r ∈ c.reads, r.has l
  writes : ∀ c l, (step c).writes l → ∃ r ∈ c.writes, r.has l

theorem apart_sound {a b : Range} (h : a.apart b = true) {l : String × Int} (ha : a.has l) : ¬ b.has l := by
  intro hb
  obtain ⟨pa, la, ua⟩ := ha
  obtain ⟨pb, lb, ub⟩ := hb
  simp only [Range.apart, Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq] at h
  rcases h with (h | h) | h
  · exact h (pa.symm.trans pb)
  · omega
  · omega

theorem free_sound (M : Meaning V) {a b : Command} (h : a.free b = true) : Independent (M.step a) (M.step b) := by
  simp only [Command.free, Bool.and_eq_true, List.all_eq_true] at h
  refine ⟨fun l hl => ?_, fun l hl hr => ?_⟩
  · obtain ⟨w, hw, hwl⟩ := M.writes a l hl
    refine ⟨fun hr => ?_, fun hr => ?_⟩
    · obtain ⟨r, hr, hrl⟩ := M.reads b l hr
      exact apart_sound ((h.1 w hw).1 r hr) hwl hrl
    · obtain ⟨r, hr, hrl⟩ := M.writes b l hr
      exact apart_sound ((h.1 w hw).2 r hr) hwl hrl
  · obtain ⟨w, hw, hwl⟩ := M.writes b l hl
    obtain ⟨r, hr, hrl⟩ := M.reads a l hr
    exact apart_sound (h.2 w hw r hr) hwl hrl

theorem takeOut_sound (M : Meaning V) {c : Command} {before rest : List Command} (h : takeOut c before = some rest)
    (s : String × Int → V) : run ((c :: rest).map M.step) s = run (before.map M.step) s := by
  induction before generalizing rest s with
  | nil => simp [takeOut] at h
  | cons b before ih =>
    unfold takeOut at h
    split at h
    · next e => cases h; rw [e]
    · split at h
      · next free =>
        obtain ⟨rest', h', rfl⟩ := Option.map_eq_some_iff.mp h
        have := ih h' (((M.step b)).run s)
        simp only [List.map_cons, run] at this ⊢
        rw [← this, commute (free_sound M free) s]
      · cases h

/-- Two command lists `reordered` accepts leave every machine in the same state, whatever the commands compute. -/
theorem reordered_sound {before after : List Command} (h : reordered before after = true) (M : Meaning V)
    (s : String × Int → V) : run (after.map M.step) s = run (before.map M.step) s := by
  induction after generalizing before s with
  | nil => simp only [reordered, List.isEmpty_iff] at h; rw [h]
  | cons c after ih =>
    unfold reordered at h
    split at h
    · cases h
    · next rest e => rw [← takeOut_sound M e s]; exact ih h _

/-! ### Dropping repeated commands -/

/-- `c` writes nothing that `x` reads or writes. It may read what `x` wrote. -/
def Command.spares (c x : Command) : Bool := c.writes.all fun w => x.reads.all w.apart && x.writes.all w.apart

/-- `c` does not write what it reads, so running it twice in a row is running it once. -/
def Command.settles (c : Command) : Bool := c.writes.all fun w => c.reads.all w.apart

/-- `before` without the commands of `extra` that repeat one in `live`: commands whose effect is still in place. -/
def dropRepeats : (extra live before : List Command) → List Command
  | _, _, [] => []
  | extra, live, c :: rest =>
    if c ∈ extra ∧ c ∈ live then dropRepeats (extra.erase c) live rest
    else c :: dropRepeats extra ((if c.settles then [c] else []) ++ live.filter c.spares) rest

/-- Whether `after` is `before` with only repeats dropped and independent commands reordered. -/
def rewritten (before after : List Command) : Bool :=
  reordered (dropRepeats (after.foldl List.erase before) [] before) after

theorem ranges_apart {ws rs : List Range} (h : ws.all (fun w => rs.all w.apart) = true) {l : String × Int}
    (hw : ∃ w ∈ ws, w.has l) : ¬ ∃ r ∈ rs, r.has l := by
  simp only [List.all_eq_true] at h
  obtain ⟨w, hw, hwl⟩ := hw
  rintro ⟨r, hr, hrl⟩
  exact apart_sound (h w hw r hr) hwl hrl

/-- The effect of `x` survives a command that spares it. -/
theorem spares_sound (M : Meaning V) {c x : Command} (h : c.spares x = true) {s : String × Int → V}
    (e : (M.step x).run s = s) : (M.step x).run ((M.step c).run s) = (M.step c).run s := by
  simp only [Command.spares, List.all_eq_true, Bool.and_eq_true] at h
  have reads : c.writes.all (fun w => x.reads.all w.apart) = true := by
    simp only [List.all_eq_true]; exact fun w hw => (h w hw).1
  have writes : c.writes.all (fun w => x.writes.all w.apart) = true := by
    simp only [List.all_eq_true]; exact fun w hw => (h w hw).2
  funext l
  by_cases hx : (M.step x).writes l
  · have kept : ¬ (M.step c).writes l := fun hc => ranges_apart writes (M.writes c l hc) (M.writes x l hx)
    rw [(M.step x).depends _ s (fun r hr => (M.step c).frame _ _ fun hc =>
      ranges_apart reads (M.writes c r hc) (M.reads x r hr)) l hx, e, (M.step c).frame _ _ kept]
  · exact (M.step x).frame _ _ hx

theorem settles_sound (M : Meaning V) {c : Command} (h : c.settles = true) (s : String × Int → V) :
    (M.step c).run ((M.step c).run s) = (M.step c).run s := by
  funext l
  by_cases hc : (M.step c).writes l
  · exact (M.step c).depends _ _ (fun r hr => (M.step c).frame _ _ fun hw =>
      ranges_apart h (M.writes c r hw) (M.reads c r hr)) l hc
  · exact (M.step c).frame _ _ hc

theorem dropRepeats_sound (M : Meaning V) {extra live before : List Command} {s : String × Int → V}
    (inPlace : ∀ x ∈ live, (M.step x).run s = s) :
    run ((dropRepeats extra live before).map M.step) s = run (before.map M.step) s := by
  induction before generalizing extra live s with
  | nil => rfl
  | cons c rest ih =>
    unfold dropRepeats
    split
    · next h => rw [ih inPlace, List.map_cons, run, inPlace c h.2]
    · simp only [List.map_cons, run]
      refine ih fun x hx => ?_
      rcases List.mem_append.mp hx with hx | hx
      · split at hx
        · next settled => rw [List.mem_singleton.mp hx]; exact settles_sound M settled s
        · cases hx
      · have hx := List.mem_filter.mp hx
        exact spares_sound M hx.2 (inPlace x hx.1)

/-- Two command lists `rewritten` accepts leave every machine in the same state, whatever the commands compute. -/
theorem rewritten_sound {before after : List Command} (h : rewritten before after = true) (M : Meaning V)
    (s : String × Int → V) : run (after.map M.step) s = run (before.map M.step) s := by
  rw [reordered_sound h M s]
  exact dropRepeats_sound M fun _ h => by cases h

end Merlin.Reorder
