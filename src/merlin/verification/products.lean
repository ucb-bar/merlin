import verification.reorder
import Std.Data.HashMap

/-!
A command schedule the checker accepts computes its matrix product.

`accepts` runs a schedule on names instead of numbers: for every memory row it tracks which part of
which input the row holds, or which output its partial sum belongs to and which K steps it contains.
`accepted_computes_product` is about numbers: if a schedule is accepted, then for every pair of
inputs and every starting memory the machine ends with `A * B` in the output, even when the commands
of one epoch run at the same time, in any interleaving of their rows.

A schedule is a list of epochs; an epoch ends with a wait for everything issued in it. Commands that
finish before the next one starts are epochs of one command. The numbers are any type with an
associative, commutative addition, so the result holds for wrapping 32-bit sums (`int8_product`).
-/
namespace Merlin.Products
open Merlin.Reorder

/-- A place: memory space, row and lane. Space 0 is the output in host memory. -/
abbrev Loc := Nat × Nat × Nat

inductive Cmd
  /-- Copy a tile of A (or of B, `right`) into rows of a memory. -/
  | load (right : Bool) (hostRow hostCol rows cols space row : Nat)
  /-- Multiply a held tile of A by a held tile of B into rows of sums, adding to them or replacing them. -/
  | product (leftSpace leftRow rightSpace rightRow sumSpace sumRow rows depth cols : Nat) (add : Bool)
  /-- Write rows of sums to the output. -/
  | store (sumSpace sumRow hostRow hostCol rows cols : Nat)
  /-- Copy the first columns of rows to rows of another memory, like weights into the unit that multiplies them. -/
  | copy (space row toSpace toRow rows cols : Nat)
  /-- Fill rows with zeros. -/
  | zero (space row rows cols : Nat)
deriving DecidableEq, Repr, Inhabited

/-- The part of a command that fills one row. -/
inductive RowOp
  | load (right : Bool) (hostRow hostCol cols space row : Nat)
  | product (leftSpace leftRow rightSpace rightRow sumSpace sumRow depth cols : Nat) (add : Bool)
  | store (sumSpace sumRow hostRow hostCol cols : Nat)
  | copy (space row toSpace toRow cols : Nat)
  | zero (space row cols : Nat)
deriving DecidableEq, Repr, Inhabited

def Cmd.rowOps : Cmd → List RowOp
  | .load right hr hc rows cols space row => (List.range rows).map fun i => .load right (hr + i) hc cols space (row + i)
  | .product ls lr rs rr as ar rows depth cols add =>
    (List.range rows).map fun i => .product ls (lr + i) rs rr as (ar + i) depth cols add
  | .store as ar hr hc rows cols => (List.range rows).map fun i => .store as (ar + i) (hr + i) hc cols
  | .copy sp r ts tr rows cols => (List.range rows).map fun i => .copy sp (r + i) ts (tr + i) cols
  | .zero sp r rows cols => (List.range rows).map fun i => .zero sp (r + i) cols

/-! ### What the commands do to numbers -/

section numbers
variable {R : Type} [Add R] [Mul R] [Zero R]

def sum (xs : List R) : R := xs.foldr (· + ·) 0

/-- The inputs, and what a store does to a sum in each output column (nothing, or a rounding rule). -/
structure Inputs (R : Type) where
  a : Nat → Nat → R
  b : Nat → Nat → R
  readout : Nat → R → R

def Inputs.of (x : Inputs R) (right : Bool) : Nat → Nat → R := if right then x.b else x.a

def exec (x : Inputs R) (op : RowOp) (s : Loc → R) (l : Loc) : R :=
  match op with
  | .load right hr hc cols space row =>
    if l.1 = space ∧ l.2.1 = row ∧ l.2.2 < cols then x.of right hr (hc + l.2.2) else s l
  | .product ls lr rs rr as ar depth cols add =>
    if l.1 = as ∧ l.2.1 = ar ∧ l.2.2 < cols then
      (if add then s (as, ar, l.2.2) else 0) + sum ((List.range depth).map fun k => s (ls, lr, k) * s (rs, rr + k, l.2.2))
    else s l
  | .store as ar hr hc cols =>
    if l.1 = 0 ∧ l.2.1 = hr ∧ hc ≤ l.2.2 ∧ l.2.2 < hc + cols then x.readout l.2.2 (s (as, ar, l.2.2 - hc)) else s l
  | .copy sp r ts tr cols => if l.1 = ts ∧ l.2.1 = tr ∧ l.2.2 < cols then s (sp, r, l.2.2) else s l
  | .zero sp r cols => if l.1 = sp ∧ l.2.1 = r ∧ l.2.2 < cols then 0 else s l

/-- The product the output must hold. -/
def value (x : Inputs R) (depth i j : Nat) : R := sum ((List.range depth).map fun k => x.a i k * x.b k j)

end numbers

/-! ### Which places a command touches -/

/-- Rows and lanes of one space. -/
structure Box where
  space : Nat
  row : Nat
  rows : Nat
  lane : Nat
  lanes : Nat

def Box.has (b : Box) (l : Loc) : Prop :=
  l.1 = b.space ∧ b.row ≤ l.2.1 ∧ l.2.1 < b.row + b.rows ∧ b.lane ≤ l.2.2 ∧ l.2.2 < b.lane + b.lanes

def Box.apart (a b : Box) : Bool :=
  a.space != b.space || decide (a.row + a.rows ≤ b.row) || decide (b.row + b.rows ≤ a.row)
    || decide (a.lane + a.lanes ≤ b.lane) || decide (b.lane + b.lanes ≤ a.lane)

def Cmd.reads : Cmd → List Box
  | .load .. => []
  | .product ls lr rs rr as ar rows depth cols add =>
    [⟨ls, lr, rows, 0, depth⟩, ⟨rs, rr, depth, 0, cols⟩] ++ if add then [⟨as, ar, rows, 0, cols⟩] else []
  | .store as ar _ _ rows cols | .copy as ar _ _ rows cols => [⟨as, ar, rows, 0, cols⟩]
  | .zero .. => []

def Cmd.writes : Cmd → Box
  | .load _ _ _ rows cols space row => ⟨space, row, rows, 0, cols⟩
  | .product _ _ _ _ as ar rows _ cols _ => ⟨as, ar, rows, 0, cols⟩
  | .store _ _ hr hc rows cols => ⟨0, hr, rows, hc, cols⟩
  | .copy _ _ sp r rows cols | .zero sp r rows cols => ⟨sp, r, rows, 0, cols⟩

def Cmd.free (a b : Cmd) : Bool :=
  a.writes.apart b.writes && b.reads.all a.writes.apart && a.reads.all b.writes.apart

/-- No two commands of an epoch conflict. -/
def allFree : List Cmd → Bool
  | [] => true
  | c :: rest => rest.all c.free && allFree rest

/-! ### The checker -/

/-- What a memory row is known to hold. -/
inductive Held
  | input (right : Bool) (hostRow hostCol cols : Nat)
  | partialSum (outRow outCol cols : Nat) (steps : List Nat)
deriving DecidableEq, Repr, Inhabited

/-- What the first `cols` columns of a row hold. -/
def Held.first (cols : Nat) : Held → Option Held
  | .input right hr hc width => if cols ≤ width then some (.input right hr hc cols) else none
  | .partialSum i j width steps => if cols ≤ width then some (.partialSum i j cols steps) else none

structure Problem where
  m : Nat
  k : Nat
  n : Nat

structure Known where
  held : Std.HashMap (Nat × Nat) Held := {}
  stored : List (Nat × Nat × Nat) := []

def Known.step (p : Problem) (known : Known) : RowOp → Option Known
  | .load right hr hc cols space row =>
    if space ≠ 0 ∧ hr < (if right then p.k else p.m) ∧ hc + cols ≤ (if right then p.n else p.k) then
      some { known with held := known.held.insert (space, row) (.input right hr hc cols) }
    else none
  | .product ls lr rs rr as ar depth cols add =>
    match known.held[(ls, lr)]?, known.held[(rs, rr)]? with
    | some (.input false i first width), some (.input true _ j _) =>
      if as ≠ 0 ∧ depth ≤ width ∧ (List.range depth).all (fun k => match known.held[(rs, rr + k)]? with
          | some (.input true row col wide) => row == first + k && col == j && decide (cols ≤ wide)
          | _ => false) then
        let added := (List.range depth).map (first + ·)
        if add then match known.held[(as, ar)]? with
          | some (.partialSum i' j' width' steps) =>
            if i' = i ∧ j' = j ∧ cols ≤ width' then
              some { known with held := known.held.insert (as, ar) (.partialSum i j cols (steps ++ added)) }
            else none
          | _ => none
        else some { known with held := known.held.insert (as, ar) (.partialSum i j cols added) }
      else none
    | _, _ => none
  | .store as ar hr hc cols => match known.held[(as, ar)]? with
    | some (.partialSum i j width steps) =>
      if hr = i ∧ hc = j ∧ cols ≤ width ∧ steps.isPerm (List.range p.k) then
        some { known with stored := (i, j, cols) :: known.stored }
      else none
    | _ => none
  | .copy sp r ts tr cols => match known.held[(sp, r)]? with
    | some held =>
      if ts ≠ 0 then (held.first cols).map fun h => { known with held := known.held.insert (ts, tr) h } else none
    | none => none
  | .zero sp r _ => if sp ≠ 0 then some { known with held := known.held.erase (sp, r) } else none

def Known.steps (p : Problem) : Known → List RowOp → Option Known
  | known, [] => some known
  | known, op :: rest => match known.step p op with
    | none => none
    | some next => next.steps p rest

def Known.covers (p : Problem) (known : Known) : Bool :=
  (List.range p.m).all fun i =>
    let row := known.stored.filter (·.1 == i)
    (List.range p.n).all fun j => row.any fun (_, first, cols) => decide (first ≤ j ∧ j < first + cols)

def accepts (p : Problem) (epochs : List (List Cmd)) : Bool :=
  epochs.all allFree && match Known.steps p {} (epochs.flatten.flatMap Cmd.rowOps) with
    | none => false
    | some known => known.covers p

/-! ### Proof: independent commands -/

section proofs
variable {R : Type} [Add R] [Mul R] [Zero R]

def RowOp.reads : RowOp → Loc → Prop
  | .load .., _ => False
  | .product ls lr rs rr as ar depth cols add, l =>
    (l.1 = ls ∧ l.2.1 = lr ∧ l.2.2 < depth) ∨ (l.1 = rs ∧ rr ≤ l.2.1 ∧ l.2.1 < rr + depth ∧ l.2.2 < cols)
      ∨ (add = true ∧ l.1 = as ∧ l.2.1 = ar ∧ l.2.2 < cols)
  | .store as ar _ _ cols, l | .copy as ar _ _ cols, l => l.1 = as ∧ l.2.1 = ar ∧ l.2.2 < cols
  | .zero .., _ => False

def RowOp.writes : RowOp → Loc → Prop
  | .load _ _ _ cols space row, l => l.1 = space ∧ l.2.1 = row ∧ l.2.2 < cols
  | .product _ _ _ _ as ar _ cols _, l => l.1 = as ∧ l.2.1 = ar ∧ l.2.2 < cols
  | .store _ _ hr hc cols, l => l.1 = 0 ∧ l.2.1 = hr ∧ hc ≤ l.2.2 ∧ l.2.2 < hc + cols
  | .copy _ _ sp r cols, l | .zero sp r cols, l => l.1 = sp ∧ l.2.1 = r ∧ l.2.2 < cols

def action (x : Inputs R) (op : RowOp) : Step Loc R where
  reads := op.reads
  writes := op.writes
  run := exec x op
  frame s l h := by cases op <;> exact ite_eq_right h
  depends s t h l w := by
    cases op with
    | load | zero => simp only [exec, RowOp.writes] at w ⊢; rw [ite_eq_left w, ite_eq_left w]
    | copy sp r => simp only [exec, RowOp.writes] at w ⊢; rw [ite_eq_left w, ite_eq_left w, h (sp, r, l.2.2) ⟨rfl, rfl, w.2.2⟩]
    | product ls lr rs rr as ar depth cols add =>
      simp only [exec, RowOp.writes] at w ⊢; rw [ite_eq_left w, ite_eq_left w]
      have e : (if add then s (as, ar, l.2.2) else 0) = if add then t (as, ar, l.2.2) else 0 := by
        cases add with
        | false => rfl
        | true => exact h _ (.inr (.inr ⟨rfl, rfl, rfl, w.2.2⟩))
      rw [e]
      congr 2
      apply List.map_congr_left
      intro k hk
      have hk := List.mem_range.mp hk
      rw [h (ls, lr, k) (.inl ⟨rfl, rfl, hk⟩), h (rs, rr + k, l.2.2)
        (.inr (.inl ⟨rfl, Nat.le_add_right .., Nat.add_lt_add_left hk _, w.2.2⟩))]
    | store as ar hr hc cols =>
      simp only [exec, RowOp.writes] at w ⊢; rw [ite_eq_left w, ite_eq_left w, h (as, ar, l.2.2 - hc) ⟨rfl, rfl, by have := w.2.2; simp only; omega⟩]

theorem writes_box {c : Cmd} {op : RowOp} (h : op ∈ c.rowOps) {l : Loc} (w : op.writes l) : c.writes.has l := by
  cases c <;> obtain ⟨i, hi, rfl⟩ := List.mem_map.mp h <;> have hi := List.mem_range.mp hi <;>
    simp only [RowOp.writes, Cmd.writes, Box.has] at w ⊢ <;> omega

theorem reads_box {c : Cmd} {op : RowOp} (h : op ∈ c.rowOps) {l : Loc} (r : op.reads l) : ∃ b ∈ c.reads, b.has l := by
  cases c with
  | load | zero => obtain ⟨i, _, rfl⟩ := List.mem_map.mp h; exact r.elim
  | store | copy =>
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp h
    have hi := List.mem_range.mp hi
    simp only [RowOp.reads] at r
    exact ⟨_, List.mem_singleton.mpr rfl, by simp only [Box.has]; omega⟩
  | product ls lr rs rr as ar rows depth cols add =>
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp h
    have hi := List.mem_range.mp hi
    simp only [RowOp.reads] at r
    rcases r with r | r | ⟨rfl, r⟩
    · exact ⟨⟨ls, lr, rows, 0, depth⟩, by simp [Cmd.reads], by simp only [Box.has]; omega⟩
    · exact ⟨⟨rs, rr, depth, 0, cols⟩, by simp [Cmd.reads], by simp only [Box.has]; omega⟩
    · exact ⟨⟨as, ar, rows, 0, cols⟩, by simp [Cmd.reads], by simp only [Box.has]; omega⟩

theorem box_apart {a b : Box} (h : a.apart b = true) {l : Loc} (ha : a.has l) : ¬ b.has l := by
  intro hb
  simp only [Box.apart, Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq, Box.has] at h ha hb
  omega

theorem free_independent (x : Inputs R) {a b : Cmd} (h : a.free b = true) {p q : RowOp} (hp : p ∈ a.rowOps)
    (hq : q ∈ b.rowOps) : Independent (action x p) (action x q) := by
  simp only [Cmd.free, Bool.and_eq_true, List.all_eq_true] at h
  refine ⟨fun l w => ⟨fun r => ?_, fun w' => box_apart h.1.1 (writes_box hp w) (writes_box hq w')⟩, fun l w r => ?_⟩
  · obtain ⟨box, hb, hl⟩ := reads_box hq r
    exact box_apart (h.1.2 box hb) (writes_box hp w) hl
  · obtain ⟨box, hb, hl⟩ := reads_box hp r
    exact box_apart (h.2 box hb) (writes_box hq w) hl

theorem allFree_pairwise {cs : List Cmd} (h : allFree cs = true) : cs.Pairwise fun a b => a.free b = true := by
  induction cs with
  | nil => exact .nil
  | cons c rest ih =>
    simp only [allFree, Bool.and_eq_true, List.all_eq_true] at h
    exact .cons h.1 (ih h.2)

/-- `Runs epochs trace`: the machine may perform the row operations in the order `trace`. Epochs follow each
other; inside one, commands overlap freely and only each command's own rows keep their order. -/
inductive Runs : List (List Cmd) → List RowOp → Prop
  | done : Runs [] []
  | epoch {cs rest now later} : Merge (cs.map Cmd.rowOps) now → Runs rest later → Runs (cs :: rest) (now ++ later)

theorem Merge.map {α β : Type} (f : α → β) {ts : List (List α)} {l : List α} (h : Merge ts l) :
    Merge (ts.map (·.map f)) (l.map f) := by
  induction h with
  | done h =>
    refine .done fun t ht => ?_
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp ht
    rw [h u hu]; rfl
  | step _ ih =>
    simp only [List.map_append, List.map_cons] at ih ⊢
    exact .step ih

theorem runs_in_order (x : Inputs R) {epochs : List (List Cmd)} {trace : List RowOp} (r : Runs epochs trace)
    (free : ∀ cs ∈ epochs, allFree cs = true) (s : Loc → R) :
    run (trace.map (action x)) s = run ((epochs.flatten.flatMap Cmd.rowOps).map (action x)) s := by
  induction r generalizing s with
  | done => rfl
  | @epoch cs rest now later m _ ih =>
    have now' := any_order (Merge.map (action x) m) (by
      rw [List.pairwise_map, List.pairwise_map]
      refine (allFree_pairwise (free cs List.mem_cons_self)).imp fun h u hu v hv => ?_
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hu
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hv
      exact free_independent x h hp hq) s
    rw [List.map_append, run_append, now', ih (fun c h => free c (List.mem_cons_of_mem _ h)), List.flatten_cons,
      List.flatMap_append, List.map_append, run_append]
    congr 1
    rw [← List.map_flatten, List.flatMap_def]

/-! ### Proof: names stand for numbers -/

variable (assoc : ∀ a b c : R, a + b + c = a + (b + c)) (comm : ∀ a b : R, a + b = b + a) (zero : ∀ a : R, 0 + a = a)
include assoc zero

omit [Mul R] in
theorem sum_append (xs ys : List R) : sum (xs ++ ys) = sum xs + sum ys := by
  induction xs with
  | nil => exact (zero _).symm
  | cons a xs ih => show a + sum (xs ++ ys) = a + sum xs + sum ys; rw [ih, assoc]

include comm
omit [Mul R] zero in
theorem sum_perm {xs ys : List R} (h : xs.Perm ys) : sum xs = sum ys := by
  induction h with
  | nil => rfl
  | cons a _ ih => show a + _ = a + _; exact congrArg _ ih
  | swap a b l => show b + (a + _) = a + (b + _); rw [← assoc, comm b a, assoc]
  | trans _ _ h h' => exact h.trans h'
omit assoc comm

/-- What the machine holds where the checker claims to know something. -/
def Held.Means (x : Inputs R) (s : Loc → R) (space row : Nat) : Held → Prop
  | .input right hr hc cols => ∀ l < cols, s (space, row, l) = x.of right hr (hc + l)
  | .partialSum i j cols steps => ∀ l < cols, s (space, row, l) = sum (steps.map fun k => x.a i k * x.b k (j + l))

structure Agrees (p : Problem) (x : Inputs R) (known : Known) (s : Loc → R) : Prop where
  held : ∀ space row h, known.held[(space, row)]? = some (h : Held) → space ≠ 0 ∧ Held.Means x s space row h
  stored : ∀ i j cols, (i, j, cols) ∈ known.stored → ∀ l < cols, s (0, i, j + l) = x.readout (j + l) (value x p.k i (j + l))

omit zero in
/-- Replacing one memory row keeps every other fact. -/
theorem Agrees.replace {p : Problem} {x : Inputs R} {known : Known} {s t : Loc → R} (a : Agrees p x known s)
    {space row : Nat} (nz : space ≠ 0) (same : ∀ l : Loc, ¬ (l.1 = space ∧ l.2.1 = row) → t l = s l) {h : Held}
    (new : Held.Means x t space row h) : Agrees p x { known with held := known.held.insert (space, row) h } t := by
  constructor
  · intro sp r h' e
    rw [Std.HashMap.getElem?_insert] at e
    split at e
    · next eq =>
      have eq := eq_of_beq eq
      cases e; cases eq
      exact ⟨nz, new⟩
    · next ne =>
      have ne : ¬ (sp = space ∧ r = row) := fun q => ne (by rw [q.1, q.2]; exact beq_self_eq_true _)
      obtain ⟨z, tr⟩ := a.held sp r h' e
      refine ⟨z, ?_⟩
      cases h' <;> exact fun l hl => (same (sp, r, l) ne).trans (tr l hl)
  · intro i j cols e l hl
    rw [same (0, i, j + l) (fun q => nz q.1.symm)]
    exact a.stored i j cols e l hl

include assoc comm zero

theorem step_agrees {p : Problem} {x : Inputs R} {known next : Known} {s : Loc → R} {op : RowOp}
    (a : Agrees p x known s) (h : known.step p op = some next) : Agrees p x next (exec x op s) := by
  cases op with
  | load right hr hc cols space row =>
    obtain ⟨c, e⟩ := Option.ite_none_right_eq_some.mp h
    cases e
    exact a.replace c.1 (fun l ne => ite_eq_right fun q => ne ⟨q.1, q.2.1⟩) fun l hl => ite_eq_left ⟨rfl, rfl, hl⟩
  | copy sp r ts tr cols =>
    simp only [Known.step] at h
    split at h
    · next held e =>
      split at h
      · next nz =>
        obtain ⟨new, first, rfl⟩ := Option.map_eq_some_iff.mp h
        refine a.replace nz (fun l ne => ite_eq_right fun q => ne ⟨q.1, q.2.1⟩) ?_
        have means := (a.held _ _ _ e).2
        cases held <;>
          · obtain ⟨c, e⟩ := Option.ite_none_right_eq_some.mp first
            cases e
            exact fun l hl => (ite_eq_left ⟨rfl, rfl, hl⟩).trans (means l (Nat.lt_of_lt_of_le hl c))
      · cases h
    · cases h
  | zero sp r cols =>
    obtain ⟨nz, e⟩ := Option.ite_none_right_eq_some.mp h
    cases e
    have same : ∀ l : Loc, ¬ (l.1 = sp ∧ l.2.1 = r) → exec x (.zero sp r cols) s l = s l :=
      fun l ne => ite_eq_right fun q => ne ⟨q.1, q.2.1⟩
    constructor
    · intro sp' r' h' e
      rw [Std.HashMap.getElem?_erase] at e
      split at e
      · cases e
      · next ne =>
        have ne : ¬ (sp' = sp ∧ r' = r) := fun q => ne (by rw [q.1, q.2]; exact beq_self_eq_true _)
        obtain ⟨z, means⟩ := a.held sp' r' h' e
        refine ⟨z, ?_⟩
        cases h' <;> exact fun l hl => (same (sp', r', l) ne).trans (means l hl)
    · intro i j cols e l hl
      rw [same (0, i, j + l) (fun q => nz q.1.symm)]
      exact a.stored i j cols e l hl
  | store as ar hr hc cols =>
    simp only [Known.step] at h
    split at h
    · next i j width steps e =>
      split at h
      · next c =>
        cases h
        obtain ⟨rfl, rfl, wide, perm⟩ := c
        obtain ⟨nz, tr⟩ := a.held _ _ _ e
        have full : ∀ l < cols, s (as, ar, l) = value x p.k hr (hc + l) := fun l hl => by
          rw [tr l (by omega)]
          exact sum_perm assoc comm ((List.isPerm_iff.mp perm).map _)
        constructor
        · intro sp r h' e'
          obtain ⟨z, tr'⟩ := a.held sp r h' e'
          refine ⟨z, ?_⟩
          cases h' <;> exact fun l hl => (ite_eq_right fun q => z q.1).trans (tr' l hl)
        · intro i j w mem l hl
          show (if _ then _ else _) = _
          split
          · next q =>
            obtain ⟨-, q1, q2, q3⟩ := q
            simp only at q1 q2 q3
            subst q1
            show x.readout (j + l) (s (as, ar, j + l - hc)) = _
            rw [full _ (by omega)]
            congr 2; omega
          · next q =>
            rcases List.mem_cons.mp mem with eq | mem
            · cases eq; exact absurd ⟨rfl, rfl, Nat.le_add_right .., Nat.add_lt_add_left hl _⟩ q
            · exact a.stored i j w mem l hl
      · cases h
    · cases h
  | product ls lr rs rr as ar depth cols add =>
    simp only [Known.step] at h
    split at h
    case h_2 => cases h
    next i first width _ j _ eL eR0 =>
    split at h
    case isFalse => cases h
    next c =>
    obtain ⟨nz, deep, right⟩ := c
    obtain ⟨-, left⟩ := a.held _ _ _ eL
    have term : ∀ l < cols, (List.range depth).map (fun k => s (ls, lr, k) * s (rs, rr + k, l))
        = ((List.range depth).map (first + ·)).map fun k => x.a i k * x.b k (j + l) := fun l hl => by
      rw [List.map_map]
      apply List.map_congr_left
      intro k hk
      have r := List.all_eq_true.mp right k hk
      have hk := List.mem_range.mp hk
      split at r
      · next row col wide e =>
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at r
        obtain ⟨⟨rfl, rfl⟩, w⟩ := r
        have l1 := left k (by omega)
        have r1 := (a.held _ _ _ e).2 l (by omega)
        rw [l1, r1]; rfl
      · cases r
    have only : ∀ l : Loc, ¬ (l.1 = as ∧ l.2.1 = ar) → exec x (.product ls lr rs rr as ar depth cols add) s l = s l :=
      fun l ne => ite_eq_right fun q => ne ⟨q.1, q.2.1⟩
    cases add with
    | false =>
      simp only [Bool.false_eq_true, ite_false] at h
      cases h
      refine a.replace nz only fun l hl => ?_
      refine (ite_eq_left ⟨rfl, rfl, hl⟩).trans ?_
      simp only [Bool.false_eq_true, ite_false]
      rw [zero, term l hl]
    | true =>
      simp only [ite_true] at h
      split at h
      · next i' j' width' steps e =>
        split at h
        · next c =>
          cases h
          obtain ⟨rfl, rfl, wide⟩ := c
          refine a.replace nz only fun l hl => ?_
          refine (ite_eq_left ⟨rfl, rfl, hl⟩).trans ?_
          simp only [ite_true]
          rw [term l hl, (a.held _ _ _ e).2 l (by omega), List.map_append, sum_append assoc zero]
        · cases h
      · cases h

theorem steps_agree {p : Problem} {x : Inputs R} {ops : List RowOp} {known final : Known} {s : Loc → R}
    (a : Agrees p x known s) (h : known.steps p ops = some final) : Agrees p x final (run (ops.map (action x)) s) := by
  induction ops generalizing known s with
  | nil => cases h; exact a
  | cons op rest ih =>
    unfold Known.steps at h
    split at h
    · cases h
    · next e => exact ih (step_agrees assoc comm zero a e) h

/-- An accepted schedule writes `A * B`, for all inputs, from any starting memory, in every order the machine may
take inside an epoch. -/
theorem accepted_computes_product {p : Problem} {epochs : List (List Cmd)} (h : accepts p epochs = true)
    {trace : List RowOp} (r : Runs epochs trace) (x : Inputs R) (s : Loc → R) {i j : Nat} (hi : i < p.m) (hj : j < p.n) :
    run (trace.map (action x)) s (0, i, j) = x.readout j (value x p.k i j) := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨free, h⟩ := h
  rw [runs_in_order x r free s]
  split at h
  · cases h
  · next known e =>
    have start : Agrees p x {} s := ⟨fun _ _ _ e => by simp at e, fun _ _ _ e => by simp at e⟩
    have a := steps_agree assoc comm zero start e
    simp only [Known.covers, List.all_eq_true, List.any_eq_true, List.mem_range] at h
    obtain ⟨⟨row, first, cols⟩, found, c⟩ := h i hi j hj
    obtain ⟨mem, same⟩ := List.mem_filter.mp found
    have same : row = i := eq_of_beq same
    simp only [decide_eq_true_eq] at c
    have := a.stored i first cols (same ▸ mem) (j - first) (by omega)
    have back : first + (j - first) = j := by omega
    rwa [back] at this

end proofs

/-- Signed 8-bit inputs, wrapping 32-bit sums: the output is exactly the product the hardware should give. -/
theorem int8_product {p : Problem} {epochs : List (List Cmd)} (h : accepts p epochs = true) {trace : List RowOp}
    (r : Runs epochs trace) (a b : Nat → Nat → BitVec 8) (s : Loc → BitVec 32) {i j : Nat} (hi : i < p.m) (hj : j < p.n) :
    run (trace.map (action ⟨fun i k => (a i k).signExtend 32, fun k j => (b k j).signExtend 32, fun _ v => v⟩)) s (0, i, j)
      = sum ((List.range p.k).map fun k => (a i k).signExtend 32 * (b k j).signExtend 32) :=
  accepted_computes_product BitVec.add_assoc BitVec.add_comm BitVec.zero_add h r _ s hi hj

end Merlin.Products
