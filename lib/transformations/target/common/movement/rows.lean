/-!
The row rule of `target/common/movement/rows.py` (`row_problem`), for every data mover.

A transfer copies `rowBytes` bytes from one buffer to another. A list of commands may replace it
when the commands follow each other without a gap, end where the row ends, and each satisfies the
mover's limits. `accepts` is that rule. The theorems say what an accepted list does; nothing is
assumed about who wrote it or which mover it is for.

Not modelled: reading the commands out of MLIR, completion tags and channels.
-/
namespace Merlin.Lib.Rows

/-- `TransferBounds` with the local row size and the row's first host and local byte. -/
structure Site where
  maxBytes : Nat
  sizeMultiple : Nat
  addressMultiple : Nat
  localRow : Nat
  host : Nat
  inside : Nat

/-- First byte, relative to the row, and size. -/
structure Command where
  start : Nat
  size : Nat

def Legal (s : Site) (c : Command) : Prop :=
  0 < c.size ∧ c.size ≤ s.maxBytes ∧ c.size % s.sizeMultiple = 0 ∧
  (s.host + c.start) % s.addressMultiple = 0 ∧ (s.inside + c.start) % s.localRow = 0

instance (s : Site) (c : Command) : Decidable (Legal s c) := by unfold Legal; infer_instance

/-- `row_problem` from byte `position` on: true where Python returns "". -/
def acceptsFrom (s : Site) (rowBytes : Nat) : Nat → List Command → Bool
  | position, [] => decide (position = rowBytes)
  | position, c :: cs => decide (c.start = position) && decide (Legal s c) && acceptsFrom s rowBytes (position + c.size) cs

def accepts (s : Site) (rowBytes : Nat) (cs : List Command) : Bool := acceptsFrom s rowBytes 0 cs

/-- A buffer: the value of each byte, counted from the start of the row. -/
abbrev Bytes (V : Type) := Nat → V

def copy {V : Type} (source : Bytes V) (start size : Nat) (target : Bytes V) : Bytes V :=
  fun b => if start ≤ b ∧ b < start + size then source b else target b

def run {V : Type} (source : Bytes V) (cs : List Command) (target : Bytes V) : Bytes V :=
  cs.foldl (fun t c => copy source c.start c.size t) target

/-- How many commands move byte `b`. -/
def moved (b : Nat) : List Command → Nat
  | [] => 0
  | c :: cs => (if c.start ≤ b ∧ b < c.start + c.size then 1 else 0) + moved b cs

theorem acceptsFrom_spec {s : Site} {n : Nat} : ∀ (cs : List Command) (p : Nat), acceptsFrom s n p cs = true →
    p ≤ n ∧ (∀ c ∈ cs, Legal s c) ∧ (∀ b, moved b cs = if p ≤ b ∧ b < n then 1 else 0) ∧
    ∀ {V : Type} (source target : Bytes V), run source cs target = copy source p (n - p) target := by
  intro cs
  induction cs with
  | nil =>
    intro p h
    simp only [acceptsFrom, decide_eq_true_eq] at h
    subst h
    refine ⟨Nat.le_refl _, by simp, fun b => ?_, fun source target => ?_⟩
    · simp only [moved]; split <;> omega
    · funext b; simp only [run, List.foldl, copy]; split
      · omega
      · rfl
  | cons c cs ih =>
    intro p h
    simp only [acceptsFrom, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨hs, hl⟩, hr⟩ := h
    obtain ⟨hle, hall, hm, hrun⟩ := ih _ hr
    refine ⟨by omega, fun d hd => ?_, fun b => ?_, fun source target => ?_⟩
    · rcases List.mem_cons.mp hd with rfl | hd
      · exact hl
      · exact hall d hd
    · simp only [moved, hm b, hs]; repeat' split
      all_goals omega
    · have step : run source (c :: cs) target = run source cs (copy source c.start c.size target) := rfl
      rw [step, hrun]
      funext b
      simp only [copy, hs]
      repeat' split
      all_goals first | rfl | omega

/-- An accepted list issues only legal commands, moves every byte of the row exactly once and moves
no other byte. -/
theorem accepts_sound {s : Site} {n : Nat} {cs : List Command} (h : accepts s n cs = true) :
    (∀ c ∈ cs, Legal s c) ∧ (∀ b, b < n → moved b cs = 1) ∧ (∀ b, n ≤ b → moved b cs = 0) := by
  obtain ⟨_, hall, hm, _⟩ := acceptsFrom_spec cs 0 h
  refine ⟨hall, fun b hb => ?_, fun b hb => ?_⟩ <;> rw [hm b] <;> split <;> omega

/-- Running an accepted list leaves the same bytes as the one transfer it replaces. -/
theorem accepts_copies {s : Site} {n : Nat} {cs : List Command} (h : accepts s n cs = true)
    {V : Type} (source target : Bytes V) : run source cs target = copy source 0 n target :=
  (acceptsFrom_spec cs 0 h).2.2.2 source target

namespace Counterexample

/-- A mover with 64-byte commands in multiples of 16 bytes. -/
def small : Site := ⟨64, 16, 16, 16, 0, 0⟩
/-- A mover with 4096-byte commands in multiples of 32 bytes. -/
def wide : Site := ⟨4096, 32, 32, 32, 0, 0⟩

theorem accepts_split : accepts small 112 [⟨0, 64⟩, ⟨64, 48⟩] = true := by decide
theorem rejects_long : accepts small 112 [⟨0, 112⟩] = false := by decide
theorem rejects_gap : accepts small 112 [⟨0, 32⟩, ⟨48, 64⟩] = false := by decide
theorem rejects_overlap : accepts small 112 [⟨0, 64⟩, ⟨48, 64⟩] = false := by decide
/-- The start is aligned and the row fits, but its length is not a multiple of 32. -/
theorem rejects_partial_unit : accepts wide 112 [⟨0, 112⟩] = false := by decide

/-- Checking only that the sizes add up to the row, without the starts, is wrong. -/
theorem sizes_alone_wrong : ([⟨0, 64⟩, ⟨48, 48⟩] : List Command).foldl (fun t c => t + c.size) 0 = 112 ∧
    run (fun _ => 1) [⟨0, 64⟩, ⟨48, 48⟩] (fun _ => 0) ≠ copy (fun _ => 1) 0 112 (fun _ => 0) := by
  refine ⟨by decide, fun h => ?_⟩
  have := congrFun h 100
  revert this
  decide

end Counterexample
end Merlin.Lib.Rows
