import Std

namespace Merlin.Dispatch

/-- Applies to every prefix, including tails shorter than the declared panel. -/
theorem boundedDot (length magnitude bits : Nat)
    (safe : length * (magnitude * magnitude) < 2^(bits-1)) (xs : List (Int × Int))
    (size : xs.length ≤ length)
    (bounds : ∀ p ∈ xs, p.1.natAbs ≤ magnitude ∧ p.2.natAbs ≤ magnitude) :
    ((xs.map (fun p : Int × Int => p.1 * p.2)).sum).natAbs < 2^(bits-1) := by
  suffices h : ((xs.map (fun p : Int × Int => p.1 * p.2)).sum).natAbs ≤ xs.length * (magnitude * magnitude) from
    Nat.lt_of_le_of_lt (Nat.le_trans h (Nat.mul_le_mul_right _ size)) safe
  clear size safe
  induction xs with
  | nil => simp
  | cons p xs ih =>
    obtain ⟨ha,hb⟩ := bounds p (by simp)
    have tail := ih (fun q hq => bounds q (by simp [hq]))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    have hp := Nat.mul_le_mul ha hb
    rw [← Int.natAbs_mul] at hp
    exact Nat.le_trans (Int.natAbs_add_le _ _) (by omega)

/-- Associativity of wrapping result-width addition lets each panel start at zero
    and the accumulator start at a broadcast bias, even when the biased result wraps. -/
def acc {w : Nat} (a : BitVec w) (xs : List (BitVec w)) := xs.foldl (· + ·) a

theorem accShift {w : Nat} (a b : BitVec w) (xs : List (BitVec w)) :
    acc (a + b) xs = a + acc b xs := by
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih =>
    simp only [acc, List.foldl_cons, BitVec.add_assoc] at *
    exact ih (b+x)

theorem panels {w : Nat} (bias : BitVec w) (chunks : List (List (BitVec w))) :
    acc bias (chunks.map (acc 0)) = bias + acc 0 chunks.flatten := by
  induction chunks generalizing bias with
  | nil => simp [acc]
  | cons xs xss ih =>
    simp only [List.map_cons, List.flatten_cons, acc, List.foldl_cons, List.foldl_append] at *
    rw [ih]
    have h := accShift (xs.foldl (· + ·) (0 : BitVec w)) 0 xss.flatten
    simp [acc] at h
    rw [BitVec.add_assoc]
    exact congrArg (fun z => bias + z) h.symm

/-- For an integer-valued monotone readout fixing zero, rectification may follow narrowing. -/
theorem reluAfter (f : Int → Int) (monotone : ∀ a b, a ≤ b → f a ≤ f b)
    (zero : f 0 = 0) (x : Int) : f (max x 0) = max (f x) 0 := by
  by_cases h : x ≤ 0
  · have hf := monotone x 0 h
    rw [zero] at hf
    rw [Int.max_eq_right h, zero, Int.max_eq_right hf]
  · have hx : 0 ≤ x := by omega
    have hf := monotone 0 x hx
    rw [zero] at hf
    rw [Int.max_eq_left hx, Int.max_eq_left hf]

/-- Map a whole ordered row reduction over an arbitrarily long concatenation.
    Its weight operand and reduction within each row are unchanged. -/
theorem rowStack (f : A → B) (groups : List (List A)) :
    groups.flatten.map f = (groups.map (List.map f)).flatten := by
  induction groups with
  | nil => rfl
  | cons _ _ ih => simp [ih]

/-- Packing lhs/rhs in the same batch order preserves each output pairing. -/
theorem batched (dot : A → B → C) (pairs : List (A × B)) :
    List.zipWith dot (pairs.map Prod.fst) (pairs.map Prod.snd) =
      pairs.map (fun p => dot p.1 p.2) := by
  induction pairs with
  | nil => rfl
  | cons _ _ ih => simp [ih]

/-- Explicit model of immutable reads across intervening writes. -/
def update (memory : Nat → A) (write : Nat × A) : Nat → A :=
  fun key => if key = write.1 then write.2 else memory key

theorem retained (writes : List (Nat × A)) (memory : Nat → A) (key : Nat)
    (safe : ∀ w ∈ writes, w.1 ≠ key) :
    (writes.foldl update memory) key = memory key := by
  induction writes generalizing memory with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.foldl_cons]
    rw [ih (update memory w) (fun x hx => safe x (by simp [hx]))]
    simp [update, Ne.symm (safe w (by simp))]

/-- Replacing selected state transitions in execution order preserves the complete observed state
    provided each replacement preserves its boundary state. -/
theorem composition (steps : List (State → State)) (indices : List Nat)
    (replacement : Nat → State → State)
    (valid : ∀ i ∈ indices, ∀ f, steps[i]? = some f → ∀ s, replacement i s = f s)
    (initial : State) :
    (steps.zipIdx.map (fun p => if p.2 ∈ indices then replacement p.2 else p.1)).foldl
      (fun s f => f s) initial = steps.foldl (fun s f => f s) initial := by
  have hm : steps.zipIdx.map (fun p => if p.2 ∈ indices then replacement p.2 else p.1) = steps := by
    apply List.ext_getElem
    · simp
    · intro i hi hj
      simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
      split
      · apply funext
        exact valid i (by assumption) steps[i] (by simp [hj])
      · rfl
  rw [hm]

/-- With independent lowering stages, equality of each quantized port and the
    consumer's arithmetic preserves the contracted output and both exports. -/
theorem quantizedPorts (quant : A → C × S) (codes : A → C) (scales : A → S)
    (contract lowered : C → S → R) (input : A)
    (codeEq : codes input = (quant input).1)
    (scaleEq : scales input = (quant input).2)
    (contractEq : ∀ c s, lowered c s = contract c s) :
    (lowered (codes input) (scales input), codes input, scales input) =
      (contract (quant input).1 (quant input).2, (quant input).1, (quant input).2) := by
  rw [codeEq, scaleEq, contractEq]

/-- Reading a group-major scale buffer into a row-major tensor preserves every
    scale coordinate. Each index stays inside the same dense allocation. -/
theorem transposeScaleIndex (rows groups row group : Nat)
    (r : row < rows) (g : group < groups) :
    group * rows + row < rows * groups ∧
    row * groups + group < rows * groups ∧
    ((row * groups + group) % groups) * rows + (row * groups + group) / groups =
      group * rows + row := by
  constructor
  · have h := Nat.mul_le_mul_right rows (show group + 1 ≤ groups from g)
    rw [Nat.add_mul, Nat.one_mul] at h
    rw [Nat.mul_comm rows groups]
    omega
  constructor
  · have h := Nat.mul_le_mul_right groups (show row + 1 ≤ rows from r)
    rw [Nat.add_mul, Nat.one_mul] at h
    omega
  rw [Nat.add_comm (row * groups) group, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt g,
      Nat.add_mul_div_right _ _ (Nat.zero_lt_of_lt g), Nat.div_eq_of_lt g, Nat.zero_add]

abbrev Row (k w : Nat) := Fin k → BitVec w
abbrev Weights (k n w : Nat) := Fin n → Row k w

def orderedRow (k n w a : Nat) (weight : Weights k n w) (row : Row k w) (col : Fin n) : BitVec a :=
  (List.finRange k).foldl (fun sum i => sum + (row i).signExtend a * (weight col i).signExtend a) 0

abbrev Bounded (len magnitude bits : Nat) := ∀ (xs : List (Int × Int)), xs.length ≤ len →
  (∀ p ∈ xs, p.1.natAbs ≤ magnitude ∧ p.2.natAbs ≤ magnitude) →
  ((xs.map (fun p : Int × Int => p.1 * p.2)).sum).natAbs < 2^(bits-1)

abbrev ExactPrefix (len magnitude bits : Nat) := ∀ (xs : List (Int × Int)), xs.length ≤ len →
  (∀ p ∈ xs, p.1.natAbs ≤ magnitude ∧ p.2.natAbs ≤ magnitude) →
  let value := (xs.map (fun p : Int × Int => p.1 * p.2)).sum
  (BitVec.ofInt bits value).toInt = value

theorem exactPrefix (len magnitude bits : Nat) (width : 0 < bits)
    (bound : len * (magnitude * magnitude) < 2^(bits-1)) : ExactPrefix len magnitude bits := by
  intro xs size operands
  let value := (xs.map (fun p : Int × Int => p.1 * p.2)).sum
  have h : value.natAbs < 2^(bits-1) := boundedDot _ _ _ bound xs size operands
  have hu : value ≤ (value.natAbs : Int) := Int.le_natAbs
  have hl : -value ≤ (value.natAbs : Int) := by simpa using (Int.le_natAbs (a := -value))
  have hn : (value.natAbs : Int) < (2 : Int)^(bits-1) := by exact_mod_cast h
  exact BitVec.toInt_ofInt_eq_self width (by omega : -(2 : Int)^(bits-1) ≤ value)
    (by omega : value < (2 : Int)^(bits-1))

/-- A proof for a larger reduction domain also covers every smaller prefix. -/
theorem restrictPrefix {small large magnitude bits : Nat} (le : small ≤ large)
    (largeExact : ExactPrefix large magnitude bits) : ExactPrefix small magnitude bits := by
  intro xs size operands
  exact largeExact xs (Nat.le_trans size le) operands

end Merlin.Dispatch
