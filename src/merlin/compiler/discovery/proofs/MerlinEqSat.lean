import Std

namespace Merlin.EqSat

/-- An integer numerator in units of 2^-149 represents every finite binary32 value. -/
def units : Int := 2^149

/-- Round a finite represented value to an integer, preserving the common scale.
The quotient and remainder use Euclidean division, also for negative numerators. -/
def roundEven (n : Int) : Int :=
  let q := n / units
  let r := n % units
  if 2*r < units ∨ (2*r = units ∧ q%2 = 0) then q*units else (q+1)*units

private theorem units_pos : 0 < units := by decide

private theorem bracket (x : Int) :
    x / units * units ≤ roundEven x ∧ roundEven x ≤ (x / units + 1) * units := by
  have hu := units_pos
  simp only [roundEven]
  split <;> constructor <;> simp_all [Int.add_mul] <;> omega

theorem roundEven_mono {x y : Int} (h : x ≤ y) : roundEven x ≤ roundEven y := by
  have hq := Int.ediv_le_ediv units_pos h
  by_cases heq : x / units = y / units
  · have hr : x % units ≤ y % units := by
      have hx := Int.emod_add_mul_ediv x units
      have hy := Int.emod_add_mul_ediv y units
      rw [heq] at hx
      omega
    simp only [roundEven, heq]
    have hu := units_pos
    split <;> split <;> (try simp only [Int.add_mul, Int.one_mul]) <;> omega
  · have hnext : x / units + 1 ≤ y / units := by omega
    exact Int.le_trans (bracket x).2
      (Int.le_trans (Int.mul_le_mul_of_nonneg_right hnext (Int.le_of_lt units_pos)) (bracket y).1)

theorem roundEven_integral (l : Int) : roundEven (l*units) = l*units := by
  have hu := units_pos
  simp [roundEven, Int.mul_ediv_cancel _ (by omega : units ≠ 0), Int.mul_emod_left, hu]

theorem round_max (x l : Int) :
    roundEven (max x (l*units)) = max (roundEven x) (l*units) := by
  by_cases h : x ≤ l * units
  · have hr := roundEven_mono h
    rw [roundEven_integral] at hr
    rw [Int.max_eq_right h, Int.max_eq_right hr, roundEven_integral]
  · have h' : l * units ≤ x := by omega
    have hr := roundEven_mono h'
    rw [roundEven_integral] at hr
    rw [Int.max_eq_left h', Int.max_eq_left hr]

theorem round_min (x l : Int) :
    roundEven (min x (l*units)) = min (roundEven x) (l*units) := by
  by_cases h : x ≤ l * units
  · have hr := roundEven_mono h
    rw [roundEven_integral] at hr
    rw [Int.min_eq_left h, Int.min_eq_left hr]
  · have h' : l * units ≤ x := by omega
    have hr := roundEven_mono h'
    rw [roundEven_integral] at hr
    rw [Int.min_eq_right h', Int.min_eq_right hr, roundEven_integral]

inductive ReadoutStage where
  | roundEven | lower | upper
  deriving DecidableEq, Repr

def evalStage (lo hi x : Int) : ReadoutStage → Int
  | .roundEven => roundEven x
  | .lower => max x (lo * units)
  | .upper => min x (hi * units)

def evalReadout (lo hi : Int) (order : List ReadoutStage) (x : Int) : Int :=
  order.foldl (evalStage lo hi) x

private theorem commute (lo hi x : Int) (h : lo ≤ hi) (a b : ReadoutStage) :
    evalStage lo hi (evalStage lo hi x a) b = evalStage lo hi (evalStage lo hi x b) a := by
  have hb := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt units_pos)
  cases a <;> cases b <;> simp only [evalStage, round_min, round_max] <;>
    simp only [Int.max_def, Int.min_def] <;> (repeat' split) <;> omega

theorem evalReadout_perm {lo hi : Int} {xs ys : List ReadoutStage} (h : lo ≤ hi)
    (p : xs.Perm ys) (x : Int) : evalReadout lo hi xs x = evalReadout lo hi ys x := by
  induction p generalizing x with
  | nil => rfl
  | cons a _ ih => exact ih _
  | swap a b l => simp only [evalReadout, List.foldl_cons, commute lo hi x h a b]
  | trans _ _ ih₁ ih₂ => exact (ih₁ x).trans (ih₂ x)

theorem fractionalLowerCounterexample :
    roundEven (max 0 (units / 2)) ≠ max (roundEven 0) (units / 2) := by decide

/-- A fractional lower endpoint where even truncation to the final signed byte
retains the difference. The two paths produce 2 and 1. -/
theorem fractionalLowerByteCounterexample :
    roundEven (max 0 (3 * units / 2)) / units ≠ max (roundEven 0) (3 * units / 2) / units := by decide

/-- Independent output rows keep the complete original list of reduction indices.
The step may include arbitrary finite-precision transformations of the accumulator. -/
def orderedDot {Acc A B K : Type} (step : Acc → A → B → Acc) (ks : List K) (initial : Acc)
    (a : K → A) (b : K → B) : Acc :=
  ks.foldl (fun acc k => step acc (a k) (b k)) initial

/-- Selecting a batch/row/column before an ordered dot equals selecting its result afterwards. -/
theorem orderedDot_reindex {Acc A B C K I : Type} (step : Acc → A → B → Acc) (ks : List K)
    (initial : C → Acc) (a : C → K → A) (b : C → K → B) (pick : I → C) (i : I) :
    orderedDot step ks (initial (pick i)) (fun k => a (pick i) k) (fun k => b (pick i) k) =
    (fun c => orderedDot step ks (initial c) (a c) (b c)) (pick i) := rfl

/-- Flatten an explicitly ordered patch-index enumeration. Accessors may implement
padding, stride, dilation, and channel selection. Both sides use the same accessors. -/
theorem orderedDot_patch {Acc A B K Patch : Type} (step : Acc → A → B → Acc) (ks : List K)
    (initial : Acc) (decode : K → Patch) (pixel : Patch → A) (weight : Patch → B) :
    orderedDot step (ks.map decode) initial pixel weight =
    orderedDot step ks initial (fun k => pixel (decode k)) (fun k => weight (decode k)) := by
  simp [orderedDot, List.foldl_map]

/-- Reference patch loop, independently nested in (channel, kernel row, kernel column) order. -/
def patchLoop (kh kw chans : Nat) : List (Nat × Nat × Nat) :=
  (List.range chans).flatMap fun ch =>
    (List.range kh).flatMap fun r => (List.range kw).map fun c => (ch, r, c)

/-- Packed row-major reduction index, decoded from a column of the gathered matrix. -/
def patchIndex (kh kw k : Nat) : Nat × Nat × Nat :=
  (k / (kh * kw), k / kw % kh, k % kw)

/-- A single padded spatial access in the original convolution. Positions are signed
so subtracting padding does not silently turn negative coordinates into zero. -/
def paddedPixel {A : Type} (zero : A) (image : Nat → Nat → Nat → A) (height width : Nat)
    (y x : Int) (ch : Nat) : A :=
  if 0 ≤ y ∧ y < (height : Int) ∧ 0 ≤ x ∧ x < (width : Int)
    then image ch y.toNat x.toNat else zero

/-- The finite index equality is decidable per kernel shape. Everything else in
this equality is universal, including image, padding values, and the step order. -/
theorem indexedPatch {Acc A B : Type} (kh kw chans : Nat)
    (indices : (List.range (kh * kw * chans)).map (patchIndex kh kw) = patchLoop kh kw chans)
    (step : Acc → A → B → Acc) (initial : Acc) (pixel : Nat × Nat × Nat → A)
    (weight : Nat × Nat × Nat → B) :
    orderedDot step (patchLoop kh kw chans) initial pixel weight =
      orderedDot step (List.range (kh * kw * chans)) initial
        (fun k => pixel (patchIndex kh kw k)) (fun k => weight (patchIndex kh kw k)) := by
  rw [← indices]
  exact orderedDot_patch ..

def sliceRows {α : Type} {rows : Nat} (a : Fin rows → α) (offset count : Nat)
    (bounds : offset + count ≤ rows) (i : Fin count) : α :=
  a ⟨offset + i.val, by have := i.isLt; omega⟩

def concatRows {α : Type} {a b : Nat} (lhs : Fin a → α) (rhs : Fin b → α)
    (i : Fin (a + b)) : α :=
  if h : i.val < a then lhs ⟨i.val, h⟩ else rhs ⟨i.val - a, by have := i.isLt; omega⟩

def orderedMatrix {Acc A B K Col : Type} {rows : Nat}
    (step : Acc → A → B → Acc) (ks : List K) (zero : Acc)
    (lhs : Fin rows → K → A) (rhs : Col → K → B) (i : Fin rows) (j : Col) : Acc :=
  orderedDot step ks zero (lhs i) (rhs j)

/-- Selecting and concatenating output rows commutes with an entire ordered matrix
reduction on the same right operand. Both windows are statically in bounds. -/
theorem orderedDotRows {Acc A B K Col : Type} {rows₀ rows₁ : Nat}
    (step : Acc → A → B → Acc) (ks : List K) (zero : Acc)
    (a : Fin rows₀ → K → A) (b : Fin rows₁ → K → A) (w : Col → K → B)
    (offset₀ count₀ offset₁ count₁ : Nat)
    (bound₀ : offset₀ + count₀ ≤ rows₀) (bound₁ : offset₁ + count₁ ≤ rows₁) :
    concatRows (sliceRows (orderedMatrix step ks zero a w) offset₀ count₀ bound₀)
      (sliceRows (orderedMatrix step ks zero b w) offset₁ count₁ bound₁) =
    orderedMatrix step ks zero
      (concatRows (sliceRows a offset₀ count₀ bound₀) (sliceRows b offset₁ count₁ bound₁)) w := by
  funext i j
  simp only [concatRows, orderedMatrix, sliceRows]
  split <;> rfl

/-- A zero-padded image window. Channels precede kernel rows and columns in NCHW reduction order. -/
def windowPixel {A : Type} (zero : A) (image : Nat → Nat → Nat → A) (h w : Nat)
    (oy ox sy sx dy dx top left : Nat) (p : Nat × Nat × Nat) : A :=
  paddedPixel zero image h w ((oy * sy + p.2.1 * dy : Nat) - (top : Int))
    ((ox * sx + p.2.2 * dx : Nat) - (left : Int)) p.1

/-- Padded convolution and an im2col dot at an arbitrary output position. The packed
weight and activation columns use the same k, with the original sequence checked. -/
theorem paddedConv {Acc A B : Type} (kh kw chans : Nat)
    (indices : (List.range (kh * kw * chans)).map (patchIndex kh kw) = patchLoop kh kw chans)
    (step : Acc → A → B → Acc) (initial : Acc) (zero : A)
    (image : Nat → Nat → Nat → A) (weight : Nat × Nat × Nat → B)
    (h w oy ox sy sx dy dx top left : Nat) :
    orderedDot step (patchLoop kh kw chans) initial
      (windowPixel zero image h w oy ox sy sx dy dx top left) weight =
      orderedDot step (List.range (kh * kw * chans)) initial
        (fun k => windowPixel zero image h w oy ox sy sx dy dx top left (patchIndex kh kw k))
        (fun k => weight (patchIndex kh kw k)) :=
  indexedPatch kh kw chans indices step initial _ weight

/-- Flatten an output plane into rows, retaining the original signed padded lookup
and the original logical reduction length. The input and output extents may differ. -/
theorem paddedNCHW {Acc A B : Type} (kh kw chans : Nat)
    (indices : (List.range (kh * kw * chans)).map (patchIndex kh kw) = patchLoop kh kw chans)
    (step : Acc → A → B → Acc) (initial : Acc) (zero : A)
    (image : Nat → Nat → Nat → A) (weight : Nat × Nat × Nat → B)
    (h w outH outW sy sx dy dx top left : Nat) (oy : Fin outH) (ox : Fin outW) :
    orderedDot step (patchLoop kh kw chans) initial
      (windowPixel zero image h w oy ox sy sx dy dx top left) weight =
    orderedDot step (List.range (kh * kw * chans)) initial
      (fun k => windowPixel zero image h w ((oy.val * outW + ox.val) / outW)
        ((oy.val * outW + ox.val) % outW) sy sx dy dx top left (patchIndex kh kw k))
      (fun k => weight (patchIndex kh kw k)) := by
  have hw : 0 < outW := Nat.lt_of_le_of_lt (Nat.zero_le ox.val) ox.isLt
  have hrow : (oy.val * outW + ox.val) / outW = oy.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hw, Nat.div_eq_of_lt ox.isLt, Nat.zero_add]
  have hcol : (oy.val * outW + ox.val) % outW = ox.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ox.isLt]
  rw [hrow, hcol]
  exact paddedConv kh kw chans indices step initial zero image weight h w oy ox sy sx dy dx top left

end Merlin.EqSat
