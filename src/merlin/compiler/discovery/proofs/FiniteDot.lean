import Std

namespace Merlin.FiniteDot

/-- Equality lifts through an indexed reduction in the same order, including every initial prefix. -/
theorem ordered {A : Type} (source tile : Nat → A → A)
    (equalStep : ∀ i a, source i a = tile i a) (indices : List Nat) (initial : A) :
    indices.foldl (fun a i => source i a) initial = indices.foldl (fun a i => tile i a) initial := by
  induction indices generalizing initial with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.foldl_cons, equalStep]

/-- Finite E4M3 magnitudes in units of 2^-9; subnormals flush on the declared device. -/
def operand (byte : Nat) : Int :=
  let e := (byte / 8) % 16
  let mag := if e == 0 then 0 else (8 + byte % 8) * 2^(e-1)
  if byte < 128 then Int.ofNat mag else -(Int.ofNat mag)

/-- Kernel-reducible floor(log2) for clamped BF16 sums in 2^-18 units (below 2^147). -/
def topBit (m : Nat) : Nat :=
  [128, 64, 32, 16, 8, 4, 2, 1].foldl (fun i bit => if 2^(i + bit) ≤ m then i + bit else i) 0

/-- Round an exact signed sum of products in units of 2^-18 to eight significant bits. -/
def rne (value : Int) : Int :=
  let m := value.natAbs
  let quantum := 2^(topBit m - 7)
  let integral := m / quantum
  let twice := 2 * (m % quantum)
  let up := decide (twice > quantum ∨ (twice = quantum ∧ integral % 2 = 1))
  let rounded := (integral + if up then 1 else 0) * quantum
  let clamped := min rounded (255 * 2^138)
  if value < 0 then -(Int.ofNat clamped) else Int.ofNat clamped

/-- Encode the already-rounded value, with the smallest nonzero term at least 2^-18. -/
def word (value : Int) : Nat :=
  if value == 0 then 0 else
    let mag := value.natAbs
    let top := topBit mag
    (if value < 0 then 32768 else 0) + (top + 109) * 128 + ((mag * 128 / 2^top) % 128)

def dot : List Nat → List Nat → Int → Int
  | a :: as, b :: bs, acc => dot as bs (rne (acc + operand a * operand b))
  | _, _, acc => acc

def cells (row : List Nat) (weights : List (List Nat)) : List Nat :=
  weights.map (fun column => word (dot row column 0))

end Merlin.FiniteDot
