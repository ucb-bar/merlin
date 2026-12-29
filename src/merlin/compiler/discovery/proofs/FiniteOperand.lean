import Std

namespace Merlin.FiniteOperand

set_option maxRecDepth 8192

/-- Finite E4M3FN magnitude codes, including extended exponent 15 up to 448,
    expressed in units of binary32's smallest subnormal. Magnitude code 127 is NaN. -/
def level (i : Nat) : Nat :=
  let e := i / 8
  (if e = 0 then i else (8 + i % 8) * 2^(e-1)) * 2^140

/-- Crossing an adjacent midpoint at equality selects the even significand. -/
def crossed (u j : Nat) : Bool :=
  let midpointTwice := level j + level (j+1)
  decide (midpointTwice < 2*u ∨ (midpointTwice = 2*u ∧ (j+1)%2 = 0))

def carrier (u : Nat) : Nat := (List.range 126).countP (crossed u)

private theorem count_mono (xs : List Nat) {a b : Nat} (h : a ≤ b) :
    xs.countP (crossed a) ≤ xs.countP (crossed b) := by
  induction xs with
  | nil => simp
  | cons j xs ih =>
    have pass : crossed a j = true → crossed b j = true := by
      simp only [crossed, decide_eq_true_eq]; omega
    cases ha : crossed a j <;> cases hb : crossed b j <;> simp_all <;> omega

theorem carrier_mono {a b : Nat} (h : a ≤ b) : carrier a ≤ carrier b :=
  count_mono _ h

def encode (sign : Bool) (mag : Nat) : Nat := (if sign then 128 else 0) + mag

/-- This model preserves the source sign even when a finite input is flushed to zero.
    The outer framework clamp may be wider than the admitted device range. -/
def quantize (maxMag flush frameworkLimit : Nat) (sign : Bool) (inputMagnitude : Nat) : Nat :=
  let bounded := min maxMag inputMagnitude
  let magnitude := if bounded < flush then 0 else bounded
  encode sign (carrier (min frameworkLimit magnitude))

def AdmissibleByte (high maxMag flush frameworkLimit : Nat) (sign : Bool) (x : Nat) : Prop :=
    let byte := quantize maxMag flush frameworkLimit sign x
    byte < 256 ∧ (byte / 128 = if sign then 1 else 0) ∧
      ((byte % 128 = 0) ∨ (1 ≤ byte / 8 % 16 ∧ byte / 8 % 16 ≤ high ∧ byte % 128 < 127))

/-- Bind all three numerical constants read from SSA. The source is a finite f32,
    so its sign and magnitude in 2^-149 units are defined even for negative zero. -/
theorem admissible (high maxMag flush frameworkLimit : Nat)
    (cap : (high = 14 ∧ maxMag = 240 * 2^149) ∨ (high = 15 ∧ maxMag = 448 * 2^149)) (cut : flush = 15 * 2^139)
    (outer : maxMag ≤ frameworkLimit) (sign : Bool) (x : Nat) :
    AdmissibleByte high maxMag flush frameworkLimit sign x := by
  unfold AdmissibleByte
  dsimp only
  have c : carrier maxMag ≤ high * 8 + 7 ∧ carrier maxMag ≤ 126 := by
    rcases cap with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> decide
  have f : carrier flush = 8 := by rw [cut]; decide
  have zero : carrier 0 = 0 := by decide
  have bnd : min maxMag x ≤ frameworkLimit := by omega
  by_cases small : min maxMag x < flush
  · simp only [quantize, ite_eq_left small, Nat.min_zero, zero]
    cases sign <;> simp [encode]
  · simp only [quantize, ite_eq_right small, Nat.min_eq_right bnd]
    have lower := carrier_mono (Nat.le_of_not_gt small)
    have upper := carrier_mono (Nat.min_le_left maxMag x)
    rw [f] at lower
    have bound := Nat.le_trans upper c.1
    have finite := Nat.le_trans upper c.2
    cases sign <;> simp [encode] <;> omega

end Merlin.FiniteOperand
