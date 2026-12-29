import Std

namespace Merlin.Quantization

/-- Exact arithmetic on integer samples in storage order, before bias and readout. -/
def dot : List (Int × Int) → Int
  | [] => 0
  | (a, w) :: xs => a * w + dot xs

theorem dot_bound (am wm : Nat) (xs : List (Int × Int))
    (h : ∀ p ∈ xs, p.1.natAbs ≤ am ∧ p.2.natAbs ≤ wm) :
    (dot xs).natAbs ≤ xs.length * (am * wm) := by
  induction xs with
  | nil => simp [dot]
  | cons p xs ih =>
    obtain ⟨a,w⟩ := p
    have hp := h (a,w) (by simp)
    have ht := ih (fun p hm => h p (by simp [hm]))
    calc
      (dot ((a,w)::xs)).natAbs ≤ (a*w).natAbs + (dot xs).natAbs := Int.natAbs_add_le _ _
      _ ≤ am * wm + xs.length * (am * wm) := by
        rw [Int.natAbs_mul]
        exact Nat.add_le_add (Nat.mul_le_mul hp.1 hp.2) ht
      _ = ((a,w)::xs).length * (am * wm) := by simp [Nat.succ_mul, Nat.add_comm]

/-- Applies to every prefix within a hardware tile or a full reduction. The
caller specializes widths, bounds, tile length and maximum reduction length. -/
theorem grid (am wm bits k : Nat) (hk : k * (am * wm) ≤ 2^(bits-1)-1)
    (xs : List (Int × Int)) (hlen : xs.length ≤ k)
    (h : ∀ p ∈ xs, p.1.natAbs ≤ am ∧ p.2.natAbs ≤ wm) :
    (dot xs).natAbs ≤ 2^(bits-1)-1 :=
  Nat.le_trans (dot_bound am wm xs h) (Nat.le_trans (Nat.mul_le_mul_right _ hlen) hk)

/-- Magnitude of framework E4M3 bytes in units of 2^-9 excluding NaN codes. -/
def frameworkMagnitude (b : Nat) : Nat :=
  let e := (b / 8) % 16
  if e == 0 then b % 8 else (8 + b % 8) * 2^(e-1)

/-- The finite raw device operand flushes exponent zero. The sign has no effect on its magnitude. -/
def rawMagnitude (b : Nat) : Nat :=
  let e := (b / 8) % 16
  if e == 0 then 0 else (8 + b % 8) * 2^(e-1)

def CarrierAgreement (high limit : Nat) : Prop :=
    ∀ b : Fin 256, (b.val / 8) % 16 ≤ high → b.val % 128 < 127 →
      ((b.val / 8) % 16 = 0 → b.val % 8 = 0) →
      frameworkMagnitude b.val = rawMagnitude b.val ∧ rawMagnitude b.val ≤ limit * 512

set_option maxRecDepth 8192 in
/-- The capsule emits only signed zeros and normals in the declared exponent domain.
Both readers then interpret every emitted bit pattern identically. -/
theorem finiteE4m3 (high limit : Nat)
    (cap : (high = 14 ∧ limit = 240) ∨ (high = 15 ∧ limit = 448)) :
    CarrierAgreement high limit := by
  unfold CarrierAgreement
  rcases cap with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> decide

end Merlin.Quantization
