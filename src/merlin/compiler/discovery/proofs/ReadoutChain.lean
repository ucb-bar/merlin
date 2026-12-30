import MerlinEqSat

namespace Merlin.EqSat.ReadoutChain

/-- Every finite binary32 value is an integer multiple of 2^-149. Signed zeros
    have identical denotations at the signed-integer result. -/
def largest : Int := (2^24 - 1) * 2^253

abbrev Finite := {x : Int // -largest ≤ x ∧ x ≤ largest}

def finite (x : Int) : Option Finite :=
  if h : -largest ≤ x ∧ x ≤ largest then some ⟨x, h⟩ else none

/-- Round an unsigned rational to an integer, ties to even. -/
def nearest (n d : Nat) : Nat :=
  let q := n / d
  let twice := 2 * (n % d)
  if twice < d ∨ (twice = d ∧ q % 2 = 0) then q else q+1

/-- Round a rational numerator/d with the value expressed in units of 2^-149.
    Normal bins have 24 significant bits, subnormal bins have unit spacing.
    Rounding at the maximum exponent can carry into infinity. -/
def binary32 (num : Int) (d : Nat) : Option Finite :=
  let step := 2^((num.natAbs / d).log2 - 23)
  let mag : Nat := nearest num.natAbs (d*step) * step
  finite (if num < 0 then -(mag : Int) else (mag : Int))

/-- Decode a binary32 bit pattern directly into finite units. -/
def decode (bits : Nat) : Option Int :=
  let exponent := bits / 2^23 % 256
  let frac : Nat := bits % 2^23
  let mag : Nat := if exponent = 0 then frac else (2^23 + frac) * 2^(exponent-1)
  if bits ≥ 2^32 ∨ exponent = 255 then none
  else some (if bits ≥ 2^31 then -(mag : Int) else (mag : Int))

/-- The signed i32 conversion rounds before the product rounds a second time. -/
def scaled (acc : BitVec 32) (scale : Int) : Option Finite := do
  let a ← binary32 (acc.toInt * units) 1
  binary32 (a.val * scale) (2^149)

private theorem nearest_le {n d k : Nat} (hd : d > 0) (h : n ≤ d*k) : nearest n d ≤ k := by
  by_cases he : n = d*k
  · subst n
    simp [nearest, Nat.mul_div_cancel_left _ hd, hd]
  · have hdv := Nat.div_lt_of_lt_mul (show n < d*k by omega)
    simp only [nearest]
    split <;> omega

private theorem rounded_le {n d cap : Nat} (hd : d > 0) (bound : n ≤ d*cap)
    (representable : 2^(cap.log2 - 23) ∣ cap) :
    let step := 2^((n / d).log2 - 23)
    nearest n (d * step) * step ≤ cap := by
  let step := 2^((n / d).log2 - 23)
  have lg : (n/d).log2 ≤ cap.log2 := by
    by_cases h : n/d = 0
    · simp [h, Nat.log2_zero]
    · have hcap : cap ≠ 0 := by
        intro hz
        have he : n/d ≤ 0 := hz ▸ Nat.div_le_of_le_mul bound
        exact h (Nat.eq_zero_of_le_zero he)
      exact (Nat.le_log2 hcap).2 (Nat.le_trans (Nat.log2_self_le h) (Nat.div_le_of_le_mul bound))
  have divides : step ∣ cap := Nat.dvd_trans ((Nat.pow_dvd_pow_iff_le_right (by decide : 1 < 2)).2
      (Nat.sub_le_sub_right lg 23)) representable
  obtain ⟨m, hm⟩ := divides
  have pos : 0 < step := Nat.pow_pos (by decide)
  have result := nearest_le (Nat.mul_pos hd pos) (show n ≤ (d*step)*m by
    simpa [hm, Nat.mul_assoc] using bound)
  change nearest n (d * step) * step ≤ cap
  rw [hm]
  simpa only [Nat.mul_comm step m] using Nat.mul_le_mul_right step result

private theorem abs_iff (x : Int) (n : Nat) : x.natAbs ≤ n ↔ -(n : Int) ≤ x ∧ x ≤ n := by
  cases x <;> simp [Int.natAbs] <;> omega

private theorem binary32_bound {x : Int} {d cap : Nat} (hd : d > 0)
    (h : x.natAbs ≤ d*cap) (finiteCap : (cap : Int) ≤ largest)
    (repr : 2^(cap.log2 - 23) ∣ cap) :
    ∃ a, binary32 x d = some a ∧ a.val.natAbs ≤ cap := by
  let step := 2^((x.natAbs / d).log2 - 23)
  let mag : Nat := nearest x.natAbs (d*step) * step
  let signed : Int := if x < 0 then -(mag : Int) else (mag : Int)
  have bounded : mag ≤ cap := rounded_le hd h repr
  have hAbs : signed.natAbs ≤ cap := by
    dsimp only [signed]
    split <;> simpa using bounded
  have hs := (abs_iff signed cap).mp hAbs
  have hf : -largest ≤ signed ∧ signed ≤ largest := by omega
  refine ⟨⟨signed, hf⟩, ?_, hAbs⟩
  change finite signed = _
  simp [finite, hf]

/-- For scales admitted by the worst-case accumulator bound the equality cannot
    hold vacuously at overflow: both binary32 stages return finite values. -/
theorem finiteScaled (scale : Int) (safe : 2^31 * scale.natAbs ≤ largest.natAbs) (acc : BitVec 32) :
    ∃ a, scaled acc scale = some a := by
  have ha : acc.toInt.natAbs ≤ 2^31 := (abs_iff _ _).2
    ⟨BitVec.le_toInt _, Int.le_of_lt BitVec.toInt_lt⟩
  obtain ⟨a, ea, ba⟩ := @binary32_bound (acc.toInt * units) 1 (2^31 * 2^149) (by decide)
    (by rw [Int.natAbs_mul, Nat.one_mul, show units.natAbs = 2^149 by decide]; exact Nat.mul_le_mul_right _ ha)
    (by decide) (by decide)
  obtain ⟨b, eb, _⟩ := @binary32_bound (a.val * scale) (2^149) largest.natAbs (by decide)
    (by
      rw [Int.natAbs_mul]
      have left := Nat.mul_le_mul_right scale.natAbs ba
      have right := Nat.mul_le_mul_left (2^149) safe
      have eq : 2^31 * 2^149 * scale.natAbs = 2^149 * (2^31 * scale.natAbs) := by ac_rfl
      rw [eq] at left
      exact Nat.le_trans left right)
    (by decide) (by decide)
  exact ⟨b, by simp [scaled, ea, eb]⟩

inductive Stage
  | rne | lower (bound : Int) | upper (bound : Int)
  deriving DecidableEq

def applyStage : Stage → Int → Int
  | .rne, x => roundEven x
  | .lower b, x => max b x
  | .upper b, x => min b x

structure Bounds where
  lo : Int
  hi : Int
  rounded : Bool
  deriving DecidableEq

def Bounds.eval (r : Bounds) (x : Int) :=
  min r.hi (max r.lo (if r.rounded then roundEven x else x))

def initial : Bounds := ⟨-largest, largest, false⟩

def update (r : Bounds) (s : Stage) : Bounds :=
  ⟨applyStage s r.lo, applyStage s r.hi, match s with | .rne => true | _ => r.rounded⟩

private theorem mono_map (f : Int → Int) (mono : ∀ {a b}, a ≤ b → f a ≤ f b) (x y : Int) :
    f (min x y) = min (f x) (f y) ∧ f (max x y) = max (f x) (f y) := by
  by_cases h : x ≤ y
  · simp [Int.min_eq_left h, Int.max_eq_right h, Int.min_eq_left (mono h), Int.max_eq_right (mono h)]
  · have h' : y ≤ x := by omega
    simp [Int.min_eq_right h', Int.max_eq_left h', Int.min_eq_right (mono h'), Int.max_eq_left (mono h')]

private theorem round_idem (x : Int) : roundEven (roundEven x) = roundEven x := by
  have repr : ∃ k : Int, roundEven x = k * units := by
    simp only [roundEven]
    split <;> exact ⟨_, rfl⟩
  obtain ⟨k, hk⟩ := repr
  rw [hk, roundEven_integral]

private theorem monoMax (b : Int) {x y : Int} (h : x ≤ y) : max b x ≤ max b y := by omega
private theorem monoMin (b : Int) {x y : Int} (h : x ≤ y) : min b x ≤ min b y := by omega

private theorem update_eq (s : Stage) (r : Bounds) (x : Int) :
    (update r s).eval x = applyStage s (r.eval x) := by
  cases s with
  | rne =>
    simp only [Bounds.eval, update, applyStage]
    rw [(mono_map roundEven roundEven_mono _ _).1, (mono_map roundEven roundEven_mono _ _).2]
    cases r.rounded <;> simp [round_idem]
  | lower b =>
    simp only [Bounds.eval, update, applyStage]
    rw [(mono_map (max b) (monoMax b) _ _).1]
    simp only [Int.min_def, Int.max_def]
    repeat' split <;> omega
  | upper b =>
    simp only [Bounds.eval, update, applyStage]
    rw [(mono_map (min b) (monoMin b) _ _).1,
        (mono_map (min b) (monoMin b) _ _).2]
    simp only [Int.min_def, Int.max_def]
    repeat' split <;> omega

private theorem fold_eq (ss : List Stage) (r : Bounds) (x : Int) :
    (ss.foldl update r).eval x = ss.foldl (fun a s => applyStage s a) (r.eval x) := by
  induction ss generalizing r with
  | nil => rfl
  | cons s ss ih => simp only [List.foldl_cons, ih, update_eq]

def signedByte (x : Int) : Option (BitVec 8) :=
  if -128*units ≤ x ∧ x ≤ 127*units then some (BitVec.ofInt 8 (x.tdiv units)) else none

def narrow (ss : List Stage) (x : Finite) : Option (BitVec 8) :=
  signedByte (ss.foldl (fun a s => applyStage s a) x.val)

theorem sameNarrow (xs ys : List Stage)
    (norm : xs.foldl update initial = ys.foldl update initial) (x : Finite) :
    narrow xs x = narrow ys x := by
  have init : initial.eval x.val = x.val := by
    simp [initial, Bounds.eval, Int.max_eq_right x.property.1, Int.min_eq_right x.property.2]
  have h := congrArg (fun r : Bounds => r.eval x.val) norm
  simp only [fold_eq, init] at h
  simp only [narrow, h]

def machineStages : List Stage := [.rne, .lower (-128*units), .upper (127*units)]

theorem narrowed (x : Finite) : ∃ byte, narrow machineStages x = some byte := by
  simp only [narrow, machineStages, List.foldl_cons, List.foldl_nil, applyStage, signedByte]
  have bounds : -128 * units ≤ 127 * units := by decide
  split
  · exact ⟨_, rfl⟩
  · omega

def source (acc : BitVec 32) (scale : Int) (ss : List Stage) : Option (BitVec 8) :=
  (scaled acc scale).bind (narrow ss)

def machine (acc : BitVec 32) (word offset ctrl ctrlOff ctrlWidth sel : Nat) : Option (BitVec 8) :=
  if ctrl / 2^ctrlOff % 2^ctrlWidth = sel then do
    let scale ← decode (word / 2^offset % 2^32)
    (scaled acc scale).bind (narrow machineStages)
  else none

/-- Finite IEEE RNE conversion and multiply, encoded operand extraction,
    the captured readout program and final signed-byte encoding. -/
theorem chain (scale : Int) (ss : List Stage) (word offset ctrl ctrlOff ctrlWidth sel : Nat)
    (selected : ctrl / 2^ctrlOff % 2^ctrlWidth = sel)
    (binding : decode (word / 2^offset % 2^32) = some scale)
    (norm : ss.foldl update initial = machineStages.foldl update initial) (acc : BitVec 32) :
    source acc scale ss = machine acc word offset ctrl ctrlOff ctrlWidth sel := by
  unfold machine source
  rw [if_pos selected, binding]
  change (scaled acc scale).bind (narrow ss) = (scaled acc scale).bind (narrow machineStages)
  cases scaled acc scale with
  | none => rfl
  | some x => exact sameNarrow ss machineStages norm x


/-- Every accumulator produces an in-range signed byte and both paths agree. -/
theorem chainTotal (scale : Int) (ss : List Stage) (word offset ctrl ctrlOff ctrlWidth sel : Nat)
    (safe : 2^31 * scale.natAbs ≤ largest.natAbs)
    (selected : ctrl / 2^ctrlOff % 2^ctrlWidth = sel)
    (binding : decode (word / 2^offset % 2^32) = some scale)
    (norm : ss.foldl update initial = machineStages.foldl update initial) (acc : BitVec 32) :
    ∃ byte, source acc scale ss = some byte ∧
      machine acc word offset ctrl ctrlOff ctrlWidth sel = some byte := by
  obtain ⟨a, ha⟩ := finiteScaled scale safe acc
  obtain ⟨byte, hb⟩ := narrowed a
  have hm : machine acc word offset ctrl ctrlOff ctrlWidth sel = some byte := by
    simp [machine, selected, binding, ha, hb]
  exact ⟨byte, (chain scale ss word offset ctrl ctrlOff ctrlWidth sel selected binding norm acc).trans hm, hm⟩

private theorem roundedSigns {x : Int} {d : Nat} {y : Finite} (hd : 0 < d)
    (h : binary32 x d = some y) : (0 ≤ x → 0 ≤ y.val) ∧ (x ≤ 0 → y.val ≤ 0) := by
  have val_eq {z : Int} (hz : finite z = some y) : y.val = z := by
    unfold finite at hz
    split at hz
    · injection hz with he
      exact congrArg Subtype.val he.symm
    · contradiction
  have val := val_eq h
  change y.val = (if x < 0 then _ else _) at val
  rw [val]
  by_cases zero : x = 0
  · subst x
    simp [nearest, hd, Nat.log2_zero]
  · split <;> omega

private theorem scaledSigns {scale : Int} (positive : 0 ≤ scale) {acc : BitVec 32} {p : Finite}
    (hp : scaled acc scale = some p) :
    (0 ≤ acc.toInt → 0 ≤ p.val) ∧ (acc.toInt ≤ 0 → p.val ≤ 0) := by
  unfold scaled at hp
  cases h : binary32 (acc.toInt * units) 1 with
  | none => simp [h] at hp
  | some a =>
    simp [h] at hp
    have ac := roundedSigns (by decide) h
    have prod := roundedSigns (by decide) hp
    have hu : 0 ≤ units := by decide
    exact ⟨fun s => prod.1 (Int.mul_nonneg (ac.1 (Int.mul_nonneg s hu)) positive),
      fun s => prod.2 (Int.mul_nonpos_of_nonpos_of_nonneg (ac.2 (Int.mul_nonpos_of_nonpos_of_nonneg s hu)) positive)⟩

private theorem narrowSigns {p : Finite} {byte : BitVec 8} (hb : narrow machineStages p = some byte) :
    (0 ≤ p.val → 0 ≤ byte.toInt) ∧ (p.val ≤ 0 → byte.toInt ≤ 0) := by
  let y := min (127*units) (max (-128*units) (roundEven p.val))
  have u : 0 < units := by decide
  have hbds : -128*units ≤ 127*units := by decide
  have lb : -128*units ≤ y := by dsimp only [y]; omega
  have ub : y ≤ 127*units := by dsimp only [y]; omega
  change signedByte y = some byte at hb
  simp only [signedByte, lb, ub, and_self, ↓reduceIte, Option.some.injEq] at hb
  subst byte
  have dl := Int.tdiv_le_tdiv u lb
  have du := Int.tdiv_le_tdiv u ub
  rw [show (-128*units).tdiv units = -128 by decide] at dl
  rw [show (127*units).tdiv units = 127 by decide] at du
  rw [BitVec.toInt_ofInt_eq_self (by decide) (by exact dl) (by change y.tdiv units < 128; omega)]
  have rz : roundEven 0 = 0 := by decide
  have l0 : -128*units ≤ 0 := by decide
  have u0 : 0 ≤ 127*units := by decide
  constructor
  · intro s
    have := roundEven_mono s
    apply Int.tdiv_nonneg _ (by omega)
    dsimp only [y]
    omega
  · intro s
    have := roundEven_mono s
    have hy : y ≤ 0 := by dsimp only [y]; omega
    simpa using Int.tdiv_le_tdiv u hy

def relu {w : Nat} (x : BitVec w) : BitVec w := if x.toInt < 0 then 0 else x

/-- Exact commutation with accumulator ReLU for a nonnegative scale. -/
theorem reluChain (scale : Int) (ss : List Stage) (word offset ctrl ctrlOff ctrlWidth sel : Nat)
    (positive : 0 ≤ scale) (safe : 2^31 * scale.natAbs ≤ largest.natAbs)
    (selected : ctrl / 2^ctrlOff % 2^ctrlWidth = sel)
    (binding : decode (word / 2^offset % 2^32) = some scale)
    (norm : ss.foldl update initial = machineStages.foldl update initial) (acc : BitVec 32) :
    source (relu acc) scale ss = (machine acc word offset ctrl ctrlOff ctrlWidth sel).map relu := by
  obtain ⟨a, ea⟩ := finiteScaled scale safe acc
  obtain ⟨b, eb⟩ := narrowed a
  have hp := scaledSigns positive ea
  have hbyte := narrowSigns eb
  have hm : machine acc word offset ctrl ctrlOff ctrlWidth sel = some b := by
    simp [machine, selected, binding, ea, eb]
  rw [hm, Option.map_some]
  by_cases neg : acc.toInt < 0
  · have hb : b.toInt ≤ 0 := hbyte.2 (hp.2 (by omega))
    have rb : relu b = 0 := by
      unfold relu
      split
      · rfl
      · have z : b.toInt = 0 := by omega
        rw [← BitVec.ofInt_toInt (x := b), z]
        rfl
    rw [rb, show relu acc = 0 by simp [relu, neg]]
    have z : scaled (0 : BitVec 32) scale = some ⟨0, by decide⟩ := by
      simp [scaled, binary32, finite, nearest, Nat.log2_zero, units, largest]
    unfold source
    rw [z]
    change narrow ss _ = some 0
    rw [sameNarrow ss machineStages norm]
    decide
  · have hb := hbyte.1 (hp.1 (by omega))
    rw [show relu acc = acc by simp [relu, neg], show relu b = b by simp [relu, Int.not_lt_of_ge hb]]
    exact (chain scale ss word offset ctrl ctrlOff ctrlWidth sel selected binding norm acc).trans hm

/-- The declared activation selector is checked against the payload used for this region. -/
theorem selectedReluChain (scale : Int) (ss : List Stage) (word offset ctrl ctrlOff ctrlWidth sel : Nat)
    (actWord actOffset actWidth actValue : Nat)
    (active : actWord / 2^actOffset % 2^actWidth = actValue)
    (positive : 0 ≤ scale) (safe : 2^31 * scale.natAbs ≤ largest.natAbs)
    (selected : ctrl / 2^ctrlOff % 2^ctrlWidth = sel)
    (binding : decode (word / 2^offset % 2^32) = some scale)
    (norm : ss.foldl update initial = machineStages.foldl update initial) (acc : BitVec 32) :
    source (relu acc) scale ss =
      (if actWord / 2^actOffset % 2^actWidth = actValue
       then (machine acc word offset ctrl ctrlOff ctrlWidth sel).map relu
       else machine acc word offset ctrl ctrlOff ctrlWidth sel) := by
  rw [if_pos active]
  exact reluChain scale ss word offset ctrl ctrlOff ctrlWidth sel positive safe selected binding norm acc

end Merlin.EqSat.ReadoutChain
