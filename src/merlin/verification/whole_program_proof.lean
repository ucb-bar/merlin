import verification.whole_program

/-! The proof that the judge in `whole_program.lean` is right: see `Program.proved_sound` at the end.

Every rule of the judge gives a value that stands for the same number (`Val.Is`), for whatever numbers the atoms of the
table stand for. `Sound` says that of one step, and `Sound.bind` joins steps. -/

namespace WholeProgram
variable {w : World} {fns : Array Fn} {ρ : Nat → Int} {v a b c : Val} {x y z : Int}

/-! ### Polynomials -/

def Mono.eval (ρ : Nat → Int) (m : Mono) : Int := m.foldr (fun i r => ρ i * r) 1
def Poly.eval (ρ : Nat → Int) (p : Poly) : Int := p.foldr (fun mc r => mc.2 * Mono.eval ρ mc.1 + r) 0

@[simp] theorem Mono.eval_nil (ρ) : Mono.eval ρ [] = 1 := rfl
@[simp] theorem Mono.eval_cons (ρ i m) : Mono.eval ρ (i :: m) = ρ i * Mono.eval ρ m := rfl
@[simp] theorem Poly.eval_nil (ρ) : Poly.eval ρ [] = 0 := rfl
@[simp] theorem Poly.eval_cons (ρ m c p) : Poly.eval ρ ((m, c) :: p) = c * Mono.eval ρ m + Poly.eval ρ p := rfl

@[simp] theorem Poly.eval_const (ρ c) : (Poly.const c).eval ρ = c := by
  unfold Poly.const; split <;> simp_all
@[simp] theorem Poly.eval_atom (ρ i) : (Poly.atom i).eval ρ = ρ i := by simp [Poly.atom]

@[simp] theorem Poly.eval_add (ρ) (p q : Poly) : (p.add q).eval ρ = p.eval ρ + q.eval ρ := by
  fun_induction Poly.add p q <;> simp_all <;> grind

@[simp] theorem Poly.eval_scale (ρ k) (p : Poly) : (p.scale k).eval ρ = k * p.eval ρ := by
  unfold Poly.scale
  split
  · simp_all
  · induction p with
    | nil => simp
    | cons mc p ih => obtain ⟨m, c⟩ := mc; simp_all [Int.mul_add, Int.mul_assoc]

@[simp] theorem Poly.eval_sub (ρ) (p q : Poly) : (p.sub q).eval ρ = p.eval ρ - q.eval ρ := by
  simp [Poly.sub]; omega

theorem Mono.eval_join (ρ) (bool : Nat → Bool) (h : ∀ i, bool i → ρ i * ρ i = ρ i) (m n : Mono) :
    (m.join bool n).eval ρ = m.eval ρ * n.eval ρ := by
  fun_induction Mono.join bool m n <;> simp_all <;> grind

theorem Poly.eval_mul (ρ) (bool : Nat → Bool) (h : ∀ i, bool i → ρ i * ρ i = ρ i) (p q : Poly) :
    (p.mul bool q).eval ρ = p.eval ρ * q.eval ρ := by
  unfold Poly.mul
  induction p with
  | nil => simp
  | cons mc p ih =>
    obtain ⟨m, c⟩ := mc
    simp only [List.foldr_cons, Poly.eval_add, ih, Poly.eval_cons, Int.add_mul]
    congr 1
    split
    · clear ih; induction q with
      | nil => simp
      | cons nd q ih => obtain ⟨n, d⟩ := nd; simp_all [Mono.eval_join ρ bool h]; grind
    · clear ih; induction q with
      | nil => simp
      | cons nd q ih => obtain ⟨n, d⟩ := nd; simp_all [Mono.eval_join ρ bool h]; grind

/-- Splitting every coefficient splits the value. -/
theorem Poly.eval_split (ρ) (f g : Int → Int) (k : Int) (h : ∀ c, c = k * f c + g c) (p : Poly) :
    p.eval ρ = k * (p.coefs f).eval ρ + (p.coefs g).eval ρ := by
  have one : ∀ (f : Int → Int) (p : Poly), (p.coefs f).eval ρ = p.foldr (fun mc r => f mc.2 * Mono.eval ρ mc.1 + r) 0 := by
    intro f p
    induction p with
    | nil => rfl
    | cons mc p ih =>
      obtain ⟨m, c⟩ := mc
      simp only [Poly.coefs, List.map_cons, List.filter_cons, List.foldr_cons] at ih ⊢
      by_cases hf : f c = 0
      · simpa [hf] using ih
      · simpa [hf] using ih
  rw [one, one]
  induction p with
  | nil => simp
  | cons mc p ih =>
    obtain ⟨m, c⟩ := mc
    simp only [Poly.eval_cons, List.foldr_cons, ih]
    have := congrArg (· * Mono.eval ρ m) (h c)
    simp only [Int.add_mul, Int.mul_assoc] at this
    rw [this, Int.mul_add]; omega

/-! ### Numbers of `n` bits -/

theorem two_half {n : Nat} (h : n ≠ 0) : (2 : Int) ^ n = 2 * half n := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero h
  simp [half, Int.pow_succ]; omega
theorem half_pos (n : Nat) : 0 < half n := Int.pow_pos (by decide)
theorem pow_pos (n : Nat) : (0 : Int) < 2 ^ n := Int.pow_pos (by decide)
theorem cast_pow (n : Nat) : ((2 ^ n : Nat) : Int) = 2 ^ n := by simp

theorem wrap_same {n : Nat} {x : Int} (h : n ≠ 0) (l : -half n ≤ x) (u : x < half n) : x.bmod (2 ^ n) = x := by
  have := two_half h; have := cast_pow n
  apply Int.bmod_eq_of_le <;> omega

theorem wrap_range (n : Nat) (x : Int) : -half n ≤ x.bmod (2 ^ n) ∧ x.bmod (2 ^ n) ≤ half n - 1 := by
  have hp : 0 < 2 ^ n := Nat.pow_pos (by decide)
  have h1 := Int.le_bmod (x := x) hp
  have h2 := Int.bmod_lt (x := x) hp
  have := cast_pow n
  rcases Nat.eq_zero_or_pos n with h | h
  · subst h; simp [half]
  · have := two_half (n := n) (by omega); omega

/-- The same lowest `n` bits. -/
def SameBits (n : Nat) (x y : Int) : Prop := (2 : Int) ^ n ∣ x - y

theorem SameBits.refl (n x) : SameBits n x x := by simp [SameBits]
theorem SameBits.add {n x y a b} (h : SameBits n x y) (g : SameBits n a b) : SameBits n (x + a) (y + b) := by
  have := Int.dvd_add h g; rwa [show x - y + (a - b) = x + a - (y + b) by omega] at this
theorem SameBits.mul {n x y a b} (h : SameBits n x y) (g : SameBits n a b) : SameBits n (x * a) (y * b) := by
  have := Int.dvd_add (Int.dvd_mul_of_dvd_left (c := a) h) (Int.dvd_trans g (Int.dvd_mul_left y (a - b)))
  rwa [show (x - y) * a + y * (a - b) = x * a - y * b by grind] at this
theorem SameBits.trans {n x y z} (h : SameBits n x y) (g : SameBits n y z) : SameBits n x z := by
  have := Int.dvd_add h g; rwa [show x - y + (y - z) = x - z by omega] at this
theorem SameBits.symm {n x y} (h : SameBits n x y) : SameBits n y x := by
  have := Int.dvd_neg.mpr h; rwa [show -(x - y) = y - x by omega] at this

theorem SameBits.wrap {n m : Nat} (h : n ≤ m) (x : Int) : SameBits n (x.bmod (2 ^ m)) x := by
  have : ((2 ^ m : Nat) : Int) ∣ x.bmod (2 ^ m) - x := by
    have := Int.dvd_self_sub_bmod (x := x) (m := 2 ^ m)
    have := Int.dvd_neg.mpr this
    rwa [show -(x - x.bmod (2 ^ m)) = x.bmod (2 ^ m) - x by omega] at this
  exact Int.dvd_trans (by exact_mod_cast Nat.pow_dvd_pow 2 h) this

theorem SameBits.bmod {n : Nat} {x y : Int} (h : SameBits n x y) : x.bmod (2 ^ n) = y.bmod (2 ^ n) := by
  have : (((2 ^ n : Nat) : Int)) ∣ x - y := by rw [cast_pow]; exact h
  obtain ⟨k, hk⟩ := this
  rw [show x = y + (2 ^ n : Nat) * k by omega]; exact Int.add_mul_bmod_self_left y (2 ^ n) k

/-- Bits that are the same stay so after a shift. -/
theorem SameBits.shr {n k : Nat} {x y : Int} (h : SameBits (n + k) x y) : SameBits n (x / 2 ^ k) (y / 2 ^ k) := by
  obtain ⟨c, hc⟩ := h
  refine ⟨c, ?_⟩
  rw [Int.pow_add] at hc
  rw [show x = y + 2 ^ k * (2 ^ n * c) by grind, Int.add_mul_ediv_left _ _ (by have := pow_pos k; omega)]; omega

theorem low_eq {n : Nat} {x : Int} (l : -2 ^ n ≤ x) (u : x < 2 ^ n) : x % 2 ^ n = x + 2 ^ n * flag (0 < -1 * x) := by
  unfold flag; split
  · rw [← Int.add_mul_emod_self_left x (2 ^ n) 1, Int.emod_eq_of_lt] <;> omega
  · rw [Int.emod_eq_of_lt] <;> omega

theorem shr_sign {n : Nat} {x : Int} (l : -2 ^ n ≤ x) (u : x < 2 ^ n) : x / 2 ^ n = -1 * flag (0 < -1 * x) := by
  have := Int.emod_add_mul_ediv x (2 ^ n); rw [low_eq l u] at this
  have p := pow_pos n
  have : 2 ^ n * (x / 2 ^ n + flag (0 < -1 * x)) = 0 := by rw [Int.mul_add]; omega
  rcases Int.mul_eq_zero.mp this with h | h <;> omega

theorem low_mod {n : Nat} {x y : Int} (h : SameBits n x y) : x % 2 ^ n = y % 2 ^ n := by
  obtain ⟨k, hk⟩ := h; rw [show x = y + 2 ^ n * k by omega]; simp

theorem SameBits.low {n m : Nat} (h : n ≤ m) (x : Int) : SameBits n (x % 2 ^ m) x := by
  have : (2 : Int) ^ m ∣ x % 2 ^ m - x := ⟨-(x / 2 ^ m), by have := Int.emod_add_mul_ediv x (2 ^ m); grind⟩
  exact Int.dvd_trans (by exact_mod_cast Nat.pow_dvd_pow 2 h) this

theorem shift_fits {n k : Nat} (h : k < n) (x : Int) : (2 ^ k * x).bmod (2 ^ n) = 2 ^ k * x.bmod (2 ^ (n - k)) := by
  have e : 2 ^ n = 2 ^ k * 2 ^ (n - k) := by rw [← Nat.pow_add]; congr 1; omega
  have r := wrap_range (n - k) x
  have p := pow_pos k
  have hh : half n = 2 ^ k * half (n - k) := by unfold half; rw [← Int.pow_add]; congr 1; omega
  rw [← wrap_same (n := n) (x := 2 ^ k * x.bmod (2 ^ (n - k))) (by omega)]
  · apply SameBits.bmod
    obtain ⟨c, hc⟩ := SameBits.wrap (Nat.le_refl (n - k)) x
    refine ⟨-c, ?_⟩
    rw [← Int.mul_sub, show x - x.bmod (2 ^ (n - k)) = 2 ^ (n - k) * -c by grind, ← Int.mul_assoc, ← Int.pow_add]; congr 2; omega
  · rw [hh]; have := Int.mul_le_mul_of_nonneg_left r.1 (Int.le_of_lt p); grind
  · rw [hh]; have := Int.mul_le_mul_of_nonneg_left r.2 (Int.le_of_lt p); grind

theorem shr_wrap {m k : Nat} (h : k < m) (x : Int) : (x / 2 ^ k).bmod (2 ^ (m - k)) = x.bmod (2 ^ m) / 2 ^ k := by
  have r := wrap_range m x
  have p := pow_pos k
  have hh : half m = half (m - k) * 2 ^ k := by unfold half; rw [← Int.pow_add]; congr 1; omega
  rw [← wrap_same (n := m - k) (x := x.bmod (2 ^ m) / 2 ^ k) (by omega)]
  · exact (SameBits.shr (n := m - k) (by rw [Nat.sub_add_cancel (by omega)]; exact (SameBits.wrap (Nat.le_refl m) x).symm)).bmod
  · rw [Int.le_ediv_iff_mul_le p]; have := r.1; rw [hh] at this; grind
  · rw [Int.ediv_lt_iff_lt_mul p, ← hh]; omega

def Def.eval (w : World) (fns : Array Fn) (ρ : Nat → Int) : Def → Int
  | .input n k => (w.input k).bmod (2 ^ n)
  | .wrap n p => (p.eval ρ).bmod (2 ^ n)
  | .low n p => p.eval ρ % 2 ^ n
  | .shr n p => p.eval ρ / 2 ^ n
  | .above p => max 0 (p.eval ρ)
  | .pos p => flag (0 < p.eval ρ)
  | .zero p => flag (p.eval ρ = 0)
  | .bits o p q => o.on (p.eval ρ) (q.eval ρ)
  | .call n f args => (w.call f (args.map (Poly.eval ρ))).bmod (2 ^ n)
  | .test f args => flag (w.call f (args.map (Poly.eval ρ)) ≠ 0)
  | .fn k p => match fns[k]? with | some g => g.eval w (p.eval ρ) | none => 0

/-- `ρ` gives every atom of the table the number that its definition says. -/
def Table.Defs (w : World) (fns : Array Fn) (ρ : Nat → Int) (t : Table) : Prop :=
  t.broken = false ∧ t.fns = fns ∧ ∀ (i : Nat) (e : Entry), t.entries[i]? = some e → ρ i = e.what.eval w fns ρ

def Table.Ranged (ρ : Nat → Int) (t : Table) : Prop :=
  ∀ (i : Nat) (e : Entry), t.entries[i]? = some e → e.lo ≤ ρ i ∧ ρ i ≤ e.hi

def Val.Is (ρ : Nat → Int) (v : Val) (x : Int) : Prop := v.p.eval ρ = x ∧ v.lo ≤ x ∧ x ≤ v.hi

theorem Table.Ext.defs {t t' : Table} (h : t.Ext t') (d : t'.Defs w fns ρ) : t.Defs w fns ρ := by
  refine ⟨?_, h.1 ▸ d.2.1, fun i e he => d.2.2 i e (h.2.2 i e he)⟩
  have := h.2.1; have := d.1; cases hb : t.broken <;> simp_all

/-- What `m` gives has property `P`, when `ρ` fits the table that `m` leaves. -/
def Sound (w : World) (fns : Array Fn) (ρ : Nat → Int) {α} (m : M α) (P : α → Prop) : Prop :=
  ∀ t : Table, (m.run t).2.Defs w fns ρ → t.Ranged ρ → (m.run t).2.Ranged ρ ∧ P (m.run t).1

theorem Sound.pure {α} {a : α} {P : α → Prop} (h : P a) : Sound w fns ρ (pure a) P := fun _ _ q => ⟨q, h⟩
theorem Sound.bind {α β} {m : M α} {f : α → M β} {P : α → Prop} {Q : β → Prop} (h : Sound w fns ρ m P)
    (g : ∀ a, P a → Sound w fns ρ (f a) Q) : Sound w fns ρ (m >>= f) Q := by
  intro t d q
  have ⟨a, b⟩ := h t (((f _).keeps _).defs d) q
  exact g _ b _ d a
theorem Sound.mono {α} {m : M α} {P Q : α → Prop} (h : Sound w fns ρ m P) (g : ∀ a, P a → Q a) : Sound w fns ρ m Q :=
  fun t d q => ⟨(h t d q).1, g _ (h t d q).2⟩
theorem Sound.look {α} {f : Table → α} {P : α → Prop} (h : ∀ t : Table, t.Defs w fns ρ → t.Ranged ρ → P (f t)) : Sound w fns ρ (look f) P :=
  fun t d q => ⟨q, h t d q⟩
theorem Sound.fail {α} {a : α} {P : α → Prop} : Sound w fns ρ (fail a) P := fun _ d => by have := d.1; simp [WholeProgram.fail] at this

theorem between {a b x : Int} (y : Int) (h : a ≤ x) (g : x ≤ b) : min (a * y) (b * y) ≤ x * y ∧ x * y ≤ max (a * y) (b * y) := by
  rcases Int.le_total 0 y with hy | hy
  · have := Int.mul_le_mul_of_nonneg_right h hy; have := Int.mul_le_mul_of_nonneg_right g hy; omega
  · have := Int.mul_le_mul_of_nonpos_right h hy; have := Int.mul_le_mul_of_nonpos_right g hy; omega

theorem times_sound (a b : Int × Int) (x y : Int) (h1 : a.1 ≤ x) (h2 : x ≤ a.2) (h3 : b.1 ≤ y) (h4 : y ≤ b.2) :
    (times a b).1 ≤ x * y ∧ x * y ≤ (times a b).2 := by
  have := between y h1 h2; have := between a.1 h3 h4; have := between a.2 h3 h4
  simp only [times, Int.mul_comm a.1, Int.mul_comm a.2] at *; omega

theorem Table.bounds_sound {t : Table} (q : t.Ranged ρ) (p : Poly) : ∀ b, t.bounds p = some b → b.1 ≤ p.eval ρ ∧ p.eval ρ ≤ b.2 := by
  induction p with
  | nil => intro b h; simp [Table.bounds] at h; subst h; simp
  | cons mc p ih =>
    obtain ⟨m, c⟩ := mc
    intro b h
    simp only [Table.bounds, List.foldr_cons] at h ih
    have mono : ∀ (m : Mono) (b : Int × Int), m.foldr (fun i r => do let e ← t.entries[i]?; return times (e.lo, e.hi) (← r)) (some (c, c)) = some b →
        b.1 ≤ c * m.eval ρ ∧ c * m.eval ρ ≤ b.2 := by
      intro m
      induction m with
      | nil => intro b h; simp at h; subst h; simp
      | cons i m ih =>
        intro b h
        simp only [List.foldr_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
        obtain ⟨e, he, r, hr, h⟩ := h
        have := q i e he
        have := ih r hr
        have := times_sound (e.lo, e.hi) r (ρ i) (c * Mono.eval ρ m) (by simp_all) (by simp_all) (by simp_all) (by simp_all)
        simp at h; subst h
        rw [Mono.eval_cons, Int.mul_left_comm]; exact this
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨one, h1, sum, h2, h⟩ := h
    have := mono m one h1
    have := ih sum h2
    simp at h; subst h
    simp; omega

/-! ### Values -/

theorem Val.Is.const (c : Int) : (Val.const c).Is ρ c := by simp [Val.Is, Val.const]
theorem Val.Is.of_eq {a : Val} {x y : Int} (h : a.Is ρ x) (e : x = y) : a.Is ρ y := e ▸ h
theorem Val.Is.add {a b : Val} {x y : Int} (h : a.Is ρ x) (g : b.Is ρ y) : (a.add b).Is ρ (x + y) := by
  simp_all [Val.Is, Val.add]; omega
theorem Val.Is.scale {a : Val} {x : Int} (k : Int) (h : a.Is ρ x) : (a.scale k).Is ρ (k * x) := by
  obtain ⟨h1, h2, h3⟩ := h
  have := between k h2 h3
  rw [Int.mul_comm x k] at this
  exact ⟨by simp [Val.scale, h1], this⟩
theorem Val.Is.sub {a b : Val} {x y : Int} (h : a.Is ρ x) (g : b.Is ρ y) : (a.sub b).Is ρ (x - y) :=
  (h.add (g.scale (-1))).of_eq (by omega)
theorem const_is {c x : Int} (h : c = x) : (Val.const c).Is ρ x := (Val.Is.const c).of_eq h

theorem flag_one {p : Prop} [Decidable p] (h : p) : flag p = 1 := if_pos h
theorem flag_zero {p : Prop} [Decidable p] (h : ¬p) : flag p = 0 := if_neg h
theorem flag_range (p : Prop) [Decidable p] : 0 ≤ flag p ∧ flag p ≤ 1 := by unfold flag; split <;> decide

/-! ### Atoms -/

theorem push_sound (e : Entry) (h : e.lo ≤ e.what.eval w fns ρ ∧ e.what.eval w fns ρ ≤ e.hi) :
    Sound w fns ρ (push e) fun i => ρ i = e.what.eval w fns ρ := by
  intro t d q
  have new := d.2.2 t.entries.size e (by simp [push])
  refine ⟨fun i f hf => ?_, new⟩
  simp only [push, Array.getElem?_push] at hf
  split at hf
  · next hs => subst hs; simp at hf; subst hf; omega
  · exact q i f hf

/-- An atom has the value of its definition, if that is in the range that the table gives it. -/
theorem atom_sound' (d : Def) (h : ∀ t : Table, t.Defs w fns ρ → t.Ranged ρ → ∀ b, t.range d = some b → b.1 ≤ d.eval w fns ρ ∧ d.eval w fns ρ ≤ b.2) :
    Sound w fns ρ (atom d) (·.Is ρ (d.eval w fns ρ)) := by
  refine .bind (P := fun r => ∀ b, r = some b → b.1 ≤ d.eval w fns ρ ∧ d.eval w fns ρ ≤ b.2) (.look h) fun b hb => ?_
  match b with
  | none => exact .fail
  | some (lo, hi) =>
    have hb := hb _ rfl
    refine .bind (P := fun r => ∀ i e, r = some (i, some e) → ρ i = e.what.eval w fns ρ) (.look fun t dt q i e he => ?_) fun r hr => ?_
    · simp only [Option.map_eq_some_iff] at he
      obtain ⟨j, _, he⟩ := he
      simp at he; exact he.1 ▸ dt.2.2 j e he.2
    · match r with
      | none => exact .bind (push_sound _ hb) fun i hi => .pure ⟨by simp [hi], hb⟩
      | some (i, e) =>
        dsimp only; split
        · next he => exact .pure ⟨by simp [hr i _ (by rw [he])], hb⟩
        · exact .fail

/-- Definitions whose range follows from the ranges of the atoms in them. -/
theorem Table.range_sound {t : Table} (q : t.Ranged ρ) (d : Def) (h : ∀ k p, d ≠ .fn k p) (b : Int × Int) (hb : t.range d = some b) :
    b.1 ≤ d.eval w fns ρ ∧ d.eval w fns ρ ≤ b.2 := by
  cases d <;> simp only [Table.range, Option.map_eq_some_iff, Option.some.injEq] at hb <;> simp only [Def.eval]
  case fn k p => exact absurd rfl (h k p)
  case low n p =>
    subst hb
    have := pow_pos n
    have := Int.emod_nonneg (p.eval ρ) (b := 2 ^ n) (by omega); have := Int.emod_lt_of_pos (p.eval ρ) (pow_pos n); omega
  case shr n p =>
    obtain ⟨c, hc, rfl⟩ := hb
    have := t.bounds_sound q p c hc
    exact ⟨Int.ediv_le_ediv (pow_pos n) this.1, Int.ediv_le_ediv (pow_pos n) this.2⟩
  case above p =>
    obtain ⟨c, hc, rfl⟩ := hb
    have := t.bounds_sound q p c hc
    dsimp only; omega
  all_goals subst hb; first | exact wrap_range _ _ | exact flag_range _ | skip
  case bits o p q =>
    have : ∀ x : BitVec 64, -half 64 ≤ x.toInt ∧ x.toInt ≤ half 64 - 1 := by
      intro x; have := x.le_toInt; have := x.toInt_lt; simp [half] at *; omega
    exact this _

theorem atom_sound (d : Def) {x : Int} (h : ∀ k p, d ≠ .fn k p) (e : d.eval w fns ρ = x) : Sound w fns ρ (atom d) (·.Is ρ x) :=
  e ▸ atom_sound' d fun _ _ q b hb => Table.range_sound q d h b hb

theorem what_sound (i : Nat) : Sound w fns ρ (what i) fun o => ∀ d, o = some d → ρ i = d.eval w fns ρ :=
  .look fun t d _ e he => by
    simp only [Option.map_eq_some_iff] at he
    obtain ⟨e, h, rfl⟩ := he
    exact d.2.2 i e h

theorem val_sound (p : Poly) : Sound w fns ρ (val p) (·.Is ρ (p.eval ρ)) := by
  refine .bind (P := fun r => ∀ b, r = some b → b.1 ≤ p.eval ρ ∧ p.eval ρ ≤ b.2) (.look fun t _ q => t.bounds_sound q p) fun b hb => ?_
  match b with
  | none => exact .fail
  | some (lo, hi) => exact .pure ⟨rfl, hb _ rfl⟩

theorem Table.bool_sound {t : Table} (q : t.Ranged ρ) (i : Nat) (h : t.bool i = true) : ρ i * ρ i = ρ i := by
  unfold Table.bool at h
  split at h
  · next e he =>
    have := q i e he
    simp at h
    rcases (by omega : ρ i = 0 ∨ ρ i = 1) with h | h <;> simp [h]
  · simp at h


theorem mul_sound (h : a.Is ρ x) (g : b.Is ρ y) : Sound w fns ρ (mul a b) (·.Is ρ (x * y)) := by
  obtain ⟨h1, h2, h3⟩ := h; obtain ⟨g1, g2, g3⟩ := g
  refine .bind (P := fun p => p.eval ρ = x * y) (.look fun t _ q => ?_) fun p hp => .pure ⟨hp, times_sound _ _ _ _ h2 h3 g2 g3⟩
  rw [Poly.eval_mul ρ t.bool (t.bool_sound q), h1, g1]

/-! ### The rules -/

theorem pos_sound (h : v.Is ρ x) : Sound w fns ρ (pos v) (·.Is ρ (flag (0 < x))) := by
  have ⟨h1, h2, h3⟩ := h
  unfold pos
  split
  · exact .pure (const_is (flag_one (by omega)).symm)
  split
  · exact .pure (const_is (flag_zero (by omega)).symm)
  split
  · exact .pure (h.of_eq (by unfold flag; split <;> omega))
  split
  · exact atom_sound _ (by simp) (by simp [Def.eval, h1])
  · refine .bind (atom_sound _ (x := flag (0 < 1 - x)) (by simp) (by simp [Def.eval, h1])) fun a ha => .pure (((Val.Is.const 1).sub ha).of_eq ?_)
    unfold flag; split <;> split <;> omega

theorem neg_sound (h : v.Is ρ x) : Sound w fns ρ (neg v) (·.Is ρ (flag (0 < -1 * x))) := pos_sound (h.scale (-1))

theorem above_sound (h : v.Is ρ x) : Sound w fns ρ (above v) (·.Is ρ (max 0 x)) := by
  have ⟨h1, h2, h3⟩ := h
  unfold above
  split
  · exact .pure (h.of_eq (by omega))
  split
  · exact .pure (const_is (by omega))
  split
  · exact atom_sound _ (by simp) (by simp [Def.eval, h1])
  · exact .bind (atom_sound _ (x := max 0 (-1 * x)) (by simp) (by simp [Def.eval, h1])) fun a ha => .pure ((h.add ha).of_eq (by omega))

theorem shift_sound (n : Nat) (h : v.Is ρ x) : Sound w fns ρ (shift n v) (·.Is ρ (x / 2 ^ n)) := by
  have ⟨h1, h2, h3⟩ := h
  have lo := Int.ediv_le_ediv (pow_pos n) h2; have hi := Int.ediv_le_ediv (pow_pos n) h3
  unfold shift
  split
  · exact .pure (const_is (by omega))
  split
  · exact .bind (neg_sound h) fun a ha => .pure ((ha.scale (-1)).of_eq (shr_sign (by omega) (by omega)).symm)
  · exact atom_sound _ (by simp) (by simp [Def.eval, h1])

theorem shr_sound (n : Nat) (h : v.Is ρ x) : Sound w fns ρ (shr n v) (·.Is ρ (x / 2 ^ n)) := by
  have ⟨h1, h2, h3⟩ := h
  have pw := pow_pos n
  refine .bind (val_sound _) fun rest hr => .bind (shift_sound n hr) fun r hr => .pure ⟨?_, Int.ediv_le_ediv pw h2, Int.ediv_le_ediv pw h3⟩
  rw [Poly.eval_add, hr.1, ← h1, Poly.eval_split ρ (· / 2 ^ n) (· % 2 ^ n) (2 ^ n) (fun c => (Int.mul_ediv_add_emod c _).symm) v.p,
    Int.add_comm (2 ^ n * _), Int.add_mul_ediv_left _ _ (by omega), Int.add_comm]

/-! ### Only the lowest bits count -/

theorem reduce_same (n : Nat) (p : Poly) : SameBits n ((p.reduce n).eval ρ) (p.eval ρ) := by
  have := Poly.eval_split ρ (fun c => (c - c.bmod (2 ^ n)) / 2 ^ n) (·.bmod (2 ^ n)) (2 ^ n) (fun c => by
    have := Int.dvd_self_sub_bmod (x := c) (m := 2 ^ n)
    rw [cast_pow] at this
    simp only [Int.mul_ediv_cancel' this]; omega) p
  exact ⟨-(p.coefs fun c => (c - c.bmod (2 ^ n)) / 2 ^ n).eval ρ, by unfold Poly.reduce; rw [this]; grind⟩

theorem replaceMono_sound {n : Nat} {f : Nat → M Poly} (h : ∀ i, Sound w fns ρ (f i) fun q => SameBits n (q.eval ρ) (ρ i)) (c : Int) (m : Mono) :
    Sound w fns ρ (replaceMono f c m) fun q => SameBits n (q.eval ρ) (c * m.eval ρ) := by
  induction m with
  | nil => exact .pure (by simp [SameBits.refl])
  | cons i m ih =>
    refine .bind (h i) fun q hq => .bind ih fun r hr => .look fun t _ q' => ?_
    rw [Poly.eval_mul ρ t.bool (t.bool_sound q')]
    have := hq.mul hr
    rwa [show ρ i * (c * Mono.eval ρ m) = c * Mono.eval ρ (i :: m) by simp; grind] at this

theorem replace_sound {n : Nat} {f : Nat → M Poly} (h : ∀ i, Sound w fns ρ (f i) fun q => SameBits n (q.eval ρ) (ρ i)) (p : Poly) :
    Sound w fns ρ (replace f p) fun q => SameBits n (q.eval ρ) (p.eval ρ) := by
  induction p with
  | nil => exact .pure (SameBits.refl _ _)
  | cons mc p ih =>
    obtain ⟨m, c⟩ := mc
    refine .bind (replaceMono_sound h c m) fun q hq => .bind ih fun r hr => .pure ?_
    simpa using hq.add hr

theorem uncut_sound (n i : Nat) : Sound w fns ρ (uncut n i) fun q => SameBits n (q.eval ρ) (ρ i) := by
  refine .bind (what_sound i) fun o ho => ?_
  split
  · next m q =>
    refine .pure ?_
    split
    · next h => rw [ho _ rfl]; exact (SameBits.wrap h _).symm
    · simp [SameBits.refl]
  · next m q =>
    refine .pure ?_
    split
    · next h => rw [ho _ rfl]; exact (SameBits.low h _).symm
    · simp [SameBits.refl]
  · exact .pure (by simp [SameBits.refl])

theorem inside_sound (n i : Nat) : Sound w fns ρ (inside n i) fun q => SameBits n (q.eval ρ) (ρ i) := by
  refine .bind (what_sound i) fun o ho => ?_
  split
  · next k q =>
    refine .bind (replace_sound (n := n + k) (uncut_sound (n + k)) q) fun r hr => ?_
    split
    · exact .pure (by simp [SameBits.refl])
    · refine .bind (val_sound _) fun v hv => .bind (shr_sound k hv) fun v hv => .pure ?_
      rw [hv.1, ho _ rfl]
      exact ((reduce_same (n + k) r).trans hr).shr
  · exact uncut_sound n i

theorem strip_sound (n : Nat) (p : Poly) : Sound w fns ρ (strip n p) fun q => SameBits n (q.eval ρ) (p.eval ρ) := by
  refine .bind (P := fun _ => True) (.look fun _ _ _ => trivial) fun o _ => ?_
  split
  · exact replace_sound (inside_sound n) p
  · exact .pure (SameBits.refl _ _)

theorem twos_le (k : Nat) (p : Poly) : p.twos k ≤ k := by
  fun_induction Poly.twos k p <;> omega

theorem wrap_sound (n : Nat) (h : v.Is ρ x) : Sound w fns ρ (wrap n v) (·.Is ρ (x.bmod (2 ^ n))) := by
  have ⟨h1, h2, h3⟩ := h
  unfold wrap
  split
  · next h0 => subst h0; exact .pure (const_is (by simp [Int.bmod_one]))
  next h0 =>
  split
  · exact .pure (h.of_eq (wrap_same h0 (by omega) (by omega)).symm)
  refine .bind (strip_sound n _) fun p hp => .bind (strip_sound n p) fun q hq => ?_
  replace hq := hq.trans hp
  extract_lets q' k
  have hk : k ≤ n - 1 := twos_le _ _
  split
  · exact .fail
  next hz =>
  have parts := Poly.eval_split ρ (· / 2 ^ k) (· % 2 ^ k) (2 ^ k) (fun c => (Int.mul_ediv_add_emod c _).symm) q'
  have hz : q'.coefs (· % 2 ^ k) = [] := by simpa using hz
  have e : x.bmod (2 ^ n) = 2 ^ k * ((q'.coefs (· / 2 ^ k)).eval ρ).bmod (2 ^ (n - k)) := by
    rw [← shift_fits (by omega), show 2 ^ k * (q'.coefs (· / 2 ^ k)).eval ρ = q'.eval ρ by rw [parts, hz]; simp, ← h1]
    exact ((reduce_same n q).trans hq).symm.bmod
  refine .bind (val_sound _) fun r hr => ?_
  have ⟨_, r2, r3⟩ := hr
  rw [e]
  split
  · refine .pure ((hr.scale _).of_eq ?_)
    rw [wrap_same (by omega) (by omega) (by omega)]
  · exact .bind (atom_sound _ (by simp) (by simp [Def.eval, hr.1])) fun a ha => .pure (ha.scale _)

theorem upper_sound (k : Nat) (h : v.Is ρ x) : Sound w fns ρ (upper k v) (·.Is ρ (x / 2 ^ k)) := by
  unfold upper
  split
  · next i hp =>
    refine .bind (what_sound i) fun o ho => ?_
    split
    · next m q =>
      split
      · next hk =>
        refine .bind (val_sound q) fun v hv => .bind (shr_sound k hv) fun r hr => (wrap_sound (m - k) hr).mono fun a ha => ha.of_eq ?_
        have : x = (q.eval ρ).bmod (2 ^ m) := by rw [← h.1, hp]; simpa [Def.eval] using ho _ rfl
        rw [this]; exact shr_wrap hk _
      · exact shr_sound k h
    · exact shr_sound k h
  · exact shr_sound k h

theorem low_sound (n : Nat) (h : v.Is ρ x) : Sound w fns ρ (low n v) (·.Is ρ (x % 2 ^ n)) := by
  have ⟨h1, h2, h3⟩ := h
  have pw := pow_pos n
  have l := Int.emod_nonneg x (b := 2 ^ n) (by omega); have u := Int.emod_lt_of_pos x pw
  unfold low
  split
  · exact .pure (h.of_eq (Int.emod_eq_of_lt (by omega) (by omega)).symm)
  split
  · refine .bind (neg_sound h) fun s hs => .pure ⟨?_, by simpa using l, by simp only; omega⟩
    rw [low_eq (by omega) (by omega)]; exact (h.add (hs.scale _)).1
  · refine .bind (wrap_sound n h) fun r hr => ?_
    have e : x.bmod (2 ^ n) % 2 ^ n = x % 2 ^ n := low_mod (SameBits.wrap (Nat.le_refl n) x)
    split
    · have := Int.bmod_le (x := x) (m := 2 ^ n) (by exact_mod_cast pw)
      exact .pure (hr.of_eq (by rw [← e]; refine (Int.emod_eq_of_lt (by have := hr.2.1; omega) ?_).symm; push_cast at *; omega))
    · exact atom_sound _ (by simp) (by simp only [Def.eval, hr.1]; exact e)

/-! ### Larger, smaller, equal, and a choice -/

theorem larger_sound (h : a.Is ρ x) (g : b.Is ρ y) : Sound w fns ρ (larger a b) (·.Is ρ (max x y)) := by
  have ⟨h1, h2, h3⟩ := h; have ⟨g1, g2, g3⟩ := g
  unfold larger
  split
  · exact .pure (h.of_eq (by omega))
  split
  · exact .pure (g.of_eq (by omega))
  · refine .bind (above_sound (h.sub g)) fun r hr => .pure ⟨?_, ?_, ?_⟩
    · rw [(g.add hr).1]; omega
    · simp only; omega
    · simp only; omega

theorem smaller_sound (h : a.Is ρ x) (g : b.Is ρ y) : Sound w fns ρ (smaller a b) (·.Is ρ (min x y)) :=
  .bind (larger_sound (h.scale (-1)) (g.scale (-1))) fun r hr => .pure ((hr.scale (-1)).of_eq (by omega))

theorem equal_sound (h : a.Is ρ x) (g : b.Is ρ y) : Sound w fns ρ (equal a b) (·.Is ρ (flag (x = y))) := by
  have s := h.sub g
  unfold equal
  generalize a.sub b = d at s
  have ⟨s1, s2, s3⟩ := s
  dsimp only
  split
  · exact .pure (const_is (flag_zero (by omega)).symm)
  split
  · next h0 => exact .pure (const_is (flag_one (by rw [h0] at s1; simp at s1; omega)).symm)
  split
  · exact .pure (((Val.Is.const 1).sub s).of_eq (by unfold flag; split <;> omega))
  split
  · exact .pure (((Val.Is.const 1).add s).of_eq (by unfold flag; split <;> omega))
  · refine atom_sound _ (by simp) ?_
    simp only [Def.eval]
    split
    · rw [s1]; unfold flag; split <;> split <;> omega
    · rw [Poly.eval_scale, s1]; unfold flag; split <;> split <;> omega

theorem tested_sound (h : c.Is ρ z) : Sound w fns ρ (tested c) fun o => ∀ d, o = some d → z = flag (0 < d.eval ρ) := by
  have none : Sound w fns ρ (pure (none : Option Poly)) fun o => ∀ d, o = some d → z = flag (0 < d.eval ρ) := .pure (by simp)
  unfold tested
  split
  · next i hp =>
    refine .bind (what_sound i) fun o ho => ?_
    split
    · next d => refine .pure fun e he => ?_; cases he; rw [← h.1, hp]; simpa [Def.eval] using ho _ rfl
    · exact none
  · next i hp =>
    refine .bind (what_sound i) fun o ho => ?_
    split
    · next d =>
      refine .pure fun e he => ?_; cases he; rw [← h.1, hp]
      have := ho _ rfl
      simp only [Def.eval] at this
      simp [this]; unfold flag; split <;> split <;> omega
    · exact none
  · exact none

theorem pick_sound (h : c.Is ρ z) (hz : z = 0 ∨ z = 1) (g : a.Is ρ x) (k : b.Is ρ y) :
    Sound w fns ρ (pick c a b) (·.Is ρ (if z = 0 then y else x)) := by
  have ⟨g1, g2, g3⟩ := g; have ⟨k1, k2, k3⟩ := k
  unfold pick
  split
  · next he => exact .pure (g.of_eq (by rw [he] at g1; split <;> omega))
  extract_lets d hit
  have hit_sound : ∀ e x : Poly, hit e x = true → e.eval ρ = x.eval ρ ∨ e.eval ρ = x.eval ρ - 1 := by
    intro e x h; simp only [hit, Bool.or_eq_true, decide_eq_true_eq] at h; rcases h with h | h <;> simp [h]
  have hd : d.eval ρ = x - y := by simp [d, g1, k1]
  refine .bind (tested_sound h) fun test ht => ?_
  have use : ∀ e, test.any (hit e) = true → ∃ f : Poly, z = flag (0 < f.eval ρ) ∧ (e.eval ρ = f.eval ρ ∨ e.eval ρ = f.eval ρ - 1) := by
    intro e he
    cases test with
    | none => simp at he
    | some f => exact ⟨f, ht f rfl, hit_sound e f (by simpa using he)⟩
  split
  · next hh =>
    obtain ⟨f, hf, hv⟩ := use _ hh
    refine (larger_sound g k).mono fun r hr => hr.of_eq ?_
    unfold flag at hf; split at hf <;> split <;> omega
  split
  · next hh =>
    obtain ⟨f, hf, hv⟩ := use _ hh
    refine (smaller_sound g k).mono fun r hr => hr.of_eq ?_
    simp only [Poly.eval_scale] at hv
    unfold flag at hf; split at hf <;> split <;> omega
  · refine .bind (mul_sound h (g.sub k)) fun r hr => .pure ⟨?_, ?_, ?_⟩
    · rw [(hr.add k).1]; rcases hz with hz | hz <;> simp [hz]
    · simp only; split <;> omega
    · simp only; split <;> omega

theorem choose_sound (h : c.Is ρ z) (g : a.Is ρ x) (k : b.Is ρ y) : Sound w fns ρ (choose c a b) (·.Is ρ (if z = 0 then y else x)) := by
  have ⟨_, h2, h3⟩ := h
  unfold choose
  split
  · exact .pure (g.of_eq (by split <;> omega))
  split
  · exact .pure (k.of_eq (by split <;> omega))
  split
  · exact pick_sound h (by omega) g k
  · refine .bind (equal_sound h (.const 0)) fun e he => (pick_sound he ?_ k g).mono fun r hr => hr.of_eq ?_
    · unfold flag; split <;> omega
    · unfold flag; split <;> split <;> simp_all

/-! ### Bits -/

theorem word {x : Int} (l : -half 64 ≤ x) (u : x < half 64) : (BitVec.ofInt 64 x).toInt = x := by
  rw [BitVec.toInt_ofInt]; exact wrap_same (by omega) l u
theorem nat_word (x : Int) : ((BitVec.ofInt 64 x).toNat : Int) = x % 2 ^ 64 := by
  rw [BitVec.toNat_ofInt]; have := Int.emod_nonneg x (b := 2 ^ 64) (by decide); simp; omega
theorem half64 : half 64 = 2 ^ 63 := rfl

theorem and_comm' (x y : Int) : Bits.and.on x y = Bits.and.on y x := by simp [Bits.on, BitVec.and_comm]
theorem or_comm' (x y : Int) : Bits.or.on x y = Bits.or.on y x := by simp [Bits.on, BitVec.or_comm]

theorem and_ones {k : Nat} (hk : k < 64) (x : Int) : Bits.and.on x (2 ^ k - 1) = x % 2 ^ k := by
  have p := pow_pos k
  have le : (2 : Int) ^ k ≤ 2 ^ 63 := by exact_mod_cast Nat.pow_le_pow_right (by decide) (by omega : k ≤ 63)
  have m := Int.emod_nonneg x (b := 2 ^ k) (by omega); have m' := Int.emod_lt_of_pos x p
  have e : BitVec.ofInt 64 x &&& BitVec.ofInt 64 (2 ^ k - 1) = BitVec.ofInt 64 (x % 2 ^ k) := by
    apply BitVec.eq_of_toNat_eq
    have o : (BitVec.ofInt 64 (2 ^ k - 1)).toNat = 2 ^ k - 1 := by
      have := nat_word (2 ^ k - 1); rw [Int.emod_eq_of_lt (by omega) (by omega)] at this
      have c := cast_pow k; have := Nat.pow_pos (n := k) (show 0 < 2 by decide); omega
    rw [BitVec.toNat_and, o, Nat.and_two_pow_sub_one_eq_mod]
    apply Int.ofNat.inj
    show ((_ : Nat) : Int) = ((_ : Nat) : Int)
    rw [nat_word, Int.emod_eq_of_lt (b := 2 ^ 64) (by omega) (by omega), Int.natCast_emod, nat_word, cast_pow]
    exact Int.emod_emod_of_dvd x (by exact_mod_cast Nat.pow_dvd_pow 2 (by omega : k ≤ 64))
  simp only [Bits.on]; rw [e]; exact word (by rw [half64]; omega) (by rw [half64]; omega)

theorem or_apart {k : Nat} (hk : k < 64) {x y : Int} (h : x % 2 ^ k = 0) (l : 0 ≤ y) (u : y < 2 ^ k)
    (lx : -half 64 ≤ x) (ux : x < half 64) : Bits.or.on x y = x + y := by
  obtain ⟨c, hc⟩ := Int.dvd_of_emod_eq_zero h
  have p := pow_pos k
  have le : (2 : Int) ^ k ≤ 2 ^ 63 := by exact_mod_cast Nat.pow_le_pow_right (by decide) (by omega : k ≤ 63)
  have e63 : (2 : Int) ^ 63 = 2 ^ k * 2 ^ (63 - k) := by rw [← Int.pow_add]; congr 1; omega
  have e64 : (2 : Int) ^ 64 = 2 ^ k * 2 ^ (64 - k) := by rw [← Int.pow_add]; congr 1; omega
  rw [half64] at lx ux
  have top : x + 2 ^ k ≤ 2 ^ 63 := by
    rw [hc, e63] at ux ⊢
    have : c < 2 ^ (63 - k) := Int.lt_of_mul_lt_mul_left ux (Int.le_of_lt p)
    have := Int.mul_le_mul_of_nonneg_left (show c + 1 ≤ 2 ^ (63 - k) by omega) (Int.le_of_lt p)
    rw [Int.mul_add] at this; omega
  have xe : x % 2 ^ 64 = 2 ^ k * (c % 2 ^ (64 - k)) := by rw [hc, e64, Int.mul_emod_mul_of_pos _ _ p]
  have xn := Int.emod_nonneg c (b := 2 ^ (64 - k)) (by have := pow_pos (64 - k); omega)
  have e : BitVec.ofInt 64 x ||| BitVec.ofInt 64 y = BitVec.ofInt 64 (x + y) := by
    apply BitVec.eq_of_toNat_eq
    obtain ⟨a, ha⟩ := Int.eq_ofNat_of_zero_le xn
    obtain ⟨b, hb⟩ := Int.eq_ofNat_of_zero_le l
    have hx : (BitVec.ofInt 64 x).toNat = 2 ^ k * a := by
      have := nat_word x; rw [xe, ha] at this; exact_mod_cast this
    have hy : (BitVec.ofInt 64 y).toNat = b := by
      have := nat_word y; rw [Int.emod_eq_of_lt l (by omega)] at this; omega
    have small : b < 2 ^ k := by rw [hb] at u; exact_mod_cast u
    have below : x < 0 → x + 2 ^ k ≤ 0 := by
      intro neg
      have : c < 0 := by
        by_cases h : c < 0
        · exact h
        · have := Int.mul_nonneg (Int.le_of_lt p) (show 0 ≤ c by omega); omega
      have := Int.mul_le_mul_of_nonneg_left (show c + 1 ≤ 0 by omega) (Int.le_of_lt p)
      rw [Int.mul_add] at this; omega
    rw [BitVec.toNat_or, hx, hy, ← Nat.two_pow_add_eq_or_of_lt small]
    apply Int.ofNat.inj
    show ((_ : Nat) : Int) = ((_ : Nat) : Int)
    rw [nat_word]
    have : x % 2 ^ 64 = x ∨ x % 2 ^ 64 = x + 2 ^ 64 := by omega
    have s : ((2 ^ k * a + b : Nat) : Int) = x % 2 ^ 64 + y := by rw [xe, ha, hb]; push_cast; rfl
    rw [s]; omega
  simp only [Bits.on]; rw [e]; exact word (by rw [half64]; omega) (by rw [half64]; omega)

theorem ones_word : BitVec.ofInt 64 (-1) = BitVec.allOnes 64 := by decide
theorem xor_ones {x : Int} (l : -half 64 ≤ x) (u : x < half 64) : Bits.xor.on x (-1) = -1 - x := by
  rw [half64] at l u
  have e : BitVec.ofInt 64 x ^^^ BitVec.ofInt 64 (-1) = BitVec.ofInt 64 (-1 - x) := by
    rw [ones_word, BitVec.xor_allOnes]
    apply BitVec.eq_of_toNat_eq
    apply Int.ofNat.inj
    show ((_ : Nat) : Int) = ((_ : Nat) : Int)
    have := nat_word x; have := nat_word (-1 - x); have := (BitVec.ofInt 64 x).isLt
    rw [BitVec.toNat_not]; omega
  simp only [Bits.on]; rw [e]; exact word (by rw [half64]; omega) (by rw [half64]; omega)
theorem mask_and {x y : Int} (h : x = 0 ∨ x = -1) (l : -half 64 ≤ y) (u : y < half 64) : Bits.and.on x y = -1 * (x * y) := by
  rcases h with rfl | rfl
  · simp [Bits.on]
  · simp only [Bits.on]; rw [ones_word, BitVec.allOnes_and, word l u]; omega
theorem flags_on {x y : Int} (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) :
    Bits.and.on x y = x * y ∧ Bits.or.on x y = x + y - x * y ∧ Bits.xor.on x y = x + y - 2 * (x * y) := by
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide

theorem ones_sound {k : Nat} (h : v.Is ρ x) (e : ones v = some k) : x = 2 ^ k - 1 ∧ k < 64 := by
  unfold ones at e
  split at e
  · have := List.find?_some e; have m := List.mem_of_find?_eq_some e
    simp at this m; have := h.2; omega
  · simp at e
theorem isFlag_sound (h : v.Is ρ x) (e : isFlag v = true) : x = 0 ∨ x = 1 := by
  simp [isFlag] at e; have := h.2; omega
theorem isMask_sound (h : v.Is ρ x) (e : isMask v = true) : x = 0 ∨ x = -1 := by
  simp [isMask] at e; have := h.2; omega

theorem packed_or_sound (h : a.Is ρ x) (g : b.Is ρ y) (e : apart a b = true) :
    Bits.or.on x y = (x + y).bmod (2 ^ 64) := by
  unfold apart at e
  extract_lets k at e
  simp only [Bool.and_eq_true, decide_eq_true_eq] at e
  have hk : k ≤ 63 := twos_le _ _
  have parts := Poly.eval_split ρ (· / 2 ^ k) (· % 2 ^ k) (2 ^ k) (fun c => (Int.mul_ediv_add_emod c _).symm) a.p
  rw [e.1.1, h.1] at parts
  have := g.2
  have same : BitVec.ofInt 64 (x.bmod (2 ^ 64)) = BitVec.ofInt 64 x := by
    rw [← BitVec.toInt_ofInt, BitVec.ofInt_toInt]
  have lo : (x.bmod (2 ^ 64)) % 2 ^ k = 0 := by
    rw [low_mod (SameBits.wrap (show k ≤ 64 by omega) x), parts]; simp
  have r := wrap_range 64 x
  have eq := or_apart (k := k) (by omega) lo (y := y) (by omega) (by omega) r.1 (by omega)
  have fixed : (Bits.or.on x y).bmod (2 ^ 64) = Bits.or.on x y := by
    simp only [Bits.on, ← BitVec.toInt_ofInt, BitVec.ofInt_toInt]
  have eq' : Bits.or.on x y = x.bmod (2 ^ 64) + y := by
    simpa only [Bits.on, same] using eq
  calc
    _ = (Bits.or.on x y).bmod (2 ^ 64) := fixed.symm
    _ = _ := by rw [eq']; exact ((SameBits.wrap (Nat.le_refl 64) x).add (.refl 64 y)).bmod

theorem bitwise_sound (o : Bits) (h : a.Is ρ x) (g : b.Is ρ y) : Sound w fns ρ (bitwise o a b) (·.Is ρ (o.on x y)) := by
  have plain : Sound w fns ρ (atom (.bits o a.p b.p)) (·.Is ρ (o.on x y)) := atom_sound _ (by simp) (by simp [Def.eval, h.1, g.1])
  unfold bitwise
  split
  · exact plain
  next hw =>
  simp only [isWord, Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false, Bool.and_eq_true, decide_eq_true_eq] at hw
  have ⟨_, h2, h3⟩ := h; have ⟨_, g2, g3⟩ := g
  cases o with
  | and =>
    dsimp only
    split
    · next k hk =>
      have ⟨e, l⟩ := ones_sound h hk
      exact (low_sound k g).mono fun r hr => hr.of_eq (by rw [e, and_comm', and_ones l])
    · next k hk _ =>
      have ⟨e, l⟩ := ones_sound g hk
      exact (low_sound k h).mono fun r hr => hr.of_eq (by rw [e, and_ones l])
    split
    · next m => exact .bind (mul_sound h g) fun r hr => .pure ((hr.scale (-1)).of_eq (mask_and (isMask_sound h m) (by omega) (by omega)).symm)
    split
    · next m => exact .bind (mul_sound g h) fun r hr => .pure ((hr.scale (-1)).of_eq (by rw [and_comm']; exact (mask_and (isMask_sound g m) (by omega) (by omega)).symm))
    split
    · next f =>
      simp only [Bool.and_eq_true] at f
      exact (mul_sound h g).mono fun r hr => hr.of_eq (flags_on (isFlag_sound h f.1) (isFlag_sound g f.2)).1.symm
    · exact plain
  | or =>
    dsimp only
    split
    · next f =>
      simp only [Bool.and_eq_true] at f
      exact .bind (mul_sound h g) fun r hr => .pure (((h.add g).sub hr).of_eq (flags_on (isFlag_sound h f.1) (isFlag_sound g f.2)).2.1.symm)
    · exact plain
  | xor =>
    dsimp only
    split
    · next f =>
      refine .pure (((Val.Is.const (-1)).sub h).of_eq ?_)
      rw [show y = -1 by omega, xor_ones (by omega) (by omega)]
    split
    · next f =>
      simp only [Bool.and_eq_true] at f
      exact .bind (mul_sound h g) fun r hr => .pure (((h.add g).sub (hr.scale 2)).of_eq (flags_on (isFlag_sound h f.1) (isFlag_sound g f.2)).2.2.symm)
    · exact plain

/-! ### Every table has a meaning -/

theorem Mono.eval_congr {ρ ρ' : Nat → Int} {n : Nat} (h : ∀ i, i < n → ρ i = ρ' i) (m : Mono) (b : m.all (· < n) = true) : m.eval ρ = m.eval ρ' := by
  induction m with
  | nil => rfl
  | cons i m ih => simp at b ih; simp [h i b.1, ih b.2]
theorem Poly.eval_congr {ρ ρ' : Nat → Int} {n : Nat} (h : ∀ i, i < n → ρ i = ρ' i) (p : Poly)
    (b : (p.all fun (m, _) => m.all (· < n)) = true) : p.eval ρ = p.eval ρ' := by
  induction p with
  | nil => rfl
  | cons mc p ih =>
    obtain ⟨m, c⟩ := mc
    rw [List.all_cons, Bool.and_eq_true] at b
    simp [Mono.eval_congr h m b.1, ih b.2]

theorem Def.eval_congr {ρ ρ' : Nat → Int} {n : Nat} (h : ∀ i, i < n → ρ i = ρ' i) (d : Def)
    (b : (d.polys.all fun p => p.all fun (m, _) => m.all (· < n)) = true) : d.eval w fns ρ = d.eval w fns ρ' := by
  have e : ∀ p ∈ d.polys, p.eval ρ = p.eval ρ' := fun p hp => Poly.eval_congr h p (List.all_eq_true.mp b p hp)
  cases d <;> simp only [Def.polys, List.mem_cons, List.not_mem_nil, or_false, forall_eq, forall_eq_or_imp] at e <;> simp only [Def.eval]
  case bits => rw [e.1, e.2]
  case call => rw [List.map_congr_left e]
  case test => rw [List.map_congr_left e]
  all_goals first | rfl | rw [e]

theorem grounded_get {es : List Entry} {first i : Nat} {e : Entry} (h : grounded first es = true) (he : es[i]? = some e) :
    (e.what.polys.all fun p => p.all fun (m, _) => m.all (· < first + i)) = true := by
  induction es generalizing first i with
  | nil => simp at he
  | cons f es ih =>
    rw [grounded, Bool.and_eq_true] at h
    cases i with
    | zero => simp at he; subst he; exact h.1
    | succ i => have := ih h.2 (by simpa using he); rwa [show first + 1 + i = first + (i + 1) by omega] at this

theorem meaning (t : Table) (h : grounded 0 t.entries.toList = true) :
    ∃ ρ : Nat → Int, ∀ (i : Nat) (e : Entry), t.entries[i]? = some e → ρ i = e.what.eval w fns ρ := by
  have : ∀ n, ∃ ρ : Nat → Int, ∀ (i : Nat) (e : Entry), i < n → t.entries[i]? = some e → ρ i = e.what.eval w fns ρ := by
    intro n
    induction n with
    | zero => exact ⟨fun _ => 0, fun i _ h => by omega⟩
    | succ n ih =>
      obtain ⟨ρ, hρ⟩ := ih
      let v := match t.entries[n]? with | some e => e.what.eval w fns ρ | none => 0
      refine ⟨fun i => if i = n then v else ρ i, fun i e hi he => ?_⟩
      have g := grounded_get h (i := i) (e := e) (by simpa using he)
      rw [Nat.zero_add] at g
      rw [← Def.eval_congr (ρ := ρ) (fun j hj => by simp; omega) _ g]
      by_cases c : i = n
      · subst c; simp [v, he]
      · simp only [c, if_false]; exact hρ i e (by omega) he
  obtain ⟨ρ, hρ⟩ := this t.entries.size
  refine ⟨ρ, fun i e he => hρ i e ?_ he⟩
  by_cases c : i < t.entries.size
  · exact c
  · simp [Array.getElem?_eq_none (by omega : t.entries.size ≤ i)] at he

/-! ### What operations compute -/

theorem Op.eval_rename {env env' : Array Int} {g : Nat → Nat} (op : Op) (h : ∀ j, .ref j ∈ op.args → env.getD (g j) 0 = env'.getD j 0) :
    (op.rename g).eval w env = op.eval w env' := by
  have e : ∀ a ∈ op.args, (a.rename g).eval env = a.eval env' := by
    intro a ha; cases a with
    | num c => rfl
    | ref j => exact h j ha
  cases op <;> simp only [Op.args, List.mem_cons, List.not_mem_nil, or_false, forall_eq, forall_eq_or_imp] at e <;> simp only [Op.eval, Op.rename]
  case call n f args => rw [List.map_map, show args.map (Arg.eval env ∘ Arg.rename g) = args.map (Arg.eval env') from List.map_congr_left e]
  case test f args => rw [List.map_map, show args.map (Arg.eval env ∘ Arg.rename g) = args.map (Arg.eval env') from List.map_congr_left e]
  all_goals simp only [e]

theorem Op.eval_congr {env env' : Array Int} (op : Op) (h : ∀ j, .ref j ∈ op.args → env.getD j 0 = env'.getD j 0) : op.eval w env = op.eval w env' := by
  have e : ∀ a ∈ op.args, a.eval env = a.eval env' := by
    intro a ha; cases a with
    | num c => rfl
    | ref j => exact h j ha
  cases op <;> simp only [Op.args, List.mem_cons, List.not_mem_nil, or_false, forall_eq, forall_eq_or_imp] at e <;> simp only [Op.eval]
  case call => rw [List.map_congr_left e]
  case test => rw [List.map_congr_left e]
  all_goals simp only [e]

theorem inOrder_get {ops : List Op} {first i : Nat} {op : Op} (h : inOrder first ops = true) (ho : ops[i]? = some op) :
    ∀ j, .ref j ∈ op.args → j < first + i := by
  induction ops generalizing first i with
  | nil => simp at ho
  | cons o ops ih =>
    rw [inOrder, Bool.and_eq_true] at h
    cases i with
    | zero =>
      simp at ho; subst ho
      intro j hj; have := List.all_eq_true.mp h.1 _ hj; simpa using this
    | succ i => intro j hj; have := ih h.2 (by simpa using ho) j hj; omega

theorem run_append (ops ops' : List Op) (env : Array Int) : run w (ops ++ ops') env = run w ops' (run w ops env) := by simp [run]
theorem run_size (ops : List Op) (env : Array Int) : (run w ops env).size = env.size + ops.length := by
  induction ops generalizing env with
  | nil => rfl
  | cons o ops ih => simp only [run, List.foldl_cons] at ih ⊢; rw [ih]; simp; omega
theorem run_keeps (ops : List Op) (env : Array Int) (i : Nat) (h : i < env.size) : (run w ops env).getD i 0 = env.getD i 0 := by
  induction ops generalizing env with
  | nil => rfl
  | cons o ops ih =>
    simp only [run, List.foldl_cons] at ih ⊢
    rw [ih _ (by simp; omega)]
    simp [Array.getD_eq_getD_getElem?, Array.getElem?_push, show i ≠ env.size by omega]

/-- After the run, every operation has the value of its meaning. -/
theorem run_get {ops : List Op} (h : inOrder 0 ops = true) {i : Nat} {op : Op} (ho : ops[i]? = some op) :
    (run w ops).getD i 0 = op.eval w (run w ops) := by
  have hi : i < ops.length := by
    by_cases c : i < ops.length
    · exact c
    · simp [List.getElem?_eq_none (by omega : ops.length ≤ i)] at ho
  have split : ops = ops.take i ++ op :: ops.drop (i + 1) := by
    have e : ops[i] = op := by rw [List.getElem?_eq_getElem hi] at ho; simpa using ho
    rw [← e, ← List.drop_eq_getElem_cons hi, List.take_append_drop]
  have size : (run w (ops.take i)).size = i := by rw [run_size]; simp; omega
  have whole : run w ops = run w (ops.drop (i + 1)) ((run w (ops.take i)).push (op.eval w (run w (ops.take i)))) := by
    conv => lhs; rw [split, run_append]
    rfl
  have keep : ∀ j, j < i → (run w ops).getD j 0 = (run w (ops.take i)).getD j 0 := by
    intro j hj
    rw [whole, run_keeps _ _ _ (by simp; omega)]
    simp [Array.getD_eq_getD_getElem?, Array.getElem?_push, show j ≠ (run w (ops.take i)).size by omega]
  rw [Op.eval_congr op (env' := run w (ops.take i)) fun j hj => keep j (by simpa using inOrder_get h ho j hj)]
  rw [whole, run_keeps _ _ _ (by simp; omega)]
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_push, if_pos size.symm]; rfl

/-! ### One operation -/

theorem ordered_call (f : String) (args : List Poly) : w.call f ((ordered f args).map (Poly.eval ρ)) = w.call f (args.map (Poly.eval ρ)) := by
  unfold ordered
  split
  · split
    · next h => exact (w.comm f _ _ h.1).symm
    · rfl
  · rfl

theorem step_sound {vals : Array Val} {env : Array Int} (op : Op) (h : ∀ a ∈ op.args, (a.val vals).Is ρ (a.eval env)) :
    Sound w fns ρ (step vals op) (·.Is ρ (op.eval w env)) := by
  have calls : ∀ args : List Arg, (∀ a ∈ args, (a.val vals).Is ρ (a.eval env)) →
      (args.map fun a => (a.val vals).p).map (Poly.eval ρ) = args.map (Arg.eval env) := by
    intro args h; rw [List.map_map]; exact List.map_congr_left fun a ha => (h a ha).1
  cases op <;> simp only [Op.args, List.mem_cons, List.not_mem_nil, or_false, forall_eq, forall_eq_or_imp] at h <;> simp only [step, Op.eval]
  case input => exact atom_sound _ (by simp) rfl
  case add => exact .pure (h.1.add h.2)
  case mul => exact mul_sound h.1 h.2
  case wrap => exact wrap_sound _ h
  case low => exact low_sound _ h
  case shr => exact upper_sound _ h
  case max => exact larger_sound h.1 h.2
  case min => exact smaller_sound h.1 h.2
  case lt => exact (pos_sound (h.2.sub h.1)).mono fun r hr => hr.of_eq (by unfold flag; split <;> split <;> omega)
  case eq => exact equal_sound h.1 h.2
  case ite => exact choose_sound h.1 h.2.1 h.2.2
  case and => exact bitwise_sound _ h.1 h.2
  case or =>
    unfold wordOr
    split
    · next f =>
      refine (wrap_sound 64 (h.1.add h.2)).mono fun v hv => hv.of_eq ?_
      simp only [Bool.or_eq_true] at f
      rcases f with e | e
      · exact (packed_or_sound h.1 h.2 e).symm
      · rw [or_comm', packed_or_sound h.2 h.1 e, Int.add_comm]
    · exact bitwise_sound _ h.1 h.2
  case xor => exact bitwise_sound _ h.1 h.2
  case call n f args => exact atom_sound _ (by simp) (by simp only [Def.eval]; rw [ordered_call, calls args h])
  case test f args => exact atom_sound _ (by simp) (by simp only [Def.eval]; rw [ordered_call, calls args h])

theorem fits_sound {u : Use} {f : Fn} {ops : Array Op} {env : Array Int} (h : u.fits f ops = true) (o : inOrder 1 f.ops = true)
    (he : ∀ i op, ops[i]? = some op → env.getD i 0 = op.eval w env) {last : Nat} (hl : u.nodes.getLast? = some last) :
    env.getD last 0 = f.eval w (env.getD u.leaf 0) := by
  unfold Use.fits at h
  extract_lets at_ at h
  rw [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨len, h⟩ := h
  have each : ∀ (i k : Nat) (op : Op), u.nodes[i]? = some k → f.ops[i]? = some op → ops[k]? = some (op.rename fun i => at_.getD i 0) := by
    intro i k op hk hop
    have m : (k, op) ∈ u.nodes.zip f.ops := List.mem_of_getElem? (i := i) (by rw [List.getElem?_zip_eq_some]; exact ⟨hk, hop⟩)
    simpa using List.all_eq_true.mp h _ m
  have run_is : ∀ n, n ≤ f.ops.length → ∀ i, i ≤ n → (run w (f.ops.take n) #[env.getD u.leaf 0]).getD i 0 = env.getD (at_.getD i 0) 0 := by
    intro n
    induction n with
    | zero => intro _ i hi; obtain rfl : i = 0 := by omega
              simp [run, at_]
    | succ n ih =>
      intro hn i hi
      have hop : f.ops[n]? = some f.ops[n] := List.getElem?_eq_getElem (by omega)
      have hk : u.nodes[n]? = some u.nodes[n] := List.getElem?_eq_getElem (by omega)
      have size : (run w (f.ops.take n) #[env.getD u.leaf 0]).size = n + 1 := by rw [run_size]; simp; omega
      rw [List.take_add_one, hop, run_append]
      simp only [Option.toList_some, run, List.foldl_cons, List.foldl_nil]
      change ((run w (f.ops.take n) #[env.getD u.leaf 0]).push _).getD i 0 = _
      rw [Array.getD_eq_getD_getElem?, Array.getElem?_push, size]
      by_cases c : i = n + 1
      · subst c
        rw [if_pos rfl, Option.getD_some]
        have a1 : at_.getD (n + 1) 0 = u.nodes[n] := by simp [at_, Array.getD_eq_getD_getElem?, hk]
        rw [a1, he _ _ (each n _ _ hk hop)]
        refine (Op.eval_rename _ fun j hj => ?_).symm
        have := inOrder_get o hop j hj
        exact (ih (by omega) j (by omega)).symm
      · rw [if_neg c, ← Array.getD_eq_getD_getElem?]; exact ih (by omega) i (by omega)
  have ne : u.nodes.length ≠ 0 := by intro c; simp [List.length_eq_zero_iff.mp c] at hl
  have final := run_is f.ops.length (Nat.le_refl _) f.ops.length (Nat.le_refl _)
  rw [List.take_length] at final
  have size : (run w f.ops #[env.getD u.leaf 0]).size = f.ops.length + 1 := by rw [run_size]; simp; omega
  have a1 : at_.getD f.ops.length 0 = last := by
    rw [List.getLast?_eq_getElem?] at hl
    simp only [at_, Array.getD_eq_getD_getElem?, List.getElem?_toArray]
    rw [show f.ops.length = (u.nodes.length - 1) + 1 by omega, List.getElem?_cons_succ, hl]; rfl
  rw [a1] at final
  rw [← final, Fn.eval, Array.back?, size, Array.getD_eq_getD_getElem?]; rfl

theorem apply_sound {ops : Array Op} {env : Array Int} {vals : Array Val} (tried : Tried w fns) (o : ∀ f ∈ fns.toList, inOrder 1 f.ops = true)
    (he : ∀ i op, ops[i]? = some op → env.getD i 0 = op.eval w env) (hv : ∀ (i : Nat) (v : Val), vals[i]? = some v → v.Is ρ (env.getD i 0))
    {u : Use} {m : M Val} (h : apply fns ops vals u = some m) : Sound w fns ρ m (·.Is ρ (env.getD vals.size 0)) := by
  unfold apply at h
  split at h
  case h_2 => simp at h
  next f x hf hx =>
  split at h
  case isFalse => simp at h
  next c =>
  simp only [Bool.and_eq_true, decide_eq_true_eq] at c
  have is := hv _ _ hx
  have inside : ∀ g : Fn, g.has x = true → g.lo ≤ env.getD u.leaf 0 ∧ env.getD u.leaf 0 ≤ g.hi := by
    intro g hg; simp [Fn.has] at hg; have := is.2; omega
  have fm : f ∈ fns.toList := List.mem_of_getElem? (i := u.f) (by simpa using hf)
  have value := fits_sound c.1.2 (o f fm) he c.2
  have seen := tried _ f hf _ (inside f c.1.1).1 (inside f c.1.1).2
  rw [value, seen.1]
  split at h
  · next a b hs =>
    cases h
    refine .pure (((is.scale a).add (.const b)).of_eq ?_)
    rw [hs]; rfl
  · next k hs =>
    split at h
    case isFalse => simp at h
    next hk =>
    cases h
    obtain ⟨g, hg, hgx⟩ : ∃ g, fns[k]? = some g ∧ g.has x = true := by
      cases e : fns[k]? with
      | none => simp [e] at hk
      | some g => exact ⟨g, rfl, by simpa [e] using hk⟩
    have d : (Def.fn k x.p).eval w fns ρ = (Same.fn k).eval w fns (env.getD u.leaf 0) := by simp [Def.eval, Same.eval, hg, is.1]
    rw [hs, ← d]
    refine atom_sound' _ fun t dt _ b hb => ?_
    simp only [Table.range, dt.2.1, hg, Option.map_some, Option.some.injEq] at hb
    subst hb
    have := (tried _ g hg _ (inside g hgx).1 (inside g hgx).2).2
    simpa [d, Same.eval, hg] using this

/-! ### The whole program -/

theorem next_ext (p : Program) (ops : List Op) (s : Array Val × Table) : s.2.Ext (ops.foldl p.next s).2 := by
  induction ops generalizing s with
  | nil => exact .refl _
  | cons op ops ih => exact ((p.value s.1 op).keeps s.2).trans (ih _)

theorem values_sound {p : Program} (o : inOrder 0 p.ops.toList = true) (of : ∀ f ∈ p.fns.toList, inOrder 1 f.ops = true) (tried : Tried w p.fns)
    (d : p.values.2.Defs w p.fns ρ) :
    p.values.2.Ranged ρ ∧ ∀ (i : Nat) (v : Val), p.values.1[i]? = some v → v.Is ρ ((run w p.ops.toList).getD i 0) := by
  have he : ∀ i op, p.ops[i]? = some op → (run w p.ops.toList).getD i 0 = op.eval w (run w p.ops.toList) :=
    fun i op h => run_get o (by simpa using h)
  have go : ∀ (rest : List Op) (s : Array Val × Table), p.ops.toList.drop s.1.size = rest → (rest.foldl p.next s).2.Defs w p.fns ρ → s.2.Ranged ρ →
      (∀ (i : Nat) (v : Val), s.1[i]? = some v → v.Is ρ ((run w p.ops.toList).getD i 0)) →
      (rest.foldl p.next s).2.Ranged ρ ∧ ∀ (i : Nat) (v : Val), (rest.foldl p.next s).1[i]? = some v → v.Is ρ ((run w p.ops.toList).getD i 0) := by
    intro rest
    induction rest with
    | nil => intro s _ _ r h; exact ⟨r, h⟩
    | cons op rest ih =>
      intro s hs d r h
      have at_ : p.ops.toList[s.1.size]? = some op := by
        have := congrArg (·[0]?) hs; simpa using this
      have now : Sound w p.fns ρ (p.value s.1 op) (·.Is ρ ((run w p.ops.toList).getD s.1.size 0)) := by
        unfold Program.value
        split
        · next m hm =>
          obtain ⟨u, _, hu⟩ := Option.bind_eq_some_iff.mp hm
          exact apply_sound tried of he h hu
        · rw [he _ op (by simpa using at_)]
          refine step_sound op fun a ha => ?_
          cases a with
          | num c => exact .const c
          | ref j =>
            have hj : j < s.1.size := by have := inOrder_get o at_ j ha; omega
            have hv : s.1[j]? = some s.1[j] := Array.getElem?_eq_getElem hj
            have := h j _ hv
            simpa [Arg.val, Arg.eval, Array.getD_eq_getD_getElem?, hv] using this
      have ⟨r', is⟩ := now s.2 ((next_ext p rest _).defs d) r
      refine ih (p.next s op) ?_ d r' fun i v hi => ?_
      · simp only [Program.next, Array.size_push]
        rw [← List.drop_drop, hs]; rfl
      · simp only [Program.next, Array.getElem?_push] at hi
        split at hi
        · next c => cases hi; rw [c]; exact is
        · exact h i v hi
  exact go _ _ (by simp) d (fun i e h => by simp at h) (fun i v h => by simp at h)

theorem agreeing_ext (vals : Array Val) (t : Table) (n : Nat) (pairs : List Pair) : t.Ext (agreeing vals t n pairs).2 := by
  induction pairs generalizing t n with
  | nil => exact .refl _
  | cons g rest ih =>
    have k := (g.agree vals).keeps t
    unfold agreeing
    split
    · next h => rw [h] at k; exact k.trans (ih _ _)
    · next h => rw [h] at k; exact k

theorem agreeing_sound {vals : Array Val} {env : Array Int} (size : ∀ a : Arg, (a.val vals).Is ρ (a.eval env)) (pairs : List Pair) (t : Table) (n : Nat)
    (d : (agreeing vals t n pairs).2.Defs w fns ρ) (r : t.Ranged ρ) :
    ∀ i g, n + i < (agreeing vals t n pairs).1 → pairs[i]? = some g → (g.a.eval env).bmod (2 ^ g.n) = (g.b.eval env).bmod (2 ^ g.n) := by
  induction pairs generalizing t n with
  | nil => intro i g _ h; simp at h
  | cons g rest ih =>
    intro i g' hi hg
    have one : Sound w fns ρ (g.agree vals) fun b => b = true → (g.a.eval env).bmod (2 ^ g.n) = (g.b.eval env).bmod (2 ^ g.n) := by
      refine .bind (wrap_sound g.n (size g.a)) fun a ha => .bind (wrap_sound g.n (size g.b)) fun b hb => .pure fun e => ?_
      rw [← ha.1, ← hb.1, of_decide_eq_true e]
    unfold agreeing at hi d
    split at hi
    · next t' h =>
      rw [h] at d
      have ⟨r', now⟩ := one t (by rw [h]; exact (agreeing_ext _ _ _ _).defs d) r
      rw [h] at r' now
      cases i with
      | zero => simp at hg; subst hg; exact now rfl
      | succ i => exact ih t' (n + 1) d r' i g' (by omega) (by simpa using hg)
    · dsimp only at hi; omega

/-- **The judge is right.** Take any meaning of the float operations where the order of the operands of `add`, `mul`, `min`,
`max` and `eq` does not matter, and where the functions that were tried behave as seen. Then every pair that the judge
counts as proved has the same lowest `n` bits, whatever the inputs are. -/
theorem Program.proved_sound (p : Program) (pairs : List Pair) (w : World) (tried : Tried w p.fns) (i : Nat) (g : Pair)
    (h : i < p.proved pairs) (hg : pairs[i]? = some g) :
    (g.a.eval (run w p.ops.toList)).bmod (2 ^ g.n) = (g.b.eval (run w p.ops.toList)).bmod (2 ^ g.n) := by
  unfold Program.proved at h
  dsimp only at h
  split at h
  case isFalse => omega
  next c =>
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at c
  obtain ⟨⟨⟨o, of⟩, nb⟩, gr⟩ := c
  obtain ⟨ρ, hρ⟩ := meaning (w := w) (fns := p.fns) _ gr
  have ext := agreeing_ext p.values.1 p.values.2 0 pairs
  have d : (agreeing p.values.1 p.values.2 0 pairs).2.Defs w p.fns ρ :=
    ⟨nb, ext.1.trans (next_ext p p.ops.toList (#[], { fns := p.fns })).1, hρ⟩
  have ⟨r, vals⟩ := values_sound o (List.all_eq_true.mp of) tried (ext.defs d)
  have sizes : p.values.1.size = p.ops.toList.length := by
    have : ∀ (l : List Op) (s : Array Val × Table), (l.foldl p.next s).1.size = s.1.size + l.length := by
      intro l; induction l with
      | nil => intro s; rfl
      | cons op l ih => intro s; rw [List.foldl_cons, ih]; simp [Program.next]; omega
    have := this p.ops.toList (#[], { fns := p.fns }); simpa [Program.values] using this
  refine agreeing_sound (env := run w p.ops.toList) (fun a => ?_) pairs _ 0 d r i g (by omega) hg
  cases a with
  | num c => exact .const c
  | ref j =>
    by_cases hj : j < p.values.1.size
    · have hv := Array.getElem?_eq_getElem hj
      have := vals j _ hv
      simpa [Arg.val, Arg.eval, Array.getD_eq_getD_getElem?, hv] using this
    · have a1 := Array.getElem?_eq_none (Nat.le_of_not_lt hj)
      have a2 : (run w p.ops.toList)[j]? = none := Array.getElem?_eq_none (by rw [run_size]; simp at sizes ⊢; omega)
      simpa [Arg.val, Arg.eval, Array.getD_eq_getD_getElem?, a1, a2] using Val.Is.const 0

/-! ### Other inputs in the same places

Outputs that are computed in the same way, from other inputs, need only one proof (`rows.py`). -/

/-- The same operation, which reads input `σ k` where this one reads input `k`. -/
def Op.reading (σ : Nat → Nat) : Op → Op
  | .input n k => .input n (σ k)
  | op => op

/-- The inputs seen through `σ`. -/
def World.through (w : World) (σ : Nat → Nat) : World := { w with input := w.input ∘ σ }

theorem run_reading (w : World) (σ : Nat → Nat) (ops : List Op) (env : Array Int) :
    run w (ops.map (Op.reading σ)) env = run (w.through σ) ops env := by
  induction ops generalizing env with
  | nil => rfl
  | cons op ops ih =>
    have : (op.reading σ).eval w env = op.eval (w.through σ) env := by cases op <;> rfl
    simpa [run, this] using ih (env.push (op.eval (w.through σ) env))

/-- **One proof for every output of a kind.** What the judge counts as proved also holds with other inputs in the same
places, even if several places then read the same input. -/
theorem Program.proved_elsewhere (p : Program) (pairs : List Pair) (w : World) (σ : Nat → Nat) (tried : Tried (w.through σ) p.fns)
    (i : Nat) (g : Pair) (h : i < p.proved pairs) (hg : pairs[i]? = some g) :
    (g.a.eval (run w (p.ops.toList.map (Op.reading σ)))).bmod (2 ^ g.n) =
      (g.b.eval (run w (p.ops.toList.map (Op.reading σ)))).bmod (2 ^ g.n) := by
  rw [run_reading]; exact p.proved_sound pairs _ tried i g h hg

end WholeProgram
