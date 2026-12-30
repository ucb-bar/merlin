import Std.Data.HashMap

/-! Decide whether two programs compute the same numbers for every input.

`terms.py` records the source program and the binary as one list of operations on integers. This file gives each
operation its meaning (`Op.eval`), writes every value as a polynomial over a table of atoms (`step`), and compares.
Functions of a single number were tried on every number that they can get (`one_variable.py`); `Tried` says what that
showed, and it is the only thing about float arithmetic that is assumed besides the order of operands. -/

namespace WholeProgram

/-! ## What the operations mean -/

/-- What nothing is assumed about: the inputs, and the float operations except that some do not care about order. -/
structure World where
  input : Nat → Int
  call : String → List Int → Int
  comm : ∀ f a b, f ∈ ["add", "mul", "min", "max", "eq"] → call f [a, b] = call f [b, a]

inductive Arg where
  | num (c : Int)
  | ref (k : Nat)
  deriving Inhabited, DecidableEq

inductive Op where
  | input (n k : Nat)
  | add (a b : Arg)
  | mul (a b : Arg)
  | wrap (n : Nat) (a : Arg)
  | low (n : Nat) (a : Arg)
  | shr (n : Nat) (a : Arg)
  | max (a b : Arg)
  | min (a b : Arg)
  | lt (a b : Arg)
  | eq (a b : Arg)
  | ite (c a b : Arg)
  | and (a b : Arg)
  | or (a b : Arg)
  | xor (a b : Arg)
  | call (n : Nat) (f : String) (args : List Arg)
  | test (f : String) (args : List Arg)
  deriving Inhabited, DecidableEq

def flag (p : Prop) [Decidable p] : Int := if p then 1 else 0

inductive Bits where
  | and | or | xor
  deriving DecidableEq, Hashable

def Bits.on (o : Bits) (a b : Int) : Int :=
  let x := BitVec.ofInt 64 a
  let y := BitVec.ofInt 64 b
  (match o with | .and => x &&& y | .or => x ||| y | .xor => x ^^^ y).toInt

def Arg.eval (env : Array Int) : Arg → Int
  | .num c => c
  | .ref k => env.getD k 0

def Op.eval (w : World) (env : Array Int) : Op → Int
  | .input n k => (w.input k).bmod (2 ^ n)
  | .add a b => a.eval env + b.eval env
  | .mul a b => a.eval env * b.eval env
  | .wrap n a => (a.eval env).bmod (2 ^ n)
  | .low n a => a.eval env % 2 ^ n
  | .shr n a => a.eval env / 2 ^ n
  | .max a b => Max.max (a.eval env) (b.eval env)
  | .min a b => Min.min (a.eval env) (b.eval env)
  | .lt a b => flag (a.eval env < b.eval env)
  | .eq a b => flag (a.eval env = b.eval env)
  | .ite c a b => if c.eval env = 0 then b.eval env else a.eval env
  | .and a b => Bits.and.on (a.eval env) (b.eval env)
  | .or a b => Bits.or.on (a.eval env) (b.eval env)
  | .xor a b => Bits.xor.on (a.eval env) (b.eval env)
  | .call n f args => (w.call f (args.map (Arg.eval env))).bmod (2 ^ n)
  | .test f args => flag (w.call f (args.map (Arg.eval env)) ≠ 0)

/-- The number that every operation gives, in order, after the numbers that are already there. -/
def run (w : World) (ops : List Op) (env : Array Int := #[]) : Array Int := ops.foldl (fun env op => env.push (op.eval w env)) env

/-- A function of one number, which its operations call `ref 0`. On all numbers from `lo` to `hi` it was seen to give
the same as `same`, and nothing outside `least` to `most`. -/
inductive Same where
  | line (a b : Int)
  | fn (k : Nat)
  deriving Inhabited

structure Fn where
  ops : List Op
  lo : Int
  hi : Int
  same : Same
  least : Int
  most : Int
  deriving Inhabited

def Fn.eval (w : World) (f : Fn) (x : Int) : Int := (run w f.ops #[x]).back?.getD 0

def Same.eval (w : World) (fns : Array Fn) (x : Int) : Same → Int
  | .line a b => a * x + b
  | .fn k => match fns[k]? with | some g => g.eval w x | none => 0

/-- What trying the functions showed. -/
def Tried (w : World) (fns : Array Fn) : Prop := ∀ (k : Nat) (f : Fn), fns[k]? = some f → ∀ x, f.lo ≤ x → x ≤ f.hi →
  f.eval w x = f.same.eval w fns x ∧ f.least ≤ f.eval w x ∧ f.eval w x ≤ f.most

/-! ## Polynomials over atoms -/

abbrev Mono := List Nat
abbrev Poly := List (Mono × Int)

def Mono.before (a b : Mono) : Bool := a.length < b.length || (a.length == b.length && decide (a < b))

def Poly.const (c : Int) : Poly := if c = 0 then [] else [([], c)]
def Poly.atom (i : Nat) : Poly := [([i], 1)]

def Poly.add : Poly → Poly → Poly
  | [], q => q
  | p, [] => p
  | (m, c) :: p, (n, d) :: q =>
    if m = n then (if c + d = 0 then Poly.add p q else (m, c + d) :: Poly.add p q)
    else if m.before n then (m, c) :: Poly.add p ((n, d) :: q)
    else (n, d) :: Poly.add ((m, c) :: p) q
  termination_by p q => p.length + q.length

def Poly.scale (k : Int) (p : Poly) : Poly := if k = 0 then [] else p.map fun (m, c) => (m, k * c)
/-- The polynomial with other coefficients. -/
def Poly.coefs (f : Int → Int) (p : Poly) : Poly := (List.map (fun (m, c) => (m, f c)) p).filter fun (_, c) => c ≠ 0
def Poly.sub (p q : Poly) : Poly := p.add (q.scale (-1))

/-- Atoms of a product in order. An atom that is 0 or 1 is its own square. -/
def Mono.join (bool : Nat → Bool) : Mono → Mono → Mono
  | [], n => n
  | m, [] => m
  | i :: m, j :: n =>
    if i = j ∧ bool i then i :: Mono.join bool m n
    else if i ≤ j then i :: Mono.join bool m (j :: n)
    else j :: Mono.join bool (i :: m) n
  termination_by m n => m.length + n.length

def Poly.mul (bool : Nat → Bool) (p q : Poly) : Poly :=
  p.foldr (fun (m, c) sum => Poly.add
    (if m.any bool then q.foldr (fun (n, d) s => Poly.add [(Mono.join bool m n, c * d)] s) []
     else q.map fun (n, d) => (Mono.join bool m n, c * d)) sum) []

/-! ## The table of atoms, and values -/

inductive Def where
  | input (n k : Nat)
  | wrap (n : Nat) (p : Poly)
  | low (n : Nat) (p : Poly)
  | shr (n : Nat) (p : Poly)
  | above (p : Poly)
  | pos (p : Poly)
  | zero (p : Poly)
  | bits (o : Bits) (p q : Poly)
  | call (n : Nat) (f : String) (args : List Poly)
  | test (f : String) (args : List Poly)
  | fn (k : Nat) (p : Poly)
  deriving DecidableEq, Hashable

structure Entry where
  what : Def
  lo : Int
  hi : Int
  deriving DecidableEq

structure Table where
  fns : Array Fn := #[]
  entries : Array Entry := #[]
  seen : Std.HashMap Def Nat := {}
  broken : Bool := false  -- an atom was used that is not in the table, which never happens

/-- A value: its polynomial, and bounds that can be better than what the polynomial shows. -/
structure Val where
  p : Poly
  lo : Int
  hi : Int

def Table.bool (t : Table) (i : Nat) : Bool := match t.entries[i]? with
  | some e => 0 ≤ e.lo && e.hi ≤ 1
  | none => false

def times (a b : Int × Int) : Int × Int :=
  let w := a.1 * b.1; let x := a.1 * b.2; let y := a.2 * b.1; let z := a.2 * b.2
  (min (min w x) (min y z), max (max w x) (max y z))

/-- The bounds of a polynomial from those of its atoms. -/
def Table.bounds (t : Table) (p : Poly) : Option (Int × Int) :=
  p.foldr (fun (m, c) sum => do
    let one ← m.foldr (fun i r => do let e ← t.entries[i]?; return times (e.lo, e.hi) (← r)) (some (c, c))
    let (lo, hi) ← sum
    return (one.1 + lo, one.2 + hi)) (some (0, 0))

def half (n : Nat) : Int := 2 ^ (n - 1)

def Table.range (t : Table) : Def → Option (Int × Int)
  | .input n _ | .wrap n _ | .call n _ _ => some (-half n, half n - 1)
  | .low n _ => some (0, 2 ^ n - 1)
  | .shr n p => (t.bounds p).map fun b => (b.1 / 2 ^ n, b.2 / 2 ^ n)
  | .above p => (t.bounds p).map fun b => (0, max 0 b.2)
  | .pos _ | .zero _ | .test _ _ => some (0, 1)
  | .bits .. => some (-half 64, half 64 - 1)
  | .fn k _ => (t.fns[k]?).map fun f => (f.least, f.most)

def Val.const (c : Int) : Val := ⟨Poly.const c, c, c⟩
def Val.add (a b : Val) : Val := ⟨a.p.add b.p, a.lo + b.lo, a.hi + b.hi⟩
def Val.scale (k : Int) (a : Val) : Val := ⟨a.p.scale k, min (a.lo * k) (a.hi * k), max (a.lo * k) (a.hi * k)⟩
def Val.sub (a b : Val) : Val := a.add (b.scale (-1))

/-- `t'` has everything that `t` has. -/
def Table.Ext (t t' : Table) : Prop :=
  t'.fns = t.fns ∧ (t.broken = true → t'.broken = true) ∧ ∀ (i : Nat) (e : Entry), t.entries[i]? = some e → t'.entries[i]? = some e

theorem Table.Ext.refl (t : Table) : t.Ext t := ⟨rfl, id, fun _ _ => id⟩
theorem Table.Ext.trans {a b c : Table} (h : a.Ext b) (g : b.Ext c) : a.Ext c :=
  ⟨g.1.trans h.1, g.2.1 ∘ h.2.1, fun i e he => g.2.2 i e (h.2.2 i e he)⟩

/-- A computation that uses the table and can add to it. -/
structure M (α : Type) where
  run : Table → α × Table
  keeps : ∀ t : Table, t.Ext (run t).2

instance : Monad M where
  pure a := ⟨fun t => (a, t), .refl⟩
  bind m f := ⟨fun t => (f (m.run t).1).run (m.run t).2, fun t => (m.keeps t).trans ((f _).keeps _)⟩

def look {α} (f : Table → α) : M α := ⟨fun t => (f t, t), .refl⟩

def fail {α} (a : α) : M α := ⟨fun t => (a, { t with broken := true }), fun _ => ⟨rfl, fun _ => rfl, fun _ _ => id⟩⟩

theorem Table.push_ext (t : Table) (e : Entry) (s : Std.HashMap Def Nat) : t.Ext { t with entries := t.entries.push e, seen := s } := by
  refine ⟨rfl, id, fun i e he => ?_⟩
  have : i < t.entries.size := by
    rcases Nat.lt_or_ge i t.entries.size with h | h
    · exact h
    · simp [Array.getElem?_eq_none h] at he
  simp only [Array.getElem?_push]; rw [if_neg (by omega)]; exact he

def push (e : Entry) : M Nat :=
  ⟨fun t => (t.entries.size, { t with entries := t.entries.push e, seen := t.seen.insert e.what t.entries.size }), fun t => t.push_ext e _⟩

/-- The atom for a definition, which is made if the table does not have it. -/
def atom (d : Def) : M Val := do
  match ← look (·.range d) with
  | none => fail (.const 0)
  | some (lo, hi) =>
    match ← look fun t => t.seen[d]?.map fun i => (i, t.entries[i]?) with
    | some (i, e) => if e = some ⟨d, lo, hi⟩ then return ⟨Poly.atom i, lo, hi⟩ else fail (.const 0)
    | none => return ⟨Poly.atom (← push ⟨d, lo, hi⟩), lo, hi⟩

def what (i : Nat) : M (Option Def) := look fun t => (t.entries[i]?).map (·.what)

/-- The value of a polynomial, with the bounds that its atoms give. -/
def val (p : Poly) : M Val := do
  match ← look (·.bounds p) with
  | some (lo, hi) => return ⟨p, lo, hi⟩
  | none => fail (.const 0)

/-! ## The rules -/

def mul (a b : Val) : M Val := do
  let r := times (a.lo, a.hi) (b.lo, b.hi)
  return ⟨← look fun t => a.p.mul t.bool b.p, r.1, r.2⟩

/-- The same coefficients modulo `2 ^ n`, as small signed numbers. -/
def Poly.reduce (n : Nat) (p : Poly) : Poly := p.coefs (·.bmod (2 ^ n))

/-- How many times 2 divides every coefficient, up to `most`. -/
def Poly.twos : Nat → Poly → Nat
  | 0, _ => 0
  | k + 1, p => if p.all fun (_, c) => c % 2 ^ (k + 1) = 0 then k + 1 else Poly.twos k p

/-- The first coefficient that is not of the constant. -/
def lead (p : Poly) : Int := ((p.find? fun (m, _) => m ≠ []).map (·.2)).getD 1

/-- 1 when the value is positive. The first coefficient of what is tested is positive. -/
def pos (v : Val) : M Val :=
  if 0 < v.lo then return .const 1 else if v.hi ≤ 0 then return .const 0 else if 0 ≤ v.lo ∧ v.hi ≤ 1 then return v else
  if 0 < lead v.p then atom (.pos v.p) else return (Val.const 1).sub (← atom (.pos ((Poly.const 1).sub v.p)))

def neg (v : Val) : M Val := pos (v.scale (-1))

/-- The value, or 0 when it is negative. -/
def above (v : Val) : M Val :=
  if 0 ≤ v.lo then return v else if v.hi ≤ 0 then return .const 0 else
  if 0 < lead v.p then atom (.above v.p) else return v.add (← atom (.above (v.p.scale (-1))))

/-- The rest of a shift by `n` when nothing can be taken out. -/
def shift (n : Nat) (v : Val) : M Val :=
  if v.lo / 2 ^ n = v.hi / 2 ^ n then return .const (v.lo / 2 ^ n) else
  if -2 ^ n ≤ v.lo ∧ v.hi < 2 ^ n then return (← neg v).scale (-1) else atom (.shr n v.p)

def shr (n : Nat) (v : Val) : M Val := do
  let r ← shift n (← val (v.p.coefs (· % 2 ^ n)))
  return ⟨(v.p.coefs (· / 2 ^ n)).add r.p, v.lo / 2 ^ n, v.hi / 2 ^ n⟩

/-- Replace each atom by a polynomial, one atom after the other. -/
def replaceMono (f : Nat → M Poly) (c : Int) : Mono → M Poly
  | [] => return Poly.const c
  | i :: m => do
    let q ← f i
    let r ← replaceMono f c m
    look fun t => q.mul t.bool r

def replace (f : Nat → M Poly) : Poly → M Poly
  | [] => return []
  | (m, c) :: p => return (← replaceMono f c m).add (← replace f p)

/-- What is cut to `n` bits or more. That changes none of the lowest `n` bits. -/
def uncut (n i : Nat) : M Poly := do
  match ← what i with
  | some (.wrap m q) | some (.low m q) => return if n ≤ m then q else Poly.atom i
  | _ => return Poly.atom i

/-- Something simpler with the same lowest `n` bits as atom `i`. -/
def inside (n i : Nat) : M Poly := do
  match ← what i with
  | some (.shr k q) =>
    let r ← replace (uncut (n + k)) q
    if r = q then return Poly.atom i else return (← shr k (← val (r.reduce (n + k)))).p
  | _ => uncut n i

def Table.loose (t : Table) (n : Nat) (p : Poly) : Bool := p.any fun (m, _) => m.any fun i => match t.entries[i]? with
  | some ⟨.wrap m _, _, _⟩ | some ⟨.low m _, _, _⟩ => n ≤ m
  | some ⟨.shr .., _, _⟩ => true
  | _ => false

def strip (n : Nat) (p : Poly) : M Poly := do
  if ← look (·.loose n p) then replace (inside n) p else return p

def wrap (n : Nat) (v : Val) : M Val :=
  if n = 0 then return .const 0 else if -half n ≤ v.lo ∧ v.hi < half n then return v else do
  let q := (← strip n (← strip n v.p)).reduce n
  let k := q.twos (n - 1)
  if q.coefs (· % 2 ^ k) ≠ [] then fail (.const 0) else
  let r ← val (q.coefs (· / 2 ^ k))
  if -half (n - k) ≤ r.lo ∧ r.hi < half (n - k) then return r.scale (2 ^ k)
  else return (← atom (.wrap (n - k) r.p)).scale (2 ^ k)

/-- A shift, which takes the upper bits of a number that was wrapped. -/
def upper (k : Nat) (v : Val) : M Val := do
  match v.p with
  | [([i], 1)] => match ← what i with
    | some (.wrap m q) => if k < m then wrap (m - k) (← shr k (← val q)) else shr k v
    | _ => shr k v
  | _ => shr k v

def low (n : Nat) (v : Val) : M Val :=
  if 0 ≤ v.lo ∧ v.hi < 2 ^ n then return v else
  if -2 ^ n ≤ v.lo ∧ v.hi < 2 ^ n ∧ (v.lo < -half n ∨ half n ≤ v.hi ∨ v.hi ≤ 0 ∧ -1 ≤ v.lo) then
    return ⟨(v.add ((← neg v).scale (2 ^ n))).p, 0, 2 ^ n - 1⟩
  else do
    let r ← wrap n v
    if 0 ≤ r.lo then return r else atom (.low n r.p)

def larger (a b : Val) : M Val :=
  if b.hi ≤ a.lo then return a else if a.hi ≤ b.lo then return b else
  return ⟨(b.add (← above (a.sub b))).p, max a.lo b.lo, max a.hi b.hi⟩

def smaller (a b : Val) : M Val := return (← larger (a.scale (-1)) (b.scale (-1))).scale (-1)

def equal (a b : Val) : M Val :=
  let d := a.sub b
  if 0 < d.lo ∨ d.hi < 0 then return .const 0 else
  if d.p = [] then return .const 1 else
  if 0 ≤ d.lo ∧ d.hi ≤ 1 then return (Val.const 1).sub d else
  if -1 ≤ d.lo ∧ d.hi ≤ 0 then return (Val.const 1).add d else
  atom (.zero (if 0 < lead d.p then d.p else d.p.scale (-1)))

/-- `d` such that the value is 1 when `0 < d` and 0 otherwise. -/
def tested (c : Val) : M (Option Poly) := do
  match c.p with
  | [([i], 1)] => match ← what i with
    | some (.pos d) => return some d
    | _ => return none
  | [([], 1), ([i], -1)] => match ← what i with
    | some (.pos d) => return some ((Poly.const 1).sub d)
    | _ => return none
  | _ => return none

/-- One of two values, by a flag. A test of which one is larger gives a maximum or a minimum. -/
def pick (c a b : Val) : M Val :=
  if a.p = b.p then return a else do
  let d := a.p.sub b.p
  let hit (e : Poly) (x : Poly) : Bool := e = x || e = x.sub (Poly.const 1)
  let test ← tested c
  if test.any (hit d) then larger a b else
  if test.any (hit (d.scale (-1))) then smaller a b else
  return ⟨((← mul c (a.sub b)).add b).p, min a.lo b.lo, max a.hi b.hi⟩

def choose (c a b : Val) : M Val :=
  if 0 < c.lo ∨ c.hi < 0 then return a else if c.lo = 0 ∧ c.hi = 0 then return b else
  if 0 ≤ c.lo ∧ c.hi ≤ 1 then pick c a b else do pick (← equal c (.const 0)) b a

def isFlag (v : Val) : Bool := 0 ≤ v.lo && v.hi ≤ 1
def isMask (v : Val) : Bool := -1 ≤ v.lo && v.hi ≤ 0
def isWord (v : Val) : Bool := -half 64 ≤ v.lo && v.hi < half 64
/-- `k` when the value is always `2 ^ k - 1`. -/
def ones (v : Val) : Option Nat := if v.lo = v.hi then (List.range 64).find? fun k => v.lo = 2 ^ k - 1 else none
/-- Whether every value of `a` is a multiple of a power of two that is more than every value of `b`. -/
def apart (a b : Val) : Bool :=
  let k := a.p.twos 63
  a.p.coefs (· % 2 ^ k) = [] && 0 ≤ b.lo && b.hi < 2 ^ k

/-- Operations on the bits of 64-bit numbers, where arithmetic gives the same. -/
def bitwise (o : Bits) (a b : Val) : M Val := do
  if !isWord a || !isWord b then atom (.bits o a.p b.p) else
  match o with
  | .and =>
    match ones a, ones b with
    | some k, _ => low k b
    | _, some k => low k a
    | none, none =>
      if isMask a then return (← mul a b).scale (-1) else
      if isMask b then return (← mul b a).scale (-1) else
      if isFlag a && isFlag b then mul a b else atom (.bits o a.p b.p)
  | .or =>
    if isFlag a && isFlag b then return (a.add b).sub (← mul a b) else atom (.bits o a.p b.p)
  | .xor =>
    if b.lo = -1 ∧ b.hi = -1 then return (Val.const (-1)).sub a else
    if isFlag a && isFlag b then return (a.add b).sub ((← mul a b).scale 2) else atom (.bits o a.p b.p)

/-- Packing the high lanes can set the sign bit. Keep the fields visible to
    later shifts by wrapping the disjoint sum only after combining them. -/
def wordOr (a b : Val) : M Val :=
  if apart a b || apart b a then wrap 64 (a.add b) else bitwise .or a b

def ordered (f : String) (args : List Poly) : List Poly := match args with
  | [a, b] => if f ∈ ["add", "mul", "min", "max", "eq"] ∧ hash b < hash a then [b, a] else [a, b]
  | _ => args

/-! ## The check -/

def Arg.val (vals : Array Val) : Arg → Val
  | .num c => .const c
  | .ref k => vals.getD k (.const 0)

def step (vals : Array Val) : Op → M Val
  | .input n k => atom (.input n k)
  | .add a b => return (a.val vals).add (b.val vals)
  | .mul a b => mul (a.val vals) (b.val vals)
  | .wrap n a => wrap n (a.val vals)
  | .low n a => low n (a.val vals)
  | .shr n a => upper n (a.val vals)
  | .max a b => larger (a.val vals) (b.val vals)
  | .min a b => smaller (a.val vals) (b.val vals)
  | .lt a b => pos ((b.val vals).sub (a.val vals))
  | .eq a b => equal (a.val vals) (b.val vals)
  | .ite c a b => choose (c.val vals) (a.val vals) (b.val vals)
  | .and a b => bitwise .and (a.val vals) (b.val vals)
  | .or a b => wordOr (a.val vals) (b.val vals)
  | .xor a b => bitwise .xor (a.val vals) (b.val vals)
  | .call n f args => atom (.call n f (ordered f (args.map fun a => (a.val vals).p)))
  | .test f args => atom (.test f (ordered f (args.map fun a => (a.val vals).p)))

/-- Operation `k` is function `f` of value `leaf`: `nodes` says which operations are those of the function. -/
structure Use where
  f : Nat
  leaf : Nat
  nodes : List Nat
  deriving Inhabited

def Arg.rename (g : Nat → Nat) : Arg → Arg
  | .num c => .num c
  | .ref k => .ref (g k)

def Op.rename (g : Nat → Nat) : Op → Op
  | .input n k => .input n k
  | .add a b => .add (a.rename g) (b.rename g)
  | .mul a b => .mul (a.rename g) (b.rename g)
  | .wrap n a => .wrap n (a.rename g)
  | .low n a => .low n (a.rename g)
  | .shr n a => .shr n (a.rename g)
  | .max a b => .max (a.rename g) (b.rename g)
  | .min a b => .min (a.rename g) (b.rename g)
  | .lt a b => .lt (a.rename g) (b.rename g)
  | .eq a b => .eq (a.rename g) (b.rename g)
  | .ite c a b => .ite (c.rename g) (a.rename g) (b.rename g)
  | .and a b => .and (a.rename g) (b.rename g)
  | .or a b => .or (a.rename g) (b.rename g)
  | .xor a b => .xor (a.rename g) (b.rename g)
  | .call n f args => .call n f (args.map (Arg.rename g))
  | .test f args => .test f (args.map (Arg.rename g))

/-- Whether the operations at `nodes` are those of the function, where its operation `i` is at `(leaf :: nodes)[i]`. -/
def Use.fits (u : Use) (f : Fn) (ops : Array Op) : Bool :=
  let at_ := (u.leaf :: u.nodes).toArray
  u.nodes.length = f.ops.length && (u.nodes.zip f.ops).all fun (k, op) => ops[k]? = some (op.rename fun i => at_.getD i 0)

/-- The value of a function whose argument is in the range where it was tried. -/
def Fn.has (f : Fn) (x : Val) : Bool := f.lo ≤ x.lo && x.hi ≤ f.hi

/-- The value of an operation that is a function which was tried on all that its argument can be. -/
def apply (fns : Array Fn) (ops : Array Op) (vals : Array Val) (u : Use) : Option (M Val) :=
  match fns[u.f]?, vals[u.leaf]? with
  | some f, some x =>
    if f.has x && u.fits f ops && u.nodes.getLast? = some vals.size then match f.same with
      | .line a b => some (return (x.scale a).add (.const b))
      | .fn k => if fns[k]?.any (·.has x) then some (atom (.fn k x.p)) else none
    else none
  | _, _ => none

structure Program where
  fns : Array Fn := #[]
  ops : Array Op := #[]
  uses : Array (Option Use) := #[]
  deriving Inhabited

def Op.args : Op → List Arg
  | .input _ _ => []
  | .wrap _ a | .low _ a | .shr _ a => [a]
  | .add a b | .mul a b | .max a b | .min a b | .lt a b | .eq a b | .and a b | .or a b | .xor a b => [a, b]
  | .ite c a b => [c, a, b]
  | .call _ _ args | .test _ args => args

/-- Whether every operation only uses numbers that come before it. -/
def inOrder (first : Nat) : List Op → Bool
  | [] => true
  | op :: ops => (op.args.all fun | .ref k => decide (k < first) | .num _ => true) && inOrder (first + 1) ops

def Program.value (p : Program) (vals : Array Val) (op : Op) : M Val :=
  match (p.uses[vals.size]?).join.bind (apply p.fns p.ops vals) with
  | some m => m
  | none => step vals op

/-- One operation after the other. This is a loop, because a program can have a million of them. -/
def Program.next (p : Program) (s : Array Val × Table) (op : Op) : Array Val × Table :=
  let (v, t) := (p.value s.1 op).run s.2
  (s.1.push v, t)

def Program.values (p : Program) : Array Val × Table := p.ops.toList.foldl p.next (#[], { fns := p.fns })

/-- Two values that must have the same lowest `n` bits. -/
structure Pair where
  n : Nat
  a : Arg
  b : Arg
  deriving Inhabited

def Pair.agree (vals : Array Val) (g : Pair) : M Bool := do
  return (← wrap g.n (g.a.val vals)).p = (← wrap g.n (g.b.val vals)).p

/-- How many pairs, from the first on, are proved to agree. -/
def agreeing (vals : Array Val) (t : Table) (count : Nat := 0) : List Pair → Nat × Table
  | [] => (count, t)
  | g :: rest => match (g.agree vals).run t with
    | (true, t) => agreeing vals t (count + 1) rest
    | (false, t) => (count, t)

def Def.polys : Def → List Poly
  | .input _ _ => []
  | .wrap _ p | .low _ p | .shr _ p | .above p | .pos p | .zero p | .fn _ p => [p]
  | .bits _ p q => [p, q]
  | .call _ _ ps | .test _ ps => ps

/-- Whether every atom is defined by atoms that come before it. -/
def grounded (first : Nat) : List Entry → Bool
  | [] => true
  | e :: es => (e.what.polys.all fun p => p.all fun (m, _) => m.all (· < first)) && grounded (first + 1) es

/-- The judge: how many pairs are proved to agree on every input. None, if the program is not well formed. -/
def Program.proved (p : Program) (pairs : List Pair) : Nat :=
  let (vals, t) := p.values
  let (count, t) := agreeing vals t 0 pairs
  if inOrder 0 p.ops.toList && p.fns.toList.all (fun f => inOrder 1 f.ops) && !t.broken && grounded 0 t.entries.toList then count else 0

end WholeProgram
