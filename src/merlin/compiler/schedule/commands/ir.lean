/-!
The kernel IR `mk` (`merlin.compiler.schedule.commands.ir`): index expressions, calls, counted
loops and kernels, with the target-free structure check and the printability rules of
`CommandSchedule.text`. Field names and failure cases follow the Python; floats are kept as their
`float.hex()` text.
-/
namespace Merlin.KernelIR

/-- `Const`, `Var`, `Sum`, `Scaled`, `Select`. -/
inductive Expr where
  | const (value : Int)
  | var (name : String)
  | sum (terms : List Expr)
  | scaled (expr : Expr) (factor : Int)
  | select (var : String) (equals : Int) (thenExpr other : Expr)
deriving Repr, Inhabited

mutual
def Expr.decEq : (a b : Expr) → Decidable (a = b)
  | .const x, .const y => if h : x = y then isTrue (h ▸ rfl) else isFalse (fun e => by injection e; contradiction)
  | .var x, .var y => if h : x = y then isTrue (h ▸ rfl) else isFalse (fun e => by injection e; contradiction)
  | .sum xs, .sum ys =>
    match Expr.decEqList xs ys with
    | isTrue h => isTrue (h ▸ rfl)
    | isFalse h => isFalse (fun e => by injection e; contradiction)
  | .scaled e f, .scaled e' f' =>
    match Expr.decEq e e' with
    | isTrue h => if hf : f = f' then isTrue (h ▸ hf ▸ rfl) else isFalse (fun e => by injection e; contradiction)
    | isFalse h => isFalse (fun e => by injection e; contradiction)
  | .select v q t o, .select v' q' t' o' =>
    match Expr.decEq t t', Expr.decEq o o' with
    | isTrue ht, isTrue ho =>
      if hv : v = v' ∧ q = q' then isTrue (by obtain ⟨rfl, rfl⟩ := hv; subst ht; subst ho; rfl)
      else isFalse (fun e => by injection e; exact hv ⟨by assumption, by assumption⟩)
    | isFalse _, _ => isFalse (fun e => by injection e; contradiction)
    | _, isFalse _ => isFalse (fun e => by injection e; contradiction)
  | .const _, .var _ | .const _, .sum _ | .const _, .scaled .. | .const _, .select .. => isFalse (fun e => by cases e)
  | .var _, .const _ | .var _, .sum _ | .var _, .scaled .. | .var _, .select .. => isFalse (fun e => by cases e)
  | .sum _, .const _ | .sum _, .var _ | .sum _, .scaled .. | .sum _, .select .. => isFalse (fun e => by cases e)
  | .scaled .., .const _ | .scaled .., .var _ | .scaled .., .sum _ | .scaled .., .select .. =>
    isFalse (fun e => by cases e)
  | .select .., .const _ | .select .., .var _ | .select .., .sum _ | .select .., .scaled .. =>
    isFalse (fun e => by cases e)
def Expr.decEqList : (a b : List Expr) → Decidable (a = b)
  | [], [] => isTrue rfl
  | x :: xs, y :: ys =>
    match Expr.decEq x y, Expr.decEqList xs ys with
    | isTrue h, isTrue t => isTrue (h ▸ t ▸ rfl)
    | isFalse _, _ => isFalse (fun e => by injection e; contradiction)
    | _, isFalse _ => isFalse (fun e => by injection e; contradiction)
  | [], _ :: _ => isFalse (fun e => by cases e)
  | _ :: _, [] => isFalse (fun e => by cases e)
end

instance : DecidableEq Expr := Expr.decEq

/-- A loop environment; the first binding of a name is the live one. -/
abbrev Env := List (String × Int)

def Env.get? : Env → String → Option Int
  | [], _ => none
  | (k, v) :: rest, n => if k = n then some v else Env.get? rest n

mutual
/-- `evaluate`; `none` is `ExprError` (an unbound variable). -/
def Expr.eval (env : Env) : Expr → Option Int
  | .const v => some v
  | .var n => env.get? n
  | .sum ts => Expr.evalSum env ts
  | .scaled e f => (e.eval env).map (· * f)
  | .select v q t o =>
    match env.get? v with
    | none => none
    | some x => if x = q then t.eval env else o.eval env
def Expr.evalSum (env : Env) : List Expr → Option Int
  | [] => some 0
  | t :: ts => match t.eval env, Expr.evalSum env ts with
    | some a, some b => some (a + b)
    | _, _ => none
end

mutual
/-- `free_vars`, as a list. -/
def Expr.vars : Expr → List String
  | .const _ => []
  | .var n => [n]
  | .sum ts => Expr.varsList ts
  | .scaled e _ => e.vars
  | .select v _ t o => v :: (t.vars ++ o.vars)
def Expr.varsList : List Expr → List String
  | [] => []
  | t :: ts => t.vars ++ Expr.varsList ts
end

/-- An operand value: an index expression, a pointer into a tensor argument, `NULL`, or a float. -/
inductive Value where
  | expr (e : Expr)
  | ptr (tensor : String) (offset : Expr)
  | null
  | float (hex : String)
deriving DecidableEq, Repr, Inhabited

structure Stage where
  memory : String
  row : Int
  rows : Int
  bank : Option Int := none
  writes : Bool := false
  depth : Int := 1
deriving DecidableEq, Repr, Inhabited

structure Call where
  instr : String
  args : List (String × Value) := []
  unit : Option String := none
  produces : Option String := none
  awaits : List String := []
  stages : List Stage := []
  sets : List (String × Value) := []
  assumes : List (String × Value) := []
deriving DecidableEq, Repr, Inhabited

/-- Python truthiness of `produces`: `None` and `""` produce no token. -/
def Call.producesToken (c : Call) : Option String :=
  match c.produces with
  | some t => if t = "" then none else some t
  | none => none

inductive Stmt where
  | call (c : Call)
  | loop (var : String) (extent : Int) (body : List Stmt)
      (iterArgs : List (String × String)) (yields results : List String)
deriving Repr, Inhabited

structure TensorArg where
  name : String
  shape : List Int
  dtype : String
  access : String
deriving DecidableEq, Repr, Inhabited

structure Kernel where
  name : String
  args : List TensorArg
  body : List Stmt
  attrs : List (String × String) := []
deriving Repr, Inhabited

/-! ### `check_structure` -/

def dtypes : List String := ["i8", "i16", "i32", "f32", "f64"]
def accesses : List String := ["read", "write", "readwrite"]

def TensorArg.ok (t : TensorArg) : Bool :=
  t.dtype ∈ dtypes && t.access ∈ accesses && !t.shape.isEmpty && t.shape.all (1 ≤ ·)

def argsOk (args : List TensorArg) : Bool :=
  let names := args.map (·.name)
  names.eraseDups.length == names.length && args.all TensorArg.ok

/-- Operands: pointers name a tensor argument and every index variable is bound. -/
def Call.operandsOk (names bound : List String) (c : Call) : Bool :=
  c.args.all (fun (_, v) => match v with
    | .ptr t e => t ∈ names && e.vars.all (· ∈ bound)
    | .expr e => e.vars.all (· ∈ bound)
    | _ => true) &&
  (c.sets ++ c.assumes).all (fun (_, v) => match v with
    | .expr e => e.vars.all (· ∈ bound)
    | _ => true)

mutual
def Stmt.ok (names bound : List String) : Stmt → Bool
  | .call c => c.operandsOk names bound
  | .loop v n body _ _ _ => !(v ∈ bound || v ∈ names) && 1 ≤ n && Stmt.okList names (bound ++ [v]) body
def Stmt.okList (names bound : List String) : List Stmt → Bool
  | [] => true
  | s :: rest => s.ok names bound && Stmt.okList names bound rest
end

mutual
/-- Completion tokens of a body without carried events: awaited after produced, produced once. -/
def Stmt.tokens (produced : List String) : Stmt → Bool × List String
  | .call c =>
    let fresh := match c.producesToken with
      | some t => !(t ∈ produced)
      | none => true
    (c.awaits.all (· ∈ produced) && fresh,
     match c.producesToken with
     | some t => produced ++ [t]
     | none => produced)
  | .loop _ _ body _ _ _ => Stmt.tokensList produced body
def Stmt.tokensList (produced : List String) : List Stmt → Bool × List String
  | [] => (true, produced)
  | s :: rest =>
    let (a, p) := s.tokens produced
    let (b, q) := Stmt.tokensList p rest
    (a && b, q)
end

mutual
def Stmt.carried : Stmt → Bool
  | .call _ => false
  | .loop _ _ body iterArgs yields results =>
    !iterArgs.isEmpty || !yields.isEmpty || !results.isEmpty || Stmt.carriedList body
def Stmt.carriedList : List Stmt → Bool
  | [] => false
  | s :: rest => s.carried || Stmt.carriedList rest
end

/-- `check_structure(kernel) == []`, for kernels without carried completion events (whose
lexical event rules are not modelled). -/
def Kernel.structureOk (k : Kernel) : Bool :=
  argsOk k.args && Stmt.okList (k.args.map (·.name)) [] k.body && (Stmt.tokensList [] k.body).1

/-! ### `CommandSchedule.text` failures -/

/-- `repr` of a string without quotes, backslashes or unprintable characters. -/
def pyRepr (s : String) : String := "'" ++ s ++ "'"

/-- The `CommandScheduleError` that `CommandSchedule.text` (and so `digest`) raises, if any. -/
def Kernel.textError (k : Kernel) : Option String :=
  k.attrs.findSome? fun (key, value) =>
    if (key.splitOn ", ").length > 1 then
      some s!"kernel {pyRepr k.name} attribute key {pyRepr key} contains {pyRepr ", "}, which separates attributes in the printed form, so the kernel would not read back"
    else if key.any (· = '=') then
      some s!"kernel {pyRepr k.name} attribute key {pyRepr key} contains {pyRepr "="}, which separates attributes in the printed form, so the kernel would not read back"
    else if (value.splitOn ", ").length > 1 then
      some s!"kernel {pyRepr k.name} attribute {pyRepr key} has value {pyRepr value} containing {pyRepr ", "}, which separates attributes in the printed form, so the kernel would not read back. Spell the value without it."
    else none

/-! ### Dynamic instances (`instances`) -/

mutual
def Stmt.instances (env : Env) : Stmt → List (Call × Env)
  | .call c => [(c, env)]
  | .loop v n body _ _ _ => (List.range n.toNat).flatMap fun (i : Nat) => Stmt.instancesList ((v, (i : Int)) :: env) body
def Stmt.instancesList (env : Env) : List Stmt → List (Call × Env)
  | [] => []
  | s :: rest => s.instances env ++ Stmt.instancesList env rest
end

/-- Every dynamic instance of every call, in program order, with its loop environment. -/
def Kernel.instances (k : Kernel) : List (Call × Env) := Stmt.instancesList [] k.body

/-! ### Calls in program order -/

mutual
/-- Every call of a statement, nested loops included, in program order. -/
def Stmt.calls : Stmt → List Call
  | .call c => [c]
  | .loop _ _ body _ _ _ => Stmt.callsList body
def Stmt.callsList : List Stmt → List Call
  | [] => []
  | s :: rest => s.calls ++ Stmt.callsList rest
end

end Merlin.KernelIR
