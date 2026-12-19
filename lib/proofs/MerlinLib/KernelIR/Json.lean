import Lean.Data.Json
import MerlinLib.KernelIR.Semantics

/-!
The JSON form that `lib/proofs/py/export.py` writes for kernels and configuration effects.

  expr   {"const": i} | {"var": s} | {"sum": [expr]} | {"scaled": [expr, i]}
         | {"select": {"var": s, "equals": i, "then": expr, "other": expr}}
  value  {"expr": expr} | {"ptr": {"tensor": s, "offset": expr}} | {"null": true} | {"float": hex}
  call   {"instr", "args": [[s, value]], "unit", "produces", "awaits", "stages", "sets", "assumes"}
  stmt   {"call": call} | {"loop": {"var", "extent", "body", "iter_args", "yields", "results"}}
  kernel {"name", "args": [{"name", "shape", "dtype", "access"}], "body": [stmt], "attrs": [[s, s]]}
  effect null | {"reads": [[s, i]], "writes": [[s, i]], "clobbers": [s], "ordered", "pure_write"}
-/
namespace Merlin.KernelIR
open Lean (Json)

abbrev Decode := Except String

def field (j : Json) (k : String) : Decode Json := j.getObjVal? k

def str (j : Json) : Decode String := j.getStr?
def int (j : Json) : Decode Int := j.getInt?
def bool (j : Json) : Decode Bool := j.getBool?
def arr (j : Json) : Decode (List Json) := return (← j.getArr?).toList

def optStr (j : Json) : Decode (Option String) := if j.isNull then pure none else some <$> str j
def optInt (j : Json) : Decode (Option Int) := if j.isNull then pure none else some <$> int j

def pair {α β : Type} (a : Json → Decode α) (b : Json → Decode β) (j : Json) : Decode (α × β) := do
  match ← arr j with
  | [x, y] => return (← a x, ← b y)
  | _ => throw "expected a pair"

def list {α : Type} (f : Json → Decode α) (j : Json) : Decode (List α) := do (← arr j).mapM f

partial def decodeExpr (j : Json) : Decode Expr := do
  if let .ok v := field j "const" then return .const (← int v)
  if let .ok v := field j "var" then return .var (← str v)
  if let .ok v := field j "sum" then return .sum (← list decodeExpr v)
  if let .ok v := field j "scaled" then
    let (e, f) ← pair decodeExpr int v
    return .scaled e f
  if let .ok v := field j "select" then
    return .select (← str (← field v "var")) (← int (← field v "equals"))
      (← decodeExpr (← field v "then")) (← decodeExpr (← field v "other"))
  throw s!"not an expression: {j.compress}"

def decodeValue (j : Json) : Decode Value := do
  if let .ok v := field j "expr" then return .expr (← decodeExpr v)
  if let .ok v := field j "ptr" then return .ptr (← str (← field v "tensor")) (← decodeExpr (← field v "offset"))
  if let .ok _ := field j "null" then return .null
  if let .ok v := field j "float" then return .float (← str v)
  throw s!"not an operand value: {j.compress}"

def decodeStage (j : Json) : Decode Stage :=
  return { memory := ← str (← field j "memory"), row := ← int (← field j "row"), rows := ← int (← field j "rows"),
           bank := ← optInt (← field j "bank"), writes := ← bool (← field j "writes"),
           depth := ← int (← field j "depth") }

def decodeCall (j : Json) : Decode Call :=
  return { instr := ← str (← field j "instr"), args := ← list (pair str decodeValue) (← field j "args"),
           unit := ← optStr (← field j "unit"), produces := ← optStr (← field j "produces"),
           awaits := ← list str (← field j "awaits"), stages := ← list decodeStage (← field j "stages"),
           sets := ← list (pair str decodeValue) (← field j "sets"),
           assumes := ← list (pair str decodeValue) (← field j "assumes") }

partial def decodeStmt (j : Json) : Decode Stmt := do
  if let .ok c := field j "call" then return .call (← decodeCall c)
  let l ← field j "loop"
  return .loop (← str (← field l "var")) (← int (← field l "extent")) (← list decodeStmt (← field l "body"))
    (← list (pair str str) (← field l "iter_args")) (← list str (← field l "yields")) (← list str (← field l "results"))

def decodeTensor (j : Json) : Decode TensorArg :=
  return { name := ← str (← field j "name"), shape := ← list int (← field j "shape"),
           dtype := ← str (← field j "dtype"), access := ← str (← field j "access") }

def decodeKernel (j : Json) : Decode Kernel :=
  return { name := ← str (← field j "name"), args := ← list decodeTensor (← field j "args"),
           body := ← list decodeStmt (← field j "body"), attrs := ← list (pair str str) (← field j "attrs") }

/-- `null`, or effects that `ConfigurationEffects.__post_init__` would admit. -/
def decodeEffect (j : Json) : Decode (Option StateEffect) := do
  if j.isNull then return none
  let e : StateEffect := {
    reads := ← list (pair str int) (← field j "reads"), writes := ← list (pair str int) (← field j "writes"),
    clobbers := ← list str (← field j "clobbers"), ordered := ← bool (← field j "ordered"),
    pureWrite := ← bool (← field j "pure_write") }
  if e.wellFormed then return some e else throw "configuration effects are not well formed"

/-! ### Encoding -/

def ofInt (i : Int) : Json := .num (Lean.JsonNumber.fromInt i)
def ofStr (s : String) : Json := .str s
def ofList {α : Type} (f : α → Json) (xs : List α) : Json := .arr (xs.map f).toArray
def ofPair {α β : Type} (f : α → Json) (g : β → Json) (p : α × β) : Json := .arr #[f p.1, g p.2]
def ofOpt {α : Type} (f : α → Json) : Option α → Json
  | some a => f a
  | none => .null

partial def encodeExpr : Expr → Json
  | .const v => Json.mkObj [("const", ofInt v)]
  | .var n => Json.mkObj [("var", ofStr n)]
  | .sum ts => Json.mkObj [("sum", ofList encodeExpr ts)]
  | .scaled e f => Json.mkObj [("scaled", .arr #[encodeExpr e, ofInt f])]
  | .select v q t o => Json.mkObj [("select", Json.mkObj
      [("var", ofStr v), ("equals", ofInt q), ("then", encodeExpr t), ("other", encodeExpr o)])]

def encodeValue : Value → Json
  | .expr e => Json.mkObj [("expr", encodeExpr e)]
  | .ptr t e => Json.mkObj [("ptr", Json.mkObj [("tensor", ofStr t), ("offset", encodeExpr e)])]
  | .null => Json.mkObj [("null", .bool true)]
  | .float h => Json.mkObj [("float", ofStr h)]

def encodeStage (s : Stage) : Json :=
  Json.mkObj [("memory", ofStr s.memory), ("row", ofInt s.row), ("rows", ofInt s.rows),
    ("bank", ofOpt ofInt s.bank), ("writes", .bool s.writes), ("depth", ofInt s.depth)]

def encodeCall (c : Call) : Json :=
  Json.mkObj [("instr", ofStr c.instr), ("args", ofList (ofPair ofStr encodeValue) c.args),
    ("unit", ofOpt ofStr c.unit), ("produces", ofOpt ofStr c.produces), ("awaits", ofList ofStr c.awaits),
    ("stages", ofList encodeStage c.stages), ("sets", ofList (ofPair ofStr encodeValue) c.sets),
    ("assumes", ofList (ofPair ofStr encodeValue) c.assumes)]

partial def encodeStmt : Stmt → Json
  | .call c => Json.mkObj [("call", encodeCall c)]
  | .loop v n body ia ys rs => Json.mkObj [("loop", Json.mkObj
      [("var", ofStr v), ("extent", ofInt n), ("body", ofList encodeStmt body),
       ("iter_args", ofList (ofPair ofStr ofStr) ia), ("yields", ofList ofStr ys), ("results", ofList ofStr rs)])]

def encodeTensor (t : TensorArg) : Json :=
  Json.mkObj [("name", ofStr t.name), ("shape", ofList ofInt t.shape), ("dtype", ofStr t.dtype),
    ("access", ofStr t.access)]

def encodeKernel (k : Kernel) : Json :=
  Json.mkObj [("name", ofStr k.name), ("args", ofList encodeTensor k.args), ("body", ofList encodeStmt k.body),
    ("attrs", ofList (ofPair ofStr ofStr) k.attrs)]

end Merlin.KernelIR
