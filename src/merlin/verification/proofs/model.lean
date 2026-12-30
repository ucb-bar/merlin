import target.common.loops.configuration_loops
import target.common.movement.rows
import commands.kernel_json
import commands.primitives
import verification.products

/-!
`model <pass> <json-in>` runs the Lean model of one lib pass on JSON cases and prints
JSON results, for differential tests against the Python pass.

Input is one case or `{"cases": [case, ...]}`; a case is
`{"kernel", "modified"?, "adapter": [[call, effect], ...], "enabled"?, "max_calls", "max_fields", "max_depth"?}`
(`max_depth` for the loop passes).
The adapter is given by its projection of every call the pass can see. Output mirrors the
input: `{"ok": ...}` or `{"error": {"kind", "message"}}` per case.
-/
open Lean (Json)
open Merlin.KernelIR
open Merlin.Lib.Configuration

def decodeAdapter (j : Json) : Decode Adapter := do
  let table ← list (pair decodeCall decodeEffect) j
  return ⟨fun c => (table.find? (·.1 = c)).bind (·.2)⟩

def kindName : ErrorKind → String
  | .value => "value"
  | .unavailable => "unavailable"
  | .kernel => "kernel"
  | .unsupported => "unsupported"

def encodeResult {α : Type} (f : α → Json) : Result α → Json
  | .ok a => Json.mkObj [("ok", f a)]
  | .error e => Json.mkObj [("error", Json.mkObj [("kind", ofStr (kindName e.kind)), ("message", ofStr e.message)])]

def encodeReport (r : Report) : List (String × Json) :=
  [("source_calls", ofInt r.sourceCalls), ("actual_calls", ofInt r.actualCalls),
   ("removed_calls", ofInt r.removedCalls), ("barriers", ofInt r.barriers)]

def encodeLoopReport (r : Merlin.Lib.ConfigurationLoops.Report) : List (String × Json) :=
  [("hoisted_static_calls", ofInt r.hoisted), ("removed_dynamic_configuration_calls", ofInt r.removed)]

/-- `row_problem`: `{"site": [max, size, address, local, host, inside], "row", "commands": [[start, size], ...]}`. -/
def runRows (j : Json) : Decode Json := do
  let site ← list int (← field j "site")
  let row ← int (← field j "row")
  let commands ← list (pair int int) (← field j "commands")
  match site.map Int.toNat with
  | [m, s, a, l, h, i] =>
    return .bool (Merlin.Lib.Rows.accepts ⟨m, s, a, l, h, i⟩ row.toNat (commands.map fun c => ⟨c.1.toNat, c.2.toNat⟩))
  | _ => throw "a site has six numbers"

/-- A command is its kind and its numbers, in the order of `products.py`; flags are 0 or 1. -/
def decodeCmd (j : Json) : Decode Merlin.Products.Cmd := do
  match ← list int j with
  | [0, r, a, b, c, d, e, f] => return .load (r == 1) a.toNat b.toNat c.toNat d.toNat e.toNat f.toNat
  | [1, a, b, c, d, e, f, g, h, i, add] =>
    return .product a.toNat b.toNat c.toNat d.toNat e.toNat f.toNat g.toNat h.toNat i.toNat (add == 1)
  | [2, a, b, c, d, e, f] => return .store a.toNat b.toNat c.toNat d.toNat e.toNat f.toNat
  | [3, a, b, c, d, e, f] => return .copy a.toNat b.toNat c.toNat d.toNat e.toNat f.toNat
  | [4, a, b, c, d] => return .zero a.toNat b.toNat c.toNat d.toNat
  | _ => throw "unknown command"

/-- `check_product`: `{"shape": [m, k, n], "epochs": [[command, ...], ...]}`. -/
def runProduct (j : Json) : Decode Json := do
  match (← list int (← field j "shape")).map Int.toNat with
  | [m, k, n] => return .bool (Merlin.Products.accepts ⟨m, k, n⟩ (← list (list decodeCmd) (← field j "epochs")))
  | _ => throw "a product has three extents"

/-- `check_reordering`, `check_rewrite`: `{"before", "after"}`, lists of commands with their text and what they touch. -/
def runReorder (rule : List Merlin.Reorder.Command → List Merlin.Reorder.Command → Bool) (j : Json) : Decode Json := do
  let range (j : Json) : Decode Merlin.Reorder.Range := do
    return ⟨← str (← field j "place"), ← int (← field j "first"), ← int (← field j "count")⟩
  let command (j : Json) : Decode Merlin.Reorder.Command := do
    return ⟨← str (← field j "text"), ← list range (← field j "reads"), ← list range (← field j "writes")⟩
  return .bool (rule (← list command (← field j "before")) (← list command (← field j "after")))

def runCase (pass : String) (j : Json) : Decode Json := do
  if pass == "row_problem" then return ← runRows j
  if pass == "check_product" then return ← runProduct j
  if pass == "check_reordering" then return ← runReorder Merlin.Reorder.reordered j
  if pass == "check_rewrite" then return ← runReorder Merlin.Reorder.rewritten j
  let kernel ← decodeKernel (← field j "kernel")
  let adapter ← decodeAdapter (← field j "adapter")
  let maxCalls ← int (← field j "max_calls")
  let maxFields ← int (← field j "max_fields")
  match pass with
  | "eliminate_redundant_configuration" =>
    let enabled ← bool (← field j "enabled")
    return encodeResult (fun (k, r) => Json.mkObj [("kernel", encodeKernel k),
      ("report", Json.mkObj (encodeReport r ++ [("enabled", .bool enabled)]))])
      (eliminate kernel adapter enabled maxCalls maxFields)
  | "verify_configuration_rewrite" =>
    let modified ← decodeKernel (← field j "modified")
    return encodeResult (fun r => Json.mkObj [("report", Json.mkObj (encodeReport r))])
      (verify kernel modified adapter maxCalls maxFields)
  | "hoist_loop_configuration" =>
    let enabled ← bool (← field j "enabled")
    let maxDepth ← int (← field j "max_depth")
    return encodeResult (fun (k, r) => Json.mkObj [("kernel", encodeKernel k),
      ("report", Json.mkObj (encodeLoopReport r ++ [("enabled", .bool enabled)]))])
      (Merlin.Lib.ConfigurationLoops.hoist kernel adapter enabled maxCalls maxFields maxDepth)
  | "verify_loop_configuration_rewrite" =>
    let modified ← decodeKernel (← field j "modified")
    let maxDepth ← int (← field j "max_depth")
    return encodeResult (fun r => Json.mkObj [("report", Json.mkObj (encodeLoopReport r))])
      (Merlin.Lib.ConfigurationLoops.verify kernel modified adapter maxCalls maxFields maxDepth)
  | "verify_configuration_state" =>
    return encodeResult (fun (r : StateReport) => Json.mkObj [("report", Json.mkObj
      [("checked_reads", ofInt r.checkedReads),
       ("known_final_state", ofList (ofPair ofStr ofInt) r.finalState)])])
      (verifyState kernel adapter maxCalls maxFields)
  | _ => throw s!"unknown pass {pass}"

def runOne (pass : String) (j : Json) : Json :=
  match runCase pass j with
  | .ok out => out
  | .error msg => Json.mkObj [("error", Json.mkObj [("kind", ofStr "decode"), ("message", ofStr msg)])]

def main (args : List String) : IO UInt32 := do
  match args with
  | [pass, path] =>
    let input ← match Json.parse (← IO.FS.readFile path) with
      | .ok j => pure j
      | .error e => throw (IO.userError e)
    let out := match input.getObjVal? "cases" with
      | .ok cases => match cases.getArr? with
        | .ok xs => Json.arr (xs.map (runOne pass))
        | .error _ => runOne pass input
      | .error _ => runOne pass input
    IO.println out.compress
    return 0
  | _ =>
    IO.eprintln "usage: model <pass> <json-in>"
    return 2
