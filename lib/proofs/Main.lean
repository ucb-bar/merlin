import MerlinLib

/-!
`merlinlib-model <pass> <json-in>` runs the Lean model of one lib pass on JSON cases and prints
JSON results, for differential tests against the Python pass.

Input is one case or `{"cases": [case, ...]}`; a case is
`{"kernel", "modified"?, "adapter": [[call, effect], ...], "enabled"?, "max_calls", "max_fields"}`.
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

def runCase (pass : String) (j : Json) : Decode Json := do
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
    IO.eprintln "usage: merlinlib-model <pass> <json-in>"
    return 2
