import verification.whole_program

/-! Read a program and the pairs of values that must agree, and print the first pair that is not proved to, if any. -/

open WholeProgram

def arg (s : String) : Arg := if s.startsWith "#" then .ref (s.drop 1).toNat! else .num s.toInt!

def op? : List String → Option Op
  | ["input", n, k] => some (.input n.toNat! k.toNat!)
  | ["add", a, b] => some (.add (arg a) (arg b))
  | ["mul", a, b] => some (.mul (arg a) (arg b))
  | ["wrap", n, a] => some (.wrap n.toNat! (arg a))
  | ["low", n, a] => some (.low n.toNat! (arg a))
  | ["shr", n, a] => some (.shr n.toNat! (arg a))
  | ["max", a, b] => some (.max (arg a) (arg b))
  | ["min", a, b] => some (.min (arg a) (arg b))
  | ["lt", a, b] => some (.lt (arg a) (arg b))
  | ["eq", a, b] => some (.eq (arg a) (arg b))
  | ["ite", c, a, b] => some (.ite (arg c) (arg a) (arg b))
  | ["and", a, b] => some (.and (arg a) (arg b))
  | ["or", a, b] => some (.or (arg a) (arg b))
  | ["xor", a, b] => some (.xor (arg a) (arg b))
  | "call" :: n :: f :: args => some (.call n.toNat! f (args.map arg))
  | "test" :: f :: args => some (.test f (args.map arg))
  | _ => none

/-- `fn` starts a function, whose operations follow until `end`; `use` says that the next operation is one. -/
structure Reader where
  program : Program := {}
  pairs : Array Pair := #[]
  open_ : Option Fn := none
  use : Option Use := none
  deriving Inhabited

def Reader.line (r : Reader) (line : String) : Reader :=
  let p := r.program
  match line.splitOn " ", r.open_ with
  | ["fn", lo, hi, least, most, a, b], _ =>
    let same := if a == "fn" then .fn b.toNat! else .line a.toInt! b.toInt!
    { r with open_ := some ⟨[], lo.toInt!, hi.toInt!, same, least.toInt!, most.toInt!⟩ }
  | ["end"], some f => { r with open_ := none, program := { p with fns := p.fns.push { f with ops := f.ops.reverse } } }
  | "use" :: f :: leaf :: nodes, _ => { r with use := some ⟨f.toNat!, leaf.toNat!, nodes.map String.toNat!⟩ }
  | ["same", n, a, b], _ => { r with pairs := r.pairs.push ⟨n.toNat!, arg a, arg b⟩ }
  | words, open_ => match op? words, open_ with
    | some op, some f => { r with open_ := some { f with ops := op :: f.ops } }
    | some op, none => { r with use := none, program := { p with ops := p.ops.push op, uses := p.uses.push r.use } }
    | none, _ => panic! s!"cannot read: {line}"

partial def showAtom (t : Table) (depth : Nat) (i : Nat) : String :=
  let poly (p : Poly) : String := if depth = 0 then "…" else
    " + ".intercalate ((p.take 6).map fun (m, c) => s!"{c}" ++ String.join (m.map fun i => "·" ++ showAtom t (depth - 1) i)) ++ (if p.length > 6 then " + …" else "")
  match (t.entries[i]?.map fun (e : Entry) => e.what : Option Def) with
  | some (.input n k) => s!"in{k}:{n}"
  | some (.wrap n p) => s!"wrap{n}({poly p})"
  | some (.low n p) => s!"low{n}({poly p})"
  | some (.shr n p) => s!"shr{n}({poly p})"
  | some (.above p) => s!"above({poly p})"
  | some (.pos p) => s!"pos({poly p})"
  | some (.zero p) => s!"zero({poly p})"
  | some (.bits o p q) => s!"{match o with | .and => "and" | .or => "or" | .xor => "xor"}({poly p}, {poly q})"
  | some (.call n f ps) => s!"{f}:{n}({", ".intercalate (ps.map poly)})"
  | some (.test f ps) => s!"{f}?({", ".intercalate (ps.map poly)})"
  | some (.fn k p) => s!"fn{k}({poly p})"
  | none => "?"

def showVal (t : Table) (v : Val) : String :=
  " + ".intercalate ((v.p.take 6).map fun (m, c) => s!"{c}" ++ String.join (m.map fun i => "·" ++ showAtom t 7 i)) ++ (if v.p.length > 6 then s!" + … ({v.p.length})" else "")

def main (args : List String) : IO UInt32 := do
  let r := (← IO.FS.lines args[0]!).foldl Reader.line ({} : Reader)
  let count := r.program.proved r.pairs.toList
  if count = r.pairs.size then IO.println s!"proved {count}"; return 0
  let p := r.pairs[count]!
  let (vals, t) := r.program.values
  let (d, t) := (do return (← wrap p.n (p.a.val vals)).sub (← wrap p.n (p.b.val vals)) : M _).run t
  IO.println s!"undecided {count}\n{showVal t d}"
  return 1
