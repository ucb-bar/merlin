# Lean proofs

A proof sits beside the Python it is about, with the same name: `configuration.lean` is next to
`configuration.py`. This folder holds only what the proofs share: the gate (`__init__.py`), the
theorem list (`theorems.json`), the Lean version (`lean-toolchain`) and `model.lean`, which runs
the Lean version of the passes so tests can compare it with the Python. `judge.lean` is a program that
grading runs: it reads two sets of values and says which are proved equal. The Lake project is
generated in `out/build/proofs` on each machine and is never committed.

| Lean | Python |
| --- | --- |
| `compiler/schedule/commands/ir.lean` | `ir.py`: `CommandSchedule`, command operands, structural checks and serialization |
| `compiler/schedule/commands/semantics.lean` | what a kernel does to a configuration state (Python has no executable semantics) |
| `compiler/schedule/commands/kernel_json.lean` | `kernel_json.py`: kernels and effects as JSON, for the comparison tests |
| `compiler/schedule/commands/primitives.lean` | `primitives.py`: its `hoist_config` rewrite |
| `verification/reorder.lean` | `reorder.py`: `check_reordering` and `check_rewrite`, which also allows dropped repeats; the proofs hold for any commands on any target |
| `verification/products.lean` | `products.py`: `check_product`; the proof holds for any schedule of loads, products and stores |
| `verification/whole_program.lean` | the judge: `whole_program.py` only writes its input. `whole_program_proof.lean` proves it right |
| `lib/transformations/target/common/loops/configuration.lean` | `configuration.py`: `ConfigurationEffects`, `_advance`, `_effects`, `eliminate_redundant_configuration`, `verify_configuration_rewrite`, `verify_configuration_state`; then the proofs |
| `lib/transformations/target/common/loops/configuration_loops.lean` | `configuration_loops.py`: `_bounded`, `_effects`, `_pure`, `_mentions`, `_invariants`, `_movable`, `verify_loop_configuration_rewrite`, `hoist_loop_configuration`; then the proofs |
| `lib/transformations/target/common/movement/rows.lean` | `rows.py`: `row_problem`, the rule `check_rows` applies to every transfer; then the proofs |

## The gate

```sh
python -m merlin.verification.proofs            # check
python -m merlin.verification.proofs --accept   # record the current statements
```

A listed theorem passes when it exists, says exactly what `theorems.json` records and rests only on
Lean's core axioms. `--accept` records changed statements; review them in the diff. The gate does
not notice a changed *definition* behind an unchanged statement, so review changes to
`semantics.lean` and `ir.lean` as well.

## Semantics

A kernel runs its dynamic instances in program order against a device whose configuration is a
total map from field names to integers (`Config`), plus a hidden state of any type `H`. The
adapter's projection decides each call's configuration effect. A `World` supplies everything
else and is universally quantified in every theorem:

- an ordered call clobbers its `clobbers` (to values the world picks), then applies its `writes`
  in order; unless it is a pure write, it also emits an event and acts on the hidden state;
- a pure write changes only the configuration and emits no event;
- a call with no effects (`None`) or unordered effects emits an event and then the world may set
  the configuration and hidden state to anything.

The observable behaviour (`Kernel.observe`) is the ordered list of events, each the call, its loop
environment and the whole configuration in force when it issued, together with the final
configuration and hidden state.

## Theorems

All are proved for every input; `theorems.json` lists what the gate checks.

- `eliminate_correct`: for an adapter whose effects are valid `ConfigurationEffects`
  (`Adapter.WellFormed`), if `eliminate_redundant_configuration` returns a kernel, that kernel's
  observable behaviour equals the input's in every world, from every configuration and hidden state.

  ```lean
  theorem eliminate_correct {a : Adapter} (wf : a.WellFormed) {k k' : Kernel} {enabled : Bool}
      {maxCalls maxFields : Int} {report : Report} (h : eliminate k a enabled maxCalls maxFields = .ok (k', report))
      {H : Type} (W : World H) (σ : Config) (hidden : H) :
      k'.observe W a.effect σ hidden = k.observe W a.effect σ hidden
  ```

- `verify_sound`: if `verify_configuration_rewrite original modified` accepts, the two kernels have
  the same observable behaviour. Proved once, for every pair of kernels, so any producer of
  rewrites (the pass, an agent) is covered once the checker is run on its output. Grading does not
  run it on agent rewrites yet: the command-schedule entries have no MLIR interface.

  ```lean
  theorem verify_sound {a : Adapter} (wf : a.WellFormed) {original modified : Kernel} {maxCalls maxFields : Int}
      {report : Report} (h : verify original modified a maxCalls maxFields = .ok report)
      {H : Type} (W : World H) (σ : Config) (hidden : H) :
      modified.observe W a.effect σ hidden = original.observe W a.effect σ hidden
  ```

- `eliminate_accepted`: once the pass has decoded the kernel and planned its omissions, the
  checker it runs on its own output never rejects it; only an unprintable kernel still fails.

  ```lean
  theorem eliminate_accepted {a : Adapter} (wf : a.WellFormed) {k : Kernel} {enabled : Bool} {maxCalls maxFields : Int}
      {effs : List (Call × Option StateEffect)} {kept : List Call}
      (he : effects k a maxCalls maxFields = .ok effs) (hp : plan enabled [] effs = .ok kept)
      (hprint : k.textError = none) :
      ∃ report, eliminate k a enabled maxCalls maxFields = .ok ({ k with body := kept.map .call }, report)
  ```

- `verify_state_sound`: if `verify_configuration_state` accepts a kernel, then in every run every
  event issues with all the reads its decoded effects declare already in force, and every field
  of the reported `known_final_state` holds that value at the end.

  ```lean
  theorem verify_state_sound {a : Adapter} {k : Kernel} {maxCalls maxFields : Int} {report : StateReport}
      (h : verifyState k a maxCalls maxFields = .ok report) {H : Type} (W : World H) (σ : Config) (hidden : H) :
      (∀ ev ∈ (k.observe W a.effect σ hidden).events, ReadsHold a ev) ∧
      (∀ p ∈ report.finalState, (k.observe W a.effect σ hidden).config p.1 = p.2)
  ```

Non-vacuity. `Preserves pass` is the property of `eliminate_correct` for a pass given as a
function. `plan_preserves` proves it for the pass's planning loop alone (no built-in check).
Three wrong variants are refuted with a concrete kernel, adapter and world:
`across_barriers_wrong` (known state survives an unknown call), `known_field_wrong` (a write is
dropped when its field is known, whatever the value), `keep_clobbered_wrong` (clobbered fields
stay known). `Counterexample.removes` shows the real pass removes a write and is accepted;
`rejects_*` show the checker rejects each wrong variant's output.

## The loop configuration hoist

`configuration_loops.py` moves a loop's leading run of pure configuration writes to just before
the loop. Its checker, `verify_loop_configuration_rewrite`, matches the actual output against the
original: every call and loop kept, each moved prefix a prefix of its loop's body, pure, not
mentioning the loop variable, in a loop that runs, and its facts preserved by every remaining
statement of the body, nested loops included (`_invariants`).

- `verify_sound`: if the checker accepts `actual` as a rewrite of `original`, the two have the
  same observable behaviour. Proved for every pair of kernels with loop nests.

  ```lean
  theorem verify_sound {a : Adapter} (wf : a.WellFormed) {original actual : Kernel}
      {maxCalls maxFields maxDepth : Int} {report : Report}
      (h : verify original actual a maxCalls maxFields maxDepth = .ok report)
      {H : Type} (W : World H) (σ : Config) (hidden : H) :
      actual.observe W a.effect σ hidden = original.observe W a.effect σ hidden
  ```

- `hoist_correct`: whenever `hoist_loop_configuration` returns a kernel, it runs the same as its
  input (the pass returns only what its checker accepted).
- `run_hoist` (in `semantics.lean`) is the loop argument: a prefix that updates the configuration
  by a fixed idempotent function may run once before a loop that runs at least once, if every
  remaining iteration preserves what it establishes. `run_hoist_loop` instantiates it for the pass.

Non-vacuity, with a concrete adapter and world: `Counterexample.hoists` (the pass hoists, and the
checker accepts); `nested_lift_differs`, `earlier_lift_differs` and `padded_differs` (each wrong
output changes what the kernel does); `rejects_nested`, `rejects_earlier`, `rejects_long_prefix`
(the checker rejects each); `keeps_nested`, `keeps_earlier` (the pass does not produce them). The
first two are `hoist_config`'s counterexamples below; the third is a moved prefix longer than the
loop body it came from, which the donor's checker accepted because it `zip`ped the two.

## A whole program

`whole_program.py` runs the source and the compiled binary on named inputs. Both give every output as a
graph of integer operations, and the judge (`whole_program.lean`) decides whether two graphs are equal: it turns
each into a sum of products, and drops a wrap or a clip where the ranges allow it. A part that depends on one
number is instead tried on every value of that number (`one_variable.py`), and gets a name; parts with equal
results get the same name.

`Program.proved_sound`: outputs that the judge accepts are equal for every input. It assumes two things about
the numbers, which Lean cannot see: that the named parts give the results that were found by trying them all
(`Tried`), and that float add, multiply, min, max and equality do not depend on the order of their operands
(`World.comm`). It does not cover how Python reads the source language, RISC-V and the design's commands into a graph.
Those rules are tested, against the reference interpreter, Spike and the RTL.

What a verdict takes for granted about the caller:

- arguments do not overlap, start at multiples of 64 bytes and are not inside the function's own data or stack;
- the stack pointer is a multiple of 16 with 1 MiB of room below it, and everything lies between 2^12 and 2^56;
- floats round to the nearest number, and no command is still running.

Nothing else is assumed. Registers, memory and accelerator state that the function did not set itself are unknown, and
an output that depends on them is not proved. In return, the function may write only its outputs, its stack and its own
static data, hands back the registers that its caller still uses, and waits for its commands before it returns. What is
below the stack pointer is lost, because an interrupt may use it. The linker's map says which static data came from the
compiler's object file, so grading keeps both files beside the binary.

Three more things to know:

- Commands see what the host stored before them, without a wait. The other direction needs one. This is how RoCC
  accelerators behave, and the check relies on it.
- Where MLIR leaves a result open, a proof asks for the result that RISC-V gives. This is the case when a float does not
  fit the integer it is converted to. Such an input is never used to call a program wrong.
- Only `forward` is judged. Another function in the same object file could still replace one of the caller's.

## Two rules for any pass

These two are not about one pass. They judge a schedule, whoever made it, so new and edited passes need
no new proof.

**Reordering** (`reorder.lean`). A command is described by the memory it reads and writes. The rule
accepts a new order of the same commands when each command that moved passes only commands it shares no
written memory with. `reordered_sound`: whatever the commands compute, the new order leaves the same
memory. `any_order`: the same for every interleaving of two independent streams, which is what hardware
running them at the same time does. `verify_stream_fusion` uses the rule. `rewritten_sound` also allows a
command to go when an earlier one like it is still in effect. Every change a pass asks for with `steps` is
judged by it, and so can any other pass over a schedule (`verification/rewrite.py`, which is trusted to say
what each command touches).

**Products** (`products.lean`). A schedule is a list of epochs; everything in one epoch may overlap, and
the epochs wait for each other. The rule walks through it once, remembering what each memory row holds.
`accepted_computes_product`: an accepted schedule writes exactly `A * B`, for every value of `A` and `B`,
every starting memory, and every order the hardware picks inside an epoch. `int8_product` is that
theorem for int8 inputs and wrapping int32 sums. `verify_dense_panel_pipeline` applies the rule to every
schedule it can expand to at most 4096 commands.

Not proved: the expansion of a loop nest into flat commands and the adapter's reading of each call
(`dense/replay.py`), and the symbolic z3 checks, which cover schedules of any length. Bias, gathered
loads and weights kept from an earlier call are not described, so the rule is not applied to them.

Convolutions, products with a bias, saturating sums and maximum pools follow the same idea in
`verification/windows.py`: each memory row remembers which input rows and which steps of K it adds up, and a store
must write exactly what its output elements need. That rule is tested on changed schedules, not proved.

## The row rule

`row_problem` decides whether a list of commands may replace one transfer on a given mover. The
mover's limits, the local row size and both start addresses are variables, so the theorems hold for
every design. `accepts_sound`: an accepted list has only legal commands, moves each byte of the row
once and moves no other byte. `accepts_copies`: running it leaves the same bytes as the transfer it
replaces.

```lean
theorem accepts_copies {s : Site} {n : Nat} {cs : List Command} (h : accepts s n cs = true)
    {V : Type} (source target : Bytes V) : run source cs target = copy source 0 n target
```

The rest of `check_rows` is tested, not proved: reading transfers out of MLIR, completion tags,
channels, and the comparison of the remaining program. `move.split_rows` is therefore labelled
`checked` in the catalog. `sizes_alone_wrong` shows why the rule must look at each start, and
`rejects_partial_unit` is a 112-byte command on a mover that moves multiples of 32 bytes.

## hoist_config

Under the IR's own configuration vocabulary (`IR.effect`: a call that only `sets` integer
configuration is a pure write, which is what `hoist_config` requires of the call it moves;
other calls read their `assumes` and write their `sets`), two theorems refute the primitive as it
was (`hoistConfigShallow`):

- `hoist_config_misses_nested_setters`: the clash check looked only at calls directly in the
  loop body. In `for i in 0..2: config_a sets s=1; mm needs s=1; for j in 0..1: config_b sets s=2`,
  hoisting `config_a` makes the second `mm` run with `s=2`.
- `hoist_config_moves_past_earlier_uses`: statements before the hoisted call saw the pre-loop
  value on the first iteration. In `config_0 sets s=0; for i in 0..1: mm needs s=0; config_a sets s=1`,
  hoisting `config_a` makes `mm` run with `s=1`.

The fixed primitive (`hoistConfig`) scans nested loops for setters of the hoisted keys, requires
every statement before the hoisted call to be a configuration-only call (a call sees the whole
configuration, not only the keys it `assumes`), and refuses a loop that never runs.
`refuses_nested_setter`, `refuses_earlier_use` and `refuses_zero_trip` show it refuses the
counterexamples; `lifts`, `lifts_past_other_setters` and `refuses_direct_clash` check it against
the Python tests. Its own correctness is not proved: that needs the path rebuild
(`rebuild`/`insertBeforeLoop`) shown to be a congruence, the hoisted call commuted past the
earlier configuration-only calls, and a hypothesis that every instance's configuration values
are integer expressions bound in scope (`IR.effect` is a havoc otherwise). The loop argument it
would use is `run_hoist`.

## Trusted

- Lean's kernel and the core axioms `propext`, `Classical.choice`, `Quot.sound`. No `sorry`,
  `admit`, new `axiom`, `native_decide` or `bv_decide`.
- The semantics: that the adapter's declared effects are true of the hardware (purity, ordering,
  reads, writes, clobbers), and that a call with unknown or unordered effects acts at its program
  point. If an unordered call's configuration writes could land after later calls, the model does
  not cover it.
- `Adapter.WellFormed` is what `ConfigurationEffects.__post_init__` enforces; the proofs need it
  (a pure write that clobbered would not be removable).
- That the Lean model is the Python pass. This is tested, not proved: see below.

## Differences from the Python

- Digests are not modelled; report fields other than the call counts are not compared.
- `CommandScheduleError` messages render names with `'...'`, which is Python's `repr` only for strings
  without quotes, backslashes or unprintable characters.
- Floats are compared as `float.hex()` text; Python's `0.0 == -0.0` and `nan != nan` differ. The
  exporter refuses both.
- Kernels with carried completion events (loop `iter_args`/`yields`/`results`) return an
  `unsupported` error; their lexical rules are not modelled. The straight-line pass refuses all
  loops anyway.
- `configuration_loops.lean` does not model the operand part of `_bounded` (operands nested
  deeper than 64, or more than `max_calls * 1024` operand values), nor the checks that the
  adapter answers alike for two equal calls (it is a function of the call here). The counted
  cleanup in the same module (`eliminate_counted_configuration`,
  `verify_counted_configuration_rewrite`) is not modelled.
- The adapter is a function of the call. A Python adapter that raises, returns a non-
  `ConfigurationEffects` value or answers differently for equal calls is outside the model.
- `instances` of a loop with extent 0 raises `KeyError` in Python and is empty in Lean;
  `check_structure` rejects such loops before either matters.

## Tests

The differential test runs the real Python pass and `model.lean` on 1000 seeded random
kernels per function (`eliminate_redundant_configuration`, `verify_configuration_rewrite`,
`verify_configuration_state`), and on 1000 seeded random kernels with loop nests per loop function
(`hoist_loop_configuration`, `verify_loop_configuration_rewrite`, with outputs of the old
`hoist_config` and mutations among the candidates), including ones outside the pass's domain, and requires the
output kernel, the report counts and every failure's kind and message to agree.
`test_products_lean.py` does the same for the two rules above, on 2500 random schedules each, correct
and broken. Both skip when Lean is not installed.
