# lib/proofs

Lean 4 proofs about the passes in `lib/transformations` and the kernel IR they rewrite
(`src/merlin/compiler/schedule/kernel_ir`, as `MerlinLib/KernelIR`). Paths mirror those trees. Toolchain:
`leanprover/lean4:v4.37.1` (`lean-toolchain`); no Mathlib, no other dependencies.

| Lean | Python |
| --- | --- |
| `MerlinLib/KernelIR/Syntax.lean` | `kernel_ir/ir.py`: `Expr`, `Call`, `Stage`, `Loop`, `Kernel`, `TensorArg`, `evaluate`, `free_vars`, `check_structure`, `instances`, the `Kernel.text` failures |
| `MerlinLib/KernelIR/Semantics.lean` | what a kernel does to a configuration state (new; Python has no executable semantics) |
| `MerlinLib/KernelIR/Json.lean` | the JSON that `py/kernel_json.py` writes |
| `MerlinLib/KernelIR/Primitives.lean` | `kernel_ir/primitives.py`: `hoist_config` and the path helpers it uses |
| `MerlinLib/Target/Common/Loops/Configuration.lean` | `target/common/loops/configuration.py`: `ConfigurationEffects`, `_advance`, `_effects`, `eliminate_redundant_configuration`, `verify_configuration_rewrite`, `verify_configuration_state`; then the proofs |
| `Main.lean` | `lake exe merlinlib-model <pass> <json-in>`: run the model on exported cases |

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
  rewrites (the pass, an agent) is covered by running the checker.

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

## hoist_config does not preserve behaviour

Under the IR's own configuration vocabulary (`IR.effect`: a call that only `sets` integer
configuration is a pure write, which is what `hoist_config` requires of the call it moves;
other calls read their `assumes` and write their `sets`), two theorems refute it:

- `hoist_config_misses_nested_setters`: the clash check looks only at calls directly in the
  loop body. In `for i in 0..2: config_a sets s=1; mm needs s=1; for j in 0..1: config_b sets s=2`,
  hoisting `config_a` makes the second `mm` run with `s=2`.
- `hoist_config_moves_past_earlier_uses`: statements before the hoisted call saw the pre-loop
  value on the first iteration. In `config_0 sets s=0; for i in 0..1: mm needs s=0; config_a sets s=1`,
  hoisting `config_a` makes `mm` run with `s=1`.

`check_config` accepts both inputs and rejects both outputs. The Python is unchanged.
`Counterexample.lifts` and `refuses_direct_clash` check the model against the Python tests.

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
- `KernelError` messages render names with `'...'`, which is Python's `repr` only for strings
  without quotes, backslashes or unprintable characters.
- Floats are compared as `float.hex()` text; Python's `0.0 == -0.0` and `nan != nan` differ. The
  exporter refuses both.
- Kernels with carried completion events (loop `iter_args`/`yields`/`results`) return an
  `unsupported` error; their lexical rules are not modelled. The pass refuses all loops anyway.
- The adapter is a function of the call. A Python adapter that raises, returns a non-
  `ConfigurationEffects` value or answers differently for equal calls is outside the model.
- `instances` of a loop with extent 0 raises `KeyError` in Python and is empty in Lean;
  `check_structure` rejects such loops before either matters.

## Running

```sh
cd lib/proofs && lake build                      # library, proofs and merlinlib-model
python lib/proofs/gate.py                        # axiom gate over theorems.json
PYTHONPATH=src:. python -m pytest tests/unit/proofs/test_configuration_lean.py
```

The differential test runs the real Python pass and `merlinlib-model` on 1000 seeded random
kernels per function (`eliminate_redundant_configuration`, `verify_configuration_rewrite`,
`verify_configuration_state`), including ones outside the pass's domain, and requires the
output kernel, the report counts and every failure's kind and message to agree. It skips when
`lake` is unavailable.
