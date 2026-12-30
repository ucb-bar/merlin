# Configuration hoist primitive

`hoist_config` in `compiler/schedule/commands/primitives.py` moves one configuration call out of a loop. [primitives.lean](../../compiler/schedule/commands/primitives.lean) models it as `hoistConfig`, shows what it refuses, and refutes a shallower variant. The correctness of the primitive itself is not proved.

The statements use the configuration vocabulary of the IR (`IR.effect`). A call that only `sets` integer configuration is a pure write, which is what `hoist_config` requires of the call it moves. Other calls read their `assumes` and write their `sets`.

## Two counterexamples for a shallow variant

`hoistConfigShallow` checks for clashes only among the calls directly in the loop body, and ignores what runs before the hoisted call. Two theorems show that it does not preserve behaviour:

- `hoist_config_misses_nested_setters`. In `for i in 0..2: config_a sets s=1; mm needs s=1; for j in 0..1: config_b sets s=2`, hoisting `config_a` makes the second `mm` run with `s=2`.
- `hoist_config_moves_past_earlier_uses`. In `config_0 sets s=0; for i in 0..1: mm needs s=0; config_a sets s=1`, hoisting `config_a` makes `mm` run with `s=1`. Statements before the hoisted call saw the value from before the loop on the first iteration.

## What the primitive does

`hoistConfig`:

- scans nested loops for setters of the hoisted keys,
- requires every statement before the hoisted call to be a configuration-only call, because a call sees the whole configuration and not only the keys it `assumes`, and
- refuses a loop that never runs.

`refuses_nested_setter`, `refuses_earlier_use` and `refuses_zero_trip` show that it refuses the counterexamples. `lifts`, `lifts_past_other_setters` and `refuses_direct_clash` check it against the Python tests.

## What a proof would need

- The path rebuild (`rebuild`, `insertBeforeLoop`) shown to be a congruence.
- The hoisted call commuted past the earlier configuration-only calls.
- A hypothesis that the configuration values of every instance are integer expressions bound in scope. Otherwise `IR.effect` treats the call as one that may set anything.

The loop argument it would use is `run_hoist` ([Loop configuration hoist theorems](loop-configuration-hoist-theorems.md)).

Back: [Lean proofs](README.md)
