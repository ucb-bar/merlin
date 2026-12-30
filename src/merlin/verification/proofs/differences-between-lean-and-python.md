# Differences between Lean and Python

The theorems are about Lean functions. That these are the Python passes is tested, not proved. This page lists the tests and every place where the two are known to differ.

## The tests

The differential test runs the real Python pass and `model.lean` on 1000 seeded random kernels per function: `eliminate_redundant_configuration`, `verify_configuration_rewrite` and `verify_configuration_state`. For the loop functions, `hoist_loop_configuration` and `verify_loop_configuration_rewrite`, it uses 1000 seeded random kernels with loop nests. The candidates include outputs of a naive hoist that moves a configuration call from anywhere in a loop body, mutations, and kernels outside the domain of the pass. The output kernel, the report counts and the kind and message of every failure must agree.

`test_products_lean.py` does the same for the reordering and product rules, on 2500 random schedules each, correct and broken. All of these tests are in `tests/unit/proofs/` and skip when Lean is not installed.

## Known differences

- Digests are not modelled. Report fields other than the call counts are not compared.
- `CommandScheduleError` messages render names with `'...'`, which is Python's `repr` only for strings without quotes, backslashes or unprintable characters.
- Floats are compared as `float.hex()` text. Python's `0.0 == -0.0` and `nan != nan` differ from that, and the exporter refuses both values.
- Kernels with carried completion events (loop `iter_args`, `yields`, `results`) return an `unsupported` error, because their lexical rules are not modelled. The straight-line pass refuses all loops anyway.
- `configuration_loops.lean` does not model the operand part of `_bounded`: operands nested deeper than 64, or more than `max_calls * 1024` operand values.
- The counted cleanup in the same module (`eliminate_counted_configuration`, `verify_counted_configuration_rewrite`) is not modelled.
- The adapter is a function of the call. A Python adapter that raises, returns a value that is not a `ConfigurationEffects`, or answers differently for two equal calls is outside the model.
- `instances` of a loop with extent 0 raises `KeyError` in Python and is empty in Lean. `check_structure` rejects such loops before either matters.

Back: [Lean proofs](README.md)
