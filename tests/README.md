# Tests

Add a test for each implemented conversion using input IR and expected output IR.
Run end-to-end compilation tests once the full conversion chain is implemented.

Run the generated machine checks with `python -m pytest tests/machine`. Set `MACHINE_OPT` to the native machine verifier to cross-check encodings.

Generate the mathematical witnesses and replay tests with `merlin design capsules SPEC --oot .`. The index is written to `tests/capsules/README.md`.
