The study supplies the selected design to the broker. Call `design_inspect()` to
read the target summary, memories, matrix mappings, `elementwise_mappings` and
test names under `cases`. Inspect `transfers` for each mover's load and store
limits. A maximum row width in bytes bounds a legal candidate. Check alignment,
size multiples, layout, tails and the emitted accesses, then compare timings
under the same invocation protocol. Use `design_generate(case=..., out=...)` for one of those cases.
The output directory receives `program.mlir` and `test.json` with concrete
`inputs` and exact `expected` outputs from the declared arithmetic.

Only pass `spec` when the tool schema requires it. Use the supplied design's
`spec/` directory containing `isa.py`, `nums.py`, `sw.py` and `app.py`.
