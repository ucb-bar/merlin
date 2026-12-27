The study supplies the selected design to the broker. Call `design_inspect()` to
read the target summary, memory limits, mappings and matrix test names under
`cases`. Use `design_generate(case=..., out=...)` for one of those cases.
The output directory receives `program.mlir` and `test.json` with concrete
`inputs` and exact `expected` outputs from the declared arithmetic.

Only pass `spec` when the tool schema requires it. Use the supplied design's
`spec/` directory containing `isa.py`, `nums.py`, `sw.py` and `app.py`.
