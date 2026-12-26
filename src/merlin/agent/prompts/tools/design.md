Merlin tools `design_inspect` and `design_generate` read a public design description: the directory with `sw.py` (software interface and tile mappings), `nums.py` (numerical behavior), `isa.py` (instructions) and `app.py` (application requirements).

When the tool schema omits `spec`, the study supplies the design. Call the
tool without a path.

- `design_inspect(spec)` validates the four files and prints a summary, including the matrix-product case names under `cases`. Start here to learn the design's tiling, formats and limits.
- `design_generate(spec, case, out)` writes `program.mlir` and `test.json` for one named case. `test.json` holds concrete `inputs` and the exact `expected` outputs, computed with the design's declared arithmetic, so you can check your own work against it.
