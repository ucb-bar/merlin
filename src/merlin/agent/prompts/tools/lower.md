Merlin tool `lower_bundle` turns a model2MLIR capture bundle into a placed program for one design. Pass `outlined_dispatches: true` for `merlin.placed` repositories.

- `lower_bundle(bundle, design, out)` runs the fixed phases with the default plan. Read `out/<program>/placement.json` first: every contraction site with its legal alternatives (host, or a region on the unit with what it absorbs), the choice and why.
- Write a `merlin.plan` with `transforms` and `placement`. Global passes run in the requested order, such as `layout.propagate`. Canonicalization, common-subexpression and dead-code elimination, and scalar loop-invariant motion always run, so a plan does not name them. `placement` chooses among legal alternatives. Read each pass's implementation fingerprint, options and changed operations in `lowering.json`.
- Every result is checked against the prepared program, integers bit for bit and floating outputs within a tolerance; `check: "none"` skips that while you explore.
