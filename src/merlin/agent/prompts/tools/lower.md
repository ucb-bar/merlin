Merlin tool `lower_bundle` turns a model2MLIR capture bundle into a placed program for one design. Pass `outlined_dispatches: true` for `merlin.placed` repositories.

- `lower_bundle(bundle, design, out)` runs the fixed phases with the default plan. Read `out/<program>/placement.json` first: every contraction site with its legal alternatives (host, or a region on the unit with what it absorbs), the choice and why.
- Write a plan (`{"schema": "merlin.plan", "transforms": [...], "placement": {...}, "why": "..."}`) and pass it as `plan`: `transforms` are exact library passes in the order you give (`layout.propagate`, `layout.islands`), and `placement` chooses among the legal alternatives only (`units`, `prefer: largest|smallest`, `shared_operands`, `sites: {site: "host" | {unit, variant}}`). Anything outside the menu is refused by name.
- Every result is checked bit for bit against the prepared program; `check: "none"` skips that while you explore.
