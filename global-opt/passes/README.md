# Global optimization passes

Two kinds, run at different times:

- **Merlin's library passes** (exact; for example `layout.propagate`, `layout.islands`)
  are selected in `../plan.json` (`transforms`). Merlin runs and checks them before the
  compiler receives the program.
- **This repository's own passes** live here and are listed in order in
  `../pipeline.json` (`{name, module}` for xDSL: the module exposes `run(text) -> str`;
  `{name}` for C++: a pass registered in `<target>-opt`). The driver runs them before the
  first conversion and must report each one in `compile.json` `passes`.
