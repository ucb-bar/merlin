# Merlin

This branch is a minimal starting point for rebuilding Merlin one component at a time. Compiler implementations, experiment data, model weights, generated artifacts, and toolchains stay in their existing repositories and releases.

The Atlas and Gemmini specification references are under `examples/designs/<design>/spec/`. Each contains `sw.py`, `nums.py`, `isa.py`, and `app.py`, with source identities and notices alongside them. These are unchanged reference files with dependencies that have not been migrated, rather than standalone executable specifications.

`sources.lock.json` records the source revisions selected on 2026-11-28:

| Source | Revision | Purpose |
| --- | --- | --- |
| Merlin `refactor/repository-layout` | `2451b8134` | Shared compiler interfaces and source organization |
| Merlin `mlsys27/full-model-optimization` | `e7df771e8` | Complete-model lowering and reproduction reference |
| Gemmini `mlsys27/full-model-optimization` | `9179a715` | Optimized backend and measured configurations |
| Gemmini `refactor/architecture` | `9c6dfe8d` | Backend integration with the refactored Merlin interface |
| model2MLIR `fix/smolvla-capture` | `3b7c110` | Latest published capture development |
| model2MLIR `main` | `7859da0` | Frontend revision pinned by the full-model release |

These sources are references for migration, not a combined or tested installation. In particular, the refactored backend uses a different interface from the measured backend. The newer model2MLIR capture branch has not been qualified here against either compiler pair. Full commit and tree identities are recorded in the lock file so moving branch tips cannot change the selected source.

## Inspect a source

`tools/sources.py` reads the lock file and existing Git repositories. It uses the pinned commit rather than files in a potentially modified checkout. Python 3.10+ and Git are sufficient. It does not install packages, fetch code, change checkouts, or run experiments.

```sh
python tools/sources.py list
python tools/sources.py check merlin-refactored --repo /path/to/merlin
python tools/sources.py show merlin-refactored \
  src/merlin/compiler/backend/interface.py --repo /path/to/merlin
python tools/sources.py show gemmini-full-model \
  experiment/full-model-optimization/profiles.json --repo /path/to/gemmini-mlir
```

Use an existing repository or a task-managed editable checkout. Fetch the named source branch explicitly if its pinned commit is missing. The tool never reads local environment files, model inputs, or generated results.

## RTL facts

`merlin circt` (`src/merlin/tools/circt`) lowers elaborated FIRRTL with CIRCT and extracts hardware facts: command decode tables, operand fields, memories, compute arrays and the instance hierarchy. Every fact cites the CIRCT operations that establish it and the Chisel source lines they came from. `report.html` shows them side by side, and `merlin circt show` prints them in a terminal. The design READMEs under `examples/designs/` give the commands for Gemmini and Atlas.

## Kernel lifting (CCA)

`merlin cca` (`src/merlin/tools/cca`) recovers accelerator commands and their operands from machine code. A program runs on an exact RISC-V scalar emulator. Every other word is classified using the command catalog extracted from the RTL. Each command is reported with its operand values, the instructions that produced them, its fields linked to the RTL slices reading them, its role, and its loops. `merlin cca compare` lists the differences between two implementations. Each design's `cca.json` declares what the RTL cannot provide: payload layouts, roles and machine conventions.

```sh
pip install -e '.[test]'
pytest tests/unit
```

`tests/integration` runs both tools on the real Gemmini and Atlas inputs when their paths are set. The test files list the variables.

## Migrate a component

Follow [MIGRATION.md](MIGRATION.md). Each change should bring one usable component, its required dependencies, a small example, and its behavior checks. Until that component passes its checks, its source remains a reference rather than an implemented capability of this branch.

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE). Referenced repositories retain their own licenses. Their code and data are not included by a source pin.
