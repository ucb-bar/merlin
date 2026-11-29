# Out-of-tree compiler repositories (`merlin.oot.v1`)

Every target compiler lives in its own repository, `<target>-mlir`, in one layout. C++ (MLIR, TableGen, CMake) and xDSL (Python) repositories use the same directories; only the files inside differ. `merlin oot check` enforces the layout, and `merlin oot probe` checks that the repository behaves like a compiler. A repository passes only if it lowers programs it has never seen through every dialect level it declares. Answering a fixed set of shapes is not enough.

```
<target>-mlir/
  merlin-oot.json          manifest: flavor, input, dialect levels, conversion chain, compiler command
  README.md
  dialect/<level>/         one directory per dialect level, from the input side down to the machine
  conversion/<a>_to_<b>/   one directory per lowering step: input -> level ... -> llvm
  global-opt/              everything that happens above the dialects
    pipeline.json          the global passes the driver runs before the first conversion
    fusion/                fusion hooks and legality
    passes/                global optimization passes
    heuristics/            cost models and selection rules, with the facts they use
    quantization/          how the inputs were quantized (torchao recipe, scheme) and how the compiler consumes it
  tools/                   the compiler driver (and <target>-opt for C++)
  tests/                   per dialect level, per conversion, and whole programs
  experiment/              written by Merlin for every version: REPORT.md, reproduce.json
```

| | C++ (`"flavor": "cpp"`) | xDSL (`"flavor": "xdsl"`) |
| --- | --- | --- |
| a dialect level holds | `<Level>Dialect.td`, `<Level>Ops.td` with op definitions, the dialect's C++ and `CMakeLists.txt` | Python with `@irdl_op_definition` ops and the `Dialect` |
| a conversion holds | a pass (`.cpp`, registered in `<target>-opt`) and `CMakeLists.txt` | a module exposing `convert(text) -> str` |
| root build file | `CMakeLists.txt` (`find_package(MLIR)`); `compiler.build` builds it | `pyproject.toml`, mapping `dialect/`, `conversion/` and `global-opt/` to `<target>_mlir.*` |
| driver | `tools/compile.py` runs `build/bin/<target>-opt` once per step | `tools/compile.py` imports each conversion in order |

`merlin oot new --target T --flavor cpp|xdsl --levels a,b DEST` creates either flavor. The C++ scaffold configures and builds against the LLVM/MLIR toolchain (`a47bddcc`) in about ten seconds. Neither scaffold contains any lowering: its dialects have no ops and its conversions fail with "not implemented", so `check` and `probe` fail until a real compiler is written.

## Kinds, accepted programs, composition

- **`kind`:** `"compiler"` (the default) is a dialect chain from Merlin's input to LLVM. This is what experiments generate. `"kernels"` declares a kernel library: `kernels` lists each kernel with its `unit`, `abi` and `path`. Kernel libraries are checked but not probed; a compiler must still lower Merlin's input to reach them.
- **`accepts`:** the program classes the compiler takes (`matmul`, `matmul_bias`; default `matmul`). The probe draws only these.
- **`extends`, `units`, `operations`:** an SoC repository inherits a base vendored at `base/<target>-mlir/`, adds hardware units, and claims operations on them. The composed compile runs the SoC's conversions down to its last level, then the base's whole chain, then the SoC's last conversion to LLVM. `merlin oot check` verifies the pin and resolves who owns every operation. See [`oot-composition.md`](oot-composition.md) for how base and SoC repositories are organized.

## Where deterministic tooling lives

| What | Where |
| --- | --- |
| Target-neutral analysis: fusion candidates and legality proofs, requantization placement, scale folding | Merlin core (`src/merlin/compiler/...`; to be migrated as MIGRATION step 3, "one fusion owner") |
| How a model was quantized (torchao recipe, schemes) | model2MLIR, recorded in the bundle; Merlin's frontend reads it, and each version's `reproduce.json` lists the recipes found in its inputs |
| The target's decisions: which candidates it accepts, its cost model, how it consumes scales | the repository's `global-opt/` (`fusion/`, `heuristics/`, `quantization/`, `pipeline.json`) |
| Making the tooling available to an agent | a tool module in `src/merlin/agent/nodes/tools/`, granted by level so it can be ablated |

Once Merlin's fusion and quantization analysis is migrated, `global-opt/pipeline.json` entries will be able to name Merlin-provided passes, so a repository uses them without copying them. That slot is not implemented yet, because there are no such passes on this branch.

## Dialect levels

A repository declares its dialects from the input side down, for example `tile` (operations on tiles in the target's memories) and then `isa` (one op per machine instruction). This follows atlas-mlir, which separates `atlas.virtual_*` SSA ops from machine ops. That separation is standard practice: `check` warns when only one level is declared. Each level's ops print as `<dialect>.<op>`, which is how the probe confirms that a program passed through the level.

## The conversion chain

`conversions` must be exactly `input -> levels[0] -> ... -> levels[-1] -> llvm`: one step per pair, in order, with no level skipped and no extra steps. The first step, `conversion/input_to_<first level>/`, is where Merlin's input becomes the target's dialect. Today that input is `merlin.prepared.v1`: the frontend's prepared linalg-on-tensors with static shapes (`src/merlin/compiler/frontend`). The Merlin interface IR will be added as a second accepted input once it is migrated.

## The compiler interface

Merlin runs one command per program, the same for both flavors:

```json
"compiler": {"build": [...], "compile": ["{python}", "tools/compile.py", "{input}", "--out", "{out}"]}
```

The command must write `{out}/compile.json`:

```json
{"schema": "merlin.oot.compile.v1",
 "stages": [{"level": "tile", "ir": "ir/1-tile.mlir"}, {"level": "isa", "ir": "ir/2-isa.mlir"},
            {"level": "llvm", "ir": "ir/3-llvm.mlir"}],
 "passes": ["<global passes>", "convert-input-to-gemmini-tile", "lower-gemmini-tile-to-gemmini-isa", "convert-gemmini-isa-to-llvm"]}
```

`merlin oot compile REPO INPUT --out DIR` runs this and checks the record: one stage per level in chain order, each IR file non-empty and holding ops of its dialect, and every conversion pass reported. `merlin.oot.probe.compile()` is the same check as a Python call.

## Compiler, not kernel library

| Check | What it catches |
| --- | --- |
| `probe` (decisive) | Draws fresh programs with random shapes on every run and compiles each through the repository's driver, failing on any compile error, missing stage or skipped level. A library of kernels for known shapes fails it. |
| `check`: chain | A missing or skipped dialect level, or a level with no ops |
| `check`: forbidden names (error) | Test-case, model or benchmark names in the compiler's code (`--forbid`, or the run's `audit.forbidden`). Behavior may not depend on them. |
| `check`: library signs (warning) | Classes or functions named `Golden*` or `HandTuned*`, and comparisons of a dimension with a constant (`k in (32, 48, 64)`). On gemmini-refactored, `check` reports all 11 `Golden*` kernel classes and the `k in (32, 48, 64)` selection. |

The probe also refuses the shortcuts a structural check invites:

- dialect names that appear only in comments or strings (ops must start a statement);
- a final stage that still holds `linalg`, `tensor` or target-dialect ops;
- final IR that is identical for programs of different shapes (a fixed kernel).

With `--sandbox` it runs the repository's code under `codex sandbox`. That code may write only to the repository and temporary files, has no network, and cannot read the run's hidden paths (`$MERLIN_LOOP_DENY`, set by the architect for every grader). So the code under test cannot read the answers or tamper with the run while it is graded.

A grader runs `check` and `probe` as its first two tiers (`["{python}", "-m", "merlin.oot", "check", "--verdict"]` and `probe --verdict`). Numerical execution on the target is a further tier. Both run the repository's code outside the agent's sandbox, with time limits, as every grader does.

## Versions and experiment records

An agent run that builds a compiler (`loop: "compiler"`, `oot: {...}` in its config) works in `<run_dir>/workspace`, which is the repository. Its history lives in `<run_dir>/oot.git`, outside the author's sandbox, so only the grader's view is recorded and the author cannot rewrite it:

1. The starting point is committed as `start: ...`: a fresh scaffold, a template, or a seed.
2. Every graded round is committed exactly as it was graded: `round 003: fail 4/9 [EL3]`.
3. When the run stops, Merlin writes `experiment/REPORT.md` and `experiment/reproduce.json` into the repository, commits it, and tags it `version-<n>`.

`reproduce.json` (`merlin.oot.experiment.v1`) holds everything needed to repeat the run:

- **Repositories:** every repository involved, with commit, branch, remote and dirty state.
- **Agent:** runner, Codex CLI and SDK versions, model, reasoning effort, sandbox.
- **Experiment:** level and ablation, and every granted tool with how it is enforced.
- **Run settings:** the full budget, the loop and roles.
- **Task digests:** task text, instructions, grader directory and prompts.
- **Inputs:** every input with its digest and repository.
- **Quantization:** recipes found in the inputs.
- **Seed:** where the run started, if it was seeded.
- **Outcome:** stop reason, rounds, tokens, final grade, failing checks.
- **History:** the commit of each round.
- **Environment:** Python, platform and package versions.

`REPORT.md` is the readable version, including the command that repeats the run.

`merlin oot export RUN_DIR DEST` clones the history (every round and every version) into a normal repository for review or publishing.

## Continuing and seeding

- **Resume** (`python -m merlin.agent run CONFIG --resume`) continues an interrupted run in place. It keeps the same workspace, the same Codex thread when its settings are unchanged, the same history and the round counter.
- **Seed** (`"seed": {"from": "<run dir or repository>", "ref": "version-2"}` in a new run's config) starts a new run from an earlier compiler. This is what the earlier harness called *seeded*:
  - The version's files become the workspace, and the new history continues the seed's, so its next tag is `version-<n+1>`.
  - The run inherits no grades. Merlin grades the seed again before round 0 and opens a fresh thread whose first brief says where it started, gives that grade, and points to `experiment/REPORT.md` and `NOTES.md`.
  - Context is recovered from files, not conversations: the author keeps `NOTES.md` (design, decisions, open problems) current every round.

## Mapping existing repositories

| Repository | What maps where | Missing |
| --- | --- | --- |
| atlas-mlir (C++) | `include/Atlas/*.td` and `lib/*.cpp` split into `dialect/virtual`, `dialect/machine`; `AtlasVirtualToMachine.cpp` → `conversion/virtual_to_machine`; `AtlasToLLVM.cpp` → `conversion/machine_to_llvm`; scheduling and allocation → `global-opt/heuristics` | a C++ `conversion/input_to_virtual` (today a pattern-matching Python importer), manifest, lit tests |
| gemmini-refactored (xDSL) | `dialect.py` (semantic and packed forms) → `dialect/tile`, `dialect/isa`; `conversion/from_interface.py` → `conversion/input_to_tile`; `conversion/to_llvm.py` → `conversion/isa_to_llvm`; `TUNING_KNOBS.json` → `global-opt/heuristics` | It is mostly a kernel library: replace the `Golden*` kernels with general lowerings so the probe passes |
