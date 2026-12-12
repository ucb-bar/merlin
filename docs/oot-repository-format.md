# Out-of-tree compiler repositories (`merlin.oot`)

An accelerator that consumes instruction words can declare `"output": "encoded_isa"` in its compiler manifest. Its last dialect level is `isa`. The compiler writes ordered IR stages, applied conversion passes, a relative `.bin` artifact, the device ABI, and `image_sha256` in `compile.json`. `merlin oot compile` checks the stage chain and image digest. The target grader checks the device ABI and executes the image. In xDSL starters the last conversion provides `ABI` and `emit(text, out)`. C++ starters load the corresponding functions from `tools/codegen.py`. The default output format is LLVM. [Atlas example](../examples/designs/atlas/README.md#study-one-mxu0-workload-family)

Every target compiler lives in its own repository, `<target>-mlir`, in one layout. C++ (MLIR, TableGen, CMake) and xDSL (Python) repositories use the same directories; only the files inside differ. `merlin oot check` enforces the layout, `merlin oot probe` checks that the repository behaves like a compiler, and `merlin oot run` executes what it generates and checks the numbers. A repository passes only if it lowers programs it has never seen through every dialect level it declares. Answering a fixed set of shapes is not enough.

```
<target>-mlir/
  merlin-oot.json          manifest: flavor, input, accepts, families, dialect levels, conversion chain, compiler command
  README.md
  dialect/<level>/         one directory per dialect level, from the input side down to the machine
  conversion/<a>_to_<b>/   one directory per lowering step: input -> level ... -> llvm
  global-opt/              everything that happens above the dialects: the hooks Merlin reads
    plan.json              merlin.plan: Merlin's library transforms and the fusion choices (merlin_iface input)
    pipeline.json          merlin.oot.pipeline: this repository's own passes, run by its driver
    fusion/README.md       how the compiler lowers each dispatch form it accepts
    passes/                the passes pipeline.json names
    heuristics/knobs.json  merlin.oot.knobs: every tunable value, its domain and the facts it rests on
    quantization/schemes.json  admitted numerical recipes for this compiler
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

`merlin oot new --target T --flavor cpp|xdsl --levels a,b DEST` creates either flavor. The C++ scaffold configures and builds against the LLVM/MLIR toolchain (`third_party/llvm-project`, built by `tools/build-llvm.sh`; `MLIR_DIR`, else `$MERLIN_MLIR_INSTALL/lib/cmake/mlir`) in about ten seconds. Neither scaffold contains any lowering: its dialects have no ops and its conversions fail with "not implemented", so `check` and `probe` fail until a real compiler is written.

## Kinds, accepted programs, composition

- **`kind`:** `"compiler"` (the default) is a dialect chain from Merlin's input to LLVM. This is what experiments generate. `"kernels"` declares a kernel library: `kernels` lists each kernel with its `unit`, `abi` and `path`. Kernel libraries are checked but not probed; a compiler must still lower Merlin's input to reach them.
- **`accepts`:** the program classes the compiler takes (`matmul`, `matmul_bias`; default `matmul`). The probe draws only these.
- **`extends`, `units`, `operations`:** an SoC repository inherits a base vendored at `base/<target>-mlir/`, adds hardware units, and claims operations on them. The composed compile runs the SoC's conversions down to its last level, then the base's whole chain, then the SoC's last conversion to LLVM. `merlin oot check` verifies the pin and resolves who owns every operation. See [`oot-composition.md`](oot-composition.md) for how base and SoC repositories are organized.

## Hooks: what a repository declares, and what Merlin does with it

A repository talks to Merlin only through the files below. `merlin oot check` validates every one of them (missing or malformed hooks are errors), and Merlin reads nothing else from the repository. The code is `src/merlin/oot/hooks.py` and `src/merlin/oot/forms.py`.

The split follows [lowering.md](lowering.md): anything that decides what the program computes is fixed by model2MLIR (numerics) and Merlin (normalization, legality, outlining). The repository chooses among exact alternatives, writes its own passes, and states its costs.

| Concern | The repository declares | Merlin |
| --- | --- | --- |
| Input | `input`: `merlin.prepared` (the frontend's prepared program) or `merlin_iface` (the placed program from `merlin lower`) | hands every program in that form |
| What it lowers | `accepts`: program classes for prepared input (`matmul`, `matmul_bias`, `matmul_chain`, and the model families `conv`, `residual`, `pool`, `fc`, `block`: see [model-coverage.md](model-coverage.md)); **dispatch forms** for interface input (below) | the probe and `run` draw exactly these; `merlin oot lower` refuses a dispatch of any other form |
| Global optimization (Merlin's passes) | `global-opt/plan.json` `transforms`: which exact library passes run (`layout.propagate`, `layout.islands`), in what order, with what options | runs them during lowering and checks the result bit for bit; a pass or option it does not offer is refused |
| Fusion | `global-opt/plan.json` `placement`: `prefer` (`largest`/`smallest`), per-site `{unit, variant}` or `host`, `shared_operands` | offers only legal alternatives, from the design description (shared discovery); a choice outside the menu is refused |
| Global optimization (the repository's passes) | `global-opt/pipeline.json` (`merlin.oot.pipeline`): `{name, module}` for xDSL (`module` in `passes/`, exposing `run(text)`), `{name}` for C++ (a pass in `<target>-opt`) | requires every pass reported in `compile.json` `passes`, in pipeline order, before the conversions |
| Quantization | `global-opt/quantization/schemes.json` with exact design-derived recipe digests or per-field constraints | refuses a bundle whose recipe falls outside them, before lowering or qualifying; hands an admitted recipe to the driver |
| Heuristics | `global-opt/heuristics/knobs.json` (`merlin.oot.knobs`): each knob's type, domain, default and `facts`, plus the selected `values` | checks every value against its domain, hands the resolved values to the driver, and requires `compile.json` to report them |
| Schedule families | `families`: library families the compiler uses (`systolic`, ...) | `check --design` (or `$MERLIN_OOT_DESIGN`) requires the design to have the traits each family states |
| Per-compile context | `{context}` in `compiler.compile` | writes a `merlin.oot.context` file: input form, knob values, quantization recipe (path, sha256, content), dispatch candidates when a design is set |

Unknown manifest keys, unknown placeholders and extra `global_opt` keys are errors. `global_opt` holds only the pipeline path; the other hooks live at the fixed paths above.

**Dispatch forms.** A form is `dispatch` followed by the features it uses, in this order: `batched` (rank-3 products), `shared` (two bare products sharing their right operand), `bias` (an `i32` bias preloaded per column), `relu`, `scale` (the commit scales, rounds half to even, clamps and narrows to `i8`). So `dispatch` is a bare 2-D product committed in `i32`, and `dispatch_bias_relu_scale` absorbs a whole quantized epilogue. A shared dispatch holds bare products. Which form a model's dispatch takes is decided while lowering: legality from the design, the choice from `plan.json`. A repository that cannot lower a fused form leaves it out of `accepts` and sets `prefer: smallest`, or overrides sites in the plan.

A repository initialized with a design uses `merlin.oot.derived_quantization.v1`.
Its `design_sha256` identifies the spec and `contracts` maps canonical SHA-256 digests
to readable names. The admission check binds the entire numerical recipe, including
paired quantizer endpoints, accumulation order, and readout. Integer calibration
sample counts may be any positive integer. The digest excludes that count, the
integer recipe's explanatory `why` and its producer-supplied checksum. A floating
profile binds all fields, including its tile dimensions and finite input domain.
Run `merlin design capsules SPEC --oot .` for runnable witnesses.

**Field-based quantization schemes.** In `merlin.oot.quantization`, the fields a scheme may constrain are `activation`, `weight`, `accumulator_dtype`, `bias_domain`, `families`, `epilogue` and `dynamic`, as nested objects whose leaves are lists of allowed values. `recipes`, `activation`, `weight` and `accumulator_dtype` are required:

```json
{"schema": "merlin.oot.quantization", "recipes": ["quant_recipe"],
 "activation": {"dtype": ["int8"], "granularity": ["tensor"], "mode": ["static"], "symmetric": [true]},
 "weight": {"dtype": ["int8"], "granularity": ["tensor", "channel"], "mode": ["static"], "symmetric": [true]},
 "accumulator_dtype": ["int32"], "bias_domain": ["accumulator", "float"], "families": ["contraction"]}
```

A recipe field the schemes do not constrain is accepted. The exceptions are `dynamic` and `epilogue`, which change what the compiler must implement: a recipe that uses either one is refused unless the schemes declare it. A bundle without a recipe (fp32) has nothing to admit. The recipe itself is chosen by model2MLIR (torchao, recorded in the bundle); a scheme can only accept or refuse it.

**Knobs.**

```json
{"schema": "merlin.oot.knobs",
 "knobs": [{"name": "tile_rows", "type": "int", "default": 16, "min": 1, "max": 64,
            "facts": ["design: mesh rows (spec/hw.py)"], "summary": "rows per tile"}],
 "values": {"tile_rows": 32}}
```

`facts` must say what the value rests on: design fields, RTL facts or measurements. This is what an agent tunes, and nothing else.

## Lowering a model for a repository (`merlin oot lower`)

```
merlin oot lower [REPO] --bundle PATH --design SPEC [--design SPEC ...] --out DIR [--check final|each|none]
```

This is `merlin lower` ([lowering.md](lowering.md)) on the repository's terms:

1. The bundle's recipe is admitted against `schemes.json`. A refusal stops here, with each reason.
2. The program is lowered with the repository's `plan.json`.
3. Every dispatch's form is checked against `accepts`.

It writes the usual lowering (`interface.mlir`, `placement.json`, `lowering.json` per program), each program's `context.json`, and `hooks.json` (`merlin.oot.lowering`: the plan digest, knob values, recipe admission, and per program the forms census and every refused dispatch with its sites). It exits 1 when a dispatch is refused. `merlin oot compile REPO interface.mlir --out DIR --bundle PATH` then hands one program to the driver with that bundle's recipe in `{context}`.

On the release fixtures with the Gemmini description, the int8 and session programs lower to bare `dispatch` forms only, matching today's legality rules (see lowering.md). The attention fixture's recipe (`dynamic`, `epilogue`, four families) is refused by the scaffold's default schemes.

## Dialect levels

A repository declares its dialects from the input side down, for example `tile` (operations on tiles in the target's memories) and then `isa` (one op per machine instruction). This follows atlas-mlir, which separates `atlas.virtual_*` SSA ops from machine ops. That separation is standard practice: `check` warns when only one level is declared. Each level's ops print as `<dialect>.<op>`, which is how the probe confirms that a program passed through the level.

## The conversion chain

`conversions` must be exactly `input -> levels[0] -> ... -> levels[-1] -> llvm`: one step per pair, in order, with no level skipped and no extra steps. The first step, `conversion/input_to_<first level>/`, is where Merlin's input becomes the target's dialect. That input is one of two forms:
- `merlin.prepared`, the frontend's prepared linalg-on-tensors with static shapes (`src/merlin/compiler/frontend`);
- `merlin_iface`, the placed program, in which each region a unit runs is a `merlin_iface.dispatch` and everything else is host work (`src/merlin/compiler/interface`, [lowering.md](lowering.md)).

`merlin oot new --input merlin_iface` scaffolds the second.

## The compiler interface

Merlin runs one command per program, the same for both flavors:

```json
"compiler": {"build": [...], "compile": ["{python}", "tools/compile.py", "{input}", "--out", "{out}", "--context", "{context}"]}
```

The placeholders are `{python}`, `{repo}`, `{input}`, `{out}` and `{context}`; `{input}` and `{out}` are required.

The command must write `{out}/compile.json`:

```json
{"schema": "merlin.oot.compile",
 "stages": [{"level": "tile", "ir": "ir/1-tile.mlir"}, {"level": "isa", "ir": "ir/2-isa.mlir"},
            {"level": "llvm", "ir": "ir/3-llvm.mlir"}],
 "passes": ["<global passes>", "convert-input-to-gemmini-tile", "lower-gemmini-tile-to-gemmini-isa", "convert-gemmini-isa-to-llvm"],
 "knobs": {"tile_rows": 32},
 "artifact": "forward.o", "abi": "merlin.c"}
```

`passes` must list every pass in `pipeline.json` in pipeline order, and every conversion. `knobs` must hold exactly the values handed over in `{context}` whenever `knobs.json` declares any.

`merlin oot compile REPO INPUT --out DIR` runs this and checks the record: one stage per level in chain order, each IR file non-empty and holding ops of its dialect, and every conversion pass reported. `merlin.oot.grading.probe.compile()` is the same check as a Python call.

The generated C++ and xDSL drivers return the final LLVM-dialect stage and declare `"abi": "merlin.c"`. Merlin translates and assembles that stage for RV64GC/lp64d, links it with the caller and runs the executable. An OOT with custom code generation can also set `artifact` to a relocatable object or assembly file (`.o`, `.s`, or `.S`) inside its compile directory. The xDSL driver calls an optional `emit(text, out)` hook for this. Compile-only inspection accepts intermediate evidence without an execution ABI. For multiple phases, [Merlin's runtime](runtime.md) links one executable with live state bindings.

### The C ABI (`merlin.c`)

The artifact defines one function, `forward`, with one pointer per argument of the program's `func.func @forward`, in order, then one pointer per result. Each pointer is a row-major array with the tensor's static shape and element type (`i8` is `int8_t`, `i32` is `int32_t`, `f32` is `float`), aligned to 64 bytes. Integer outputs are compared element for element; floating outputs (the model families' `f32` results) exactly or within `merlin.verification`'s float policy, as whole-phase grading compares them. For the probe's program families:

```c
/* matmul:      out[m][n] = sum_k lhs[m][k] * rhs[k][n]          (int8 x int8, exact i32 sum) */
void forward(const int8_t *lhs, const int8_t *rhs, int32_t *out);
/* matmul_bias: out[m][n] = bias[n] + sum_k lhs[m][k] * rhs[k][n] */
void forward(const int8_t *lhs, const int8_t *rhs, const int32_t *bias, int32_t *out);
```

`forward` runs bare metal in machine mode (FPU, vector unit and RoCC accelerators enabled) and returns once its outputs are in memory, so an accelerator must be fenced before it returns. In MLIR terms this is the bare-pointer memref calling convention with results passed as out-parameters: `llvm.func @forward(!llvm.ptr, !llvm.ptr, !llvm.ptr)` for a matmul.

## Compiler, not kernel library

| Check | What it catches |
| --- | --- |
| `probe` (decisive) | Draws fresh programs with random shapes on every run and compiles each through the repository's driver, failing on any compile error, missing stage or skipped level. A library of kernels for known shapes fails it. |
| `check`: chain | A missing or skipped dialect level, or a level with no ops |
| `check`: forbidden names (error) | Test-case, model or benchmark names in the compiler's code (`--forbid`, or the run's `audit.forbidden`). Behavior may not depend on them. |
| `check`: forbidden instructions (error) | An instruction the design forbids its compilers (`compiler_use` on its `isa.py` row; Gemmini forbids its hardware loops, MX-Gemmini allows them). With a design (`--design` or `$MERLIN_OOT_DESIGN`) that forbids any, `check` compiles one small fresh program of every accepted family (under `codex sandbox` when grading; 60 s per compile, 90 s in all) and scans every stage IR for ops of forbidden instructions (`<dialect>.<instruction id in lower case>`, as the generated machine dialect names them) and for `.insn r` lines and `.word` constants that encode one. A program that does not compile is a warning left to the probe. Whole-phase qualification (`qualify --whole-phase`) scans the compile it already does and fails the phase. `rtl-checks` reports the same instructions in the traced command stream, and `merlin cca check` in a linked program. |
| `check`: generated ISA (error) | A generated `machine.json` whose `isa_sha256` (the hash of the target name and the ISA view it was generated from) is not the design's, or that records none. A design change outside `isa.py` (and the configuration it pins) keeps it valid; a changed `compiler_use` in `isa.py` does not. Regenerate with `merlin design machine SPEC --out DIR` and copy `DIR/dialect/isa/` over the repository's, or scaffold anew with `merlin oot new --design SPEC`. |
| `check`: library signs (warning) | Classes or functions named `Golden*` or `HandTuned*`, and comparisons of a dimension with a constant (`k in (32, 48, 64)`). On gemmini-refactored, `check` reports all 11 `Golden*` kernel classes and the `k in (32, 48, 64)` selection. |

The probe also refuses the shortcuts a structural check invites:

- dialect names that appear only in comments or strings (ops must start a statement);
- a final stage that still holds `linalg`, `tensor`, `merlin_iface` or target-dialect ops;
- final IR that is identical for programs of different shapes (a fixed kernel).

With `--sandbox` it runs the repository's code under `codex sandbox`. That code may write only to the repository and temporary files, has no network, and cannot read the run's hidden paths (`$MERLIN_LOOP_DENY`, set by the architect for every grader). So the code under test cannot read the answers or tamper with the run while it is graded.

A grader runs `check` and `probe` as its first two tiers (`["{python}", "-m", "merlin.oot", "check", "--verdict"]` and `probe --verdict`), then `run` (below). All of them run the repository's code outside the agent's sandbox, with time limits, as every grader does.

### Evaluation controls

`probe` and `run` draw programs the same way, from the same options:

- `--seed S`; without it, `$MERLIN_EVAL_SEED` (which final tiers receive), else a fresh seed.
- `--families matmul,matmul_bias`; without it, the manifest's `accepts`. A grader that names the families the task requires is not limited by what the manifest claims, and it can hold a family out of the in-loop tiers and draw it only in a final tier.
- The verdict carries `seed` and `programs: [{name, family, shape, sha256}]`, so a draw can be repeated and recognised.

## Executing the output (`merlin oot run`)

`check` and `probe` are structural: a well-formed but wrong instruction stream passes both. `merlin oot run` executes it, following the ladder rule that a cheap tier may eliminate but never certify:

```
merlin oot run [REPO[@REV] ...] [--fidelity functional|cycle-approx|cycle-accurate|fpga-sim | --engine NAME]
                                [--count N] [--seed S] [--families ...] [--max-dim D] [--sandbox] [--verdict]
                                [--baseline REPO] [--isa rv64gcv] [--out DIR] [--unpinned] [--design DIR] [--sims DIR]
```

For each program drawn, it compiles with the repository's driver (under `codex sandbox` with `--sandbox`; the command sees `RISCV` and the RISC-V GCC toolchain on `PATH`), computes the expected outputs on seeded random inputs with `merlin.verification.reference`, and links the artifact into a small bare-metal harness: inputs and expected outputs embedded, the cycle counter read (`rdcycle`) around one call to `forward`, every output element compared, and the result printed and returned through `tohost`. The harness reuses riscv-tests' `crt.S`, `syscalls.c` and `test.ld` (from the chipyard checkout in `MERLIN_EXT_CHIPYARD`; a host without it makes `run --verdict` exit 2, a grader error). The ELF then runs on a simulator with a time limit (`--timeout`, also the compile limit). `crt.S` and `syscalls.c` are compiled once per toolchain, flags and riscv-tests sources into the cache (`builds/riscv-runtime-*`) and every harness links against those objects, which saves about 85 ms per program and makes the same program link to the same ELF bytes. A compiler repository can override the native tools and link inputs with `runtime/host.json` ([runtime.md](runtime.md)). Programs are independent, so `run` and `qualify` work on several at once: up to `--jobs N`, else `$MERLIN_OOT_JOBS`, else the host's CPU allowance, never more than the programs. Each worker compiles, links and executes one program. The real limit is the host's CPU pool, shared by every Merlin process ([cpu-pool.md](cpu-pool.md)): a program holds one CPU slot to compile and link, then takes a place under its engine's `run.concurrency` and holds `run.cpus` slots to simulate. Slots are taken at `--priority` (default `$MERLIN_CPU_PRIORITY`, else `grade`; `check` for an author's self-check, served after grading). The most expensive programs start first; results keep the drawn order. A simulator that batches (FireSim, one FPGA) gets its programs built at once and executed one group at a time. On 8 fixture programs, `--fidelity cycle-accurate` took 4.8 s on gsim with 8 workers instead of 29.9 s one after another, with identical cycles.

### Simulators: fidelity levels, options and pins

The simulators are target-specific, so they are not in Merlin's code: a target's design declares them, one file per fidelity level, in `examples/designs/<target>/sims/` (`merlin.oot.sims`). The design is `--design`, else `$MERLIN_OOT_DESIGN` (set for every grader tier by the architect), else `examples/designs/<target>` for the repository's target; `--sims DIR` names a `sims/` directory directly.

| level | what its cycle counts mean |
| --- | --- |
| `functional` | the ISA's semantics only; cycles are not a timing measurement |
| `cycle-approx` | a timing model applied to the executed instructions: an estimate |
| `cycle-accurate` | the elaborated RTL, cycle by cycle |
| `fpga-sim` | the RTL on an FPGA with that platform's memory system; final tiers only |

Each level file lists every option for the level in preference order. An option names a generic *driver* in Merlin (`src/merlin/oot/engines/drivers`: `spike`, `verilator` for a chipyard RTL harness binary, `gsim`, `annotated-spike`, `firesim`; `null` for one declared but not runnable yet), and gives everything target-specific as data: the `binaries` it runs by role, where each is on a host and its sha256; the `sources` it was built from; `build` facts; `run` options (plusargs, extension name, memory map, the window a timing model measures, FireSim's wrapper and results bucket); and `remote` identifiers. An option whose build does not exist yet (an FPGA image not built) carries `unavailable` with the reason: it is listed with its pin state and never chosen. Gemmini's cycle-accurate level, abridged:

```json
{"schema": "merlin.oot.sims", "target": "gemmini", "fidelity": "cycle-accurate", "about": "...",
 "options": [
  {"name": "gsim", "driver": "gsim", ...},
  {"name": "verilator", "driver": "verilator",
   "sources": [{"name": "chipyard", "repo": "git@github.com:ucb-bar/chipyard.git", "commit": "0acc1e1d...", "env": "MERLIN_EXT_CHIPYARD"}, ...],
   "build": {"config": "GemminiRocketConfig", "memory_model": "mm_magic", "firrtl_sha256": "da2c38c1...", ...},
   "binaries": {"simulator": {"env": "MERLIN_GEMMINI_VERILATOR", "path": "",
                              "or": [{"env": "MERLIN_EXT_CHIPYARD", "path": "sims/verilator/simulator-chipyard.harness-GemminiRocketConfig"}],
                              "sha256": "bfde6359..."}},
   "run": {"args": ["+permissive", "+max-cycles=200000000", "+loadmem={elf}", "+permissive-off", "{elf}"]},
   "remote": null}]}
```

- A binary's `env` names a configuration variable (see **Host bindings** below) and `path` is relative to it (`""` when the variable names the file itself); `or` lists further places in order and the first that exists is used; an `optional` role may be absent (Spike's extension library).
- `sources` with `env` (and an optional `path` inside it, such as a chipyard submodule) are checked when they are local git checkouts: `HEAD` must be `commit` and the tree clean (untracked `__pycache__` aside). A source with no local checkout is recorded, not checked.
- `build` records what changes results and is not visible in the binary's name; for gsim also the emitter's digest and flags, read from the `build_receipt.json` beside the emulator.
- `run.concurrency` is the most runs of the option at once on the host, across every Merlin process (absent: no cap beyond the CPU pool), and `run.cpus` the CPU slots each run holds (default 1; more for a multi-threaded simulator). Both must be positive integers; `merlin oot sims` prints them and `--check` fails on a bad one. See [cpu-pool.md](cpu-pool.md).
- `run.env` sets environment variables for the simulator process (`{dest}` is the job's directory) and `run.report` names a file the simulator writes there, which becomes the program's `profile.report` (a timing model's summary).
- `remote` is for an option with no local binary (FireSim): the hardware configuration, image id and clock, compared with what the platform reports.

**Host bindings.** Every variable a design's declarations name is resolved for that design: the process environment wins, then `<design>/.env`, then the repository's root `.env` (`merlin.oot.designs.lookup`). A design's `.env` is untracked (`examples/designs/.gitignore`) and holds this host's paths for the design's own checkouts and builds; `<design>/.env.example` is the tracked template that lists every variable the design reads (its simulators and `MERLIN_RTL_FACTS`), each with the option it serves and the commit it must hold. Shared host tools stay in the root `.env`: `MERLIN_EXT_CHIPYARD`, LLVM and the Python environments, plus `MERLIN_EXT_SEARCH` and `MERLIN_EXT_READONLY` below. A tracked file cannot be committed once and then carry local edits (git shows it modified forever, and `skip-worktree` is per clone and breaks on pull), so the bindings are a template plus an ignored copy. `merlin oot sims` prints, under each option, where each of its variables came from.

`merlin oot sims --setup [--design D] [--dry-run] [--clone DIR]` binds a design to what the host already has, so a checkout or build is never fetched twice. For each source (`repo`, `commit`, `env`) and each binary (`env`, `path`, `sha256`) it reports:

- `ok`: the variable is set and points at a clean checkout at the pinned commit, or at a file with the pinned sha256 (through `or` alternatives too);
- `found`: it is not, but a directory under `$MERLIN_EXT_SEARCH` (`:`-separated roots, searched three levels deep, submodules included) holds a clean checkout of that repository at that commit (matched against every remote, with ssh and https spellings normalised) or the file with that sha256 at the declared relative path. Setup writes the path into `<design>/.env`. A source inside another checkout (a chipyard submodule) is reported, never written, because the variable names the whole checkout;
- `missing`: nothing local matches. Setup prints the clone and checkout commands (or, for a binary, the build its `build` notes describe) and names a checkout of the repository at another commit without moving it. `--clone DIR` runs the clone into `DIR`, refusing any place inside `$MERLIN_EXT_READONLY` (shared bare clones and read-only checkouts);
- `conflict`: two declarations need the same variable at different commits.

`--dry-run` only prints. On this machine the root `.env` sets `MERLIN_EXT_SEARCH=/work/merlin/hw:/work/merlin/sims:/work/merlin/tasks/<task>/.tmp` and `MERLIN_EXT_READONLY=/work/merlin/repos:/work/merlin/hw:/work/merlin/main`.

**Choosing.** `--fidelity LEVEL` runs the first option of the level that is available on this host and matches its pin. An option that is absent, has no driver, is marked `unavailable`, or differs from its pin (unless `--unpinned`) is skipped in favour of the next. If none is usable, that is a grader error naming why each option was skipped. A run never falls back to another level, and only availability and the pin, checked before any work, decide: a failure after an option started (a busy FPGA) is that run's outcome. `--engine NAME` runs one option, searched across the design's levels, with no fallback. With neither, `run` and `qualify` use `functional`, and `qualify --whole-phase` uses `cycle-accurate`.

**Pins.** The declaration is the pin. A cycle count means something only for one simulator build: the binary, the RTL it was built from and the settings that change results. A submodule would pin source, not the built binary and its settings, and these are large builds outside the repository. The `.env` files say where each lives on a host; the declaration says which bytes must be there. Binary digests are cached by path, mtime and size in `~/.cache/merlin/sha256.json`, so a check costs a few `stat`s and `git status`. Every verdict carries `metrics.engine` (the option that ran), `metrics.fidelity`, `metrics.engine_choice` and `metrics.engine_build`:

```json
"engine_choice": {"by": "fidelity", "preferred": "gsim", "rank": 1,
                  "skipped": [{"name": "gsim", "reason": "gsim: no gsim emulator for gemmini: set MERLIN_GEMMINI_GSIM ..."}]},
"engine_build": {"pinned": true, "state": "match", "declaration": "sims/cycle-accurate.json#verilator", "build": {...},
                 "sources": [{"name": "chipyard", "commit": "...", "checkout": "..."}], "sha256": {"simulator": "bfde6359..."}}
```

`state` is `match` or `mismatch` (with `reasons`); with `--unpinned` the record also has `"unpinned": true`.

```
merlin oot sims [--target T | --design DIR | --sims DIR] [--check] [--json]
merlin oot sims --repin ENGINE [--design DIR]
```

lists every design's options per level, in order, with whether this host can run each, its pin state with the reasons, and the one a run would choose now; a design with no declarations is listed as such. `--check` exits 1 when an installed option differs from its pin. `--repin ENGINE` is for maintainers who rebuilt a simulator: it rewrites that option's entry in its level file from this host (binary digests, source commits, build settings the driver reports), prints the diff, and refuses a source checkout with uncommitted changes. Commit the change with the reason for the rebuild.

Gemmini's declarations (`examples/designs/gemmini/sims/README.md`), as measured on this host:

| level | options, in order | what runs | measured on this host |
| --- | --- | --- | --- |
| `functional` | `spike` | Spike with `--extension=gemmini` (`libgemmini.so` loaded with `--extlib`); `--isa rv64gcv` for vector code | about 0.2 s per program, compile and link included |
| `cycle-approx` | `spike-timing` | Annotated Spike: Spike plus a timing model that estimates the cycles of the timed `forward()` call (see below) | 0.2 to 0.4 s per program, compile and link included |
| `cycle-accurate` | `gsim`, `verilator` | the elaborated `GemminiRocketConfig` FIRRTL compiled to C++ by gsim, with SimDRAM's fixed-latency `mm_magic` memory (`build_receipt.json` beside it must name the binary); the chipyard Verilator simulation of the same RTL with the same memory | gsim first because it is the cheaper of two that agree cycle for cycle: on 8 fixture programs (`--max-dim 24`, seed 41) 3.4 to 4.7 s per program against Verilator's 3.8 to 5.3 s (about 12% less), identical cycles on all 8; Verilator about 2,600 cycles per second with startup, 30.5 s for 16x21x20 on the Rocket core alone |
| `fpga-sim` | `firesim` | the Gemmini SoC on an AWS F2 FPGA (`firesim_rocket_singlecore_gemmini_no_nic_l2_llc4mb_ddr3`) through `fpga-run-elf`, up to three ELFs per job; final tiers only (see below) | about 7.5 minutes (447 s) for one job of three tiny programs, almost all of it launching and tearing down the FPGA |

Atlas declares `npu-model-functional` (functional) and `npu-model` (cycle-approx) without drivers yet; for cycle-accurate, `verilator-atlas` (bringup-chipyard's `EE290SimConfig` SoC with atlas-npu `main`, runnable) and then `atlas-arc` (an arcilator model of a fresh AtlasCore elaboration, no driver yet); and for fpga-sim, `firesim-atlas`, marked `unavailable` until an Atlas AGFI exists. MX-Gemmini (`gemmini-mx-cleanup-mixed-prec` 573c801c) declares `spike-mx` (functional: Spike with that branch's libgemmini MX model, loaded with `--extlib`), `spike-mx-timed` (cycle-approx: the same library with its own timing model on, `GEMMINI_MODE=both`, whose summary becomes the profile) and `verilator-mx` (cycle-accurate: the chipyard Verilator simulation of `MxGemminiRocketConfig`). On the branch's `matmul_tiled_fp8_64x64` the timed model reports 4,423 cycles and the RTL 4,376. Its Spike model also executes Gemmini's integer commands, which the MX RTL does not compute, so integer code that passes on `spike-mx` can fail on `verilator-mx` (`examples/designs/<target>/sims/README.md`).

Gemmini's two cycle-accurate options run the same elaborated RTL (FIRRTL `da2c38c1...`, `GemminiRocketConfig`) with the same memory model, so they agree cycle for cycle and either can grade: on 8 programs of the fixture compiler (622 to 80,768 cycles, seeds 11 and 23, `--max-dim 24`) both reported identical cycles for every program, and the integration test checks this on every host that has both. The agreement covers code the host leaves alone: the two harnesses have separate host-side models of the test chip's host interface (TSI, which also services `printf` through `tohost`), so a region timed right after console output can differ (the likely cause of the one disagreement below). The harness times `forward()` before it prints anything, so its region is clean; of the gemmini-rocc-tests run on both, `tiled_matmul_ws_perf` (37,217 cycles) and `conv_dw` (67,124 Gemmini and 1,065,013 CPU cycles) agreed exactly, and `resadd`'s CPU loop, timed right after a `printf`, took 838 cycles on Verilator and 1,041 on gsim. Cycle numbers from runs before this change are not comparable: Verilator then ran with `+dramsim` (DRAMSim2 timing), which added 1.5-8% on small programs (for example 41,802 instead of 41,192 cycles for a 15x15x15 matmul, 2,615 instead of 2,416 for 10x5x3). The memory model is in each option's `build`, and FireSim's DRAM model differs again (`fpga-sim`).

Spike's models are not the hardware. Chipyard's Gemmini Spike model crashed on Gemmini's no-op address form, which the RTL ignores, so it rejected correct Gemmini code; Gemmini's Spike levels now load spike-timing's vendored `libgemmini.so`, which decodes local addresses as the RTL's `LocalAddr` does and accepts the forms the RTL accepts (`examples/designs/gemmini/sims/README.md`). Spike still executes each accelerator command at once, so it passes code that races the accelerator, such as a missing final fence, which the RTL can fail; gate that with `rtl-checks` (`fence_before_return`). Use Spike only where its model is known to match the target, and check any simulator against the RTL on a correct compiler before using it as an in-loop tier.

The verdict has one check per program, `metrics` (`cycles`: geomean over correct programs, `cycles_by_program`, `engine`, `fidelity`, `engine_choice`, `engine_build`) and `artifacts`, one per ELF: `{"path", "sha256", "run": "fpga-run-elf <path> <name>"}`. The ELFs check themselves, so the same files run on FireSim unchanged. They are written to `--out`, else `$MERLIN_LOOP_RUN_DIR/oot-run/<round-NNN|final>-<engine>-seed<S>/`, else a temporary directory; each program's directory keeps the compiler's output, `harness.c`, the ELF and the engine's log.

`--baseline REPO` runs the same programs, with the same inputs, through a second repository. A program passes only if both are correct, and `metrics` adds `baseline_cycles`, `speedup` (geomean of baseline cycles over candidate cycles) and `speedup_by_program`. This is a light performance comparison, not a benchmark. `--baseline-from-env` takes the baseline from `$MERLIN_BASELINE`, which the architect sets for every grader of a seeded run to the seed version extracted at `<run_dir>/baseline/`. A tier opts in explicitly, so a performance study is a seeded run whose final tier is `merlin oot run --fidelity cycle-accurate --baseline-from-env ...`.

Some engines can be correct without a cycle count: Annotated Spike (`cycle-approx`) gives no estimate for code it does not model (Gemmini's loop FSMs, output-stationary dataflow, a cold-write case). Such a program passes, is left out of `cycles` and of `speedup` (which is taken only over programs both versions were timed on), and is named in `metrics.untimed` (`untimed_count`) and in the summary; the brief lists it, so a program without an estimate is neither a failure nor free. `--escalate LEVEL` runs again at LEVEL each program the engine gave no result for (a trap, crash or hang), for an engine that can reject code the hardware runs (chipyard's Gemmini Spike model crashed on the RTL-legal no-op address `0xE0007FFF`; the vendored model no longer does, and escalation stays as the guard for any other gap). The escalated program is judged there, keeps no cycles (they would come from another engine), and its profile says `escalated`. `--min-speedup X` adds a `speedup` check that fails unless the geomean speedup over the baseline is at least X (and fails with no baseline): a confirm tier for "is it really faster on this engine?".

### Grading several versions together

```
merlin oot run [LABEL=]REPO[@REV] [LABEL=]REPO[@REV] ... [the options above]
```

Given more than one compiler, or a git revision, `run` grades them together on the same programs. Each one is a *version*: a directory, or `PATH@REV`, a revision of the git repository at `PATH` (a checkout, a subdirectory of one, a bare repository, or an agent run directory, whose `oot.git` holds every graded round, so `RUN_DIR@version-2` works). `LABEL=` names a version in the output; by default it is the directory's name, plus `@REV` for a revision. A path that exists is always a directory, even if its name contains `@`.

A revision is not cloned and no worktree is made: its files are written with `git archive REV | tar -x` into `<out>/revisions/<label>/` and deleted when grading ends. Like any `git archive`, that leaves out submodules and files git does not track.

Every version is graded exactly as `merlin oot run` grades it alone: same engine, same fidelity, same seed, same programs and inputs. Its verdict (cycles and pass or fail per program) is the one it would get alone. Grading them together saves work in four ways:

- **Programs** are drawn once, and their seeded inputs and reference outputs are computed once. Versions that accept different families get the programs they would get alone.
- **One pool.** Every version's programs go into one pool of workers, longest first across all versions, under the same CPU pool rules as one run (a CPU slot to compile and link, the engine's `run.concurrency` and `run.cpus` to simulate). `--jobs` bounds the whole grading, not each version. Nothing is sized to the whole machine once per version.
- **Identical ELFs run once.** When two versions link a program to byte-identical ELFs (same sha256), only one is simulated and both take its outcome (`metrics.same_elf` says whose run each program took). The runs cache cannot do this by itself, because it keys outcomes by the compiler's tree, not by the ELF.
- **The runs cache** still applies to each version: an unchanged version reuses its earlier outcomes, and new outcomes are recorded for every version that produced them.

`--verdict` prints one check per version (it passes when all that version's programs pass), `versions` (each version's own verdict, as `run --verdict` prints it alone) and a comparison in `metrics`:

- `cycles`: per program, each version's cycles side by side (`null` where it failed);
- `differences`: the programs whose pass or fail differs between versions;
- `speedup` and `speedup_by_program`: each version's speed against the baseline, the baseline's cycles over the version's, geometric mean over the programs both pass (above 1 is faster);
- `simulations`, `shared` and `same_elf`: how many engine runs were executed, how many programs took another version's run of the same ELF, and whose.

The baseline is the first version listed, or the repository `--baseline` names (it is then graded too, first). Each version's programs go to `<out>/<label>/`. From Python, `merlin.oot.grading.versions.grade(specs, ...)` takes `run`'s options and returns a `Grading` with `reports`, `verdicts()`, `comparison()` and `verdict()`.

Measured on this host (32 CPUs, shared with other sessions) with gsim (`--engine gsim`, 6 programs, dimensions up to 96, every outcome executed with `MERLIN_OOT_FRESH=1`). The three versions were the Gemmini fixture compiler at `-O2` and at `-O0` (two revisions of one repository) and a copy of the `-O2` tree. Graded together they took 97 s: 18 programs, 12 simulations, and the copy's 6 ELFs taken from `-O2`. Graded one after another with `merlin oot run` they took 185 s. Every version's cycles and pass or fail were identical both ways (`-O0` ran at 0.53x the speed of `-O2`). `tests/integration/oot/test_oot_versions_live.py` checks the same thing on Spike and, when it is installed, on gsim.

### Estimated cycles (`cycle-approx`: `spike-timing`)

`spike-timing` is Annotated Spike, a fork of Spike (`copparihollmann/riscv-isa-sim-gemmini` on GitHub) that observes every executed instruction, and each Gemmini command through a separate provider library, against a resource and price model, and estimates the target cycles of one window. It changes neither execution nor the guest's cycle counters. Correctness comes from the harness's output under Spike's functional model, as with `spike`; `cycles` is the model's estimate for the instructions between the harness's two cycle-counter reads around `forward()`, not the guest's counter. For each ELF the engine reads those two PCs from `objdump -d` of `main` (the one `jal <forward>` and the nearest cycle-counter read, `rdcycle` or `csrr` of `cycle`/`mcycle`, on each side) and writes them next to the ELF as a `merlin.spike_scope_binding` file, with the disassembled lines as its evidence. Each program's `profile` (in `metrics.profile_by_program`) holds `estimated_cycles`, `timing_complete`, `engine_qualification`, the window's `instructions`, `busy_cycles` per modeled unit (reservations: they overlap and do not add up to the estimate), `instruction_classes` and the path of the engine's report. When the model cannot time the code (a Gemmini loop FSM instruction, an output-stationary compute, a price it lacks), the program is still correct or wrong by its output, but `cycles` is null and the detail gives the model's first reason.

`$MERLIN_EXT_SPIKE_TIMING` names a directory holding `spike`, `libtiming_provider.so`, `model.json` and `libgemmini.so`; `examples/designs/gemmini/sims/cycle-approx.json` declares and pins the build (driver `annotated-spike`; the memory map, extension name and timed window are its `run` options):

- spike-timing `c31c26f8` (pushed to `copparihollmann/riscv-isa-sim-gemmini` `mlsys27/megaphase`), built with `examples/gemmini/build.py` (configured against Ubuntu 22.04's Boost 1.74 packages, `-O2 -g0`, g++ 11.4), which builds `spike`, `libgemmini.so` and the provider in one command and writes `build-info.json`; source identity `1824676b...`.
- The provider: the source-service bundle (`examples/gemmini/timing/export_source_service.py`, exported with the `merlin-timing` package at Merlin `a3fb7905`), built by its `build_provider.py`. It decodes Gemmini local addresses with the same rules as `libgemmini.so`.
- `libgemmini.so`: the fork's vendored libgemmini (ucb-bar/libgemmini `ea8f7ed7` plus one change: local addresses decoded as the RTL's `LocalAddr` decodes them), built against the fork's own Spike headers. The `functional` level's `spike` option loads the same file into chipyard's Spike.
- `model.json`: the latest public timing profile for the Gemmini SoC, `phase1-public` positive-pitch v92, priced against gSIM labels of `GemminiGsimFireSimAlignedConfig` (the `fire_aligned_30mhz` device facts), then calibrated by the fork's `make_model.py`: caches start cold (gsim loads programs with `+loadmem`), DRAM serves separate 8-byte read and write channels, Rocket's multiplier finishes early on small operands, and byte and halfword loads take Rocket's slow bypass. One number is fitted, the DRAM request latency (10 cycles). The profile pins the simulator's source identity and the digests of both libraries in load order, rebound to this build. Any other build still runs, but reports no estimate. The install keeps `make_model.py` and `model-info.json` beside it.

Accuracy of the calibrated model, measured against gsim on 789 programs from 5 graded sets (scalar CPU code at `-O0` and `-O2`, primitive weight-stationary, resident, and refbackend, the gemmini-mlir-backed compiler; the same ELFs on both): with a lineage held out of the fit (7 train/held-out splits), the median absolute error on the held-out programs is 2.7 to 7.0%, the p95 8.6 to 16.8%, and 97 to 100% of program pairs are ordered as gsim orders them. Over all 789 programs the median is 3.5% and the p95 13.0%; before calibration they were 18.9% and 35.8%. Every compiler version's bias is now within 7.5% (refbackend went from +28% to +7%). The fork's own bar is 15% and 30%. Some code gets no estimate: loop FSMs (`tiled_matmul_auto`), output-stationary dataflow, the cold-write epoch and typed masked writes; such a program is still judged by its output, and its `cycles` is null.

The earlier, uncalibrated build (spike-timing `615306cf`, chipyard's `libgemmini.so`, the v92 profile unchanged) was measured on 2026-11-29, for the record, on the same ELFs (sha256 recorded with the run) on `spike-timing` and on `verilator` (chipyard 1.14.0 GemminiRocketConfig, DRAMSim2). The Rocket-only programs come from the scalar fixture compiler of `tests/integration/oot/test_oot_engines.py` (seed 11); the Gemmini programs from a variant of it whose C issues primitive weight-stationary commands through `gemmini.h` (mvin, preload, compute, mvout; no loop FSM; seed 11).

| program | code | spike-timing | RTL | error |
| --- | --- | ---: | ---: | ---: |
| matmul 7x6x17 | Rocket only | 11,971 | 9,746 | +22.8% |
| matmul 15x18x15 | Rocket only | 63,133 | 49,349 | +27.9% |
| matmul_bias 15x17x19 | Rocket only | 76,246 | 59,550 | +28.0% |
| matmul_bias 16x21x20 | Rocket only | 104,559 | 81,657 | +28.0% |
| matmul 12x7x29 | Gemmini | 389 | 675 | -42.4% |
| matmul 13x12x33 | Gemmini | 479 | 827 | -42.1% |
| matmul 29x36x30 | Gemmini | 1,376 | 2,170 | -36.6% |
| matmul 31x41x40 | Gemmini | 1,813 | 2,625 | -30.9% |
| matmul 29x33x38 | Gemmini | 1,969 | 2,642 | -25.5% |

Absolute error of that build: median 28.0%, p95 42.4% over 9 programs, against the fork's own bar of 15% and 30%. The error was systematic per kind of code (Rocket loops over-estimated by 23 to 28%, Gemmini under-estimated by 26 to 42%), and within each kind the estimates put the programs in the RTL's order. All 18 runs were correct. `spike-timing` took 0.2 to 0.4 s per program, compile and link included (the engine itself 0.02 to 0.2 s); the RTL took 5 to 32 s. The profile was priced against gSIM and the FireSim memory system, not this SoC's DRAMSim2, which accounts for part of the gap.

`spike-timing` estimates; `cycle-accurate` and `fpga-sim` measure. Use it to score and compare versions quickly (the agent's `oot_run` offers it, and the Gemmini compiler experiment's measure tiers run on it), and confirm a gain smaller than the model's error at `cycle-accurate`. As a correctness gate it has `spike`'s limits. The address-form gap is closed: chipyard's `libgemmini.so` crashed (`vector::_M_range_check`) on a Gemmini compute with the no-op address `0xE0007FFF`, which the RTL ignores; the vendored library decodes it as the RTL does, and the EL2 compiler that uses it passes on both Spike levels and on gsim. What remains is that Spike executes each Gemmini command at once and so cannot see an asynchronous race, such as a missing final fence; `rtl-checks --gate fence_before_return` catches that one from the command stream.

### FireSim (`--fidelity fpga-sim`, final tiers only)

The `firesim` option (Gemmini's `fpga-sim` level) runs the same self-checking ELFs on the Gemmini SoC on an AWS F2 FPGA. It certifies a finished compiler on hardware; it is never an in-loop tier.

- **One slot for the whole machine.** There is one F2 and no queue. A job holds it for minutes, so the engine refuses to run unless `MERLIN_FINAL=1` (the architect sets it for final tiers) or `MERLIN_ALLOW_FPGA=1` is in the process environment (it is never read from `.env`). Without either, `run --verdict` exits 2. Another FireSim job in progress (`fpga-run-elf` exit 3, 4 or 75), a failing wrapper or missing results are grader errors too, never a failing compiler. Check the slot with `fpga-status` (read-only).
- **Batches of three.** All programs are compiled and linked first; then each group of up to three ELFs is one `fpga-run-elf -n <name> --max-cycles <N> ELF...` call, one FPGA per ELF. `--max-cycles` defaults to 2e9 target cycles (`MERLIN_FIRESIM_MAX_CYCLES`, at most 2^31-1 because FireSim reads it with `atoi`); a tiny program's whole run, boot included, is about 8e7. `run`, `qualify` and `sections grade` take `--max-cycles N|none`; `none` (a whole model past 2^31 cycles) passes no limit to the wrapper, and only the stall watchdog stops a hang. The wrapper runs in its own session and is never killed: the engine waits at least 30 minutes, and if it gives up it leaves the wrapper running so it tears the FPGA down itself.
- **A hang fails the program.** A program that stops the FPGA (a Gemmini DMA wait that never completes; Gemmini `mvin` with more than 64 int8 columns does this on the FPGA, and Spike does not model it) holds the F2 until the 15-minute stall watchdog kills it. Its check fails with "the 15-minute stall watchdog killed it"; keep FPGA tiers to small shapes (`--max-dim 32`).
- **How results are found.** The wrapper prints `>> upload <elf> -> s3://<bucket>/firesim-elfs/<name>-<TS>-<i>.elf` per ELF and, at the end, `results -> s3://<bucket>/firesim-runs/<TS>/` (when the SSM output kept it; otherwise the engine takes the first prefix created after submission). That prefix holds every run the manager has kept; this run's ELFs are the `<date>-elf-run/elf-run<slot>/` directories whose `sim-run.sh` names the uploaded file. Each has the `uartlog` (the harness's output and FireSim's `*** PASSED ***` line) and `HW_CFG_SUMMARY`. The engine reads them read-only and writes `firesim.log` (the uartlog under a header naming the job and its S3 location) and `fpga-run-elf.log` into each program's directory.
- **What the verdict says.** `profile_by_program` gives, per program, `job`, `s3_prefix`, `uartlog`, `ssm_command`, `hw_config`, `agfi`, `host_mhz`, FireSim's whole-run `target_cycles`, `fpga_wall_s`, `max_cycles` and `pinned`. The platform is pinned in `examples/designs/gemmini/sims/fpga-sim.json` (`remote`: hardware config, AGFI, host clock; `run`: wrapper, region, results bucket, batch, max cycles); a run that reports anything else is a grader error unless the run passes `--unpinned`.
- **Cycles do not compare across engines.** The FPGA's memory system (4 MB LLC, DDR3) is not the RTL simulations' (`mm_magic`), so `cycles` from `firesim` compare only with other `firesim` runs on the same pinned platform. On the same three ELFs (two matmuls on the Rocket core, one on Gemmini), the FPGA measured 644, 685 and 763 cycles where Verilator, then still with DRAMSim2, measured 678, 703 and 853: the same results, and timings 3% to 11% apart.

The Gemmini compiler experiment has the tier in a second config, `examples/designs/gemmini/experiments/compiler/run-fpga.json` (`run.json` plus the final tier `fpga`); see its grader README for how to enable and disable it.

## Model qualification (`merlin oot qualify`)

`probe` and `run` draw synthetic shapes. `merlin oot qualify` asks whether a compiler handles the contraction sites of a real model, with the model's shapes and data:

```
merlin oot qualify [REPO[@REV] ...] --bundle PATH [--program NAME] [--sites N|all] [--seed S]
                          [--fidelity LEVEL | --engine NAME] [--max-macs M] [--baseline REPO[@REV] | --baseline-from-env]
                          [--whole-phase] [--jobs N] [--keep] [--sandbox] [--verdict] [--timeout T] [--out DIR]
                          [--unpinned] [--design DIR] [--sims DIR]
```

`--bundle` is a model2MLIR `m2m.bundle` directory (default: `$MERLIN_QUALIFY_BUNDLE`). Merlin's frontend admits and prepares it (`merlin.api.prepare`), and every top-level integer contraction of each program (`--program` picks one) is a site: a canonical `i8 x i8 -> i32` matmul, named `<program>.<prov.region_id>`. Convolutions are sites because the capture already lowers them to im2col matmuls; nothing is lowered here. The command then:

1. chooses `--sites` sites with the seed (default `$MERLIN_EVAL_SEED`, else fresh), one per distinct shape before any repeat, or every eligible site with `--sites all`. Batched sites and sites above `--max-macs` multiply-accumulates (default 2^21; `0` means no bound) are skipped, and the verdict lists every skipped site with its reason;
2. writes each chosen site as the probe's `matmul` program at the site's own (M, K, N), in the same `merlin.prepared` form the probe uses;
3. takes the site's operands from the model: the reference evaluates the prepared program on the bundle's arguments and keeps the activations and weights that reach the site, and checks that the site's program reproduces the model's contraction output exactly. A bundle without stored tensors gets seeded int8 operands instead. Each check says which (`model operands` or `random operands`);
4. compiles, links and executes each program exactly as `merlin oot run` does, on the simulator chosen the same way (default `--fidelity functional`), and compares every output element with the reference.

The verdict has one check per site, named after the site; `metrics` adds `model` (`<workload>/<format>`), `bundle_sha256` (of `bundle.json`), `sites_total`, `sites_eligible`, `sites_chosen` and `max_macs` to `run`'s cycles; `artifacts` lists one self-checking ELF per site; `skipped` lists the sites not run. As in `run`, a passing site keeps only its records (its ELF's sha256 stays in the verdict) unless `--keep` is given, and an unchanged compiler reuses its earlier outcome for a site from the runs cache, keyed by the site's operands as well as its program (`$MERLIN_OOT_FRESH=1` runs everything again). A missing bundle or engine, or an engine build that differs from its pin, makes `--verdict` exit 2 (a grader error).

**Against a baseline.** `--baseline REPO[@REV]` runs a second compiler on the same sites with the same operands, in the same pool of workers. The verdict keeps the candidate's checks and adds the metrics `run --baseline` reports, under the same names, so a grader config reads `metrics.speedup` the same way from either command:

- `cycles_by_program` and `baseline_cycles_by_program`: each site's cycles for the candidate and for the baseline, side by side;
- `speedup`: the geometric mean, over the sites both pass, of the baseline's cycles over the candidate's (above 1 is faster), and `speedup_by_program` per site;
- `baseline_cycles`: the baseline's geometric mean;
- `baseline_failed`: the sites the baseline failed, with why.

Unlike `run --baseline`, a site the baseline fails does not fail the candidate. It is listed in `baseline_failed`, its check says so, and it is left out of the speedup. The baseline is there to measure against, not to judge. `--baseline-from-env` takes the baseline from `$MERLIN_BASELINE`, as `run` does. With a baseline the sites go to `<out>/candidate/` and `<out>/baseline/`.

**Several versions.** Given several compilers, or a `PATH@REV` revision, `qualify` grades them together on the same sites, the way `run` grades versions (see "Grading several versions together"). The sites are chosen and their operands captured once; each version's programs, compiles and simulations share one pool; versions that link a site to the same ELF (same sha256) simulate it once. Each version's verdict is the one it gets alone. `--verdict` prints one check per version, each version's own verdict under `versions`, and the comparison in `metrics` (`cycles` per site side by side, `speedup` per version against the first). With `--baseline`, the baseline is graded first and is the one compared against. `--whole-phase` does the same with whole phases. From Python, `merlin.oot.grading.qualify.grade(specs, bundle, ...)` and `merlin.oot.grading.phase.grade(specs, bundle, ...)` return the same `Grading` as `versions.grade`.

**Choosing a version.** `merlin.oot.grading.versions.select(grading, gates, metric)` picks the version a stage should keep. It returns the version with the highest `metric` among those that pass every gate, and the baseline (with `fallback` set) when none does. Ties go to the version listed first, so the same grading always gives the same answer. Its `ranking` lists every version, eligible ones first by metric, then the excluded ones with the reasons they were excluded. A gate is one of:

- `"passed"`: the version's verdict passes;
- the name of a check that must pass, such as a site (`"forward.matmul_0"`) or `"quantization"`;
- `"<metric> <op> <number>"`, such as `"speedup >= 1.05"`;
- a Python callable `(label, verdict)` that returns why the version fails, or `None`.

The metric is looked up in the comparison first (`speedup`, `cycles_geomean`) and then in the version's own verdict (`cycles`, `sites_chosen`). A version with no value for it is excluded.

Measured on this host on the int8 frontend fixture, every outcome executed (`MERLIN_OOT_FRESH=1`), with the Gemmini fixture compiler at `-O2` as the candidate and at `-O0` as the baseline. `qualify --sites all --baseline` ran the 3 sites on both compilers (6 simulations) in 0.8 s on `spike-timing` (`--fidelity cycle-approx`, speedup 1.63) and in 4.4 s on gsim (`cycle-accurate`, speedup 1.87). Grading the two compilers one after another took 1.6 s and 8.6 s. Every site passed on both, and each compiler's per-site cycles were the ones it gets alone. `tests/integration/oot/test_oot_model_versions_live.py` checks that grading versions together on the sites gives each version's verdict alone, on Spike, `spike-timing` and gsim.

On this host, with the Verilator simulation of Gemmini: the int8 frontend fixture's 3 sites take about 4 s each; SmolVLA int8 has 47 sites, 3 within 2^21 MACs (3.5 minutes in all); ResNet-50 int8 has 54, of which only the final fully connected layer (1x2048x1000, 1.2 million cycles) is within 2^21, and it takes about 7 minutes. Simulation time follows the number of output elements checked as well as the MACs.

`--blocks` runs the model's residual blocks instead (`src/merlin/oot/grading/blocks.py`): each block (its convolutions with their im2col layout and float epilogues, requantizations, the shortcut, the residual add and ReLU) is cut out of the prepared program as a standalone program at the model's shapes, on the operands the model feeds it, and must reproduce the model's block output exactly before it is graded. Its default fidelity is `cycle-approx` and it has no `--max-macs` bound unless one is given: a ResNet-50 block is about 2x10^8 multiply-accumulates.

Without `--blocks`, this qualifies the model's contraction layer, not the model. Each site runs alone, on operands Merlin's reference computed; no other op (quantize, requantize, normalization, activation, layout) is compiled and nothing passes from one site to the next. Whole-model execution still needs either a compiler that handles every op of the prepared program, or a host runtime that runs the other ops itself and dispatches each contraction to the compiled code.

## Computing on the accelerator (`merlin oot offload`)

`run` checks numbers, and a compiler that computes every product on the host core gets them right too. `merlin oot offload` tells the two apart without RTL facts, so it can gate every experiment level. Each program drawn (as `run` draws them, with the same seeded inputs) is compiled and linked into a harness that embeds Merlin's expected outputs. The ELF runs on Spike with no accelerator model: every RoCC command (custom-0..3) traps, and the harness counts it and skips it. When `forward()` returns, the harness counts the output elements that are right anyway. Outputs start as a sentinel, so an element is right only if the host core computed it.

```
merlin oot offload [REPO] [--count N] [--seed S] [--families ...] [--max-dim D] [--max-host-fraction F]
                   [--timeout T] [--isa ISA] [--out DIR] [--verdict] [--sandbox]
```

A program fails when it issues no accelerator command, or when at least `--max-host-fraction` (default 0.5) of its output elements are right with every command skipped. A program that keeps issuing commands (more than 2^22, for example while waiting on a command's result) depends on the accelerator and passes. One that does not return within `--timeout` fails. The check applies to RoCC accelerators and to families whose every output depends on a contraction; it says nothing about whether the numbers are right, which is `run`'s job. On the Gemmini fixture compiler, a 40x17x23 matmul issues 58 commands and no output element is right without them; the C fixture issues none (`tests/integration/oot/test_oot_offload_live.py`).

## Advisory RTL checks (`merlin oot rtl-checks`)

`run` says whether the numbers are right; it does not say why a stream that is wrong is wrong, or flag a hardware rule that a correct-looking run broke (a missing fence before `forward()` returns still passes, because the harness fences before it compares). `merlin oot rtl-checks` reads the accelerator command stream a compiled program issues and checks it against the RTL facts. It is advisory: its verdict says `"advisory": true` and a grade never passes or fails on it, unless `--gate` names rules.

```
merlin oot rtl-checks [REPO] [--facts FACTS] [--design DIR] [--count N] [--seed S] [--families ...] [--max-dim D]
                             [--sandbox] [--verdict] [--min-level L] [--gate RULE,...] [--isa ...] [--out DIR]
```

`--gate fence_before_return,output_store_coverage` makes those rules gate: the verdict (`"advisory": false`, `gate`) fails when one of them reports a finding, and the other rules' findings stay listed but decide nothing. A gated rule that could not run fails nothing. Below `--min-level`, a gated tier still runs, and reports only the gated rules. The Gemmini compiler experiment gates these two because Spike executes synchronously and passes code without its final fence, which the RTL fails.

Programs are drawn as `run` draws them (same seed rules, same seeded inputs; `--max-dim` defaults to 16). Each is compiled, and its artifact is linked into a trace harness that calls `forward()` once and holds no expected values. The ELF runs on Spike with `-l --log-commits` and without the accelerator model: each RoCC instruction (custom-0..3) traps as illegal and the harness's handler skips it. Replaying the log's register writes gives every command its `rs1`/`rs2` values; RISC-V fences and host loads and stores that touch an output stay in order. Only `forward()` is traced. Each program's directory under `--out` keeps the compiler output, `trace.c`, the ELF and `trace.json` (`merlin.oot.rocc_trace`). Gemmini's own Spike model is not needed: the trace takes each command's operands before any accelerator model would execute it.

The bounds come from RTL facts: `--facts`, else `MERLIN_RTL_FACTS` (the environment, the design's `.env`, then the root `.env`), a `merlin circt extract` output directory whose `facts.json` is read (`merlin.circt_facts`; no other format is read). What each command means (the decoder's command names and their classes, which operands are local addresses, which configuration each command reads, which commands store to host memory) is the target's protocol, data in its design: `examples/designs/<target>/rtl-checks.json` (`--design`, else `$MERLIN_OOT_DESIGN`, else the shipped design). Gemmini has one; a target without one is a grader error. Checks, per program:

| check | finds |
| --- | --- |
| `decode_clean` | no accelerator command at all; a command on another custom opcode; a command that does not send both source registers |
| `funct_legal` | a funct the RTL decoder does not accept |
| `local_address_bounds` | a scratchpad or accumulator access whose rows (and column blocks) run past the memory's depth, or that sets row bits the RTL drops; Gemmini's no-op address (`0xE0007FFF`, `0xFFFFFFFF`) is not an access |
| `preload_before_compute` | a `COMPUTE_PRELOADED` before any `PRELOAD` |
| `config_before_use` | a command before the configuration it reads (each `MVIN` state after its own load configuration, `MVOUT` after the store configuration, compute after the execute configuration, loops after their loop configurations) |
| `fence_before_return` | no fence after the last command, or a host access to an output while an accelerator store may be in flight |
| `output_store_coverage` | an output element no store writes (accelerator or host), or a store that runs past an output |
| `forbidden_instructions` | a command the design forbids a compiler to emit (`compiler_use` in the design's `spec/isa.py`), decoded with the design's instruction catalog; the store coverage a forbidden loop makes undecidable says so |

A check that cannot be decided (a bound the facts lack, a store with native pooling, a loop command whose stores are not modelled) is reported as not run with its reason, never as a pass. The verdict has one check per program and rule, named `<program>/<rule>`, whose detail gives the message, `expected`, `got` and a fix hint for a finding; `rtl_checks` repeats the historical per-program entries (`findings: [{id, severity, message, expected, got, ratio, fix_hint}]`, `not_run: [{id, reason}]`); `metrics` counts findings, checks not run and commands per program. No golden value appears anywhere. No facts, no toolchain or Spike, or a target without a protocol makes `--verdict` exit 2 (a grader error). `--min-level L` makes the command a no-op inside an agent run whose grant is below level L (read from `$MERLIN_LOOP_RUN_DIR/grant.json`), so one grader config can carry the EL4 treatment for every arm.

Measured on this host: about 0.3 s per program for a compiler that uses Gemmini (compile, link and trace), and 5 s for a 58x72x60 matmul computed on the Rocket core alone (a 2.5-million-instruction log).

Not ported from the historical treatment: the FileCheck over a rendered trace (it asserted the same decode facts as `decode_clean` and `funct_legal`), and the opening fence of the old fence bracket (the inputs are in memory before `forward()` is called, and the accelerator's DMA reads memory coherently with the host core).

## Versions and experiment records

An agent run that builds a compiler (`loop: "compiler"`, `oot: {...}` in its config) works in `<run_dir>/workspace`, which is the repository. Its history lives in `<run_dir>/oot.git`, outside the author's sandbox, so only the grader's view is recorded and the author cannot rewrite it:

1. The starting point is committed as `start: ...`: a fresh scaffold, a template, or a seed.
2. Every graded round is committed exactly as it was graded: `round 003: fail 4/9 [EL3]`.
3. When the run stops, Merlin writes `experiment/REPORT.md` and `experiment/reproduce.json` into the repository, commits it, and tags it `version-<n>`.

`reproduce.json` (`merlin.oot.experiment`) holds everything needed to repeat the run:

- **Repositories:** every repository involved, with commit, branch, remote and dirty state.
- **Agent:** runner, Codex CLI and SDK versions, model, reasoning effort, sandbox.
- **Experiment:** level and ablation, and every granted tool with how it is enforced.
- **Run settings:** the full budget, the loop and roles.
- **Task digests:** task text, instructions, grader directory and prompts.
- **Inputs:** every input with its digest and repository.
- **Quantization:** recipes found in the inputs.
- **Seed:** where the run started, if it was seeded.
- **Outcome:** stop reason, rounds, tokens, final grade, failing checks.
- **Final:** the final tiers' result (`final`: verdict, pass and fraction, evaluation seed, grader digests, commit), written by the architect. `REPORT.md` shows it with each ELF's `fpga-run-elf` command.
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
| gemmini-mlir (full-model backend, Python) | `compiler/backend/isa.py` (command packing) → `dialect/isa`; the dense, conv, elementwise and pool schedulers (89 modules) → `conversion/tile_to_isa` behind a `tile` level; `conversion/input_to_matrix` → `conversion/input_to_tile`; `TUNING_KNOBS.json` (64 knobs) and `tuning.json` → `global-opt/heuristics/knobs.json` with their facts; `source_composition.json` fusion switches → `global-opt/plan.json` placement; `quantized_boundary.py` → `global-opt/quantization/` | Everything: no manifest, dialect levels, `compile.json` or `pyproject.toml`. `compiler.py` puts a vendored Merlin copy (`compiler_library`) on `sys.path`, and the backend imports 74 modules of that old layout (340 import lines). Each import becomes a declared hook above or moves into the backend; the generic scheduling laws come into Merlin's library families |
| gemmini-refactored (xDSL) | `dialect.py` (semantic and packed forms) → `dialect/tile`, `dialect/isa`; `conversion/from_interface.py` → `conversion/input_to_tile`; `conversion/to_llvm.py` → `conversion/isa_to_llvm`; `TUNING_KNOBS.json` → `global-opt/heuristics` | It is mostly a kernel library: replace the `Golden*` kernels with general lowerings so the probe passes |

## Machine dialects and complete captured phases

`merlin oot new out/gemmini --target gemmini --flavor xdsl --levels tile,isa --design examples/designs/gemmini/spec` seeds the ISA package and its encoding tests. Build the standalone native verifier with CMake from `dialect/isa`. The compiler experiment selects the same generator through `oot.design_input`, which names an input in `task.paths`. The target author supplies tile operations, conversions and the global pipeline. Shared candidate discovery lives in Merlin. When `MERLIN_OOT_DESIGN` is set, Merlin runs shared discovery before invoking the compiler and sets `MERLIN_DISPATCH_CANDIDATES` to a temporary JSON file. The configured design-backed agent experiment supplies this interface both during grading and in the agent’s OOT broker tools. The file binds the incoming IR and design hashes to candidate regions, partitions and search completeness. A driver can read it from a global pass or conversion, select a plan, and lower it. Rewrites must preserve or revalidate those matches.

`merlin oot qualify REPO --whole-phase --bundle BUNDLE --fidelity cycle-accurate --out DIR` passes each entire prepared phase to the OOT compiler in one invocation. It checks the stage record, links the emitted object or assembly against a harness, and compares each result with the stored capture: integer and boolean results byte for byte, `f32` and `f64` results under `merlin.verification`'s float policy (bit-identical, or the same non-finite values in place with cosine at least 0.9999 and relative L2 error at most 1e-3 over the rest). The capture comes from the framework's own kernels, so a compiler that follows the IR exactly can differ from it in the last bits (summation order, `exp`); a donor backend that matches Merlin's reference bit for bit is 1-2 ulp from the capture on the int8 fixture. Anything `forward` needs beyond `memset`, `memcpy` and `printf` (a heap, `libm`) must be in the compiled object: the harness links with `-nostdlib -lgcc`. The output directory must be fresh or empty. The compiler receives the program before the harness is written. `--compile-only` compiles and links every phase (forbidden instructions included) and executes none: the check that a whole model compiles, one invocation per phase, without simulating it (its verdict has no cycles; the link uses any engine of the target, `functional` by default). `--bundle-env NAME` (also on `sections grade`) reads the bundle from the variable NAME, environment or `.env`, instead of `$MERLIN_QUALIFY_BUNDLE`, so one config can grade several models. With sandboxed grading the bundle and grader output directory are hidden from the compile subprocess. The driver must accept every live result and the host operations between accelerator dispatches.

Phases are independent, so they are compiled, linked and run at once, and the checks keep the phases' order. A phase's stored tensors are read only when it is built and released afterwards, and its capture and ELF can be large, so by default no more phases are in flight than the engine's `run.concurrency` allows. `--jobs N` sets the number instead (`--jobs 1` runs them one after another). `--baseline` and `--baseline-from-env` work as they do for sites: the same phases on the same captures, the speedup metrics in the verdict, and a phase the baseline fails reported in `baseline_failed`, never failed. Several versions are graded together as for sites, sharing each phase's capture, and simulating a phase once for all versions that link it to the same ELF. The phases go to `<out>/phase-<i>/`, or `<out>/candidate/` and `<out>/baseline/` with a baseline, or `<out>/<label>/` per version.

Measured on the three phases of the Gemmini experiment's fusion test bundle (`repo/tests/fusions/bundle`: two shared-operand matmul pairs and a matmul with a floor readout), compiled whole to plain C for the host core by a measurement-only compiler, with identical cycles both ways:

| | `spike-timing` (`cycle-approx`) | gsim (`cycle-accurate`) |
| --- | ---: | ---: |
| one after another (`--jobs 1`) | 1.3 s | 34.0 s |
| at once (default) | 0.7 s | 13.5 s |
| with an `-O0` baseline | 1.0 s (speedup 6.49) | 54.5 s (speedup 6.94) |
| three versions together (`-O2`, `-O0`, a copy of `-O2`; 6 simulations for 9 phases) | 1.1 s | 54.6 s |

A whole phase is one ELF and one simulation, so its size sets the time. Three ResNet-50 sections (an int8 product and its `f32` cast, the products on Gemmini through primitive commands and the cast on the host core), graded whole on `spike-timing`, were correct and took 70 s (3136x256x64, 51 million MACs), 97 s (3136x576x64, 116 million) and 276 s (12544x147x64, 118 million, four times the outputs). About 0.4 s goes to each million MACs in Gemmini's functional model. Most of the rest is the harness preparing and checking every output byte (25 of the 27 million instructions on the first section), which a full model avoids because it checks only its final results. At that rate a full ResNet-50 forward (about 4.1 billion MACs) would take roughly half an hour to an hour in one `spike-timing` run, depending on how much work the compiler leaves on the host core.

A passing whole-phase receipt covers the stored invocation of each phase. Qualification of placement needs a recorded mapping from the source regions and dispatch sites to executed accelerator commands. Qualification of a multi-phase session needs live state and outputs passed across calls and the workload metric evaluated with the application's regression policy. Neither credit follows from the stage names, the existence of kernels, or isolated site grades.
