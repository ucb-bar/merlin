# Compiler checks

Run the relevant pytest file while developing. The small default check covers design
structure, encoding boundaries, experiment validity, a rewrite refusal, schedule
identity, [CCA](../docs/09-common-compute-abstraction/README.md) dependencies and host
encoding. It needs no simulator or agent.

```sh
python -m pip install -e '.[test,float-reference]'
python -m tests.ci
```

## Where the tests live

| Path | Holds |
| --- | --- |
| `unit/<package>/` | Tests of `src/merlin/<package>/`. Most need no external input. A test that needs a tool or a variable skips when it is missing. |
| `unit/test_*.py` | Tests of the whole repository: the public API, imports, prompt selection, design names in generic code and planted mistakes. |
| [`integration/`](integration/README.md) | Tests that need simulators, toolchains, source checkouts or saved outputs. |
| `fixtures/` | Stored inputs and three fictional designs (`relay`, `finch5`, `linnet`). |

Tests may import a bundled design as code (`from examples.designs.vta.spec.isa import ...`):
pytest runs with the repository root on its path.

## Suites

The [workflow](../.github/workflows/compiler.yml) separates feedback on a change from
expensive qualification. There is no local commit hook. Documentation-only PRs skip compiler **verification**. The [documentation workflow](../.github/workflows/pages.yml) builds the site and runs the CPU examples separately.

| Command | When it runs | Scope |
| --- | --- | --- |
| `python -m tests.ci` | Relevant pull requests | Fast core |
| `python -m tests.ci portable` | Code pushes to main, weekly, manual | CPU checks across all shipped specs and mappings |
| `python -m tests.ci integration` | Weekly or manual | Compiler passes, native C execution, independent golden checks and source export. Every file of this suite is under `tests/unit/`. |
| `python -m tests.ci mutations` | Weekly or manual | Seeded schedule changes with independent evaluation and a verifier bypass control |
| `python -m tests.ci hardware` | Manual from the default branch | Native LLVM, CIRCT facts and pinned simulator evidence |

[Suite selection](ci.py) is explicit. A chosen suite fails on missing dependencies,
deselection, skips or expected failures. A new test stays outside the core unless it
protects an important boundary and is fast enough to run on every relevant change.

The suites select a small part of `tests/unit`, and only `hardware` runs files of
`tests/integration`. No job runs the rest: run `python -m pytest -q -ra tests/unit` yourself.

## Evidence by compiler boundary

| Boundary | Required evidence |
| --- | --- |
| [Design declarations](unit/contracts/test_authoring.py) | Reject misplaced encodings, malformed contracts and unbound observations before generation. |
| [Encoding](unit/contracts/test_design.py) and [machine generation](unit/contracts/test_derived.py) | Round-trip words, operand payloads and exported specs. Check generated dialect boundaries against the actual ISA. |
| [Workloads](unit/testgen/test_corpus_selection.py) and [experiments](unit/agent/test_experiment_validation.py) | Account for every declaration, reject development and held-out cases that overlap, invalid arithmetic, repeated treatments and unavailable feedback. |
| [Compiler](unit/compiler/pipeline/test_pipeline.py) and [rewrites](unit/compiler/global_opt/test_layout_exact.py) | Check placement against legal choices and compare the resulting program to the original. Test exact fallback and transformation order. |
| [Scheduling](unit/compiler/schedule/test_program_schedule.py) and [staging](unit/compiler/target/test_weight_staging.py) | Check host uses, loop carries, result identity, stale schedules and weight movement. |
| [CCA](unit/tools/cca/test_stage_boundary.py), [artifacts](unit/oot/test_artifacts.py) and [verification](unit/verification/test_renamed_design.py) | Check effect dependencies and provenance, reject tampered artifacts and repeat checks under renamed resources. |

## Adding a design or experiment

Use the [declaration guide](../docs/01-describe-a-design/lint-and-inspect-a-design.md) and [study format](../examples/experiments/).
Each new design directory needs a spec. Shared tests discover these directories.
The compiler fixtures exercise admission and host fallback. A new capability also
needs a test in which the compiler uses it, so that a compiler that always declines cannot pass.

```sh
merlin design lint examples/designs/gemmini/spec
merlin design inspect examples/designs/gemmini/spec
merlin agent describe examples/experiments/pilots/compiler-smoke.yaml --design gemmini
```

Lint checks Python structure without executing the design. Inspection evaluates trusted
declarations and validates their outputs. Preview checks the experiment against the
selected evaluator without launching a run.

## Keeping the suite small

- Add an invariant to an existing parametrized test when another shape or target exercises the same rule. Include a counterexample that should fail for the intended reason.
- Preserve hardware-specific tests where the encoding, numerical law or timing differs. Keep source checks, numerical equivalence and hardware performance as separate results.
- Use `python -m pytest --collect-only -q tests` for discovery.
- Put checks requiring external tools, device traces, trained weights or expensive simulations under `tests/integration`, and in the `hardware` suite when a job must run them. Document their inputs and inspect skips. A CPU pass alone makes no hardware or performance claim.

## Mutation results

Set `MERLIN_MUTATION_REPORT=out/mutations` to save a verdict per change. The workflow
archives both JSONL files. The real checker must reject a broken schedule or an
independent executor must observe equivalent behavior on the tested input. A crash
or an inconclusive acceptance fails this run. With the checks bypassed, each checker
family must expose a wrong result. Some changed traces remain inconclusive in that
control and receive no credit. These are mutations of compiler outputs, not a
source-line mutation score.

## Inputs that are not distributed

Some integration tests compare digests and measurements of saved outputs: archives of
whole-model runs, saved experiment directories and measured panels. These inputs are
not distributed with the repository, so the tests skip, and each skip reason names the
variable. Paths in the third column are relative to `tests/integration/`.

| Variable | Must point at | Enables | Public |
| --- | --- | --- | --- |
| `MERLIN_TEST_WORD_ARCHIVE` | The archive of whole-model captures: compiled device images, receipts and the recorded run of each model. | `contracts/test_word_banks.py`, `test_word_chip.py`, `test_word_application.py`, `test_phase_calls.py`, `test_action_boundary.py`, `test_cache_boundary.py`, `test_query_boundary.py` | No |
| `MERLIN_TEST_CACHE_REPLAY` | A saved paired decode replay (`cpu.json` and its records). | `contracts/test_cache_boundary.py` | No |
| `MERLIN_TEST_ACTION_READBACKS` | Optional. Saved readbacks of isolated calls. | `contracts/test_action_boundary.py`, `contracts/test_phase_calls.py` | No |
| `MERLIN_TEST_SECTION_BUNDLE` | The FP32 section bundle of the captured application. | `contracts/test_query_boundary.py`, `contracts/test_projection_continuation.py` | No |
| `MERLIN_TEST_PROJECTION` | The captured application directory of the projection check. | `contracts/test_projection_continuation.py` | No |
| `MERLIN_TEST_MXQ_PACKAGE` | The `mxq` package of an MXQuant checkout. | `contracts/test_projection_continuation.py` | Yes |
| `MERLIN_TEST_MX_CHAIN` | A gemmini-rocc-tests checkout with the MX tests. | `contracts/test_projection_continuation.py`, `contracts/test_packed_export.py`, `contracts/test_resident_scales.py` | Yes |
| `MERLIN_TEST_CLUSTER_SRC`, `MERLIN_TEST_ISSUER_SRC` | The source checkouts pinned in `examples/designs/radiance/provenance/sources.json`. | `contracts/test_system_issuer.py` | Yes |
| `MERLIN_TEST_READOUT`, `MERLIN_TEST_READOUT_BUNDLE` | A saved experiment directory (`combined/`, `current-spec/`) and its integer model bundle. | `oot/test_readout_replay.py` | No |
| `MERLIN_TEST_REORDER_PANEL`, `MERLIN_TEST_REORDER_RTL` | A saved panel (`verified-dense.overlap_loads.json` and its grade logs) and further RTL replays. | `tools/cca/test_calibration_splits.py` | No |
| `MERLIN_TEST_PREDICTIONS`, `MERLIN_TEST_CYCLE_REPLAYS` | A saved panel (`validation.json`, `starter.log`, `starter-stage.log`) and its replay directories, separated by `:`. | `tools/cca/test_frozen_forecast.py` | No |
| `MERLIN_TEST_WIDEN_PANEL` | A saved panel with `dense.widen_loads-measured.json` and `dense.overlap_loads-measured.json`. | `tools/cca/test_panel_read_traffic.py` | No |
| `MERLIN_CCA_CONV_ROOT`, `MERLIN_MX_PAIR`, `MERLIN_ATLAS_CONNECTED` | Saved grade verdicts and compiled program variants, described in [Integration tests](integration/README.md). | `tools/cca/test_paired.py` | No |
| arguments of the scripts | The archive of an earlier Gemmini benchmark study, see [Gemmini replay tools](integration/designs/gemmini/replay/README.md). | `designs/gemmini/replay/historical/` | No |

[Integration tests](integration/README.md) lists every other variable and what a
machine needs to run the `hardware` suite.
