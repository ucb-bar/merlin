# Compiler checks

Run the relevant pytest file while developing. The small default check covers design
structure, encoding boundaries, experiment validity, a rewrite refusal, schedule
identity, CCA dependencies and host encoding. It needs no simulator or agent.

```sh
python -m pip install -e '.[test,float-reference]'
python -m tests.ci
```

The [workflow](../.github/workflows/compiler.yml) separates feedback on a change from
expensive qualification. There is no local commit hook. Documentation-only PRs skip it.

| Command | When it runs | Scope |
| --- | --- | --- |
| `python -m tests.ci` | Relevant pull requests | Fast core |
| `python -m tests.ci portable` | Code pushes to main or the refactor branch, weekly, manual | CPU checks across all shipped specs and mappings |
| `python -m tests.ci integration` | Weekly or manual | Compiler passes, native C execution, independent golden checks and source export |
| `python -m tests.ci mutations` | Weekly or manual | Seeded schedule changes with independent evaluation and a verifier bypass control |
| `python -m tests.ci hardware` | Manual from the default branch | Native LLVM, CIRCT facts and pinned simulator evidence |

[Suite selection](ci.py) is explicit. A chosen suite fails on missing dependencies,
deselection, skips or expected failures. A new test stays outside the core unless it
protects an important boundary and is fast enough to run on every relevant change.

## Evidence by compiler boundary

| Boundary | Required evidence |
| --- | --- |
| [Design declarations](unit/contracts/test_authoring.py) | Reject misplaced encodings, malformed contracts and unbound observations before generation. |
| [Encoding](unit/contracts/test_design.py) and [machine generation](unit/contracts/test_derived.py) | Round-trip words, operand payloads and exported specs. Check generated dialect boundaries against the actual ISA. |
| [Workloads](unit/test_corpus_selection.py) and [experiments](unit/agent/test_experiment_validation.py) | Account for every declaration, reject overlapping cohorts, invalid arithmetic, repeated treatments and unavailable feedback. |
| [Compiler](unit/compiler/pipeline/test_pipeline.py) and [rewrites](unit/compiler/global_opt/test_layout_exact.py) | Check placement against legal choices and compare the resulting program to the original. Test exact fallback and transformation order. |
| [Scheduling](unit/compiler/schedule/test_program_schedule.py) and [staging](unit/compiler/target/test_weight_staging.py) | Check host uses, loop carries, result identity, stale schedules and weight movement. |
| [CCA](unit/tools/cca/test_stage_boundary.py), [artifacts](unit/oot/test_artifacts.py) and [verification](unit/verification/test_renamed_design.py) | Check effect dependencies and provenance, reject tampered artifacts and repeat checks under renamed resources. |

## Adding a design or experiment

Use the [declaration guide](../docs/design-format.md#authoring) and [study format](../examples/experiments/).
Each new design directory needs a spec. Shared tests discover these directories.
The compiler fixtures exercise admission and host fallback. A new capability also
needs an independent positive witness so a compiler that always declines cannot pass.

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
- Preserve hardware-specific witnesses where the encoding, numerical law or timing differs. Keep source checks, numerical equivalence and hardware performance as separate results.
- Use `python -m pytest --collect-only -q tests` for discovery and `python -m pytest -q -ra tests/unit` for the broader regression suite.
- Put checks requiring external tools, device traces, trained weights or expensive simulations in a provisioned job. Document its inputs and inspect skips. A CPU pass alone makes no hardware or performance claim.

## Mutation results

Set `MERLIN_MUTATION_REPORT=out/mutations` to save a verdict per change. The workflow
archives both JSONL files. The real checker must reject a broken schedule or an
independent executor must observe equivalent behavior on the tested input. A crash
or an inconclusive acceptance fails this run. With the checks bypassed, each checker
family must expose a wrong result. Some changed traces remain inconclusive in that
control and receive no credit. These are mutations of compiler outputs, not a
source-line mutation score.

## Provisioned execution

Configure the protected `hardware` environment and a trusted Linux runner labelled
`merlin-hardware`. The job expects Python with the project and frontend dependencies,
model2MLIR, Torch, the pinned MLIR and LLVM binaries, a C compiler and the Codex
sandbox on the runner. Keep credentials and external builds outside the checkout.

- Provide the extracted facts directories through `MERLIN_GEMMINI_FACTS`,
  `MERLIN_GEMMINI_MX_FACTS` and `MERLIN_ATLAS_FACTS`.
- For each design declaring image or profiled panels in its cycle model, point
  `MERLIN_<TARGET>_OOT_SOURCE` at a prepared compiler for the current design.
  Use the uppercase design name. The backend supplies build tools, quantization
  contracts and lowering. The test never writes into that compiler.
- For image panels provide `MERLIN_IMAGE_RUNNER`, `MERLIN_IMAGE_RUNNER_SHA256`
  and `MERLIN_IMAGE_CHECKER`. Keep the checker and its imports separate from the compiler.
  The runner must match the revision in the design's simulator declaration.
- For profiled panels configure the simulator checkouts in the design's
  `sims/cycle-approx.json`, the RISC-V compiler and any required reference archive
  (`MERLIN_PREP_MXQ` for mixed precision). Install the backend's Python bindings.
- Set `MERLIN_DEVICE_CI=1` for local execution. The
  [device test](integration/oot/test_spec_device_execution.py) captures the declared
  projection from PyTorch, checks two shared-weight panels against CPU results,
  executes the compiler output and requires positive compute activity.
  Timings are simulator measurements. Each test checks one declared matrix workload.
