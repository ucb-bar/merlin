# Generate tests with proofs

After this page you can put runnable evidence into a compiler repository: programs with inputs, **expected results**, regions and proofs.

A capsule links one program to everything needed to recheck a decision about it. Merlin writes capsules into the repository of an OOT compiler as tests.

## Generate and replay

Start from the starter repository of [deriving tests and a dialect](README.md). Set the CPU capability before PyTorch loads, so capture and replay use the same kernels.

```sh
export ATEN_CPU_CAPABILITY=default
merlin design capsules "$SPEC" --oot "$OOT"
MERLIN_DESIGN_SPEC="$SPEC" python -m pytest -q -rs "$OOT/tests/capsules"
```

The generator publishes `tests/capsules/` once, so regenerate into a fresh repository.

## What arrives

| Under `tests/capsules/` | Evidence |
| --- | --- |
| `index.json`, `proofs/` | Design and source digests, Lean definitions, checker status |
| `operators/` | Operator witnesses, CPU outputs and expected refusals |
| `calibration/`, `quantization.json` | Quantization recipes, scale choices and numerical checks |
| `sections/` | A site of a model phase with its live operands and expected output |
| `tiles/`, `convolutions/`, `floating/` | Packing, window and ordered-reduction tests, where they apply |

Hardware runs are not part of a capsule.

## Read a capsule

Open `candidates.json` beside `proof-index.json`. A conditional entry lists its assumptions, and an empty partition leaves the program on the host. If `complete_for_rules` is false, look at the enumeration limit before you interpret any count. Even a complete search may find no legal device region.

For one program outside the suite:

```sh
merlin design candidates "$SPEC" input.mlir --proof-out out/proofs
```

A certificate is marked `emitted` until [Lean has checked it](check-a-rewrite-proof-with-lean.md).

For a whole captured model, `merlin oot dispatch --discovery-only` publishes the catalog of regions without interpreting the program on the CPU. `merlin design study-quantization` writes the numerical probes of a study panel, and `study-readiness` audits the generated dialect, application and test evidence.

Next: [Package tests from an application](package-tests-from-an-application.md)
