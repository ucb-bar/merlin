# Check rounding when sums are split

A 32-column operand panel does not imply a single rounding step. When
two adjacent groups share a scale but each updates the accumulator, let
`p` and `q` be their rounded, scaled **partial sums**. Let `b` round to BF16.

```text
declared continuation   b(b(previous + p) + q)
sum of returned tiles   b(previous + b(p + q))
```

For example, with previous = 256 and p = q = 1, ties-to-even gives 256
on the first line and 258 on the second. A controller can preserve the
first expression internally even when its standalone tile has no seed
operand. An aligned dot can also consume a seed inside its exponent
alignment. In that case adding a separately rounded result can lose
information even with one update per instruction.

## What Merlin checks

[ReductionOrder](../../src/merlin/contracts/numerics/continuation.py) projects
the admitted evaluator, numerical policy and tile geometry into an operand
panel width, update width, optional scale width and seed capability.
The same record is part of the mapping identity in ISA numerical candidates
and of the generated mixed-precision evidence. A missing order means that
no continuation rule was derived. Rebuild saved numerical witnesses when
these identities change.

```python
from merlin.contracts.numerics.continuation import ReductionOrder, Segment

fold = ReductionOrder(24, 8, 24, "bf16", "add_scaled_partial", False)
plan = fold.check(72, [Segment(0, 48, "initial"), Segment(48, 72, "resident")])
assert plan["updates"] == 9
```

Gaps, overlaps, cuts through physical panels, a missing seed input or
a change to the addition tree cause a refusal. The check concerns update
order. Evidence of storage, lifetime, launch flags and actual execution
is still required to claim a resident accumulator.

## Two independently encoded signed panels

```sh
pytest -q tests/unit/contracts/test_mixed_equivalence.py \
  tests/unit/contracts/test_instruction_semantics.py::test_ordered_application_cases
```

[The probe](../../src/merlin/testgen/support/mixed.py) checks logical arrays
against a physical byte evaluator. Each second panel uses fresh operands,
scales and any codebooks. It also evaluates the second panel from zero
and adds that returned result to the first. With seeds 97 and 98 the
correct order had zero mismatches on every mapping.

| Mapping | K per update | Wrong words after restarting |
|---|---:|---:|
| Atlas MXU0 | 1 | 764 |
| Atlas MXU1 | 32 | 264 |
| MX-Gemmini projection | 16 | 61 |
| MX-Gemmini FP4 | 16 | 124 |
| MX-Gemmini FP6 lookup | 16 | 160 |

These are CPU witnesses for a bounded input domain. A control with zero
differences would be inconclusive. Application cases separately exercise
the full declared K for one output tile and record the effects of reversing
panels and summing restarted panels. They do not imply application placement.

## An observable control for a tile with no seed input

For the direct byte layout, [the packing check](../../src/merlin/testgen/qualification/repacking.py)
moves a single update to the front of each test panel. It keeps the
original scales and zeroes all remaining codes. A separate pass removes
that padding and compares both operands and the scales with the source
in update order. This check assumes zero encodes zero. An index into a
lookup table would need a different **proof**.

The generated K=512 case had 171 wrong words when adding 16 returned
BF16 tiles. Isolating each of 32 updates gave zero wrong words against
the ordered result. The input payload doubled. This is an arithmetic
control for TestGen, with no requirement to implement it in a compiler.

## A captured TinyLlama projection

[The integration test](../../tests/integration/contracts/test_projection_continuation.py)
binds the first attention query projection of the 32-token prefill to the
archived section, weights, normalization, emitted programs and independent
[MXQuant pin](../../src/merlin/testgen/quantization/mxquant.py). Its output
matrix has 32 rows, K = 2048 and 2048 columns. Two separately captured
tiles constrain the first activation and weight packing. The final 16
columns exercise all the reduction panels, including the last scale group.

The archive comes from the authored OOT schedule family. A compiler from
an agent experiment would need its own export and provenance. The full
projection uses the upstream test issuer. The two retained compiler objects
each implement only a pair of output tiles sharing one **weight tile**.

| Execution | Scope | Observation |
|---|---|---|
| MXQuant against FP64 | full projection | relative L2 error 0.039826 |
| Direct, K step 128 | 64 launches, 517 commands | 65,536 / 65,536 BF16 words exact |
| Blocked, K step 64 | 128 launches, 1,029 commands | 65,536 / 65,536 exact |
| Increment last weight scale | last 32 K, column 2047 | predicted all 27 wrong words and their values |
| Both OOT objects, 64 calls each | 32,768 returned words per object | all correct, then 442 / 512 wrong after host addition |
| Both OOT objects, 128 isolated calls each | 65,536 returned words per object | all correct, then 512 / 512 correct after host addition |

The [full check](../../tests/integration/contracts/projection_replay.py)
resolves scale and data addresses from each linked executable. It tests
the alternating halves, strides, continuation flag and last-panel stores.
The [tile check](../../tests/integration/contracts/projection_tiles.py) binds
each original placement and ISA stage to its object and compares committed
instructions, payloads, fences and gathered activation scales in 192 calls.
Changing one committed accumulation flag in the recorded trace must break
the check. Weight retention reduced the command count from 35 to 31
per call. Neither object accepts a seed. The doubled traffic in the
isolated test remains a cost. The functional simulator provides no
evidence of elapsed hardware time.

### Reproduction

Use the [functional manifest](../../examples/designs/mx_gemmini/sims/functional.json)
for the Chipyard, extension and source roots. The test verifies binary,
source, object and stage hashes. All artifacts are local inputs.

```sh
export MERLIN_TEST_PROJECTION=$PWD/out/tutorials/experiment-prep-tile-execution/mx-application-pretrained-tinyllama
export MERLIN_TEST_MXQ_PACKAGE=/path/to/microscaling-quant/mxq
export MERLIN_TEST_MX_CHAIN=$MERLIN_EXT_MX_GEMMINI/software/gemmini-rocc-tests
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  pytest -q tests/integration/contracts/test_projection_continuation.py
```

Set `MERLIN_TEST_SECTION_BUNDLE` when relocating the original
`pytorch-sections/bundle`. Select `::test_projection` for the numerical
part alone. The full check saves `reference.json` with the input and
golden hashes and a per-executable `trace.json` and `checked.json`
in pytest's temporary directory. The negative scale run checks the
error log and exit status without recording a command trace.

## Captured K chains through placement

When the mapping supplies an admitted anchored dot and a seed input,
`--full-reduction` follows the complete K dimension from a captured FP32
contraction. An explicit row or column selects an output tile. The
calibration covers the original operands before slicing. Missing rows,
columns and reduction lanes have positive-zero padding.

```sh
ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 \
  python -m merlin.testgen.workload.contraction_case "$MERLIN_TEST_SECTION_BUNDLE" \
  --design examples/designs/atlas/spec --mapping mxu1_matmul \
  --program section_002 --fqn lm.model.layers.0.self_attn.q_proj \
  --column 2016 --full-reduction --out "$NEW_DIRECTORY"
```

The [operand check](../../src/merlin/testgen/quantization/operand.py)
reconstructs the scale, BF16 words, rounded codes and padding independently
of TorchAO. It also reports agreement with signed-scale equations that
have compatible ports. Agreement is scoped to the observed arrays.
The [capture](../../src/merlin/testgen/quantization/seeded.py) compares the
PyTorch reduction with an integer evaluator and records all input, seed
and result digests. [TestGen](../../src/merlin/testgen/workload/reduction_case.py)
reads the emitted schedule against the placed module, checks each SSA
dependency and requires the final accumulator to be the only return.

| Artifact under the output directory | Inspect |
|---|---|
| `pytorch/row_0/program.pt2`, `program.mlir`, `tensors.npz` | Export, converted operations and actual codes |
| `bound/bundle/programs/row_0/model.mlir` | Packaged program |
| `bound/lowered/row_0/{normalized,transformed,outlined}.mlir` | Compiler stages |
| `bound/lowered/row_0/{interface,program-schedule}.mlir` | Placed payload and dependencies |
| `application-witness.json` | Source intervals, model selection, checks and file digests |

This capture produces 64 device dispatches and 63 seed edges. Every
dispatch has host completion in the new schedule. An archived image
can execute all 64 updates in one launch for this output tile. Replaying
that image supplies an independent numerical check. It does not establish
that the new compiler grouped its calls or kept their values resident.

### Why the prefill archives differ

Set `MERLIN_TEST_SECTION_BUNDLE` to the FP32 section bundle above and
the two image variables from [application replay](check-a-design-with-whole-models.md).
Run the comparison with the CPU capability set before importing PyTorch.

```sh
ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MERLIN_TEST_QUERY_BOUNDARY=1 \
  pytest -q tests/integration/contracts/test_query_boundary.py
```

[The test](../../tests/integration/contracts/test_query_boundary.py) first
matches embeddings and RMSNorm gains, the packed query weights and
both scale exponents. The archived graph rounds the normalized value
to BF16 **before** multiplying by the gain. The section uses FP32 through
that multiplication. This changes 1,072 of 65,536 activation bytes.

The same device image reproduces all 65,536 archived query results
on the first input and all 1,024 selected results on the second.
Of those last 32 columns, 536 words differ across the two paths.
A comparison that identified the workload only by layer, shape, weights
and scale would incorrectly attribute this change to the device.

Next: [Check commands against a system](check-commands-against-a-system.md)
