# Public operation suite

These cases test the 57 device operations of the frozen Gemmini compiler. A compiler author may run them.
A case passes when the compiler lowers the program on the device and three checks hold: exact values, host work
within the grader's budget, and a legal instruction trace. `tier.py` runs the suite as a grading tier.

The trace check is generic: decoding, order, fences and addresses. It does not say which instructions a case must use,
because another correct lowering may use others. The program must also execute at least one accelerator instruction.

`tier.py` names no target. It takes the target, kernel names, toolchain, simulator and opcodes from the contract in
`MERLIN_TARGET_CONTRACT` and the facts in `MERLIN_RTL_FACTS`, as the capsule grader does. Host-work limits come from the
contract's optional `host_compute_budget`. Every failure message states what is wrong and what is required, and then
gives the detail.

| File | Content |
|---|---|
| `spec-cases.jsonl` | Generated integer cases: program, inputs, PyTorch result |
| `form-cases.jsonl` | 115 quantized and exact forms, generated on 2026-11-09 by an older script that is not in this repository |
| `device_operations.json` | The operations a target must run. This is an input, not a derived list |
| `capture_cases.py` | Records the generated cases |
| `admission_report.py` | Compares `device_operations.json` with what the software spec, contract and facts admit |

## How the spec cases are derived

    build_tools/scripts/build_bounded_core_aten_suite.py \
        --software-spec examples/gemmini/target/software-spec.yaml --facts FACTS.json \
        --operations experiments/mlsys27/operation-suite/device_operations.json --output-dir DIR
    experiments/mlsys27/operation-suite/capture_cases.py --suite DIR/bounded_core_aten_suite.json \
        --software-spec examples/gemmini/target/software-spec.yaml \
        --m2m MODEL2MLIR --m2m-python PYTHON --out spec-cases.jsonl

No case is edited after generation. The inputs decide the cases:

- **Software spec.** The operand and accumulator dtypes. Its `excluded_constructions` decide which captured programs
  the accelerator does not have to run.
- **Hardware facts.** The array size gives the contraction shapes and one pointwise shape past the array. The largest
  transfer gives a row longer than one transfer. A bound the facts do not state is recorded in the profile.
- **PyTorch.** The operation schemas, their controls and every expected result.

The generator covers each pair of dtype, shape and control with the fewest cases. Tensor values and memory layout do
not reach a captured program, so they do not multiply the cases. Each payload instead gets distinct values that
include both ends of its range.

## Limits

- No shape or scalar comes from a workload capture yet.
- 18 operations, all movement except `scalar_tensor`, keep the one shape in the case registry.
- No case exceeds the scratchpad or the accumulator.
- Operations without an integer form in PyTorch, such as the pools, appear only in `form-cases.jsonl`.
- `device_operations.json` lists overload names. The software spec admits operations by signature, so the list cannot
  yet be computed from it. `admission_report.py` prints where the two agree, conflict or cannot be compared.
