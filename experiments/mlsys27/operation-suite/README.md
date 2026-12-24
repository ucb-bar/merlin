# Public operation suite

These cases show that the accelerator can run each of the 57 device operations in some way, with exact values. They
do not measure speed. A compiler author may run them. A case passes when the compiler lowers the program on the device
and three checks hold: exact values in the type and shape the program returns, including the sign of a zero, host work
within the grader's budget, and a legal instruction trace. A program whose host work the grader cannot count does not
pass, nor does one that changes an input or the memory next to a tensor. `tier.py` runs the suite as a grading tier.

The trace check is generic: decoding, order, fences and addresses. It does not say which instructions a case must use,
because another correct lowering may use others. The program must also execute at least one accelerator instruction.

The expected values are PyTorch's exact results, with one exception. The three `div.Scalar` forms `look_048` to
`look_050` divide a float32 tensor. They follow the declared quantized model in
`docs/compiler/quantized_native_fallback.md`, which rounds the operand and the result to a grid of 1/64. PyTorch gives
-0.2893 / 3 = -0.0964, and the case expects -0.09375.

`tier.py` names no target. It takes the target, kernel names, toolchain, simulator and opcodes from the contract in
`MERLIN_TARGET_CONTRACT` and the facts in `MERLIN_RTL_FACTS`, as the capsule grader does. Host-work limits come from the
contract's optional `host_compute_budget`. Every failure message states what is wrong and what is required, and then
gives the detail.

| File | Content |
|---|---|
| `spec-cases.jsonl` | Generated cases: program, inputs, PyTorch result |
| `form-cases.jsonl` | Quantized and exact forms. An older script that is not in this repository made them on 2026-11-09 |
| `device_operations.json` | The operations a target must run. This is an input, not a derived list |
| `capture_cases.py` | Records the generated cases |
| `admission_report.py` | Compares `device_operations.json` with what the software spec, contract and facts admit |
| `reduce_forms.py` | Drops the form cases that the generated cases cover |
| `coverage_table.py` | Prints the table below |

## What is proven

| Operations | Exact integers | Shape past the array | Other forms |
|---|---|---|---|
| `as_strided`, `clone`, `constant_pad_nd`, `copy`, `diagonal`, `expand`, `flip`, `full_like`, `neg`, `reflection_pad1d`, `reflection_pad2d`, `reflection_pad3d`, `relu`, `repeat`, `replication_pad2d`, `replication_pad3d`, `select.int`, `select_scatter`, `slice.Tensor`, `slice_scatter`, `split_with_sizes`, `unsqueeze` | int32, int8 | yes | none |
| `_adaptive_avg_pool2d`, `_adaptive_avg_pool2d_backward`, `_adaptive_avg_pool3d`, `adaptive_avg_pool1d`, `avg_pool1d`, `avg_pool2d`, `avg_pool2d_backward`, `avg_pool3d`, `mean`, `mean.dim`, `upsample_nearest2d.vec` | no | no | i8 to int8 |
| `alias`, `bmm`, `convolution`, `fill.Scalar`, `mm`, `permute`, `squeeze.dim`, `squeeze.dims`, `view` | int32, int8 | yes | i8 to int32 |
| `add.Scalar`, `mul.Scalar`, `sub.Scalar` | int32, int8 | yes | i32 to float32, i8 to float32, i8 to int32 |
| `add.Tensor`, `cat`, `sub.Tensor` | int32, int8 | yes | i32+i8 to int32 |
| `col2im`, `convolution_backward` | no | no | i8 to int32 |
| `_to_copy` | int32, int8 | yes | i1 to int32, i1 to int8, i32 to int8, i8 to int32 |
| `addmm` | int32, int8 | yes | i32+i8 to int8 |
| `cumsum` | int32, int8 | yes | i8 to int32, i8 to int64 |
| `div.Scalar` | int32, int8 | yes | f32 to float32, i32 to float32, i8 to float32 |
| `full` | int32, int8 | yes | none to int64 |
| `scalar_tensor` | int32, int8 | no | none |
| `sum.dim_IntList` | int32, int8 | yes | i32 to int8, i8 to int32, i8 to int64 |

"Shape past the array" means a case in each dtype whose shape crosses the array size and, for a pointwise or movement
operation, also one transfer. "Other forms" gives the input and result types of the form cases, and of the generated
cases whose operand and result types differ. A form that several operations share as one program is listed under the
first of them.

## How the cases are derived

    build_tools/scripts/build_bounded_core_aten_suite.py \
        --software-spec examples/gemmini/target/software-spec.yaml --facts FACTS.json \
        --operations experiments/mlsys27/operation-suite/device_operations.json \
        --workloads examples/gemmini/target/phase0-workloads.yaml --captures CAPTURES --output-dir DIR
    experiments/mlsys27/operation-suite/capture_cases.py --suite DIR/bounded_core_aten_suite.json \
        --software-spec examples/gemmini/target/software-spec.yaml \
        --m2m MODEL2MLIR --m2m-python PYTHON --out spec-cases.jsonl
    experiments/mlsys27/operation-suite/reduce_forms.py --forms form-cases.jsonl \
        --spec-cases spec-cases.jsonl --out form-cases.jsonl

No case is edited after generation. The inputs decide the cases:

- **Software spec.** The operand and accumulator dtypes, and the width of one multiply-accumulate. Its
  `excluded_constructions` decide which captured programs the accelerator does not have to run.
- **Hardware facts.** The array size, the largest transfer and the sizes of the two on-chip stores. Every generated
  shape crosses one of these bounds, except the canonical one of each operation and an empty input to a sum. The
  profile records a bound the facts do not state.
- **Workloads.** `CAPTURES/LABEL/linalg.mlir` for each label of the roster. The capture inventory refuses held-out
  models. A workload gives calls with their arguments, and scalars.
- **PyTorch.** The operation schemas, their controls, their default result types and every expected result.

A case stays only if it shows something new about its operation:

- Each operation runs its canonical shape and one shape past the bounds, in each dtype. Contractions run the fewest
  shapes that show every tiling regime.
- Every matrix product crosses the operand store. Only the plainest one crosses the accumulator and the
  multiply-accumulate width, because those limits belong to the hardware and not to an operation.
- A workload call stays only if no other shape shows its regime. One dtype is enough, except for a bool operand or an
  addend that the product repeats.
- A scalar that rounds, such as 0.1 or 3, runs in each dtype. Exact scalars, axes and flags ride on other cases.
- One case for each operation and operand dtype leaves the result type out, so PyTorch's default applies. For an int8
  sum the default is int64. The case exists only if the default is an integer type that the spec does not declare, and
  if no operand values can overflow the accumulator. The generator proves the second part: it runs the call in float64
  with every operand at the end of its range. The device can then compute the exact result, and only the finished
  values are widened.
- A result can have another integer type than its operands, and that is another program. PyTorch wraps a value that does
  not fit in the narrower type, where a device often saturates, and it widens the narrower of two operands. Each
  operation that can convert gets one case for each such pair of declared types. An int32 to int8 case exists only
  if the result depends on the operand and some value wraps.
- One convolution has two groups, because the spec declares independent batches for a contraction and does not exclude
  groups. All 19 convolutions of the workloads have one group, so one case is enough.
- A form case stays if the generator does not reach its operation. Otherwise one form stays for each combination of
  types and input ranks, if no generated case of the operation has those types.

Integer arguments that PyTorch accepts in any order get values that tell them apart: a padding is `[1, 2, 3, 4]` and not
`[1, 1, 1, 1]`. An argument also gets a value that differs from its default, if that is legal. Exchanging two of them, or
ignoring one, then changes the expected result.

The generator checks each expected result. If zeros could replace an operand, or if all elements are equal, other operand
values must show more, or the case is refused. If no values can, the case says so in its field `not_shown`: `copy` never
reads its first operand, and `fill` writes one value everywhere.

Each input gets distinct values that include both ends of its range. Only the multiply-accumulate cases use one value,
the range minimum, because nothing smaller overflows.

## Fresh draw

The fixed suite is public, so a compiler could fit it. For a final grading run, choose a seed then and record it:

    build_bounded_core_aten_suite.py ... --draw-seed SEED --output-dir DIR
    capture_cases.py --suite DIR/fresh_draw_suite.json ... --out spec-cases.jsonl

This draws three cases per operation and dtype, or five if the operation takes a number. One more leaves the result
type out, under the rule above. Shapes, integer arguments and values are random. An axis list is sometimes all the axes
and sometimes a part of them. The scalars span negative, integer,
fractional, tiny and huge values, as far as PyTorch accepts them and the result stays finite. The same seed gives the
same cases, and each case stores its seed. A random call that PyTorch refuses, or that shows too little, is drawn again.
The suite file counts those calls by reason in `refused_draws`.

## Limits

- 13 operations have no generated case. PyTorch has no integer form of 11 of them, such as the pools. It accepts an int8
  operand for `mean` and `mean.dim` only with a floating result type, and the spec does not declare one. The 13 appear
  only in `form-cases.jsonl`, with small shapes, and a fresh draw does not reach them.
- No case asks for the int64 sum of an int32 tensor. A single int32 value can fill the accumulator, so no exact result
  is provable. The profile records this as `int32_operand_default_result` in `missing_bounds`, and the pool of each
  operation records the refused calls with the reason.
- `scalar_tensor` without a result type does not appear, and a fresh draw does not reach it either. Its default type is
  always float32, and the spec does not declare float32.
- PyTorch has no integer reference for a dilated convolution, so the dilation is always 1.
- The frontend has no program for a `cumsum` from int32 to int8. `capture_cases.py` prints the case and skips it. It
  captures `copy` and `slice_scatter` with operands of two types as programs with ill-typed operations, so those pairs
  have no case.
- A workload call that is too large to store, or that has no element, gives no case. The profile counts such calls by
  reason in `dropped_calls`: 207 calls of 14 operations are too large, and 6 sums are empty.
- No pointwise or movement case exceeds an on-chip store.
- A convolution past the operand store would need 557,100 stored numbers, so the generator refuses it. A compact tensor
  encoding would allow it.
- The int8 multiply-accumulate case detects saturation but not a wrap: the error is a multiple of 256. The int32 case
  detects both.
- The roster's `residual_cnn_scale` has no capture.
- `device_operations.json` lists overload names. The software spec admits operations by signature, so the list cannot
  yet be computed from it.
- Another target needs a software spec, a contract and hardware facts, and dtypes that PyTorch can compute with.
