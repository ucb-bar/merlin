# One-site TorchAO → Merlin → Atlas VMEM selected-precision bridge

[`compile_torchao_gate32_vmem.py`](compile_torchao_gate32_vmem.py) is a
fail-closed bridge for **one** source-derived 32×32×32 tile from SmolVLA
`vlm_with_expert.lm_expert.layers.0.mlp.gate_proj`. It reconstructs the Linear
from the pinned BF16 source panel, runs Model2MLIR's TorchAO
`atlas_e8m0_fp8_linear` capture, verifies the activation and weight FP8 bytes
against the fixture and Merlin's RTL FP8Pack oracle, and creates Merlin's
`pack_fp8 → matmul → mul_bf16_zero` semantic request. It then binds that
request to the reviewed, hand-scheduled Atlas VMEM machine template and emits
the 168-byte program with `atlas-opt` and `atlas-emit`. This is a one-site
template-backed lowering, **not a general automatic converter** from arbitrary
TorchAO MLIR.

The command requires `--selected-precision mxu1-ordered-bf16-vpu-scale-v1`.
This deliberately changes the captured TorchAO FP8-dequantized **F32** matmul
to Atlas MXU1's ordered **BF16** accumulation and BF16 VPU output scale. The
receipt records `source_equivalent: false`; no F32 equivalence is claimed.
At runtime, the BF16 input and immutable FP8 weight start in VMEM, and the
activation pack, MXU result, and scaled output stay on device. There is no
host numerical intermediate, DRAM, or DMA in the image. The host computes
source and target references only for this offline check.

## Run

Use a Model2MLIR environment for capture and a Python 3.14 environment for
the pinned `npu_model`. Both the model source archive and its Git object
directory are required so the profiler verifies every source blob against
revision `74982e7c68bd28ba6505b4df37290f198102ccce`.

```sh
export PYTHONPATH="$MODEL2MLIR_ROOT:$ATLAS_MLIR_ROOT/python:$ATLAS_MLIR_ROOT:$PWD/src"
python examples/atlas/whole-model/compile_torchao_gate32_vmem.py \
  --fixture "$MODEL2MLIR_ROOT/workloads/smolvla/fixtures/gate32_mxu0_domain/panel.npz" \
  --fixture-receipt "$MODEL2MLIR_ROOT/workloads/smolvla/fixtures/gate32_mxu0_domain/receipt.json" \
  --atlas-source "$ATLAS_MLIR_ROOT" --atlas-bin "$ATLAS_BIN" \
  --model-root "$MODEL_ROOT" --model-git-dir "$MODEL_GIT_DIR" \
  --model-python "$PYTHON314" \
  --selected-precision mxu1-ordered-bf16-vpu-scale-v1 \
  --out "$TMPDIR/torchao-gate32-vmem"
```

The output contains `captured-source.mlir`, `merlin-request.json`,
`machine.mlir`, `program.bin`, `program.json`,
`activation-bf16-rowmajor.bin`, `weight-fp8.bin`, `staging.json`,
`model-receipt.json`, and `bridge-receipt.json`. `staging.json` binds the
initial VMEM inputs at `0x1000` and `0x1800`, the output at `0x1c00`, and the
packed activation at `0x2400`; the exclusive end is `0x2800`. The output
directory must be fresh. Any change to the
pinned source fixture, TorchAO capture shape, machine template, emitted
program, or model source tree fails before claiming success.

## Verified result

The checked [bridge receipt](evidence/torchao-gate32-selected-vmem-v1.json)
and [model receipt](evidence/torchao-gate32-selected-vmem-model-v1.json) bind
these facts:

| Check | Result |
| --- | ---: |
| Source-derived TorchAO capture | 21 decomposed, 0 opaque; SHA-256 `b3c2a1fd…` |
| E8M0 activation / weight codes | `122 / 116`; exact FP8 bytes match fixture and RTL pack |
| Merlin semantic request | `71404542d496…`; MXU1 ordered BF16 policy explicitly selected |
| Atlas machine / binary | `2cdf366b704d…` / `87788057c060…`; 168 bytes |
| VMEM window / guards | 6,144 bytes / 8 bytes; entire touched window and guards exact |
| Model repetitions | 2 identical; full output SHA-256 `cd798ea07fb8…` |
| Counters per repetition | 1,099 device cycles; cycle CSR 1,091; instruction CSR 33 |
| Busy cycles | MXU1 101; VPU 197; DMA 0 |
| Runtime host numerical intermediate / DRAM / DMA | 0 bytes / none / none |
| Captured F32 versus selected BF16 target, 1,024 outputs | mean absolute `0.0001045437093`; max `0.0009384155273`; RMS `0.0001575374087`; 998 differ |

The profiler checks the packed activation and physical BF16 output against
the independent MXU1 reference, verifies every byte of the touched VMEM
window including input and guards, and requires the program to halt and drain.
It reads cycle and instruction CSRs and requires both MXU1 and VPU busy cycles
to be positive. These counters describe a small correctness tile; they are
not a full-layer utilization result. No physical board was used.
