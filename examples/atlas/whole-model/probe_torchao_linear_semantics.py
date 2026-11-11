"""Reproduce the one-Linear Model2MLIR → Merlin semantic boundary.

This is an offline diagnostic. It does not select an Atlas target, run the
physical board, or rewrite F32 source arithmetic into an MXU operation.

Run with Model2MLIR and Merlin on PYTHONPATH, for example:

  PYTHONPATH=/path/to/model2mlir:src python \
    examples/atlas/whole-model/probe_torchao_linear_semantics.py \
    --receipt /path/to/task/.tmp/torchao_linear_semantics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from m2m.api import convert
from m2m.capture.atlas_torchao import atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig
from torch import nn

from merlin.semantic_compiler.linalg_bridge import (
    LinalgBridgeError,
    translate_linalg_text,
)
from merlin.semantic_compiler.rtl_fp8pack import rtl_fp8pack_codes

ACTIVATION_CODE = 122
WEIGHT_CODE = 116
LANE_VALUES = (1.0, 1.0 / 16.0, 1.0 / 16.0)
EXPECTED_REJECTION = "BF16-to-FP8 truncation needs policy, domain, and scale code"


def _fixture() -> tuple[nn.Linear, torch.Tensor]:
    model = nn.Linear(32, 32, bias=False).eval()
    with torch.no_grad():
        model.weight.zero_()
        model.weight[0, :3] = torch.tensor(LANE_VALUES, dtype=torch.float32) * 2.0 ** (WEIGHT_CODE - 127)
    source = torch.zeros(32, 32, dtype=torch.float32)
    source[0, :3] = torch.tensor(LANE_VALUES, dtype=torch.float32) * 2.0 ** (ACTIVATION_CODE - 127)
    return model, source


def _capture() -> tuple[str, float, bytes, bytes]:
    model, source = _fixture()
    result = convert(
        model,
        (source,),
        quantization=QuantizationConfig(
            scheme="atlas_e8m0_fp8_linear",
            extra_args={"scale_codes_by_module": {"": [ACTIVATION_CODE, WEIGHT_CODE]}},
        ),
        backend="fx_importer",
        capture_trace=True,
    )
    from m2m.capture.atlas_torchao import AtlasE8M0Linear

    quantized = AtlasE8M0Linear(model, ACTIVATION_CODE, WEIGHT_CODE)
    output = float(quantized(source)[0, 0])
    activation_codes = bytes(atlas_fp8pack_tensor(source, ACTIVATION_CODE)[0, :3].view(torch.uint8).tolist())
    weight_codes = bytes(quantized.weight_fp8[0, :3].view(torch.uint8).tolist())
    return result.mlir_text, output, activation_codes, weight_codes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, help="optional JSON evidence path")
    args = parser.parse_args()

    mlir, source_output, activation_codes, weight_codes = _capture()
    assert activation_codes == weight_codes == bytes((0x38, 0x18, 0x18))
    model, source = _fixture()
    for code, values, packed in (
        (ACTIVATION_CODE, source[0, :3].numpy(), activation_codes),
        (WEIGHT_CODE, model.weight.detach()[0, :3].numpy(), weight_codes),
    ):
        assert bytes(rtl_fp8pack_codes(np.asarray(values, dtype=np.float32), code)) == packed

    # In the captured source the two dequantized operands feed an F32 matmul.
    # MXU0 rounds its running accumulator to BF16 after every product. The
    # two 1/256 products are each exactly half a BF16 ulp at 1, so each tie
    # rounds back to 1. This is an analytically exact counterexample.
    source_dot = Fraction(1) + 2 * Fraction(1, 256)
    target_dot = Fraction(1)
    combined_scale = Fraction(1, 2 ** (127 - ACTIVATION_CODE + 127 - WEIGHT_CODE))
    assert source_output == float(source_dot * combined_scale)
    assert source_dot != target_dot

    signatures = {
        "module_quantization": 'prov.quantization = "atlas_e8m0_fp8_linear"' in mlir,
        "module_scale_codes": 'prov.atlas_e8m0_scale_codes_by_module = "{\\22\\22:[122,116]}"' in mlir,
        "one_f32_matmul": len(re.findall(r'"linalg\.matmul"\(', mlir)) == 1
        and '"linalg.matmul"(%' in mlir
        and ': (tensor<32x32xf32>, tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>' in mlir,
        "f32_to_bf16_round": bool(re.search(r'"arith\.truncf"\(%\d+\).*: \(f32\) -> bf16', mlir)),
        "bf16_to_f32_extension": bool(re.search(r'"arith\.extf"\(%\d+\).*: \(bf16\) -> f32', mlir)),
        "f32_to_fp8_cast": bool(re.search(r'"arith\.truncf"\(%\d+\).*: \(f32\) -> f8E4M3FN', mlir)),
        "f32_dequantization": 'value = 3.125000e-02 : f32' in mlir
        and 'value = 0.00048828125 : f32' in mlir,
        "no_op_policy": "merlin.numeric_semantics" not in mlir,
        "no_op_domain": "merlin.input_domain" not in mlir,
        "no_op_scale": "merlin.scale_code" not in mlir,
    }
    assert all(signatures.values()), signatures
    try:
        translate_linalg_text(mlir, entry="forward", target_identity="synthetic")
    except LinalgBridgeError as exc:
        rejection = str(exc)
    else:
        raise AssertionError("Merlin unexpectedly admitted F32 TorchAO capture as an Atlas kernel")
    assert rejection == EXPECTED_REJECTION, rejection

    receipt = {
        "status": "compiler_refusal_confirmed",
        "mlir_sha256": hashlib.sha256(mlir.encode()).hexdigest(),
        "shape": [32, 32],
        "scale_codes": {"activation": ACTIVATION_CODE, "weight": WEIGHT_CODE},
        "fp8_codes_first_three": list(activation_codes),
        "torchao_fp8_bytes_equal_rtl_pack": True,
        "captured_signatures": signatures,
        "merlin_rejection": rejection,
        "f32_source_output_first_lane": source_output,
        "analytic_ordered_bf16_reference_first_lane": float(target_dot * combined_scale),
        "source_ordered_bf16_reference_first_lane_equal": False,
        "npu_model_qemu_spike_or_board_executed": False,
    }
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.receipt:
        args.receipt.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
