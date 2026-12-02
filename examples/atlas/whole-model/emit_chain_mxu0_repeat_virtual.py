#!/usr/bin/env python3
"""Emit a source-bound, synthetic repeated-panel MXU0 saturation diagnostic.

The two M blocks and the first K32/N32 panel come from the pinned quantized
SmolVLA chain fixture. Repeating that same panel is an ablation, not a model
operator. Merlin and Atlas-MLIR still own all machine-code generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from atlas_bringup_gate import digest
from emit_unit_utilization_virtual import mxu0_raw_oracle

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

TARGET = "atlas-npu-0079c0541111197741a231c002e3843fa6f545b2"
BASE_WORD = 0x84000 // 4
REPEATS = (1, 2, 4, 8, 16, 32, 64)


def _physical_bf16(words: np.ndarray) -> bytes:
    return words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def prepare(fixture_path: Path, receipt_path: Path, repeats: int, output: Path) -> dict:
    if repeats not in REPEATS or output.exists():
        raise ValueError("repeats must be bounded and output directory fresh")
    capture = json.loads(receipt_path.read_text())
    if (
        capture.get("schema") != "smolvla.atlas_quantized_chain_gate_fixture.v1"
        or capture.get("quantization_id") != "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
        or capture.get("prefix_cache_sha256") != "7c72e5714aa05933793c03d2d1393906ac79fed172c9fec0d8017afe8c852fbf"
        or capture.get("fixture_mnk") != [50, 128, 720]
        or digest(fixture_path.read_bytes()) != capture.get("fixture_sha256")
    ):
        raise ValueError("not the pinned quantized-chain gate fixture")
    with np.load(fixture_path, allow_pickle=False) as arrays:
        for name, row in capture["arrays"].items():
            value = arrays[name]
            if (
                list(value.shape) != row["shape"]
                or str(value.dtype) != row["dtype"]
                or digest(value.tobytes()) != row["sha256"]
            ):
                raise ValueError(f"source array changed: {name}")
        source_a = arrays["activation_fp8"].copy()
        source_w = arrays["weight_fp8"].copy()
    activation = np.zeros((2, 32, 32), dtype=np.uint8)
    activation[0] = source_a[:32, :32]
    activation[1, :18] = source_a[32:50, :32]
    weight = source_w[:32, :32].copy()

    fp8 = TensorType((32, 32), "fp8_e4m3fn", "atlas_e8m0")
    bf16 = TensorType((32, 32), "bf16", "atlas_rtl_bf16")
    acc = TensorType((32, 32), "atlas_mxu0_acc", "atlas_ordered_bf16_fma")
    nodes = [
        SemanticNode("activation_0", "input", (), fp8, effect="input"),
        SemanticNode("activation_1", "input", (), fp8, effect="input"),
        SemanticNode("weight_0", "input", (), fp8, effect="input"),
    ]
    for repeat in range(repeats):
        for m in range(2):
            name = f"acc_{m}_{repeat}"
            inputs = (f"activation_{m}", "weight_0")
            if repeat:
                inputs += (f"acc_{m}_{repeat - 1}",)
            nodes.append(
                SemanticNode(name, "atlas_mxu0_reset" if repeat == 0 else "atlas_mxu0_accumulate", inputs, acc)
            )
    for m in range(2):
        nodes.append(SemanticNode(f"raw_result_{m}", "atlas_mxu0_readout_bf16", (f"acc_{m}_{repeats - 1}",), bf16))
    request = KernelRequest.from_record(
        KernelRequest(
            nodes=tuple(nodes),
            outputs=("raw_result_0", "raw_result_1"),
            output_storages=("vmem_bf16_tile", "vmem_bf16_tile"),
            input_storages=(
                ("activation_0", "vmem_fp8_tile"),
                ("activation_1", "vmem_fp8_tile"),
                ("weight_0", "vmem_fp8_tile"),
            ),
            target_identity=TARGET,
            lowering_policy="strict-native",
            source_identity=(
                f"{capture['checkpoint']}:{capture['source_module']}:{capture['quantization_id']}:"
                f"{capture['fixture_sha256']}:K32-panel0-repeat{repeats}-two-M-streams-diagnostic"
            ),
        ).record()
    )
    lines = [
        f"// Quantized-chain source panel 0, repeated {repeats} times on two M streams; diagnostic only.",
        "module {",
        "  func.func @smolvla_chain_mxu0_repeat() -> !atlas.virtual_state attributes {atlas.resident_vmem} {",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    slots = {}
    word = BASE_WORD
    for name, kind, words, purpose in (
        ("activation_0", "fp8", 256, "input"),
        ("activation_1", "fp8", 256, "input"),
        ("weight_0", "fp8", 256, "input"),
        ("raw_result_0", "bf16", 512, "output"),
        ("raw_result_1", "bf16", 512, "output"),
    ):
        slots[name] = word
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() '
            f'{{kind = "{kind}", words = {words} : i32, slot_word = {word} : i32, '
            f'purpose = "{purpose}", pinned = true}} : () -> !atlas.virtual_spill'
        )
        word += words
    if word > 196608:
        raise ValueError("diagnostic exceeds resident bank-2 frame")
    state = 0
    for name in ("activation_0", "activation_1", "weight_0"):
        state += 1
        lines.append(
            f'    %s{state}, %{name} = "atlas.virtual_restore"(%s{state - 1}, %{name}_slot) '
            ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)"
        )
    state += 1
    lines.append(
        f'    %s{state}, %weight_handle = "atlas.virtual_mxu_load_weight"(%s{state - 1}, %weight_0) '
        "{unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) "
        "-> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)"
    )
    for repeat in range(repeats):
        for m in range(2):
            name = f"acc_{m}_{repeat}"
            node = request.node(name)
            previous = f"acc_{m}_{repeat - 1}"
            if repeat == 0:
                if node.op != "atlas_mxu0_reset" or node.inputs != (f"activation_{m}", "weight_0"):
                    raise ValueError("semantic reset changed")
                operands = f"%s{state}, %activation_{m}, %weight_handle"
                types = "!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>"
                operation = "atlas.virtual_mxu_reset"
            else:
                if node.op != "atlas_mxu0_accumulate" or node.inputs != (f"activation_{m}", "weight_0", previous):
                    raise ValueError("semantic accumulation changed")
                operands = f"%s{state}, %activation_{m}, %weight_handle, %{previous}"
                types = (
                    "!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>"
                )
                operation = "atlas.virtual_mxu_accumulate"
            state += 1
            lines.append(
                f'    %s{state}, %{name} = "{operation}"({operands}) : ({types}) '
                "-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)"
            )
    for m in range(2):
        name = f"raw_result_{m}"
        state += 1
        lines.append(
            f'    %s{state}, %{name} = "atlas.virtual_mxu_readout_bf16"(%s{state - 1}, %acc_{m}_{repeats - 1}) '
            ": (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
        )
        state += 1
        lines.append(
            f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %{name}_slot, %{name}) '
            ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
        )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}"))
    virtual = "\n".join(lines) + "\n"

    first = BASE_WORD * 4 - 4
    last = word * 4 + 4
    initial = bytearray((i * 13 + 71) % 256 for i in range(last - first))
    expected = bytearray(initial)
    for m in range(2):
        at = slots[f"activation_{m}"] * 4 - first
        initial[at : at + 1024] = activation[m].tobytes()
        expected[at : at + 1024] = activation[m].tobytes()
    at = slots["weight_0"] * 4 - first
    initial[at : at + 1024] = weight.tobytes()
    expected[at : at + 1024] = weight.tobytes()
    output_hashes = []
    for m in range(2):
        raw = _physical_bf16(
            mxu0_raw_oracle(np.repeat(activation[m : m + 1], repeats, axis=0), np.repeat(weight[None], repeats, axis=0))
        )
        at = slots[f"raw_result_{m}"] * 4 - first
        initial[at : at + 2048] = b"\xa5" * 2048
        expected[at : at + 2048] = raw
        output_hashes.append(digest(raw))
    output.mkdir(parents=True)
    (output / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (output / "virtual.mlir").write_text(virtual)
    (output / "vmem-input.bin").write_bytes(initial)
    (output / "vmem-expected.bin").write_bytes(expected)
    receipt = {
        "schema": "merlin.smolvla_chain_mxu0_repeat_source.v1",
        "scope": "synthetic_repeated_source_panel_diagnostic_not_model_operator",
        "quantization_id": capture["quantization_id"],
        "fixture_sha256": capture["fixture_sha256"],
        "source_capture_receipt_sha256": digest(receipt_path.read_bytes()),
        "request_digest": request.digest(),
        "virtual_sha256": digest(virtual.encode()),
        "repeats": repeats,
        "streams": 2,
        "valid_m_rows": [32, 18],
        "source_k_panel": 0,
        "slots_word": slots,
        "window_start": first,
        "window_end": last,
        "input_window_sha256": digest(initial),
        "expected_window_sha256": digest(expected),
        "output_sha256": output_hashes,
        "synthetic_operator_valid_macs": 50 * 32 * 32 * repeats,
        "source_model_useful_macs": None,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_runs": 0,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--repeats", type=int, choices=REPEATS, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.fixture_npz, args.fixture_receipt, args.repeats, args.out_dir)
    print(json.dumps({key: result[key] for key in ("repeats", "virtual_sha256", "synthetic_operator_valid_macs")}))


if __name__ == "__main__":
    main()
