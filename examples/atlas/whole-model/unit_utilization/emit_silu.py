#!/usr/bin/env python3
"""Emit the first source expert layer's BF16 SiLU×up VPU isolation.

The 64 independent N32 tiles are semantic work, with no scheduling variant.
Atlas-MLIR chooses the machine schedule under Merlin's no-DRAM flag.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

BASE_WORD = 0x84000 // 4
TILES = 64
LANES_PER_TILE = 32 * 32
VMEM_BYTES = 1048576
TANH_TABLE_BYTES = 65536 * 2


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def bf16_rne(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def as_f32(words: np.ndarray) -> np.ndarray:
    return (words.astype(np.uint32) << 16).view(np.float32)


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    result = bf16_rne(as_f32(a) * as_f32(b))
    return np.where(np.isnan(as_f32(a) * as_f32(b)), np.uint16(0x7FC0), result).astype(np.uint16)


def add_truncated(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    result = as_f32(a) + as_f32(b)
    return np.where(np.isnan(result), np.uint16(0x7FC0), (result.view(np.uint32) >> 16).astype(np.uint16))


def physical(words: np.ndarray) -> bytes:
    if words.shape != (32, 32):
        raise ValueError("expected one BF16 M32×N32 tile")
    return words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def vpu_binary(dest: str, left: str, right: str, kind: str) -> str:
    operands = "(!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16"
    return f'    %{dest} = "atlas.virtual_vpu_binary"(%{left}, %{right}) {{kind = "{kind}"}} : {operands}'


def vpu_unary(dest: str, operand: str, kind: str) -> str:
    signature = "(!atlas.virtual_bf16) -> !atlas.virtual_bf16"
    return f'    %{dest} = "atlas.virtual_vpu_unary"(%{operand}) {{kind = "{kind}"}} : {signature}'


def emit(fixture: Path, capture_path: Path, tanh_path: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError("output must be fresh")
    capture = json.loads(capture_path.read_text())
    if (
        capture.get("schema") != "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1"
        or capture.get("source_shapes", {}).get("gate") != [1, 50, 2048]
        or capture.get("source_shapes", {}).get("up") != [1, 50, 2048]
        or sha(fixture.read_bytes()) != capture.get("fixture_sha256")
    ):
        raise ValueError("not the pinned TorchAO-chain expert layer fixture")
    with np.load(fixture, allow_pickle=False) as arrays:
        values = {}
        for name in ("gate_output_fp32", "up_output_fp32"):
            arr = arrays[name]
            recorded = capture["arrays"][name]
            if (
                list(arr.shape) != [50, 2048]
                or str(arr.dtype) != recorded["dtype"]
                or sha(arr.tobytes()) != recorded["sha256"]
            ):
                raise ValueError(f"source array changed: {name}")
            values[name] = bf16_rne(arr[:32].copy())
    table_raw = gzip.decompress(tanh_path.read_bytes())
    if len(table_raw) != TANH_TABLE_BYTES:
        raise ValueError("expected exhaustive selected-RTL BF16 tanh table")
    table = np.frombuffer(table_raw, dtype="<u2")

    bf16 = TensorType((32, 32), "bf16", "atlas_rtl_bf16")
    nodes = []
    boundaries = []
    outputs = []
    lines = [
        "// TorchAO-chain expert layer0 M0×N2048 SiLU(gate)×up; source values rounded to BF16.",
        "module {",
        "  func.func @smolvla_expert_silu_m0() -> !atlas.virtual_state "
        "attributes {atlas.resident_vmem, atlas.resident_full_vmem} {",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
        '    %half = "atlas.virtual_vpu_splat"() {bits = 16128 : i32} : () -> !atlas.virtual_bf16',
        '    %one = "atlas.virtual_vpu_splat"() {bits = 16256 : i32} : () -> !atlas.virtual_bf16',
    ]
    slots = {}
    next_word = BASE_WORD
    for tile in range(TILES):
        for kind, purpose in (("gate", "input"), ("up", "input"), ("out", "output")):
            name = f"{kind}_{tile}"
            slots[name] = next_word
            lines.append(
                f'    %{name}_slot = "atlas.virtual_slot"() '
                f'{{kind = "bf16", words = 512 : i32, slot_word = {next_word} : i32, '
                f'purpose = "{purpose}", pinned = true}} : () -> !atlas.virtual_spill'
            )
            next_word += 512
        gate, up, out = (f"{kind}_{tile}" for kind in ("gate", "up", "out"))
        nodes.extend(
            (
                SemanticNode(gate, "input", (), bf16, effect="input"),
                SemanticNode(up, "input", (), bf16, effect="input"),
                SemanticNode(f"half_{tile}", "mul_bf16_half", (gate,), bf16),
                SemanticNode(f"tanh_{tile}", "tanh_bf16", (f"half_{tile}",), bf16),
                SemanticNode(f"oneplus_{tile}", "add_bf16_one", (f"tanh_{tile}",), bf16),
                SemanticNode(f"silu_{tile}", "mul_bf16", (f"half_{tile}", f"oneplus_{tile}"), bf16),
                SemanticNode(out, "mul_bf16", (f"silu_{tile}", up), bf16),
            )
        )
        boundaries.extend(((gate, "vmem_bf16_tile"), (up, "vmem_bf16_tile")))
        outputs.append(out)
    if next_word * 4 > VMEM_BYTES:
        raise ValueError("SiLU staging exceeds conservative 1 MiB VMEM")
    request = KernelRequest(
        nodes=tuple(nodes),
        outputs=tuple(outputs),
        output_storages=("vmem_bf16_tile",) * len(outputs),
        input_storages=tuple(boundaries),
        target_identity="atlas-npu-0079c0541111197741a231c002e3843fa6f545b2",
        lowering_policy="strict-native",
        source_identity=f"{capture['checkpoint']}:{capture['quantization_id']}:expert-layer0-gate-up-M0N2048-SiLU",
    )
    request = KernelRequest.from_record(request.record())
    state = 0
    for tile in range(TILES):
        gate, up, out = (f"{kind}_{tile}" for kind in ("gate", "up", "out"))
        for name in (gate, up):
            state += 1
            lines.append(
                f'    %s{state}, %{name} = "atlas.virtual_restore"(%s{state - 1}, %{name}_slot) '
                ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
            )
        lines.extend(
            (
                vpu_binary(f"half_{tile}", gate, "half", "mul"),
                vpu_unary(f"tanh_{tile}", f"half_{tile}", "tanh"),
                vpu_binary(f"oneplus_{tile}", "one", f"tanh_{tile}", "add"),
                vpu_binary(f"silu_{tile}", f"half_{tile}", f"oneplus_{tile}", "mul"),
                vpu_binary(out, f"silu_{tile}", up, "mul"),
            )
        )
        state += 1
        lines.append(
            f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %{out}_slot, %{out}) '
            ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
        )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}", ""))
    virtual = "\n".join(lines)

    first, last = BASE_WORD * 4 - 4, next_word * 4 + 4
    initial = bytearray((i * 13 + 71) % 256 for i in range(last - first))
    expected = bytearray(initial)
    output_hashes = []
    half_words = np.full((32, 32), 0x3F00, dtype=np.uint16)
    one_words = np.full((32, 32), 0x3F80, dtype=np.uint16)
    for tile in range(TILES):
        gate = values["gate_output_fp32"][:, tile * 32 : (tile + 1) * 32]
        up = values["up_output_fp32"][:, tile * 32 : (tile + 1) * 32]
        gate_half = mul(gate, half_words)
        tanh = table[gate_half]
        one_plus = add_truncated(one_words, tanh)
        result = mul(mul(gate_half, one_plus), up)
        for kind, payload in (("gate", physical(gate)), ("up", physical(up))):
            offset = slots[f"{kind}_{tile}"] * 4 - first
            initial[offset : offset + len(payload)] = payload
            expected[offset : offset + len(payload)] = payload
        payload = physical(result)
        offset = slots[f"out_{tile}"] * 4 - first
        initial[offset : offset + len(payload)] = b"\xa5" * len(payload)
        expected[offset : offset + len(payload)] = payload
        output_hashes.append(sha(payload))
    output.mkdir(parents=True)
    (output / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (output / "virtual.mlir").write_text(virtual)
    (output / "vmem-input.bin").write_bytes(initial)
    (output / "vmem-expected.bin").write_bytes(expected)
    receipt = {
        "schema": "merlin.smolvla_unit_util_source.v1",
        "mode": "vpu",
        "operator": "expert_layer0_silu_gate_times_up",
        "source_value_scope": (
            "pinned TorchAO-chain gate/up FP32 intermediates rounded to BF16; isolated diagnostic ABI"
        ),
        "fixture_sha256": capture["fixture_sha256"],
        "source_capture_receipt_sha256": sha(capture_path.read_bytes()),
        "quantization_id": capture["quantization_id"],
        "rtl_tanh_table_sha256": sha(tanh_path.read_bytes()),
        "request_digest": request.digest(),
        "virtual_sha256": sha(virtual.encode()),
        "slots_word": slots,
        "window_start": first,
        "window_end": last,
        "window_bytes": last - first,
        "input_sha256": sha(initial),
        "expected_sha256": sha(expected),
        "output_sha256": output_hashes,
        "valid_mac_count": 0,
        "vpu_scale_elements": 0,
        "vpu_valid_lane_ops": 5 * TILES * LANES_PER_TILE,
        "vpu_issued_lane_ops": 5 * TILES * LANES_PER_TILE,
        "vpu_op_class_counts": {
            "bf16_mul": 3 * TILES * LANES_PER_TILE,
            "bf16_tanh": TILES * LANES_PER_TILE,
            "bf16_add": TILES * LANES_PER_TILE,
        },
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_runs": 0,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--tanh-table", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = emit(args.fixture, args.fixture_receipt, args.tanh_table, args.out_dir)
    print(json.dumps({key: receipt[key] for key in ("virtual_sha256", "window_bytes", "vpu_valid_lane_ops")}))


if __name__ == "__main__":
    main()
