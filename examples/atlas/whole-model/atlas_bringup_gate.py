#!/usr/bin/env python3
"""Lower a source-derived SmolVLA gate semantic request to Atlas virtual IR."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_request(fixture: Path, capture: dict, panels: int) -> KernelRequest:
    """Represent the exact FP8 gate computation without physical registers."""
    if panels not in (1, 23):
        raise ValueError("supported source milestones are K32 and K720")
    bf16 = TensorType((32, 32), "bf16", "atlas_rtl_bf16")
    fp8 = TensorType((32, 32), "fp8_e4m3fn", "atlas_e8m0")
    acc = TensorType((32, 32), "atlas_mxu0_acc", "atlas_ordered_bf16_fma")
    nodes: list[SemanticNode] = []
    boundaries: list[tuple[str, str]] = []
    previous: str | None = None
    for panel in range(panels):
        a, w, packed, product = (f"activation_{panel}", f"weight_{panel}", f"packed_{panel}", f"acc_{panel}")
        nodes.extend(
            (
                SemanticNode(a, "input", (), bf16, effect="input"),
                SemanticNode(w, "input", (), fp8, effect="input"),
                SemanticNode(
                    packed,
                    "atlas_bf16_to_fp8_e8m0",
                    (a,),
                    fp8,
                    attrs=(("scale_code", 122),),
                ),
                SemanticNode(
                    product,
                    "atlas_mxu0_reset" if previous is None else "atlas_mxu0_accumulate",
                    (packed, w) if previous is None else (packed, w, previous),
                    acc,
                ),
            )
        )
        boundaries.extend(((a, "vmem_bf16_tile"), (w, "vmem_fp8_tile")))
        previous = product
    assert previous is not None
    nodes.extend(
        (
            SemanticNode("raw_result", "atlas_mxu0_readout_bf16", (previous,), bf16),
            SemanticNode(
                "gate_output",
                "atlas_vpu_scale_bf16",
                ("raw_result",),
                bf16,
                attrs=(("bits", 14208),),
            ),
        )
    )
    return KernelRequest(
        nodes=tuple(nodes),
        outputs=("gate_output",),
        output_storages=("vmem_bf16_tile",),
        input_storages=tuple(boundaries),
        target_identity="atlas-npu-0079c0541111197741a231c002e3843fa6f545b2",
        lowering_policy="strict-native",
        source_identity=f"{capture['checkpoint']}:{capture['module']}:{digest(fixture.read_bytes())}:K{panels * 32}",
    )


def emit_virtual(request: KernelRequest, *, base_word: int) -> tuple[str, dict[str, int]]:
    """Emit typed virtual operations from the checked semantic node graph."""
    if base_word < 0 or base_word % 256:
        raise ValueError("resident base must be 256-word aligned")
    panels = (len(request.nodes) - 2) // 4
    if len(request.nodes) != panels * 4 + 2 or panels not in (1, 23):
        raise ValueError("request is not an admitted gate milestone")
    lines = [
        "// Source-derived SmolVLA gate. Logical SSA and pinned resident VMEM; no machine ops.",
        "module {",
        "  func.func @smolvla_gate() -> !atlas.virtual_state attributes {atlas.resident_vmem} {",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    slots: dict[str, int] = {}
    word = base_word
    for panel in range(panels):
        for name, kind, words in ((f"activation_{panel}", "bf16", 512), (f"weight_{panel}", "fp8", 256)):
            node = request.node(name)
            if node.op != "input" or (name, f"vmem_{kind}_tile") not in request.input_storages:
                raise ValueError("semantic input or boundary changed")
            slots[name] = word
            lines.append(
                f'    %{name}_slot = "atlas.virtual_slot"() '
                f'{{kind = "{kind}", words = {words} : i32, slot_word = {word} : i32, '
                'purpose = "input", pinned = true} : () -> !atlas.virtual_spill'
            )
            word += words
    slots["gate_output"] = word
    lines.append(
        f'    %gate_output_slot = "atlas.virtual_slot"() '
        f'{{kind = "bf16", words = 512 : i32, slot_word = {word} : i32, '
        'purpose = "output", pinned = true} : () -> !atlas.virtual_spill'
    )
    word += 512
    if word > 196608:
        raise ValueError("resident gate milestone exceeds bank2")
    state = 0
    previous_acc = ""
    for panel in range(panels):
        a, w, packed, product = (f"activation_{panel}", f"weight_{panel}", f"packed_{panel}", f"acc_{panel}")
        if request.node(packed).op != "atlas_bf16_to_fp8_e8m0" or dict(request.node(packed).attrs) != {
            "scale_code": 122
        }:
            raise ValueError("semantic activation pack changed")
        state += 1
        lines.append(
            f'    %s{state}, %{a} = "atlas.virtual_restore"(%s{state - 1}, %{a}_slot) '
            ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
        )
        state += 1
        lines.append(
            f'    %s{state}, %{w} = "atlas.virtual_restore"(%s{state - 1}, %{w}_slot) '
            ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)"
        )
        lines.append(
            f'    %{packed} = "atlas.virtual_pack_fp8"(%{a}) {{scale_code = 122 : i32}} '
            ": (!atlas.virtual_bf16) -> !atlas.virtual_fp8"
        )
        state += 1
        lines.append(
            f'    %s{state}, %weight_handle_{panel} = "atlas.virtual_mxu_load_weight"(%s{state - 1}, %{w}) '
            "{unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) "
            "-> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)"
        )
        node = request.node(product)
        if panel == 0:
            if node.op != "atlas_mxu0_reset" or node.inputs != (packed, w):
                raise ValueError("semantic MXU reset changed")
            operands = f"%s{state}, %{packed}, %weight_handle_{panel}"
            types = "!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>"
            opname = "atlas.virtual_mxu_reset"
        else:
            if node.op != "atlas_mxu0_accumulate" or node.inputs != (packed, w, previous_acc):
                raise ValueError("semantic MXU accumulation changed")
            operands = f"%s{state}, %{packed}, %weight_handle_{panel}, %{previous_acc}"
            types = "!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>"
            opname = "atlas.virtual_mxu_accumulate"
        state += 1
        lines.append(
            f'    %s{state}, %{product} = "{opname}"({operands}) : ({types}) '
            "-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)"
        )
        previous_acc = product
    if (
        request.node("raw_result").inputs != (previous_acc,)
        or request.node("raw_result").op != "atlas_mxu0_readout_bf16"
    ):
        raise ValueError("semantic readout changed")
    state += 1
    lines.append(
        f'    %s{state}, %raw_result = "atlas.virtual_mxu_readout_bf16"(%s{state - 1}, %{previous_acc}) '
        ": (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
    )
    if request.node("gate_output").op != "atlas_vpu_scale_bf16" or dict(request.node("gate_output").attrs) != {
        "bits": 14208
    }:
        raise ValueError("semantic output scale changed")
    lines.extend(
        (
            '    %scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16',
            '    %gate_output = "atlas.virtual_vpu_binary"(%raw_result, %scale) {kind = "mul"} '
            ": (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16",
        )
    )
    state += 1
    lines.append(
        f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %gate_output_slot, %gate_output) '
        ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
    )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}"))
    return "\n".join(lines) + "\n", slots


def mxu0_target_oracle(activation_fp8: np.ndarray, weight_fp8: np.ndarray, scale_power: int = -16) -> np.ndarray:
    """Ordered per-MAC BF16-FMA MXU0 output, including the VPU power-of-two scale."""

    def decode(codes: np.ndarray) -> np.ndarray:
        exponent = (codes >> 3) & 15
        mantissa = codes & 7
        if np.any((exponent == 15) & (mantissa == 7)):
            raise ValueError("FP8 NaN in pretrained gate panel")
        magnitude = np.where(
            exponent == 0,
            mantissa.astype(np.float32) * np.float32(2.0**-9),
            np.ldexp(1.0 + mantissa.astype(np.float32) / 8.0, exponent.astype(np.int32) - 7),
        )
        return np.where(codes & 128, -magnitude, magnitude).astype(np.float32)

    def bf16_round(values: np.ndarray) -> np.ndarray:
        bits = values.astype(np.float32).view(np.uint32)
        return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    result = np.zeros((32, 32), dtype=np.float32)
    for a_codes, w_codes in zip(activation_fp8, weight_fp8, strict=True):
        a = decode(a_codes)
        w = decode(w_codes)
        for inner in range(32):
            result = (bf16_round(result + np.outer(a[:, inner], w[:, inner])).astype(np.uint32) << 16).view(np.float32)
    return bf16_round(result * np.float32(2.0**scale_power))


def prepare_virtual(
    *, fixture_npz: Path, fixture_receipt: Path, k_panels: int, base_word: int, out_dir: Path
) -> dict[str, object]:
    if out_dir.exists():
        raise ValueError("output directory must be fresh")
    capture = json.loads(fixture_receipt.read_text())
    if (
        capture["schema"] != "smolvla.atlas_gate32_full_k_tile.v1"
        or capture["tile_mnk"] != [32, 32, 720]
        or capture["bias_present"]
        or digest(fixture_npz.read_bytes()) != capture["fixture_sha256"]
    ):
        raise ValueError("not the pinned pretrained gate32 source fixture")
    with np.load(fixture_npz, allow_pickle=False) as fixture:
        arrays = {}
        for name, recorded in capture["arrays"].items():
            value = fixture[name]
            if list(value.shape) != recorded["shape"] or str(value.dtype) != recorded["dtype"]:
                raise ValueError(f"source array shape/type changed: {name}")
            if digest(value.tobytes()) != recorded["sha256"]:
                raise ValueError(f"source array bytes changed: {name}")
            arrays[name] = value.copy()
    request = source_request(fixture_npz, capture, k_panels)
    request = KernelRequest.from_record(request.record())
    virtual, slots = emit_virtual(request, base_word=base_word)
    activation_bf16 = arrays["source_activation_bf16_words"][:k_panels]
    staged_activation = activation_bf16.reshape(k_panels, 32, 2, 16).transpose(0, 2, 1, 3).astype("<u2")
    oracle_words = mxu0_target_oracle(arrays["activation_fp8"][:k_panels], arrays["weight_fp8"][:k_panels])
    oracle_physical = oracle_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    out_dir.mkdir(parents=True)
    (out_dir / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (out_dir / "virtual.mlir").write_text(virtual)
    receipt = {
        "schema": "merlin.smolvla_gate_virtual_source.v1",
        "fixture_sha256": capture["fixture_sha256"],
        "request_digest": request.digest(),
        "virtual_sha256": digest(virtual.encode()),
        "k_panels": k_panels,
        "slots_word": slots,
        "bf16_input_staging_layout": "32x32 logical rows split into two consecutive 32x16 MREG halves",
        "bf16_input_staging_sha256": digest(staged_activation.tobytes()),
        "fp8_weight_staging_sha256": digest(arrays["weight_fp8"][:k_panels].tobytes()),
        "target_oracle": "mxu0_ordered_bf16_fma_then_vpu_mul_2^-16",
        "target_oracle_words_sha256": digest(oracle_words.astype("<u2").tobytes()),
        "target_oracle_vmem_bytes_sha256": digest(oracle_physical),
        "compiler_validated": False,
        "board_runs": 0,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--k-panels", type=int, choices=(1, 23), required=True)
    parser.add_argument("--base-word", type=lambda value: int(value, 0), default=0x84000 // 4)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = prepare_virtual(
        fixture_npz=args.fixture_npz,
        fixture_receipt=args.fixture_receipt,
        k_panels=args.k_panels,
        base_word=args.base_word,
        out_dir=args.out_dir,
    )
    print(json.dumps({"request_digest": receipt["request_digest"], "virtual_sha256": receipt["virtual_sha256"]}))


if __name__ == "__main__":
    sys.exit(main())
