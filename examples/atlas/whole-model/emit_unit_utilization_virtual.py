#!/usr/bin/env python3
"""Emit source-bound, resident MXU0/MXU1/VPU ablations for Atlas compilation.

The output is semantic Atlas virtual IR, never machine instructions. Its
source is the pinned pretrained SmolVLA gate tile and its natural FP8/BF16
capture. Compilation must go through Merlin's no-DRAM Atlas route.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from atlas_bringup_gate import digest
from independent_mxu1_ipt_oracle import mxu1_accumulate

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

PANELS = 23
BASE_WORD = 0x84000 // 4
FRAME_END_WORD = 196608
TARGET = "atlas-npu-0079c0541111197741a231c002e3843fa6f545b2"


def _decode_fp8(codes: np.ndarray) -> np.ndarray:
    exponent = (codes >> 3) & 15
    mantissa = codes & 7
    if np.any((exponent == 15) & (mantissa == 7)):
        raise ValueError("FP8 NaN in source tile")
    magnitude = np.where(
        exponent == 0,
        mantissa.astype(np.float32) * np.float32(2.0**-9),
        np.ldexp(1.0 + mantissa.astype(np.float32) / 8.0, exponent.astype(np.int32) - 7),
    )
    return np.where(codes & 128, -magnitude, magnitude).astype(np.float32)


def _bf16_round(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def mxu0_raw_oracle(activation: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Independent ordered BF16 FMA result, before gate output scaling."""
    result = np.zeros((32, 32), dtype=np.float32)
    for a_codes, w_codes in zip(activation, weight, strict=True):
        a, w = _decode_fp8(a_codes), _decode_fp8(w_codes)
        for k in range(32):
            result = (_bf16_round(result + np.outer(a[:, k], w[:, k])).astype(np.uint32) << 16).view(np.float32)
    return _bf16_round(result)


def _physical_bf16(logical: np.ndarray) -> bytes:
    return logical.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def _physical_fp8(logical: np.ndarray) -> bytes:
    return logical.astype("u1").tobytes()


def semantic_request(mode: str, fixture: Path, capture: dict, vpu_depth: int = 1) -> KernelRequest:
    bf16 = TensorType((32, 32), "bf16", "atlas_rtl_bf16")
    fp8 = TensorType((32, 32), "fp8_e4m3fn", "atlas_e8m0")
    nodes: list[SemanticNode] = []
    boundaries: list[tuple[str, str]] = []
    outputs: list[str] = []
    if mode in ("mxu0", "mxu1"):
        unit = int(mode[-1])
        acc = TensorType(
            (32, 32),
            f"atlas_mxu{unit}_acc",
            "atlas_ordered_bf16_fma" if unit == 0 else "atlas_rtl_ipt_cap448",
        )
        previous: str | None = None
        for panel in range(PANELS):
            a, w, product = f"activation_{panel}", f"weight_{panel}", f"acc_{panel}"
            nodes.extend(
                (
                    SemanticNode(a, "input", (), fp8, effect="input"),
                    SemanticNode(w, "input", (), fp8, effect="input"),
                    SemanticNode(
                        product,
                        f"atlas_mxu{unit}_reset" if previous is None else f"atlas_mxu{unit}_accumulate",
                        (a, w) if previous is None else (a, w, previous),
                        acc,
                    ),
                )
            )
            boundaries.extend(((a, "vmem_fp8_tile"), (w, "vmem_fp8_tile")))
            previous = product
        assert previous is not None
        nodes.append(SemanticNode("raw_result", f"atlas_mxu{unit}_readout_bf16", (previous,), bf16))
        outputs.append("raw_result")
        output_storage = "vmem_bf16_tile"
    elif mode == "vpu":
        for panel in range(PANELS):
            a, scaled = f"activation_{panel}", f"scaled_{panel}"
            nodes.append(SemanticNode(a, "input", (), bf16, effect="input"))
            previous = a
            for stage in range(vpu_depth):
                current = scaled if stage == vpu_depth - 1 else f"scaled_{panel}_stage_{stage}"
                scale_bits = 0x3F00 if stage % 2 == 0 else 0x4000
                nodes.append(
                    SemanticNode(
                        current, "atlas_vpu_scale_bf16", (previous,), bf16, attrs=(("scale_bits", scale_bits),)
                    )
                )
                previous = current
            boundaries.append((a, "vmem_bf16_tile"))
            outputs.append(scaled)
        output_storage = "vmem_bf16_tile"
    else:
        raise ValueError("mode must be mxu0, mxu1, or vpu")
    request = KernelRequest(
        nodes=tuple(nodes),
        outputs=tuple(outputs),
        output_storages=(output_storage,) * len(outputs),
        input_storages=tuple(boundaries),
        target_identity=TARGET,
        lowering_policy="strict-native",
        source_identity=f"{capture['checkpoint']}:{capture['module']}:{digest(fixture.read_bytes())}:K720:{mode}-isolation"
        + (f":depth{vpu_depth}" if mode == "vpu" and vpu_depth > 1 else ""),
    )
    return KernelRequest.from_record(request.record())


def emit_virtual(request: KernelRequest, mode: str, vpu_depth: int = 1) -> tuple[str, dict[str, int]]:
    lines = [
        f"// Source-bound SmolVLA gate K720 {mode} isolation; compiler owns machine scheduling.",
        "module {",
        f"  func.func @smolvla_util_{mode}() -> !atlas.virtual_state attributes {{atlas.resident_vmem}} {{",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    slots: dict[str, int] = {}
    word = BASE_WORD

    def slot(name: str, kind: str, words: int, purpose: str) -> None:
        nonlocal word
        if purpose == "input" and (
            request.node(name).op != "input" or (name, f"vmem_{kind}_tile") not in request.input_storages
        ):
            raise ValueError(f"semantic input or boundary changed: {name}")
        slots[name] = word
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() '
            f'{{kind = "{kind}", words = {words} : i32, slot_word = {word} : i32, '
            f'purpose = "{purpose}", pinned = true}} : () -> !atlas.virtual_spill'
        )
        word += words

    if mode == "vpu":
        for panel in range(PANELS):
            slot(f"activation_{panel}", "bf16", 512, "input")
        for panel in range(PANELS):
            slot(f"scaled_{panel}", "bf16", 512, "output")
    else:
        for panel in range(PANELS):
            slot(f"activation_{panel}", "fp8", 256, "input")
            slot(f"weight_{panel}", "fp8", 256, "input")
        slot("raw_result", "bf16", 512, "output")
    if word > FRAME_END_WORD:
        raise ValueError("ablation exceeds resident bank2 compiler frame")

    state = 0
    if mode == "vpu":
        lines.append('    %scale = "atlas.virtual_vpu_splat"() {bits = 16128 : i32} : () -> !atlas.virtual_bf16')
        if vpu_depth > 1:
            lines.append(
                '    %scale_double = "atlas.virtual_vpu_splat"() {bits = 16384 : i32} : () -> !atlas.virtual_bf16'
            )
        for panel in range(PANELS):
            a, scaled = f"activation_{panel}", f"scaled_{panel}"
            state += 1
            lines.append(
                f'    %s{state}, %{a} = "atlas.virtual_restore"(%s{state - 1}, %{a}_slot) '
                ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
            )
            previous = a
            for stage in range(vpu_depth):
                current = scaled if stage == vpu_depth - 1 else f"scaled_{panel}_stage_{stage}"
                scale_bits = 0x3F00 if stage % 2 == 0 else 0x4000
                node = request.node(current)
                if (
                    node.op != "atlas_vpu_scale_bf16"
                    or node.inputs != (previous,)
                    or dict(node.attrs) != {"scale_bits": scale_bits}
                ):
                    raise ValueError("semantic VPU scale chain changed")
                scale = "scale" if stage % 2 == 0 else "scale_double"
                lines.append(
                    f'    %{current} = "atlas.virtual_vpu_binary"(%{previous}, %{scale}) {{kind = "mul"}} '
                    ": (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16"
                )
                previous = current
            state += 1
            lines.append(
                f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %{scaled}_slot, %{scaled}) '
                ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
            )
    else:
        unit = int(mode[-1])
        previous = ""
        for panel in range(PANELS):
            a, w, product = f"activation_{panel}", f"weight_{panel}", f"acc_{panel}"
            for name in (a, w):
                state += 1
                lines.append(
                    f'    %s{state}, %{name} = "atlas.virtual_restore"(%s{state - 1}, %{name}_slot) '
                    ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)"
                )
            state += 1
            lines.append(
                f'    %s{state}, %weight_handle_{panel} = "atlas.virtual_mxu_load_weight"(%s{state - 1}, %{w}) '
                f"{{unit = {unit} : i32}} : (!atlas.virtual_state, !atlas.virtual_fp8) "
                f"-> (!atlas.virtual_state, !atlas.virtual_mxu_weight<{unit}>)"
            )
            node = request.node(product)
            if panel == 0:
                if node.op != f"atlas_mxu{unit}_reset" or node.inputs != (a, w):
                    raise ValueError("semantic MXU reset changed")
                operands = f"%s{state}, %{a}, %weight_handle_{panel}"
                types = f"!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<{unit}>"
                opname = "atlas.virtual_mxu_reset"
            else:
                if node.op != f"atlas_mxu{unit}_accumulate" or node.inputs != (a, w, previous):
                    raise ValueError("semantic MXU accumulation changed")
                operands = f"%s{state}, %{a}, %weight_handle_{panel}, %{previous}"
                types = (
                    f"!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<{unit}>, "
                    f"!atlas.virtual_mxu_acc<{unit}>"
                )
                opname = "atlas.virtual_mxu_accumulate"
            state += 1
            lines.append(
                f'    %s{state}, %{product} = "{opname}"({operands}) : ({types}) '
                f"-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>)"
            )
            previous = product
        if request.node("raw_result").op != f"atlas_mxu{unit}_readout_bf16" or request.node("raw_result").inputs != (
            previous,
        ):
            raise ValueError("semantic MXU readout changed")
        state += 1
        lines.append(
            f'    %s{state}, %raw_result = "atlas.virtual_mxu_readout_bf16"(%s{state - 1}, %{previous}) '
            f": (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
        )
        state += 1
        lines.append(
            f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %raw_result_slot, %raw_result) '
            ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
        )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}"))
    return "\n".join(lines) + "\n", slots


def prepare(fixture: Path, receipt_path: Path, mode: str, out: Path, vpu_depth: int = 1) -> dict:
    if out.exists():
        raise ValueError("source output directory must be fresh")
    if vpu_depth < 1 or vpu_depth > 16 or (mode != "vpu" and vpu_depth != 1):
        raise ValueError("VPU depth must be 1..16 and is only valid in VPU mode")
    capture = json.loads(receipt_path.read_text())
    if (
        capture.get("schema") != "smolvla.atlas_gate32_full_k_tile.v1"
        or capture.get("tile_mnk") != [32, 32, 720]
        or capture.get("bias_present")
        or digest(fixture.read_bytes()) != capture.get("fixture_sha256")
    ):
        raise ValueError("not the pinned pretrained K720 gate fixture")
    with np.load(fixture, allow_pickle=False) as arrays:
        for name in ("source_activation_bf16_words", "activation_fp8", "weight_fp8"):
            value = arrays[name]
            recorded = capture["arrays"][name]
            if (
                list(value.shape) != recorded["shape"]
                or str(value.dtype) != recorded["dtype"]
                or digest(value.tobytes()) != recorded["sha256"]
            ):
                raise ValueError(f"source array changed: {name}")
        bf16 = arrays["source_activation_bf16_words"].copy()
        activation = arrays["activation_fp8"].copy()
        weight = arrays["weight_fp8"].copy()
    if any(np.any(tensor[-1, :, 16:]) for tensor in (bf16, activation, weight)):
        raise ValueError("source K720 tail padding is not zero")
    request = semantic_request(mode, fixture, capture, vpu_depth)
    virtual, slots = emit_virtual(request, mode, vpu_depth)
    first = BASE_WORD * 4 - 4
    end_word = max(slots.values()) + 512
    last = end_word * 4 + 4
    input_window = bytearray((index * 13 + 71) % 256 for index in range(last - first))
    expected_window = bytearray(input_window)
    for panel in range(PANELS):
        a_at = slots[f"activation_{panel}"] * 4 - first
        if mode == "vpu":
            raw = _physical_bf16(bf16[panel])
        else:
            raw = _physical_fp8(activation[panel])
        input_window[a_at : a_at + len(raw)] = raw
        expected_window[a_at : a_at + len(raw)] = raw
        if mode != "vpu":
            w_at = slots[f"weight_{panel}"] * 4 - first
            raw = weight[panel].astype("u1").tobytes()
            input_window[w_at : w_at + len(raw)] = raw
            expected_window[w_at : w_at + len(raw)] = raw
    if mode == "vpu":
        output_payloads = {}
        for panel in range(PANELS):
            words = bf16[panel].copy()
            for stage in range(vpu_depth):
                factor = np.float32(0.5 if stage % 2 == 0 else 2.0)
                words = _bf16_round((words.astype(np.uint32) << 16).view(np.float32) * factor)
            output_payloads[f"scaled_{panel}"] = _physical_bf16(words)
    elif mode == "mxu0":
        output_payloads = {"raw_result": _physical_bf16(mxu0_raw_oracle(activation, weight))}
    else:
        output_payloads = {"raw_result": _physical_bf16(mxu1_accumulate(activation, weight, PANELS))}
    for name, raw in output_payloads.items():
        at = slots[name] * 4 - first
        input_window[at : at + len(raw)] = b"\xa5" * len(raw)
        expected_window[at : at + len(raw)] = raw
    out.mkdir(parents=True)
    (out / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (out / "virtual.mlir").write_text(virtual)
    (out / "vmem-input.bin").write_bytes(input_window)
    (out / "vmem-expected.bin").write_bytes(expected_window)
    receipt = {
        "schema": "merlin.smolvla_unit_util_source.v1",
        "mode": mode,
        "fixture_sha256": capture["fixture_sha256"],
        "request_digest": request.digest(),
        "virtual_sha256": digest(virtual.encode()),
        "source_capture_receipt_sha256": digest(receipt_path.read_bytes()),
        "slots_word": slots,
        "window_start": first,
        "window_end": last,
        "window_bytes": last - first,
        "input_sha256": digest(input_window),
        "expected_sha256": digest(expected_window),
        "output_sha256": {name: digest(raw) for name, raw in output_payloads.items()},
        "valid_mac_count": 32 * 32 * 720 if mode != "vpu" else 0,
        "issued_mac_count": 32 * 32 * PANELS * 32 if mode != "vpu" else 0,
        "vpu_scale_elements": vpu_depth * PANELS * 32 * 32 if mode == "vpu" else 0,
        "vpu_valid_lane_ops": vpu_depth * 32 * 720 if mode == "vpu" else 0,
        "vpu_issued_lane_ops": vpu_depth * PANELS * 32 * 32 if mode == "vpu" else 0,
        "vpu_depth": vpu_depth if mode == "vpu" else 0,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_runs": 0,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--mode", choices=("mxu0", "mxu1", "vpu"), required=True)
    parser.add_argument(
        "--vpu-depth", type=int, default=1, help="number of alternating BF16 half/double VPU operations per tile"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.fixture_npz, args.fixture_receipt, args.mode, args.out_dir, args.vpu_depth)
    print(json.dumps({key: result[key] for key in ("mode", "virtual_sha256", "window_bytes", "expected_sha256")}))


if __name__ == "__main__":
    main()
