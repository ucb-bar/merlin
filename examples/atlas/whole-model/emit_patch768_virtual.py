#!/usr/bin/env python3
"""Emit a checked pretrained Conv2d K768 contraction as resident Atlas virtual IR.

The 24 im2col BF16 panels are source-captured inputs. The patch gather itself
is not lowered here; the program performs all quantization, accumulation,
restoration and bias arithmetic on Atlas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def physical_bf16(words: np.ndarray) -> bytes:
    return words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def format_only_oracle(activations: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent ordinary BF16 RNE reference from the source fixture.

    The selected MXU0 custom FMA and VPU arithmetic are checked separately
    by the pinned model profiler; this reference is not the RTL oracle.
    """

    def decode(codes: np.ndarray) -> np.ndarray:
        exponent = (codes >> 3) & 15
        mantissa = codes & 7
        if np.any((exponent == 15) & (mantissa == 7)):
            raise ValueError("pretrained patch fixture has FP8 NaN")
        magnitude = np.where(
            exponent == 0,
            mantissa.astype(np.float32) * np.float32(2.0**-9),
            np.ldexp(1.0 + mantissa.astype(np.float32) / 8.0, exponent.astype(np.int32) - 7),
        )
        return np.where(codes & 128, -magnitude, magnitude).astype(np.float32)

    def round_bf16(values: np.ndarray) -> np.ndarray:
        bits = np.asarray(values, dtype=np.float32).view(np.uint32)
        return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    def bf16_value(words: np.ndarray) -> np.ndarray:
        return (words.astype(np.uint32) << 16).view(np.float32)

    acc = np.zeros((32, 32), dtype=np.float32)
    for a_codes, w_codes in zip(activations, weights, strict=True):
        a = decode(a_codes)
        w = decode(w_codes)
        for k in range(32):
            acc = bf16_value(round_bf16(acc + np.outer(a[:, k], w[:, k])))
    restored = round_bf16(acc * np.float32(2.0**-18))
    biased = round_bf16(bf16_value(restored) + bf16_value(bias))
    return restored, biased


def semantic_request(capture: dict, fixture_sha: str) -> KernelRequest:
    bf16 = TensorType((32, 32), "bf16", "atlas_rtl_bf16")
    fp8 = TensorType((32, 32), "fp8_e4m3fn", "atlas_e8m0")
    acc = TensorType((32, 32), "atlas_mxu0_acc", "atlas_ordered_bf16_fma")
    nodes: list[SemanticNode] = []
    boundaries: list[tuple[str, str]] = []
    previous: str | None = None
    for panel in range(24):
        a = f"activation_{panel}"
        w = f"weight_{panel}"
        packed = f"packed_{panel}"
        product = f"acc_{panel}"
        nodes.extend(
            (
                SemanticNode(a, "input", (), bf16, effect="input"),
                SemanticNode(w, "input", (), fp8, effect="input"),
                SemanticNode(packed, "atlas_bf16_to_fp8_e8m0", (a,), fp8, attrs=(("scale_code", 120),)),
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
            SemanticNode("bias", "input", (), bf16, effect="input"),
            SemanticNode("raw_result", "atlas_mxu0_readout_bf16", (previous,), bf16),
            SemanticNode("restored", "atlas_vpu_scale_bf16", ("raw_result",), bf16, attrs=(("bits", 13952),)),
            SemanticNode("output", "atlas_vpu_add_bf16", ("restored", "bias"), bf16),
        )
    )
    boundaries.append(("bias", "vmem_bf16_tile"))
    return KernelRequest(
        nodes=tuple(nodes),
        outputs=("output",),
        output_storages=("vmem_bf16_tile",),
        input_storages=tuple(boundaries),
        target_identity="atlas-npu-0079c0541111197741a231c002e3843fa6f545b2",
        lowering_policy="strict-native",
        source_identity=f"{capture['checkpoint']}:{capture['source_module']}:{fixture_sha}:patch32-k768",
    )


def emit_virtual(request: KernelRequest, *, raw_strip_alias: bool = False) -> tuple[str, dict[str, int]]:
    lines = [
        "// Pretrained Conv2d weights and source-captured im2col panels; registered virtual compiler input.",
        "module {",
        "  func.func @smolvla_patch_k768() -> !atlas.virtual_state attributes {atlas.resident_vmem} {",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    slots: dict[str, int] = {}
    word = 135168
    if raw_strip_alias:
        slot_order = [(f"activation_{panel}", "bf16", 512) for panel in range(24)] + [
            (f"weight_{panel}", "fp8", 256) for panel in range(24)
        ]
    else:
        slot_order = [
            (name, kind, words)
            for panel in range(24)
            for name, kind, words in ((f"activation_{panel}", "bf16", 512), (f"weight_{panel}", "fp8", 256))
        ]
    for name, kind, words in slot_order:
        node = request.node(name)
        if raw_strip_alias and name.startswith("activation_"):
            panel = int(name.removeprefix("activation_"))
            if (
                node.op != "atlas_patch_raw_strip_panel_alias"
                or node.inputs != ("raw_strip",)
                or dict(node.attrs)
                != {"channel": panel // 8, "row_pair": panel % 8, "source_byte_offset": panel * 2048}
            ):
                raise ValueError("semantic raw-strip alias changed")
        elif node.op != "input":
            raise ValueError("semantic panel boundary changed")
        slots[name] = word
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() '
            f'{{kind = "{kind}", words = {words} : i32, slot_word = {word} : i32, '
            'purpose = "input", pinned = true} : () -> !atlas.virtual_spill'
        )
        word += words
    if raw_strip_alias and any(slots[f"activation_{panel}"] != 135168 + panel * 512 for panel in range(24)):
        raise ValueError("raw-strip panel slots are not contiguous source bytes")
    for name, purpose in (("bias", "input"), ("output", "output")):
        slots[name] = word
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() '
            f'{{kind = "bf16", words = 512 : i32, slot_word = {word} : i32, '
            f'purpose = "{purpose}", pinned = true}} : () -> !atlas.virtual_spill'
        )
        word += 512
    if word > 196608:
        raise ValueError("Conv2d resident tile exceeds reviewed bank2 frame")
    state = 0
    previous = ""
    for panel in range(24):
        a, w, packed, product = (f"activation_{panel}", f"weight_{panel}", f"packed_{panel}", f"acc_{panel}")
        if request.node(packed).op != "atlas_bf16_to_fp8_e8m0" or dict(request.node(packed).attrs) != {
            "scale_code": 120
        }:
            raise ValueError("semantic quantization policy changed")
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
            f'    %{packed} = "atlas.virtual_pack_fp8"(%{a}) {{scale_code = 120 : i32}} '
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
            if node.op != "atlas_mxu0_accumulate" or node.inputs != (packed, w, previous):
                raise ValueError("semantic MXU accumulation changed")
            operands = f"%s{state}, %{packed}, %weight_handle_{panel}, %{previous}"
            types = "!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>"
            opname = "atlas.virtual_mxu_accumulate"
        state += 1
        lines.append(
            f'    %s{state}, %{product} = "{opname}"({operands}) : ({types}) '
            "-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)"
        )
        previous = product
    state += 1
    lines.append(
        f'    %s{state}, %raw_result = "atlas.virtual_mxu_readout_bf16"(%s{state - 1}, %{previous}) '
        ": (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
    )
    state += 1
    lines.append(
        f'    %s{state}, %bias = "atlas.virtual_restore"(%s{state - 1}, %bias_slot) '
        ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
    )
    lines.extend(
        (
            '    %scale = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16',
            '    %restored = "atlas.virtual_vpu_binary"(%raw_result, %scale) {kind = "mul"} '
            ": (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16",
            '    %output = "atlas.virtual_vpu_binary"(%restored, %bias) {kind = "add"} '
            ": (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16",
        )
    )
    state += 1
    lines.append(
        f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %output_slot, %output) '
        ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
    )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}"))
    return "\n".join(lines) + "\n", slots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    capture = json.loads(args.fixture_receipt.read_text())
    fixture_sha = digest(args.fixture_npz.read_bytes())
    if (
        capture.get("schema") != "smolvla.atlas_patch_panel.v1"
        or capture.get("full_mnk") != [1024, 768, 768]
        or capture.get("activation_e8m0_code") != 120
        or capture.get("weight_e8m0_code") != 116
        or capture.get("restoration_exponent") != -18
        or capture.get("fixture_sha256") != fixture_sha
    ):
        raise ValueError("wrong pretrained source patch fixture or quantization policy")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        arrays = {}
        for name, record in capture["arrays"].items():
            value = fixture[name]
            if list(value.shape) != record["shape"] or digest(value.tobytes()) != record["sha256"]:
                raise ValueError(f"source capture array differs: {name}")
            arrays[name] = value.copy()
    raw, biased = format_only_oracle(
        arrays["full_activation_fp8"], arrays["full_weight_fp8"], arrays["bias_broadcast_bf16_words"]
    )
    if not (
        np.array_equal(raw, arrays["expected_k768_bf16_words"])
        and np.array_equal(biased, arrays["expected_biased_bf16_words"])
    ):
        raise ValueError("independent format-only BF16 arithmetic disagrees with source fixture")
    request = semantic_request(capture, fixture_sha)
    request = KernelRequest.from_record(request.record())
    virtual, slots = emit_virtual(request)
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (args.out_dir / "virtual.mlir").write_text(virtual)
    source = {
        "schema": "merlin.smolvla_patch768_virtual_source.v1",
        "fixture_sha256": fixture_sha,
        "request_digest": request.digest(),
        "virtual_sha256": digest(virtual.encode()),
        "slots_word": slots,
        "activation_staging_sha256": digest(
            arrays["full_activation_bf16_words"].reshape(24, 32, 2, 16).transpose(0, 2, 1, 3).astype("<u2").tobytes()
        ),
        "weight_staging_sha256": digest(arrays["full_weight_fp8"].tobytes()),
        "bias_staging_sha256": digest(physical_bf16(arrays["bias_broadcast_bf16_words"])),
        "format_only_raw_sha256": digest(physical_bf16(raw)),
        "format_only_biased_sha256": digest(physical_bf16(biased)),
        "source_im2col_stage": "captured BF16 panels; device gather not yet lowered",
        "board_runs": 0,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(source, indent=2) + "\n")
    print(json.dumps({"request_digest": request.digest(), "virtual_sha256": source["virtual_sha256"]}))


if __name__ == "__main__":
    main()
