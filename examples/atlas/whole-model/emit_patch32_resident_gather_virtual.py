#!/usr/bin/env python3
"""Emit the first source patch Conv2d K32 panel as resident Atlas virtual IR.

The source fixture describes a 16x16, stride-16 RGB patch convolution. Its
first 32 flattened kernel positions are the first two rows of channel zero.
For the first 32 adjacent patches those 1024 BF16 values are contiguous in
the two source image rows, and their order equals the Atlas BF16 tile order.
The emitted scalar gather therefore has an identity index map for this panel.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def emit(receipt: dict, base_word: int) -> str:
    def ir(*parts: str) -> str:
        return "".join(parts)

    if (
        receipt["schema"] != "smolvla.atlas_patch_panel.v1"
        or receipt["source_module"] != "vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding"
        or receipt["source_input_shape"] != [1, 3, 512, 512]
        or receipt["panel_mnk"] != [32, 32, 32]
        or receipt["panel_patch_indices"] != [0, 32]
        or receipt["panel_flat_kernel_indices"] != [0, 32]
        or receipt["arrays"]["image_strip_bf16_words"]["shape"] != [2, 512]
    ):
        raise ValueError("fixture does not prove the first contiguous patch K32 map")
    a_code = int(receipt["activation_e8m0_code"])
    exponent = int(receipt["restoration_exponent"])
    if not 0 <= a_code <= 255 or not -126 <= exponent <= 127:
        raise ValueError("unsupported Atlas scale")
    scale_bits = struct.unpack("<I", struct.pack("<f", 2.0**exponent))[0] >> 16
    # Slots are nonoverlapping and inside the current bank-2 resident frame.
    strip, panel, weight, packed, output = (
        base_word,
        base_word + 512,
        base_word + 1024,
        base_word + 1280,
        base_word + 1536,
    )
    if base_word < 135168 or output + 512 > 196608:
        raise ValueError("resident slots exceed the bank-2 compiler frame")
    slots = (
        ("strip", "raw", 512, strip, "input"),
        ("panel", "bf16", 512, panel, "scratch"),
        ("weight", "fp8", 256, weight, "input"),
        ("packed", "fp8", 256, packed, "output"),
        ("output", "bf16", 512, output, "output"),
    )
    lines = [
        "// Source-derived SmolVLA patch Conv2d: one K32 partial panel, no bias.",
        "// Raw BF16 image-strip input is gathered on Atlas into a BF16 scratch tile.",
        "module {",
        ir("  func.func @smolvla_patch32_gather() -> !atlas.virtual_state ", "attributes {atlas.resident_vmem} {"),
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    for name, kind, words, address, purpose in slots:
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() '
            f'{{kind = "{kind}", words = {words} : i32, '
            f'slot_word = {address} : i32, purpose = "{purpose}", pinned = true}} '
            ": () -> !atlas.virtual_spill"
        )
    lines.extend(
        [
            '    %zero = "atlas.virtual_vpu_splat"() {bits = 0 : i32} : () -> !atlas.virtual_bf16',
            ir(
                '    %s1 = "atlas.virtual_save"(%s0, %panel_slot, %zero) : ',
                "(!atlas.virtual_state, !atlas.virtual_spill, ",
                "!atlas.virtual_bf16) -> !atlas.virtual_state",
            ),
            "    %index0 = arith.constant 0 : i32",
            "    %one = arith.constant 1 : i32",
            "    cf.br ^loop(%s1, %index0 : !atlas.virtual_state, i32)",
            "  ^loop(%loop_state: !atlas.virtual_state, %index: i32):",
            "    %limit = arith.constant 512 : i32",
            "    %more = arith.cmpi ult, %index, %limit : i32",
            ir(
                "    cf.cond_br %more, ^body(%loop_state, %index : ",
                "!atlas.virtual_state, i32), ",
                "^done(%loop_state : !atlas.virtual_state)",
            ),
            "  ^body(%body_state: !atlas.virtual_state, %body_index: i32):",
            "    %mask511 = arith.constant 511 : i32",
            "    %bounded = arith.andi %body_index, %mask511 : i32",
            ir(
                '    %s2, %word = "atlas.virtual_slot_load"(%body_state, ',
                '%strip_slot, %bounded) {kind = "lw", byte_offset = 0 : i32} : ',
                "(!atlas.virtual_state, !atlas.virtual_spill, i32) -> ",
                "(!atlas.virtual_state, i32)",
            ),
            ir(
                '    %s3 = "atlas.virtual_slot_store"(%s2, %panel_slot, ',
                '%word, %bounded) {kind = "sw", byte_offset = 0 : i32} : ',
                "(!atlas.virtual_state, !atlas.virtual_spill, i32, i32) ",
                "-> !atlas.virtual_state",
            ),
            "    %next = arith.addi %body_index, %one : i32",
            "    cf.br ^loop(%s3, %next : !atlas.virtual_state, i32)",
            "  ^done(%done_state: !atlas.virtual_state):",
            ir(
                '    %s4, %panel = "atlas.virtual_restore"(%done_state, ',
                "%panel_slot) : (!atlas.virtual_state, !atlas.virtual_spill) ",
                "-> (!atlas.virtual_state, !atlas.virtual_bf16)",
            ),
            ir(
                '    %packed = "atlas.virtual_pack_fp8"(%panel) ',
                f"{{scale_code = {a_code} : i32}} : ",
                "(!atlas.virtual_bf16) -> !atlas.virtual_fp8",
            ),
            ir(
                '    %s5 = "atlas.virtual_save"(%s4, %packed_slot, %packed) ',
                ": (!atlas.virtual_state, !atlas.virtual_spill, ",
                "!atlas.virtual_fp8) -> !atlas.virtual_state",
            ),
            ir(
                '    %s6, %weight = "atlas.virtual_restore"(%s5, %weight_slot) ',
                ": (!atlas.virtual_state, !atlas.virtual_spill) ",
                "-> (!atlas.virtual_state, !atlas.virtual_fp8)",
            ),
            ir(
                '    %s7, %weight_handle = "atlas.virtual_mxu_load_weight"',
                "(%s6, %weight) {unit = 0 : i32} : ",
                "(!atlas.virtual_state, !atlas.virtual_fp8) -> ",
                "(!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)",
            ),
            ir(
                '    %s8, %acc = "atlas.virtual_mxu_reset"',
                "(%s7, %packed, %weight_handle) : ",
                "(!atlas.virtual_state, !atlas.virtual_fp8, ",
                "!atlas.virtual_mxu_weight<0>) -> ",
                "(!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)",
            ),
            ir(
                '    %s9, %raw = "atlas.virtual_mxu_readout_bf16"',
                "(%s8, %acc) : (!atlas.virtual_state, ",
                "!atlas.virtual_mxu_acc<0>) -> ",
                "(!atlas.virtual_state, !atlas.virtual_bf16)",
            ),
            ir(
                '    %restore_scale = "atlas.virtual_vpu_splat"() ',
                f"{{bits = {scale_bits} : i32}} : () -> !atlas.virtual_bf16",
            ),
            ir(
                '    %output = "atlas.virtual_vpu_binary"',
                '(%raw, %restore_scale) {kind = "mul"} : ',
                "(!atlas.virtual_bf16, !atlas.virtual_bf16) ",
                "-> !atlas.virtual_bf16",
            ),
            ir(
                '    %s10 = "atlas.virtual_save"(%s9, %output_slot, %output) ',
                ": (!atlas.virtual_state, !atlas.virtual_spill, ",
                "!atlas.virtual_bf16) -> !atlas.virtual_state",
            ),
            "    return %s10 : !atlas.virtual_state",
            "  }",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-receipt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base-word", type=int, default=135168)
    args = parser.parse_args()
    source = emit(json.loads(args.fixture_receipt.read_text()), args.base_word)
    args.out.write_text(source)


if __name__ == "__main__":
    main()
