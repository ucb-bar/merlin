#!/usr/bin/env python3
"""Build a complete K960 prefix V producer targeting the resident attention slot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_attention_fullkeys_virtual import VirtualProgram

PANELS = 30
A_BASE = 151040
W_BASE = A_BASE + PANELS * 512
Y_BASE = W_BASE + PANELS * 256
ROW_PACKED = Y_BASE + 512
TRANSPOSED = ROW_PACKED + 256
ATTENTION_V0_0 = 137984


def build(receipt: dict, transpose: str = "scalar") -> str:
    if transpose not in {"scalar", "xlu"}:
        raise ValueError("unsupported V transpose lowering")
    if (
        receipt["schema"] != "merlin.smolvla_prefix_v_projection_k960_source.v1"
        or receipt["selected_mnk"] != [32, 32, 960]
        or receipt["activation_e8m0_code"] != 121
        or receipt["weight_e8m0_code"] != 118
        or receipt["v_output_e8m0_code"] != 121
    ):
        raise ValueError("wrong source V projection contract")
    p = VirtualProgram()
    p.lines[0] = "// Pretrained prefix V rows0:32, head0 cols0:32, complete K960."
    p.lines[1] = "// Device transpose writes the existing full-key attention v0_0 slot."
    p.lines[3] = p.lines[3].replace("@smolvla_attention_fullkeys_q0", "@smolvla_prefix_v_projection")
    p.next_word = ATTENTION_V0_0
    p.slot("v_target", "fp8", "output")
    p.next_word = A_BASE
    for panel in range(PANELS):
        p.slot(f"a{panel}", "bf16", "input")
    for panel in range(PANELS):
        p.slot(f"w{panel}", "fp8", "input")
    p.slot("y", "bf16", "scratch")
    p.slot("row_packed", "fp8", "scratch")
    p.slot("transposed", "fp8", "scratch")
    if p.next_word != TRANSPOSED + 256 or p.next_word > 196608:
        raise ValueError("producer resident slots exceed bank-2 frame")
    acc = None
    for panel in range(PANELS):
        a = p.restore(f"a{panel}", "bf16")
        packed = p.pack(f"a_fp8_{panel}", a, 121)
        w = p.restore(f"w{panel}", "fp8")
        weight = p.weight(f"weight_{panel}", w, 0)
        acc = p.matmul(f"acc_{panel}", packed, weight, 0, acc)
    raw = p.readout("raw", acc, 0)
    factor = p.scale("restore_scale", (127 - 15) << 7)
    y = p.binary("y_bf16", raw, factor, "mul")
    p.save("y", y, "bf16")
    packed_v = p.pack("v_rowmajor", y, 121)
    p.save("row_packed", packed_v, "fp8")
    if transpose == "xlu":
        transposed = p.pure(
            "v_transposed",
            "virtual_xlu_transpose",
            [(packed_v, "!atlas.virtual_fp8")],
            result_type="!atlas.virtual_fp8",
        )
        p.save("transposed", transposed, "fp8")
        p.save("v_target", transposed, "fp8")
        return p.finish()
    zero = p.scale("zero", 0)
    zero_fp8 = p.pack("zero_fp8", zero, 121)
    p.save("transposed", zero_fp8, "fp8")
    p.emit("%index0 = arith.constant 0 : i32")
    p.emit("%one = arith.constant 1 : i32")
    p.emit("%shift5 = arith.constant 5 : i32")
    p.emit(f"cf.br ^loop({p.state}, %index0 : !atlas.virtual_state, i32)")
    p.lines.append("  ^loop(%loop_state: !atlas.virtual_state, %index: i32):")
    p.emit("%limit = arith.constant 1024 : i32")
    p.emit("%more = arith.cmpi ult, %index, %limit : i32")
    p.emit(
        "cf.cond_br %more, ^body(%loop_state, %index : !atlas.virtual_state, i32), "
        "^done(%loop_state : !atlas.virtual_state)"
    )
    p.lines.append("  ^body(%body_state: !atlas.virtual_state, %body_index: i32):")
    p.emit("%mask1023 = arith.constant 1023 : i32")
    p.emit("%src = arith.andi %body_index, %mask1023 : i32")
    p.emit("%mask31 = arith.constant 31 : i32")
    p.emit("%row = arith.shrui %src, %shift5 : i32")
    p.emit("%col = arith.andi %src, %mask31 : i32")
    p.emit("%col_shift = arith.shli %col, %shift5 : i32")
    p.emit("%dst = arith.addi %col_shift, %row : i32")
    p.emit(
        '%read_state, %byte = "atlas.virtual_slot_load"'
        "(%body_state, %row_packed_slot, %src) "
        '{kind = "lbu", byte_offset = 0 : i32} : '
        "(!atlas.virtual_state, !atlas.virtual_spill, i32) "
        "-> (!atlas.virtual_state, i32)"
    )
    p.emit(
        '%write_state = "atlas.virtual_slot_store"'
        "(%read_state, %transposed_slot, %byte, %dst) "
        '{kind = "sb", byte_offset = 0 : i32} : '
        "(!atlas.virtual_state, !atlas.virtual_spill, i32, i32) "
        "-> !atlas.virtual_state"
    )
    p.emit("%next = arith.addi %body_index, %one : i32")
    p.emit("cf.br ^loop(%write_state, %next : !atlas.virtual_state, i32)")
    p.lines.append("  ^done(%done_state: !atlas.virtual_state):")
    p.state = "%done_state"
    v = p.restore("transposed", "fp8")
    p.save("v_target", v, "fp8")
    return p.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transpose", choices=("scalar", "xlu"), default="scalar")
    args = parser.parse_args()
    args.out.write_text(build(json.loads(args.fixture_receipt.read_text()), args.transpose))


if __name__ == "__main__":
    main()
