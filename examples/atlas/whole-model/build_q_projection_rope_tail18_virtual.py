#!/usr/bin/env python3
"""Build final 18 expert Q rows and BF16 RoPE into 32-row attention slots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_attention_fullkeys_virtual import VirtualProgram

PANELS = 23
Q0_TARGET = 135168
Q1_TARGET = 135680
A_BASE = 151040
W0_BASE = A_BASE + PANELS * 512
W1_BASE = W0_BASE + PANELS * 256
COS_BASE = W1_BASE + PANELS * 256
SIN_BASE = COS_BASE + 512
PRE0_BASE = SIN_BASE + 512
PRE1_BASE = PRE0_BASE + 512


def build(receipt: dict) -> str:
    if (
        receipt["schema"] != "merlin.smolvla_expert_q_projection_k720_tail_source.v1"
        or receipt["selected_mnk"] != [18, 64, 720]
        or receipt["padded_mnk"] != [32, 64, 736]
        or receipt["query_rows"] != [32, 50]
        or receipt["padded_k"] != 736
        or receipt["position_ids"] != [145, 162]
        or receipt["activation_e8m0_code"] != 122
        or receipt["weight_e8m0_code"] != 116
        or receipt["q_output_e8m0_code"] != 121
    ):
        raise ValueError("wrong source Q/RoPE contract")
    p = VirtualProgram()
    p.lines[0] = "// Pretrained expert Q rows32:50/head0 N64, complete K720, padded to M32."
    p.lines[1] = "// BF16 RoPE uses source positions145:162 and resident sin/cos tiles."
    p.lines[3] = p.lines[3].replace("@smolvla_attention_fullkeys_q0", "@smolvla_expert_q_projection_rope_tail18")
    p.next_word = Q0_TARGET
    p.slot("q0_target", "bf16", "output")
    p.slot("q1_target", "bf16", "output")
    p.next_word = A_BASE
    for panel in range(PANELS):
        p.slot(f"a{panel}", "bf16", "input")
    for half in range(2):
        for panel in range(PANELS):
            p.slot(f"w{half}_{panel}", "fp8", "input")
    p.slot("cos", "bf16", "input")
    p.slot("sin", "bf16", "input")
    p.slot("pre0", "bf16", "scratch")
    p.slot("pre1", "bf16", "scratch")
    if p.next_word != PRE1_BASE + 512 or p.next_word > 196608:
        raise ValueError("Q producer resident slots exceed bank-2 frame")
    factor = p.scale("restore_scale", (127 - 16) << 7)
    for half in range(2):
        acc = None
        for panel in range(PANELS):
            a = p.state_op(
                f"activation_{half}_{panel}",
                "virtual_restore",
                [(p.slots[f"a{panel}"], "!atlas.virtual_spill")],
                result_type="!atlas.virtual_bf16",
            )
            packed = p.pack(f"a_fp8_{half}_{panel}", a, 122)
            w = p.restore(f"w{half}_{panel}", "fp8")
            weight = p.weight(f"weight_{half}_{panel}", w, 0)
            acc = p.matmul(f"acc_{half}_{panel}", packed, weight, 0, acc)
        raw = p.readout(f"raw_{half}", acc, 0)
        value = p.binary(f"pre_rope_{half}", raw, factor, "mul")
        p.save(f"pre{half}", value, "bf16")
    x0 = p.restore("pre0", "bf16")
    x1 = p.restore("pre1", "bf16")
    cosine = p.restore("cos", "bf16")
    sine = p.restore("sin", "bf16")
    x0_cos = p.binary("x0_cos", x0, cosine, "mul")
    x1_sin = p.binary("x1_sin", x1, sine, "mul")
    q0 = p.binary("q0_rope", x0_cos, x1_sin, "sub")
    x1_cos = p.binary("x1_cos", x1, cosine, "mul")
    x0_sin = p.binary("x0_sin", x0, sine, "mul")
    q1 = p.binary("q1_rope", x1_cos, x0_sin, "add")
    p.save("q0_target", q0, "bf16")
    p.save("q1_target", q1, "bf16")
    return p.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(build(json.loads(args.fixture_receipt.read_text())))


if __name__ == "__main__":
    main()
