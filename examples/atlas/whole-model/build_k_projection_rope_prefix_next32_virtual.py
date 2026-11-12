#!/usr/bin/env python3
"""Build complete-K960 VLM prefix keys32:64 into resident attention K slots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_attention_fullkeys_virtual import VirtualProgram

PANELS = 30
K0_TARGET = 138496
K1_TARGET = 138752
A_BASE = 151040
W0_BASE = A_BASE + PANELS * 512
W1_BASE = W0_BASE + PANELS * 256
COS_BASE = W1_BASE + PANELS * 256
SIN_BASE = COS_BASE + 512
PRE0_BASE = SIN_BASE + 512
PRE1_BASE = PRE0_BASE + 512


def build(receipt: dict) -> str:
    if (
        receipt["schema"] != "merlin.smolvla_prefix_k_projection_k960_next32_source.v1"
        or receipt["selected_mnk"] != [32, 64, 960]
        or receipt["position_ids"] != [32, 63]
        or receipt["activation_e8m0_code"] != 121
        or receipt["weight_e8m0_code"] != 121
        or receipt["k_output_e8m0_code"] != 121
    ):
        raise ValueError("wrong source K/RoPE contract")
    p = VirtualProgram()
    p.lines[0] = "// Pretrained prefix K rows32:64/head0 N64, complete K960."
    p.lines[1] = "// BF16 RoPE positions32:63; packed outputs feed attention k1_0/k1_1."
    p.lines[3] = p.lines[3].replace("@smolvla_attention_fullkeys_q0", "@smolvla_prefix_k_projection_rope_next32")
    p.next_word = K0_TARGET
    p.slot("k0_target", "fp8", "output")
    p.slot("k1_target", "fp8", "output")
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
        raise ValueError("K producer resident slots exceed bank-2 frame")
    factor = p.scale("restore_scale", (127 - 12) << 7)
    for half in range(2):
        acc = None
        for panel in range(PANELS):
            activation = p.state_op(
                f"activation_{half}_{panel}",
                "virtual_restore",
                [(p.slots[f"a{panel}"], "!atlas.virtual_spill")],
                result_type="!atlas.virtual_bf16",
            )
            packed = p.pack(f"a_fp8_{half}_{panel}", activation, 121)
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
    k0_bf16 = p.binary("k0_rope", x0_cos, x1_sin, "sub")
    x1_cos = p.binary("x1_cos", x1, cosine, "mul")
    x0_sin = p.binary("x0_sin", x0, sine, "mul")
    k1_bf16 = p.binary("k1_rope", x1_cos, x0_sin, "add")
    p.save("k0_target", p.pack("k0_fp8", k0_bf16, 121), "fp8")
    p.save("k1_target", p.pack("k1_fp8", k1_bf16, 121), "fp8")
    return p.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(build(json.loads(args.fixture_receipt.read_text())))


if __name__ == "__main__":
    main()
