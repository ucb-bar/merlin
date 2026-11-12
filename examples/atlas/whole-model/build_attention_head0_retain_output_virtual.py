#!/usr/bin/env python3
"""Retain first-block attention outputs in VMEM before the tail invocation."""

from pathlib import Path

from build_attention_fullkeys_virtual import VirtualProgram

OUT0_WORD = 150016
RETAINED_WORD = 225280


def build() -> str:
    p = VirtualProgram()
    p.lines[0] = "// Keep first32 head-0 attention output rows before Q-tail overwrites out0/out1."
    p.lines[1] = "// Source and destination are resident VMEM; no host numerical transfer."
    p.lines[3] = (
        p.lines[3]
        .replace("@smolvla_attention_fullkeys_q0", "@smolvla_head0_retain_first_output")
        .replace("atlas.resident_vmem}", "atlas.resident_vmem, atlas.resident_full_vmem}")
    )
    p.next_word = OUT0_WORD
    p.slot("out0", "bf16", "input")
    p.slot("out1", "bf16", "input")
    p.next_word = RETAINED_WORD
    p.slot("retained0", "bf16", "output")
    p.slot("retained1", "bf16", "output")
    for half in range(2):
        value = p.restore(f"out{half}", "bf16")
        p.save(f"retained{half}", value, "bf16")
    return p.finish()


if __name__ == "__main__":
    Path(__file__).with_name("attention_head0_retain_output_virtual.mlir").write_text(build())
