#!/usr/bin/env python3
"""Generate a resident virtual full-key, full-value-width first query block."""

from pathlib import Path

from build_attention_fullkeys_virtual import VirtualProgram


def build() -> str:
    p = VirtualProgram()
    p.lines[0] = (
        "// Source-derived SmolVLA head 0: Q rows0:32, K64, "
        "all163 masked keys, V cols0:64."
    )
    p.lines[3] = p.lines[3].replace(
        "@smolvla_attention_fullkeys_q0", "@smolvla_attention_fullkeys_q0_n64"
    )
    for half in range(2):
        p.slot(f"q{half}", "bf16", "input")
    for tile in range(6):
        for half in range(2):
            p.slot(f"k{tile}_{half}", "fp8", "input")
        p.slot(f"mask{tile}", "bf16", "input")
        p.slot(f"p{tile}", "fp8", "output")
        p.slot(f"p_bf16_{tile}", "bf16", "output")
        for output in range(2):
            p.slot(f"v{output}_{tile}", "fp8", "input")
    for output in range(2):
        p.slot(f"out{output}", "bf16", "output")

    q = [p.pack(f"q_fp8_{half}", p.restore(f"q{half}", "bf16"), 121)
         for half in range(2)]
    qk_scale = p.scale("qk_scale", 14720)
    softmax_scale = p.scale("softmax_scale", 15929)
    pv_scale = p.scale("pv_scale", 14208)
    scores = []
    global_max = None
    for tile in range(6):
        w0 = p.weight(f"kw{tile}_0", p.restore(f"k{tile}_0", "fp8"), 0)
        acc = p.matmul(f"qk_acc{tile}_0", q[0], w0, 0)
        w1 = p.weight(f"kw{tile}_1", p.restore(f"k{tile}_1", "fp8"), 0)
        acc = p.matmul(f"qk_acc{tile}_1", q[1], w1, 0, acc)
        raw = p.readout(f"qk_raw{tile}", acc, 0)
        scaled = p.binary(f"scores{tile}", raw, qk_scale, "mul")
        masked = p.binary(f"masked{tile}", scaled, p.restore(f"mask{tile}", "bf16"), "add")
        scores.append(masked)
        maximum = p.reduce(f"max{tile}", masked, "row_max")
        global_max = (p.binary(f"global_max{tile}", global_max, maximum, "max")
                      if global_max else maximum)
    exponentials = []
    global_sum = None
    for tile, score in enumerate(scores):
        centered = p.binary(f"centered{tile}", score, global_max, "sub")
        log2 = p.binary(f"log2_scores{tile}", centered, softmax_scale, "mul")
        exp = p.unary(f"exp{tile}", log2, "exp2")
        exponentials.append(exp)
        row_sum = p.reduce(f"sum{tile}", exp, "row_sum")
        global_sum = (p.binary(f"global_sum{tile}", global_sum, row_sum, "add")
                      if global_sum else row_sum)
    reciprocal = p.unary("reciprocal", global_sum, "recip")
    probabilities = []
    for tile, exp in enumerate(exponentials):
        probability = p.binary(f"p_bf16_{tile}", exp, reciprocal, "mul")
        p.save(f"p_bf16_{tile}", probability, "bf16")
        packed = p.pack(f"p_fp8_{tile}", probability, 117)
        p.save(f"p{tile}", packed, "fp8")
        probabilities.append(packed)
    for output in range(2):
        pv_acc = None
        for tile, probability in enumerate(probabilities):
            v = p.restore(f"v{output}_{tile}", "fp8")
            weight = p.weight(f"vw{output}_{tile}", v, 1)
            pv_acc = p.matmul(f"pv_acc{output}_{tile}", probability, weight,
                              1, pv_acc)
        raw = p.readout(f"pv_raw{output}", pv_acc, 1)
        out = p.binary(f"out_bf16_{output}", raw, pv_scale, "mul")
        p.save(f"out{output}", out, "bf16")
    return p.finish()


if __name__ == "__main__":
    Path(__file__).with_name("attention_fullkeys_q0_n64_virtual.mlir").write_text(build())
