#!/usr/bin/env python3
"""Generate a resident virtual IR first-query-block full-key attention head."""

from pathlib import Path


class VirtualProgram:
    def __init__(self) -> None:
        self.lines = [
            "// Source-derived SmolVLA head 0: Q rows0:32, K64, all163 masked keys, V cols0:32.",
            "// Padded key lanes 163:192 are excluded by the resident BF16 mask.",
            "module {",
            "  func.func @smolvla_attention_fullkeys_q0() -> !atlas.virtual_state "
            "attributes {atlas.resident_vmem} {",
            '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
        ]
        self.state = "%s0"
        self.next_state = 1
        self.next_word = 135168
        self.slots: dict[str, str] = {}

    def emit(self, line: str) -> None:
        self.lines.append("    " + line)

    def slot(self, name: str, kind: str, purpose: str) -> str:
        words = 512 if kind == "bf16" else 256
        result = f"%{name}_slot"
        self.emit(
            f'{result} = "atlas.virtual_slot"() '
            f'{{kind = "{kind}", words = {words} : i32, '
            f'slot_word = {self.next_word} : i32, purpose = "{purpose}", '
            'pinned = true} : () -> !atlas.virtual_spill'
        )
        self.slots[name] = result
        self.next_word += words
        return result

    def state_op(self, result: str, operation: str, operands: list[tuple[str, str]],
                 attrs: str = "", result_type: str = "") -> str:
        next_state = f"%s{self.next_state}"
        self.next_state += 1
        names = ", ".join([self.state, *(name for name, _ in operands)])
        types = ", ".join(["!atlas.virtual_state", *(kind for _, kind in operands)])
        results = f"{next_state}, %{result}" if result else next_state
        output_types = (f"!atlas.virtual_state, {result_type}"
                        if result else "!atlas.virtual_state")
        self.emit(f'{results} = "atlas.{operation}"({names}){attrs} : '
                  f'({types}) -> ({output_types})' if result else
                  f'{results} = "atlas.{operation}"({names}){attrs} : '
                  f'({types}) -> {output_types}')
        self.state = next_state
        return f"%{result}" if result else next_state

    def pure(self, result: str, operation: str, operands: list[tuple[str, str]],
             attrs: str = "", result_type: str = "!atlas.virtual_bf16") -> str:
        names = ", ".join(name for name, _ in operands)
        types = ", ".join(kind for _, kind in operands)
        self.emit(f'%{result} = "atlas.{operation}"({names}){attrs} : '
                  f'({types}) -> {result_type}')
        return f"%{result}"

    def restore(self, name: str, kind: str) -> str:
        return self.state_op(name, "virtual_restore", [(self.slots[name], "!atlas.virtual_spill")],
                             result_type=f"!atlas.virtual_{kind}")

    def save(self, name: str, value: str, kind: str) -> None:
        self.state_op("", "virtual_save", [(self.slots[name], "!atlas.virtual_spill"),
                                           (value, f"!atlas.virtual_{kind}")])

    def scale(self, name: str, bits: int) -> str:
        return self.pure(name, "virtual_vpu_splat", [],
                         attrs=f" {{bits = {bits} : i32}}")

    def binary(self, name: str, lhs: str, rhs: str, kind: str) -> str:
        return self.pure(name, "virtual_vpu_binary",
                         [(lhs, "!atlas.virtual_bf16"), (rhs, "!atlas.virtual_bf16")],
                         attrs=f' {{kind = "{kind}"}}')

    def unary(self, name: str, src: str, kind: str) -> str:
        return self.pure(name, "virtual_vpu_unary", [(src, "!atlas.virtual_bf16")],
                         attrs=f' {{kind = "{kind}"}}')

    def reduce(self, name: str, src: str, kind: str) -> str:
        return self.pure(name, "virtual_vpu_reduce", [(src, "!atlas.virtual_bf16")],
                         attrs=f' {{kind = "{kind}"}}')

    def pack(self, name: str, src: str, code: int) -> str:
        return self.pure(name, "virtual_pack_fp8", [(src, "!atlas.virtual_bf16")],
                         attrs=f" {{scale_code = {code} : i32}}",
                         result_type="!atlas.virtual_fp8")

    def weight(self, name: str, source: str, unit: int) -> str:
        return self.state_op(name, "virtual_mxu_load_weight", [(source, "!atlas.virtual_fp8")],
                             attrs=f" {{unit = {unit} : i32}}",
                             result_type=f"!atlas.virtual_mxu_weight<{unit}>")

    def matmul(self, name: str, source: str, weight: str, unit: int,
               accumulator: str | None = None) -> str:
        operands = [(source, "!atlas.virtual_fp8"),
                    (weight, f"!atlas.virtual_mxu_weight<{unit}>")]
        if accumulator:
            operands.append((accumulator, f"!atlas.virtual_mxu_acc<{unit}>") )
        operation = "virtual_mxu_accumulate" if accumulator else "virtual_mxu_reset"
        return self.state_op(name, operation, operands,
                             result_type=f"!atlas.virtual_mxu_acc<{unit}>")

    def readout(self, name: str, accumulator: str, unit: int) -> str:
        return self.state_op(name, "virtual_mxu_readout_bf16",
                             [(accumulator, f"!atlas.virtual_mxu_acc<{unit}>")],
                             result_type="!atlas.virtual_bf16")

    def finish(self) -> str:
        self.emit(f"return {self.state} : !atlas.virtual_state")
        return "\n".join([*self.lines, "  }", "}", ""])


def build() -> str:
    p = VirtualProgram()
    for half in range(2):
        p.slot(f"q{half}", "bf16", "input")
    for tile in range(6):
        for half in range(2):
            p.slot(f"k{tile}_{half}", "fp8", "input")
        p.slot(f"mask{tile}", "bf16", "input")
        p.slot(f"v{tile}", "fp8", "input")
        p.slot(f"p{tile}", "fp8", "output")
        p.slot(f"p_bf16_{tile}", "bf16", "output")
    p.slot("out", "bf16", "output")

    q = [p.pack(f"q_fp8_{half}", p.restore(f"q{half}", "bf16"), 121)
         for half in range(2)]
    qk_scale = p.scale("qk_scale", 14720)
    softmax_scale = p.scale("softmax_scale", 15929)
    pv_scale = p.scale("pv_scale", 14208)
    scores = []
    global_max = None
    for tile in range(6):
        weight0 = p.weight(f"kw{tile}_0", p.restore(f"k{tile}_0", "fp8"), 0)
        acc = p.matmul(f"qk_acc{tile}_0", q[0], weight0, 0)
        weight1 = p.weight(f"kw{tile}_1", p.restore(f"k{tile}_1", "fp8"), 0)
        acc = p.matmul(f"qk_acc{tile}_1", q[1], weight1, 0, acc)
        raw = p.readout(f"qk_raw{tile}", acc, 0)
        scaled = p.binary(f"scores{tile}", raw, qk_scale, "mul")
        mask = p.restore(f"mask{tile}", "bf16")
        masked = p.binary(f"masked{tile}", scaled, mask, "add")
        scores.append(masked)
        row_max = p.reduce(f"max{tile}", masked, "row_max")
        global_max = (p.binary(f"global_max{tile}", global_max, row_max, "max")
                      if global_max else row_max)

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

    pv_acc = None
    for tile, exp in enumerate(exponentials):
        probability = p.binary(f"p_bf16_{tile}", exp, reciprocal, "mul")
        p.save(f"p_bf16_{tile}", probability, "bf16")
        packed = p.pack(f"p_fp8_{tile}", probability, 117)
        p.save(f"p{tile}", packed, "fp8")
        weight = p.weight(f"vw{tile}", p.restore(f"v{tile}", "fp8"), 1)
        pv_acc = p.matmul(f"pv_acc{tile}", packed, weight, 1, pv_acc)
    raw = p.readout("pv_raw", pv_acc, 1)
    out = p.binary("out_bf16", raw, pv_scale, "mul")
    p.save("out", out, "bf16")
    return p.finish()


if __name__ == "__main__":
    Path(__file__).with_name("attention_fullkeys_q0_virtual.mlir").write_text(build())
