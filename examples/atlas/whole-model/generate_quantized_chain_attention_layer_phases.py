#!/usr/bin/env python3
"""Generate a TorchAO-chain SmolVLA layer-0 attention half as no-DRAM phases.

Two source layers share one schedule, selected by ``--geometry``:

* ``expert``: the first flow step's action-expert layer 0. Queries are the 50
  expert rows; keys are the 113 cached prefix keys plus the 50 expert keys.
* ``lm``: SmolLM2 (VLM text) decoder layer 0 in the prefix program. Queries
  and keys are the 113 prefix rows under the source prefix-LM mask.

Each runs input RMSNorm with the on-device FP8 prepack, the complete q/k/v
projections for 15 query and 5 KV heads with BF16 RoPE, masked softmax with
MXU0 QK and MXU1 PV, and the complete o_proj with the residual add. Every
numerical intermediate stays in VMEM. Between halted phases the host writes
only the next program, immutable FP8 weight panels and, for the expert, the
source layer's cached prefix K/V rows of the next KV head.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
from build_attention_fullkeys_virtual import VirtualProgram

QUANTIZATION_ID = "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
SCHEMA = "merlin.atlas_layer_phase_sequence.v1"
VMEM_BYTES = 1048576
VMEM_EXTERNAL = (0x1000, 0xF9000)
HEADS, KV_HEADS, HEAD_DIM = 15, 5, 64
O_PANELS = HEADS * HEAD_DIM // 32  # o_proj K960
BF16_RMS_EPS = 0x3728  # BF16(1e-5)
BF16_LOG2E_OVER_SQRT_D = 0x3E39  # BF16(log2(e) / 8)
BF16_NEG_INF = 0xFF80


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def scale_bits(power: int) -> int:
    """BF16 bits of the exact power of two 2**power."""
    return (127 + power) << 7


@dataclasses.dataclass(frozen=True)
class Geometry:
    """One source attention half: shapes, E8M0 codes, VMEM policy and ABI text.

    Projection activation/weight codes follow the pinned plan. The Q/K/V/P codes
    are Atlas lowering choices (TorchAO keeps QK/PV in FP32): the smallest code
    keeping each operand's source maximum inside MXU0's conservative FP8 range,
    and P inside E4M3.
    """

    name: str
    fixture_schema: str
    layer_type: str
    source_module: str
    source_invocation: str
    function_prefix: str
    label: str
    queries: int
    hidden: int
    cache_keys: int
    positions: tuple[int, int]
    plan_codes: dict
    q_code: int
    k_code: int
    v_code: int
    p_code: int
    one_over_hidden: int
    norm_weight: bool
    store_x_bf16: bool
    store_attention_bf16: bool
    key_slot_order: str
    phase_order: str
    upload_policy: str

    @property
    def m_blocks(self) -> int:
        return -(-self.queries // 32)

    @property
    def panels(self) -> int:
        return -(-self.hidden // 32)

    @property
    def o_tiles(self) -> int:
        return self.panels

    @property
    def prefix_tiles(self) -> int:
        return -(-self.cache_keys // 32)

    @property
    def key_tiles(self) -> int:
        return self.prefix_tiles + self.m_blocks

    @property
    def keys(self) -> int:
        return self.cache_keys + self.queries

    @property
    def x_code(self) -> int:
        return self.plan_codes["q"][0]

    @property
    def o_act_code(self) -> int:
        return self.plan_codes["o"][0]

    def weight_code(self, kind: str) -> int:
        return self.plan_codes[kind][1]

    def projection_scale(self, kind: str) -> int:
        return scale_bits(self.x_code + self.weight_code(kind) - 254)

    @property
    def o_scale(self) -> int:
        return scale_bits(self.o_act_code + self.weight_code("o") - 254)

    @property
    def qk_scale(self) -> int:
        return scale_bits(self.q_code + self.k_code - 254)

    @property
    def pv_scale(self) -> int:
        return scale_bits(self.p_code + self.v_code - 254)

    @property
    def m_groups(self) -> list[list[int]]:
        """M32 blocks sharing one loaded MXU0 weight (two accumulators per unit)."""
        return [list(range(i, min(i + 2, self.m_blocks))) for i in range(0, self.m_blocks, 2)]

    def rows(self, m: int) -> str:
        return f"{32 * m}:{min(32 * (m + 1), self.queries)}"


EXPERT = Geometry(
    name="expert",
    fixture_schema="smolvla.atlas_quantized_chain_expert_attention_fixture.v1",
    layer_type="smolvla_action_expert_attention",
    source_module="vlm_with_expert.lm_expert.layers.0 (input_layernorm, self_attn, residual)",
    source_invocation="first_flow_step",
    function_prefix="smolvla_expert_attention",
    label="Expert layer-0",
    queries=50,
    hidden=720,
    cache_keys=113,
    positions=(113, 163),
    plan_codes={"q": [121, 115], "k": [121, 115], "v": [121, 115], "o": [120, 115]},
    q_code=122,
    k_code=123,
    v_code=121,
    p_code=119,
    one_over_hidden=0x3AB6,  # BF16(1/720)
    norm_weight=False,
    store_x_bf16=True,
    store_attention_bf16=True,
    key_slot_order="tiles 0..3 prefix keys 0..127 (113 real), tiles 4..5 expert keys 0..63 (50 real); "
    "unused slots masked with BF16 -inf",
    phase_order="2 input RMSNorm+FP8 prepacks, 15 Q heads, 5 K heads, 5 V heads, 30 (head, M32) "
    "attention calls, 23 o_proj+residual output tiles",
    upload_policy="initial image holds the source residual input, RoPE tables and mask; between halted "
    "phases only programs, immutable FP8 weight panels, and the cached prefix K/V rows of the next KV head "
    "upload; all numerical intermediates remain in VMEM",
)

LM = Geometry(
    name="lm",
    fixture_schema="smolvla.atlas_quantized_chain_lm_attention_fixture.v1",
    layer_type="smolvla_vlm_text_attention",
    source_module="vlm_with_expert.vlm.model.text_model.layers.0 (input_layernorm, self_attn, residual)",
    source_invocation="prefix_encode",
    function_prefix="smolvla_lm_attention",
    label="SmolLM2 layer-0",
    queries=113,
    hidden=960,
    cache_keys=0,
    positions=(0, 113),
    plan_codes={"q": [121, 121], "k": [121, 121], "v": [121, 117], "o": [117, 120]},
    q_code=123,
    k_code=123,
    v_code=119,
    p_code=119,
    one_over_hidden=0x3A89,  # BF16(1/960)
    norm_weight=True,
    store_x_bf16=False,
    store_attention_bf16=False,
    key_slot_order="tiles 0..3 prefix keys 0..127 (113 real); unused slots masked with BF16 -inf",
    phase_order="4 input RMSNorm+FP8 prepacks, 15 Q heads, 5 K heads, 5 V heads, 60 (head, M32) "
    "attention calls, 30 o_proj+residual output tiles",
    upload_policy="initial image holds the source residual input, the BF16 input-norm weight, RoPE tables "
    "and mask; between halted phases only programs and immutable FP8 weight panels upload; all numerical "
    "intermediates remain in VMEM; the layer output reuses the dead FP8 input and Q regions",
)

GEOMETRIES = {g.name: g for g in (EXPERT, LM)}


class Layout:
    """VMEM byte layout of one geometry inside the full-resident external window."""

    def __init__(self, g: Geometry) -> None:
        self.g = g
        m, p, kt = g.m_blocks, g.panels, g.key_tiles
        bank = max(2 * p * 1024, p * 2048 if g.norm_weight else 0)
        sizes = [("residual_bf16", m * p * 2048)]
        if g.store_x_bf16:
            sizes.append(("attention_input_bf16", m * p * 2048))
        sizes.append(("attention_input_fp8", m * p * 1024))
        if not g.store_x_bf16:
            sizes.append(("q_fp8", HEADS * m * 2 * 1024))
        sizes += [
            ("weight_bank", bank),
            ("rope_tables_bf16", m * 2 * 2048),
            ("mask_bf16", m * kt * 2048),
        ]
        if g.prefix_tiles:
            sizes.append(("prefix_kv_stage_bf16", g.prefix_tiles * 2 * 2048))
        if g.store_x_bf16:
            sizes.append(("q_fp8", HEADS * m * 2 * 1024))
        sizes += [("k_fp8", KV_HEADS * kt * 2 * 1024), ("v_transposed_fp8", KV_HEADS * 2 * kt * 1024)]
        if g.store_attention_bf16:
            sizes.append(("attention_output_bf16", m * O_PANELS * 2048))
        sizes.append(("attention_output_fp8", m * O_PANELS * 1024))
        if g.store_x_bf16:
            sizes.append(("layer_output_bf16", m * g.o_tiles * 2048))
        regions, byte = {}, VMEM_EXTERNAL[0]
        for name, size in sizes:
            regions[name] = {"byte": byte, "bytes": size}
            byte += size
        if not g.store_x_bf16:
            # The layer output overwrites the FP8 input and Q regions, both dead after attention.
            start = regions["attention_input_fp8"]["byte"]
            if regions["q_fp8"]["byte"] != start + regions["attention_input_fp8"]["bytes"] or (
                regions["attention_input_fp8"]["bytes"] + regions["q_fp8"]["bytes"] != m * g.o_tiles * 2048
            ):
                raise ValueError("layer output alias does not exactly cover the dead FP8 input and Q regions")
            self.output_base = start
        else:
            self.output_base = regions["layer_output_bf16"]["byte"]
        if byte > VMEM_EXTERNAL[1] or any(row["byte"] % 2048 for row in regions.values()):
            raise ValueError("attention layer VMEM admission failed")
        self.regions = regions

    def base(self, name: str) -> int:
        return self.regions[name]["byte"]

    def residual(self, m: int, tile: int) -> int:
        return self.base("residual_bf16") + (m * self.g.panels + tile) * 2048

    def x_bf16(self, m: int, tile: int) -> int:
        return self.base("attention_input_bf16") + (m * self.g.panels + tile) * 2048

    def x_fp8(self, m: int, panel: int) -> int:
        return self.base("attention_input_fp8") + (m * self.g.panels + panel) * 1024

    def bank(self, index: int) -> int:
        return self.base("weight_bank") + index * 1024

    def rope(self, m: int, kind: str) -> int:
        return self.base("rope_tables_bf16") + (m * 2 + ("cos", "sin").index(kind)) * 2048

    def mask(self, m: int, tile: int) -> int:
        return self.base("mask_bf16") + (m * self.g.key_tiles + tile) * 2048

    def stage(self, tile: int, half: int) -> int:
        return self.base("prefix_kv_stage_bf16") + (tile * 2 + half) * 2048

    def q(self, head: int, m: int, half: int) -> int:
        return self.base("q_fp8") + ((head * self.g.m_blocks + m) * 2 + half) * 1024

    def k(self, group: int, tile: int, half: int) -> int:
        return self.base("k_fp8") + ((group * self.g.key_tiles + tile) * 2 + half) * 1024

    def vt(self, group: int, half: int, tile: int) -> int:
        return self.base("v_transposed_fp8") + ((group * 2 + half) * self.g.key_tiles + tile) * 1024

    def att_bf16(self, m: int, panel: int) -> int:
        return self.base("attention_output_bf16") + (m * O_PANELS + panel) * 2048

    def att_fp8(self, m: int, panel: int) -> int:
        return self.base("attention_output_fp8") + (m * O_PANELS + panel) * 1024

    def out(self, m: int, tile: int) -> int:
        return self.output_base + (m * self.g.o_tiles + tile) * 2048


def phase_names(g: Geometry = EXPERT) -> list[str]:
    names = [f"norm_m{m}" for m in range(g.m_blocks)]
    names += [f"q_h{h:02d}" for h in range(HEADS)]
    names += [f"k_g{k}" for k in range(KV_HEADS)]
    names += [f"v_g{k}" for k in range(KV_HEADS)]
    names += [f"attn_h{h:02d}_m{m}" for h in range(HEADS) for m in range(g.m_blocks)]
    names += [f"o_n{n:02d}" for n in range(g.o_tiles)]
    return names


class Program(VirtualProgram):
    """Resident full-VMEM virtual function with explicitly addressed slots."""

    def __init__(self, function: str, comments: tuple[str, str]) -> None:
        super().__init__()
        self.lines[0], self.lines[1] = (f"// {line}" for line in comments)
        self.lines[3] = (
            self.lines[3]
            .replace("@smolvla_attention_fullkeys_q0", f"@{function}")
            .replace("atlas.resident_vmem}", "atlas.resident_vmem, atlas.resident_full_vmem}")
        )
        self.uses = 0

    def at(self, name: str, kind: str, byte: int, purpose: str) -> str:
        if byte % (2048 if kind == "bf16" else 1024):
            raise ValueError(f"slot {name} is misaligned")
        self.next_word = byte // 4
        return self.slot(name, kind, purpose)

    def load(self, slot: str, kind: str) -> str:
        """Restore a slot into a fresh SSA value (a slot may be read many times)."""
        self.uses += 1
        return self.state_op(
            f"{slot}_r{self.uses}",
            "virtual_restore",
            [(self.slots[slot], "!atlas.virtual_spill")],
            result_type=f"!atlas.virtual_{kind}",
        )


def inverse_rms(p: Program, slots: list[str], one_over_hidden: int) -> str:
    """BF16 1/RMS of the rows held in the given BF16 tile slots.

    Per-tile row sums of squares are added pairwise (binary counter): the same
    tree as a balanced reduction for the power-of-two prefix, with at most five
    live partials, then scaled by 1/hidden, offset by epsilon, sqrt and recip.
    """
    stack: list[tuple[int, str]] = []
    for t, slot in enumerate(slots):
        h = p.load(slot, "bf16")
        level, value = 0, p.reduce(f"row_square_sum{t}", p.binary(f"square{t}", h, h, "mul"), "row_sum")
        while stack and stack[-1][0] == level:
            value = p.binary(f"sum{t}_l{level}", stack.pop()[1], value, "add")
            level += 1
        stack.append((level, value))
    total = stack.pop()[1]
    while stack:
        total = p.binary(f"sum_tail{len(stack)}", stack.pop()[1], total, "add")
    mean = p.binary("mean_square", total, p.scale("one_over_hidden", one_over_hidden), "mul")
    variance = p.binary("variance_eps", mean, p.scale("rms_eps", BF16_RMS_EPS), "add")
    return p.unary("inverse_rms", p.unary("rms", variance, "sqrt"), "recip")


def norm_phase(g: Geometry, lay: Layout, m: int) -> str:
    p = Program(
        f"{g.function_prefix}_norm_m{m}",
        (
            f"{g.label} input RMSNorm rows {g.rows(m)}, BF16 VPU.",
            f"Writes the BF16 attention input and its FP8 projection operand (code {g.x_code})."
            if g.store_x_bf16
            else f"Applies the BF16 norm weight and writes the FP8 projection operand (code {g.x_code}).",
        ),
    )
    for t in range(g.panels):
        p.at(f"h{t}", "bf16", lay.residual(m, t), "input")
        if g.norm_weight:
            p.at(f"w{t}", "bf16", lay.bank(2 * t), "input")
        if g.store_x_bf16:
            p.at(f"x{t}", "bf16", lay.x_bf16(m, t), "output")
        p.at(f"x8_{t}", "fp8", lay.x_fp8(m, t), "output")
    inverse = inverse_rms(p, [f"h{t}" for t in range(g.panels)], g.one_over_hidden)
    for t in range(g.panels):
        x = p.binary(f"normed{t}", p.load(f"h{t}", "bf16"), inverse, "mul")
        if g.norm_weight:
            x = p.binary(f"weighted{t}", x, p.load(f"w{t}", "bf16"), "mul")
        if g.store_x_bf16:
            p.save(f"x{t}", x, "bf16")
        p.save(f"x8_{t}", p.pack(f"x_fp8_{t}", x, g.x_code), "fp8")
    return p.finish()


def projection_phase(g: Geometry, lay: Layout, kind: str, head: int) -> str:
    """Q head, K head or V head: every M32 block x both 32-column halves, complete K."""
    p = Program(
        f"{g.function_prefix}_{kind}_{head}",
        (
            f"{g.label} {kind}_proj head {head}: M{g.queries} x N64 x K{g.hidden} on MXU0, "
            f"TorchAO codes {g.x_code}/{g.weight_code(kind)}.",
            "RoPE uses resident BF16 tables; FP8 results are the resident attention operands."
            if kind != "v"
            else "V packs to FP8 and transposes on the XLU into the MXU1 PV weight layout.",
        ),
    )
    for m in range(g.m_blocks):
        for panel in range(g.panels):
            p.at(f"a{m}_{panel}", "fp8", lay.x_fp8(m, panel), "input")
    for half in range(2):
        for panel in range(g.panels):
            p.at(f"w{half}_{panel}", "fp8", lay.bank(half * g.panels + panel), "input")
    if kind in ("q", "k"):
        for m in range(g.m_blocks):
            p.at(f"cos{m}", "bf16", lay.rope(m, "cos"), "input")
            p.at(f"sin{m}", "bf16", lay.rope(m, "sin"), "input")
    if kind in ("k", "v"):
        for tile in range(g.prefix_tiles):
            for half in range(2):
                p.at(f"prefix{tile}_{half}", "bf16", lay.stage(tile, half), "input")
    for m in range(g.m_blocks):
        for half in range(2):
            if kind == "q":
                p.at(f"out{m}_{half}", "fp8", lay.q(head, m, half), "output")
            elif kind == "k":
                p.at(f"out{m}_{half}", "fp8", lay.k(head, g.prefix_tiles + m, half), "output")
            else:
                p.at(f"out{m}_{half}", "fp8", lay.vt(head, half, g.prefix_tiles + m), "output")
    if kind in ("k", "v"):
        for tile in range(g.prefix_tiles):
            for half in range(2):
                byte = lay.k(head, tile, half) if kind == "k" else lay.vt(head, half, tile)
                p.at(f"prefix_out{tile}_{half}", "fp8", byte, "output")
    code = {"q": g.q_code, "k": g.k_code, "v": g.v_code}[kind]

    def store(name: str, value: str, label: str) -> None:
        packed = p.pack(f"{label}_fp8", value, code)
        if kind == "v":
            packed = p.pure(
                f"{label}_transposed",
                "virtual_xlu_transpose",
                [(packed, "!atlas.virtual_fp8")],
                result_type="!atlas.virtual_fp8",
            )
        p.save(name, packed, "fp8")

    # Cached prefix rows of this KV head: BF16 source -> FP8 (-> XLU for V).
    if kind in ("k", "v"):
        for tile in range(g.prefix_tiles):
            for half in range(2):
                store(f"prefix_out{tile}_{half}", p.load(f"prefix{tile}_{half}", "bf16"), f"prefix{tile}_{half}")
    factor = p.scale("projection_scale", g.projection_scale(kind))
    projected = {}
    for half in range(2):
        for index, group in enumerate(g.m_groups):
            suffix = f"_g{index}" if index else ""
            acc = {}
            for panel in range(g.panels):
                weight = p.weight(f"weight{half}_{panel}{suffix}", p.load(f"w{half}_{panel}", "fp8"), 0)
                for m in group:
                    activation = p.load(f"a{m}_{panel}", "fp8")
                    acc[m] = p.matmul(f"acc{half}_{panel}_m{m}", activation, weight, 0, acc.get(m))
            for m in group:
                raw = p.readout(f"raw{half}_m{m}", acc[m], 0)
                projected[m, half] = p.binary(f"projected{half}_m{m}", raw, factor, "mul")
    for m in range(g.m_blocks):
        x0, x1 = projected[m, 0], projected[m, 1]
        if kind in ("q", "k"):
            cosine, sine = p.load(f"cos{m}", "bf16"), p.load(f"sin{m}", "bf16")
            r0 = p.binary(
                f"rope0_m{m}",
                p.binary(f"x0_cos_m{m}", x0, cosine, "mul"),
                p.binary(f"x1_sin_m{m}", x1, sine, "mul"),
                "sub",
            )
            r1 = p.binary(
                f"rope1_m{m}",
                p.binary(f"x1_cos_m{m}", x1, cosine, "mul"),
                p.binary(f"x0_sin_m{m}", x0, sine, "mul"),
                "add",
            )
            x0, x1 = r0, r1
        store(f"out{m}_0", x0, f"result0_m{m}")
        store(f"out{m}_1", x1, f"result1_m{m}")
    return p.finish()


def attention_phase(g: Geometry, lay: Layout, head: int, m: int) -> str:
    group = head // (HEADS // KV_HEADS)
    p = Program(
        f"{g.function_prefix}_h{head}_m{m}",
        (
            f"{g.label} head {head} (KV head {group}) query rows {g.rows(m)}: "
            f"MXU0 QK over {g.keys} masked keys, BF16 softmax, MXU1 PV.",
            f"Output BF16 and its FP8 o_proj operand (code {g.o_act_code}) stay resident."
            if g.store_attention_bf16
            else f"The FP8 o_proj operand (code {g.o_act_code}) stays resident.",
        ),
    )
    for half in range(2):
        p.at(f"q{half}", "fp8", lay.q(head, m, half), "input")
    for tile in range(g.key_tiles):
        for half in range(2):
            p.at(f"k{tile}_{half}", "fp8", lay.k(group, tile, half), "input")
        p.at(f"mask{tile}", "bf16", lay.mask(m, tile), "input")
    for half in range(2):
        for tile in range(g.key_tiles):
            p.at(f"vt{half}_{tile}", "fp8", lay.vt(group, half, tile), "input")
    for half in range(2):
        if g.store_attention_bf16:
            p.at(f"att{half}", "bf16", lay.att_bf16(m, 2 * head + half), "output")
        p.at(f"att8_{half}", "fp8", lay.att_fp8(m, 2 * head + half), "output")
    q = [p.load(f"q{half}", "fp8") for half in range(2)]
    qk_scale = p.scale("qk_scale", g.qk_scale)
    softmax_scale = p.scale("softmax_scale", BF16_LOG2E_OVER_SQRT_D)
    pv_scale = p.scale("pv_scale", g.pv_scale)
    scores, global_max = [], None
    for tile in range(g.key_tiles):
        acc = None
        for half in range(2):
            weight = p.weight(f"kw{tile}_{half}", p.load(f"k{tile}_{half}", "fp8"), 0)
            acc = p.matmul(f"qk_acc{tile}_{half}", q[half], weight, 0, acc)
        raw = p.readout(f"qk_raw{tile}", acc, 0)
        scaled = p.binary(f"scores{tile}", raw, qk_scale, "mul")
        masked = p.binary(f"masked{tile}", scaled, p.load(f"mask{tile}", "bf16"), "add")
        scores.append(masked)
        row_max = p.reduce(f"max{tile}", masked, "row_max")
        global_max = p.binary(f"global_max{tile}", global_max, row_max, "max") if global_max else row_max
    exponentials, global_sum = [], None
    for tile, score in enumerate(scores):
        centered = p.binary(f"centered{tile}", score, global_max, "sub")
        exp = p.unary(f"exp{tile}", p.binary(f"log2_scores{tile}", centered, softmax_scale, "mul"), "exp2")
        exponentials.append(exp)
        row_sum = p.reduce(f"sum{tile}", exp, "row_sum")
        global_sum = p.binary(f"global_sum{tile}", global_sum, row_sum, "add") if global_sum else row_sum
    reciprocal = p.unary("reciprocal", global_sum, "recip")
    pv = [None, None]
    for tile, exp in enumerate(exponentials):
        packed = p.pack(f"p_fp8_{tile}", p.binary(f"p_bf16_{tile}", exp, reciprocal, "mul"), g.p_code)
        for half in range(2):
            weight = p.weight(f"vw{half}_{tile}", p.load(f"vt{half}_{tile}", "fp8"), 1)
            pv[half] = p.matmul(f"pv_acc{half}_{tile}", packed, weight, 1, pv[half])
    for half in range(2):
        out = p.binary(f"out_bf16_{half}", p.readout(f"pv_raw{half}", pv[half], 1), pv_scale, "mul")
        if g.store_attention_bf16:
            p.save(f"att{half}", out, "bf16")
        p.save(f"att8_{half}", p.pack(f"out_fp8_{half}", out, g.o_act_code), "fp8")
    return p.finish()


def o_projection_phase(g: Geometry, lay: Layout, n: int) -> str:
    p = Program(
        f"{g.function_prefix}_o_n{n}",
        (
            f"{g.label} o_proj output columns {32 * n}:{min(32 * (n + 1), g.hidden)}: "
            f"M{g.queries} x K{HEADS * HEAD_DIM} on MXU0, TorchAO codes {g.o_act_code}/{g.weight_code('o')}.",
            "Adds the BF16 residual input and writes the attention-half output tile.",
        ),
    )
    for m in range(g.m_blocks):
        for panel in range(O_PANELS):
            p.at(f"a{m}_{panel}", "fp8", lay.att_fp8(m, panel), "input")
    for panel in range(O_PANELS):
        p.at(f"w{panel}", "fp8", lay.bank(panel), "input")
    for m in range(g.m_blocks):
        p.at(f"residual{m}", "bf16", lay.residual(m, n), "input")
        p.at(f"out{m}", "bf16", lay.out(m, n), "output")
    factor = p.scale("o_scale", g.o_scale)
    for index, group in enumerate(g.m_groups):
        suffix = f"_g{index}" if index else ""
        acc = {}
        for panel in range(O_PANELS):
            weight = p.weight(f"weight{panel}{suffix}", p.load(f"w{panel}", "fp8"), 0)
            for m in group:
                acc[m] = p.matmul(f"acc{panel}_m{m}", p.load(f"a{m}_{panel}", "fp8"), weight, 0, acc.get(m))
        for m in group:
            projected = p.binary(f"o_m{m}", p.readout(f"raw_m{m}", acc[m], 0), factor, "mul")
            p.save(f"out{m}", p.binary(f"residual_sum_m{m}", projected, p.load(f"residual{m}", "bf16"), "add"), "bf16")
    return p.finish()


def check_fixture(fixture: Path, receipt_path: Path, g: Geometry = EXPERT) -> tuple[dict, bytes, dict[str, np.ndarray]]:
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    if (
        receipt.get("schema") != g.fixture_schema
        or receipt.get("quantization_id") != QUANTIZATION_ID
        or receipt["scale_codes"] != g.plan_codes
        or sha(fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError(f"not the pinned true-chain {g.name} attention fixture")
    with np.load(fixture, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    for name, value in arrays.items():
        row = receipt["arrays"][name]
        if (
            list(value.shape) != row["shape"]
            or str(value.dtype) != row["dtype"]
            or sha(value.tobytes()) != row["sha256"]
        ):
            raise ValueError(f"attention source array changed: {name}")
    if g.norm_weight:
        weight = arrays["input_norm_weight_fp32"]
        if not np.array_equal(weight.view(np.uint32) & 0xFFFF, np.zeros_like(weight.view(np.uint32))):
            raise ValueError("input RMSNorm weight is not BF16-exact")
    elif not np.all(arrays["input_norm_weight_fp32"] == 1.0):
        raise ValueError("input RMSNorm weight is not identically one; the norm phase omits the weight multiply")
    if not np.array_equal(arrays["position_ids"], np.arange(*g.positions)):
        raise ValueError(f"{g.name} RoPE positions differ")
    if not arrays["prefix_pad_mask"].all():
        raise ValueError("prefix key padding differs from the admitted all-visible prefix")
    if g.cache_keys:
        key_max = max(np.abs(arrays["prefix_key_fp32"]).max(), np.abs(arrays["k_rope_fp32"]).max())
        value_max = max(np.abs(arrays["prefix_value_fp32"]).max(), np.abs(arrays["v_proj_output_fp32"]).max())
    else:
        key_max, value_max = np.abs(arrays["k_rope_fp32"]).max(), np.abs(arrays["v_proj_output_fp32"]).max()
    # Atlas-chosen codes keep the conservative MXU0 range; the plan's o_proj activation
    # code only has to stay inside E4M3 (its MXU0 bytes match the board-exact true-chain MLP).
    maxima = {
        "q": (np.abs(arrays["q_rope_fp32"]).max(), g.q_code, 224.0),
        "k": (key_max, g.k_code, 224.0),
        "v": (value_max, g.v_code, 224.0),
        "attention_output": (np.abs(arrays["attention_output_fp32"]).max(), g.o_act_code, 448.0),
    }
    for name, (maximum, code, limit) in maxima.items():
        if not maximum * 2.0 ** (127 - code) <= limit:
            raise ValueError(f"{name} source maximum leaves the admitted FP8 range at code {code}")
    return receipt, receipt_raw, arrays


def emit_sequence(g: Geometry, fixture: Path, receipt_path: Path, out_dir: Path) -> dict:
    receipt, receipt_raw, _ = check_fixture(fixture, receipt_path, g)
    lay = Layout(g)
    out_dir.mkdir(parents=True)
    common = {
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "quantization_id": QUANTIZATION_ID,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    sources, source_receipts = {}, {}

    def emit(name: str, content: str, record: dict) -> None:
        path = out_dir / f"{name}.mlir"
        path.write_text(content)
        sources[path.name] = sha(content.encode())
        record_path = out_dir / f"{name}.source-receipt.json"
        record = {
            "schema": "merlin.smolvla_quantized_chain_attention_phase_source.v1",
            "phase": name,
            **record,
            "virtual_sha256": sources[path.name],
            **common,
        }
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        source_receipts[name] = sha(record_path.read_bytes())

    for m in range(g.m_blocks):
        emit(
            f"norm_m{m}",
            norm_phase(g, lay, m),
            {"kind": "input_rmsnorm_and_fp8_prepack", "m_block": m, "x_code": g.x_code},
        )
    for h in range(HEADS):
        emit(
            f"q_h{h:02d}",
            projection_phase(g, lay, "q", h),
            {"kind": "q_projection_rope", "head": h, "q_code": g.q_code},
        )
    k_kind = "k_projection_rope_prefix_pack" if g.prefix_tiles else "k_projection_rope"
    v_kind = "v_projection_prefix_pack_xlu" if g.prefix_tiles else "v_projection_xlu"
    for k in range(KV_HEADS):
        emit(f"k_g{k}", projection_phase(g, lay, "k", k), {"kind": k_kind, "kv_head": k})
    for k in range(KV_HEADS):
        emit(f"v_g{k}", projection_phase(g, lay, "v", k), {"kind": v_kind, "kv_head": k})
    for h in range(HEADS):
        for m in range(g.m_blocks):
            emit(
                f"attn_h{h:02d}_m{m}",
                attention_phase(g, lay, h, m),
                {"kind": "masked_softmax_attention", "head": h, "kv_head": h // 3, "m_block": m},
            )
    for n in range(g.o_tiles):
        emit(f"o_n{n:02d}", o_projection_phase(g, lay, n), {"kind": "o_projection_residual", "output_tile": n})
    names = phase_names(g)
    if sorted(names) != sorted(source_receipts):
        raise AssertionError("phase emission order differs")
    weight_codes = {kind: g.weight_code(kind) for kind in ("q", "k", "v", "o")}
    abi = {
        "schema": SCHEMA,
        "layer_type": g.layer_type,
        "source_module": g.source_module,
        "source_invocation": g.source_invocation,
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "phase_names": names,
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "source_shape": {
            "queries": g.queries,
            "keys": g.keys,
            "hidden": g.hidden,
            "heads": HEADS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "q_proj_mnk": [g.queries, HEADS * HEAD_DIM, g.hidden],
            "k_proj_mnk": [g.queries, KV_HEADS * HEAD_DIM, g.hidden],
            "v_proj_mnk": [g.queries, KV_HEADS * HEAD_DIM, g.hidden],
            "o_proj_mnk": [g.queries, g.hidden, HEADS * HEAD_DIM],
        },
        "fp8_codes": {
            "x": g.x_code,
            "weights": weight_codes["q"] if len(set(weight_codes.values())) == 1 else weight_codes,
            "o_activation": g.o_act_code,
            "q": g.q_code,
            "k": g.k_code,
            "v": g.v_code,
            "p": g.p_code,
        },
        "key_slot_order": g.key_slot_order,
        "vmem_regions": lay.regions,
        **({} if g.store_x_bf16 else {"layer_output_alias_byte": lay.output_base}),
        "vmem_capacity_bytes": VMEM_BYTES,
        "practical_imem_limit_bytes": 65536,
        "phase_order": g.phase_order,
        "upload_policy": g.upload_policy,
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    return {
        "phase_count": len(names),
        "regions": len(lay.regions),
        "vmem_end": max(row["byte"] + row["bytes"] for row in lay.regions.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=sorted(GEOMETRIES), default="expert")
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    print(json.dumps(emit_sequence(GEOMETRIES[args.geometry], args.fixture, args.receipt, args.out_dir)))


if __name__ == "__main__":
    main()
