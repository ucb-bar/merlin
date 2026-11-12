#!/usr/bin/env python3
"""Generate SmolVLA's SigLIP vision encoder layer 0 as banked no-DRAM Atlas phases.

Source: ``vlm_with_expert.vlm.model.vision_model.encoder.layers.0`` in the
prefix program: LayerNorm1, q/k/v projections with bias, 12-head x 64
bidirectional attention over 1024 patch tokens, out_proj with bias and the
residual, LayerNorm2, fc1 with bias and gelu_pytorch_tanh, fc2 with bias and
the residual. 1024 x 768 BF16 activations (1.5 MiB) exceed the 1 MiB VMEM,
so the schedule is token-blocked:

A. Attention (head-major). 16 LayerNorm1 phases write the FP8 projection
   operand of all 32 M32 blocks (768 KiB, resident until the last projection);
   the source layer input arrives two blocks at a time. Per head, six
   weight-stationary projection phases (q/k/v x two N32 halves, all 1024
   tokens, streamed 24 KiB weight panel + BF16 bias tile) write that head's
   FP8 Q, K and transposed V (64 KiB each); eight attention phases (four
   query blocks each, full 1024-key K/V resident) write the head's FP8
   attention output over its dead Q rows.
B. Post-attention, per group of four M32 blocks (128 tokens, 8 groups):
   3 out_proj+bias+residual phases (8 N32 tiles each), 1 LayerNorm2 phase,
   12 fc1+bias+GELU phases (8 N32 tiles each) and 12 fc2+bias+residual phases
   (2 N32 tiles each). Weights stream per group.

Between halted phases the host writes programs, immutable weights/biases/norm
parameters (``weights_in``), the source layer input (``activation_in``), and
-- the only device-computed bytes -- attention outputs of heads 0..10, which
the next head's Q overwrote. Those return as ``board_staging``: the exact
bytes the device itself wrote (and the board verified) in an earlier phase.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from generate_quantized_chain_attention_layer_phases import BF16_LOG2E_OVER_SQRT_D, Program

QUANTIZATION_ID = "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
SCHEMA = "merlin.atlas_layer_phase_sequence.v1"
FIXTURE_SCHEMA = "smolvla.atlas_quantized_chain_vision_layer_fixture.v1"
LAYER_TYPE = "smolvla_vision_encoder_layer"
SOURCE_MODULE = "vlm_with_expert.vlm.model.vision_model.encoder.layers.0"
TOKENS, HIDDEN, HEADS, HEAD_DIM, INTERMEDIATE = 1024, 768, 12, 64, 3072
M_BLOCKS, PANELS, FC1_TILES = TOKENS // 32, HIDDEN // 32, INTERMEDIATE // 32
LN1_BLOCKS, ATTN_BLOCKS, GROUP_BLOCKS = 2, 4, 4
GROUPS = M_BLOCKS // GROUP_BLOCKS
O_TILES, FC1_PHASE_TILES, FC2_PHASE_TILES = 8, 8, 2
STAGED_PANELS = 2 * (HEADS - 1)  # attention-output panels of heads 0..10 per block
KIB = 1024
VMEM_BYTES = 1048576
EXTERNAL = (0x1000, 0xF9000)
# BF16 constants (raw bits): 1/768, 1e-6, softmax log2(e)/sqrt(64), GELU coefficients.
BF16_INV_HIDDEN = 0x3AAB
BF16_LN_EPS = 0x3586
GELU_HALF, GELU_ONE, GELU_CUBIC, GELU_ROOT = 0x3F00, 0x3F80, 0x3D37, 0x3F4C
# Atlas-chosen FP8 codes of the attention operands (TorchAO keeps QK/PV in FP32):
# the smallest code keeping each source maximum inside MXU0's conservative 224
# range (Q, K, V) and P = exp2(.) <= 1 inside E4M3.
P_CODE = 119


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def scale_bits(power: int) -> int:
    return (127 + power) << 7


def operand_code(maximum: float, limit: float = 224.0) -> int:
    code = 95
    while maximum * 2.0 ** (127 - code) > limit:
        code += 1
    return code


class Layout:
    """Byte addresses of every tile. Sections A and B reuse dead regions."""

    X1 = EXTERNAL[0]  # [32 m][24 p] FP8 LayerNorm1 output
    Q = X1 + M_BLOCKS * PANELS * KIB  # [32 m][2 half] FP8 Q of one head; attention output overwrites it
    K = Q + M_BLOCKS * 2 * KIB  # [32 key tile][2 half] FP8
    V = K + M_BLOCKS * 2 * KIB  # [2 half][32 key tile] FP8, transposed (MXU1 weight layout)
    BANK_A = V + M_BLOCKS * 2 * KIB  # 24 x 1 KiB weight panels of one N32 tile
    BIAS_A = BANK_A + PANELS * KIB  # one BF16 bias tile
    END_A = BIAS_A + 2 * KIB
    # LayerNorm1 scratch over the (then free) Q/K/V regions.
    LN1_X = Q  # [2 b][24 t] BF16 source layer input
    LN1_GAMMA = LN1_X + LN1_BLOCKS * PANELS * 2 * KIB
    LN1_BETA = LN1_GAMMA + PANELS * 2 * KIB
    # Section B (after the last projection; only head 11's attention output survives in Q).
    H = EXTERNAL[0]  # [4 m][24 t] BF16 residual stream: layer input, then attention half, then output
    A = H + GROUP_BLOCKS * PANELS * 2 * KIB  # [4 m][96 n] FP8 GELU output
    O_STAGE = A  # [4 m][22 panel] FP8 staged attention outputs of heads 0..10 (dead before fc1)
    X_IN = O_STAGE + GROUP_BLOCKS * STAGED_PANELS * KIB  # [4 m][24 t] BF16 source layer input (residual)
    WBANK = A + GROUP_BLOCKS * FC1_TILES * KIB  # 192 KiB weight panels; LayerNorm2 gamma/beta
    O11 = Q
    X2 = K  # [4 m][24 p] FP8 LayerNorm2 output
    BIAS_B = X2 + GROUP_BLOCKS * PANELS * KIB  # up to 8 BF16 bias tiles
    END_B = BIAS_B + O_TILES * 2 * KIB

    @classmethod
    def regions(cls) -> dict:
        def row(start: int, end: int, live: str) -> dict:
            return {"byte": start, "bytes": end - start, "live": live}

        return {
            "layer_norm1_fp8": row(cls.X1, cls.Q, "A: LayerNorm1 .. last projection"),
            "q_then_attention_output_fp8": row(cls.Q, cls.K, "A: per head; head 11 output kept through B"),
            "k_fp8": row(cls.K, cls.V, "A: per head"),
            "v_transposed_fp8": row(cls.V, cls.BANK_A, "A: per head"),
            "projection_weight_bank_fp8": row(cls.BANK_A, cls.BIAS_A, "A: per projection phase"),
            "projection_bias_bf16": row(cls.BIAS_A, cls.END_A, "A: per projection phase"),
            "layer_norm1_input_bf16": row(cls.LN1_X, cls.LN1_GAMMA, "A: LayerNorm1 phases"),
            "layer_norm1_gamma_bf16": row(cls.LN1_GAMMA, cls.LN1_BETA, "A: LayerNorm1 phases"),
            "layer_norm1_beta_bf16": row(cls.LN1_BETA, cls.V + M_BLOCKS * 2 * KIB, "A: LayerNorm1 phases"),
            "attention_half_output_bf16": row(cls.H, cls.A, "B: per group out_proj .. fc2; layer output shifts in"),
            "gelu_output_fp8": row(cls.A, cls.WBANK, "B: per group fc1 .. fc2"),
            "staged_attention_output_fp8": row(cls.O_STAGE, cls.X_IN, "B: per group out_proj"),
            "residual_input_bf16": row(cls.X_IN, cls.X_IN + GROUP_BLOCKS * PANELS * 2 * KIB, "B: per group out_proj"),
            "weight_bank_b_fp8": row(cls.WBANK, cls.Q, "B: per phase; LayerNorm2 gamma/beta in its LN2 phase"),
            "layer_norm2_fp8": row(cls.X2, cls.BIAS_B, "B: per group LN2 .. fc1"),
            "bias_bank_b_bf16": row(cls.BIAS_B, cls.END_B, "B: per phase"),
        }

    @staticmethod
    def x1(m: int, p: int) -> int:
        return Layout.X1 + (m * PANELS + p) * KIB

    @staticmethod
    def q(m: int, half: int) -> int:
        return Layout.Q + (m * 2 + half) * KIB

    @staticmethod
    def k(tile: int, half: int) -> int:
        return Layout.K + (tile * 2 + half) * KIB

    @staticmethod
    def vt(half: int, tile: int) -> int:
        return Layout.V + (half * M_BLOCKS + tile) * KIB

    @staticmethod
    def bank_a(p: int) -> int:
        return Layout.BANK_A + p * KIB

    @staticmethod
    def ln1_x(b: int, t: int) -> int:
        return Layout.LN1_X + (b * PANELS + t) * 2 * KIB

    @staticmethod
    def ln1_gamma(t: int) -> int:
        return Layout.LN1_GAMMA + t * 2 * KIB

    @staticmethod
    def ln1_beta(t: int) -> int:
        return Layout.LN1_BETA + t * 2 * KIB

    @staticmethod
    def h(m: int, t: int) -> int:
        return Layout.H + (m * PANELS + t) * 2 * KIB

    @staticmethod
    def x_in(m: int, t: int) -> int:
        return Layout.X_IN + (m * PANELS + t) * 2 * KIB

    @staticmethod
    def attention_out(m: int, half: int) -> int:
        """Head output of block m: the Q rows of block m - 4 (read by the previous phase); blocks 0..3 use the bank."""
        if m < ATTN_BLOCKS:
            return Layout.BANK_A + (m * 2 + half) * KIB
        return Layout.q(m - ATTN_BLOCKS, half)

    @staticmethod
    def layer_out(m: int, n: int) -> int:
        """fc2 output tile: the attention-half tile of column n - 2 (read by the previous phase); n < 2 use X2."""
        if n < FC2_PHASE_TILES:
            return Layout.X2 + (m * FC2_PHASE_TILES + n) * 2 * KIB
        return Layout.h(m, n - FC2_PHASE_TILES)

    @staticmethod
    def a(m: int, n: int) -> int:
        return Layout.A + (m * FC1_TILES + n) * KIB

    @staticmethod
    def o_stage(m: int, panel: int) -> int:
        return Layout.O_STAGE + (m * STAGED_PANELS + panel) * KIB

    @staticmethod
    def x2(m: int, p: int) -> int:
        return Layout.X2 + (m * PANELS + p) * KIB

    @staticmethod
    def wbank(index: int) -> int:
        return Layout.WBANK + index * KIB

    @staticmethod
    def ln2_gamma(t: int) -> int:
        return Layout.WBANK + t * 2 * KIB

    @staticmethod
    def ln2_beta(t: int) -> int:
        return Layout.WBANK + (PANELS + t) * 2 * KIB

    @staticmethod
    def bias_b(index: int) -> int:
        return Layout.BIAS_B + index * 2 * KIB


def check_layout() -> None:
    if (
        Layout.END_A > EXTERNAL[1]
        or Layout.END_B > EXTERNAL[1]
        or Layout.LN1_BETA + PANELS * 2 * KIB != Layout.BANK_A
        or Layout.WBANK + 192 * KIB != Layout.Q
        or Layout.X_IN + GROUP_BLOCKS * PANELS * 2 * KIB > Layout.WBANK
        or ATTN_BLOCKS * 2 * KIB > PANELS * KIB
        or Layout.BIAS_B + O_TILES * 2 * KIB > EXTERNAL[1]
    ):
        raise ValueError("SigLIP layer VMEM admission failed")


def phase_names() -> list[str]:
    names = [f"ln1_m{m:02d}" for m in range(0, M_BLOCKS, LN1_BLOCKS)]
    for h in range(HEADS):
        names += [f"{kind}_h{h:02d}_n{half}" for kind in ("q", "k", "v") for half in range(2)]
        names += [f"attn_h{h:02d}_m{m:02d}" for m in range(0, M_BLOCKS, ATTN_BLOCKS)]
    for g in range(GROUPS):
        names += [f"o_g{g}_n{n:02d}" for n in range(0, PANELS, O_TILES)]
        names.append(f"ln2_g{g}")
        names += [f"fc1_g{g}_n{n:02d}" for n in range(0, FC1_TILES, FC1_PHASE_TILES)]
        names += [f"fc2_g{g}_n{n:02d}" for n in range(0, PANELS, FC2_PHASE_TILES)]
    return names


class Emitter:
    """Program builder with unique SSA names and the shared tile idioms."""

    def __init__(self, function: str, comments: tuple[str, str]) -> None:
        self.p = Program(function, comments)
        self.count = 0
        self.consts: dict[int, str] = {}

    def fresh(self, stem: str) -> str:
        self.count += 1
        return f"t{self.count}_{stem}"

    def slot(self, name: str, kind: str, byte: int, purpose: str) -> str:
        if name not in self.p.slots:
            self.p.at(name, kind, byte, purpose)
        return name

    def load(self, name: str, kind: str) -> str:
        return self.p.load(name, kind)

    def const(self, bits: int) -> str:
        if bits not in self.consts:
            self.consts[bits] = self.p.scale(f"c{bits:04x}", bits)
        return self.consts[bits]

    def binary(self, a: str, b: str, kind: str) -> str:
        return self.p.binary(self.fresh(kind), a, b, kind)

    def unary(self, a: str, kind: str) -> str:
        return self.p.unary(self.fresh(kind), a, kind)

    def reduce(self, a: str, kind: str) -> str:
        return self.p.reduce(self.fresh(kind), a, kind)

    def pack(self, a: str, code: int) -> str:
        return self.p.pack(self.fresh("fp8_"), a, code)

    def transpose(self, a: str) -> str:
        return self.p.pure(
            self.fresh("xlu"), "virtual_xlu_transpose", [(a, "!atlas.virtual_fp8")], result_type="!atlas.virtual_fp8"
        )

    def save(self, name: str, value: str, kind: str) -> None:
        self.p.save(name, value, kind)

    def gemm(
        self, blocks: list, n_tiles: list, panels: int, a_slot, w_slot, epilogue, unit: int = 0, pack=None
    ) -> None:
        """Weight-stationary M32 pairs: each loaded weight panel feeds two accumulators.

        ``pack`` (an E8M0 code) restores a BF16 activation slot and packs it on the VPU at every use.
        """
        for n in n_tiles:
            for start in range(0, len(blocks), 2):
                pair = blocks[start : start + 2]
                acc: dict = {}
                for k in range(panels):
                    weight = self.p.weight(self.fresh("w"), self.load(w_slot(n, k), "fp8"), unit)
                    for m in pair:
                        if pack is None:
                            activation = self.load(a_slot(m, k), "fp8")
                        else:
                            activation = self.pack(self.load(a_slot(m, k), "bf16"), pack)
                        acc[m] = self.p.matmul(self.fresh("acc"), activation, weight, unit, acc.get(m))
                for m in pair:
                    epilogue(m, n, self.p.readout(self.fresh("raw"), acc[m], unit))

    def counter_sum(self, values) -> str:
        """Pairwise (binary-counter) truncating BF16 adds of per-tile row reductions."""
        stack: list[tuple[int, str]] = []
        for value in values:
            level = 0
            while stack and stack[-1][0] == level:
                value = self.binary(stack.pop()[1], value, "add")
                level += 1
            stack.append((level, value))
        total = stack.pop()[1]
        while stack:
            total = self.binary(stack.pop()[1], total, "add")
        return total

    def layer_norm(self, h_slots: list[str], gamma_slots: list[str], beta_slots: list[str], out) -> None:
        """BF16 LayerNorm: mean, centered variance, rsqrt, gamma, beta; centered tiles are recomputed per pass."""
        inv = self.const(BF16_INV_HIDDEN)
        mean = self.binary(self.counter_sum(self.reduce(self.load(s, "bf16"), "row_sum") for s in h_slots), inv, "mul")

        def centered(s: str) -> str:
            return self.binary(self.load(s, "bf16"), mean, "sub")

        squares = (self.reduce(self.binary(c, c, "mul"), "row_sum") for c in map(centered, h_slots))
        variance = self.binary(self.counter_sum(squares), inv, "mul")
        rstd = self.unary(self.unary(self.binary(variance, self.const(BF16_LN_EPS), "add"), "sqrt"), "recip")
        for t, s in enumerate(h_slots):
            y = self.binary(self.binary(centered(s), rstd, "mul"), self.load(gamma_slots[t], "bf16"), "mul")
            out(t, self.binary(y, self.load(beta_slots[t], "bf16"), "add"))

    def gelu(self, z: str) -> str:
        """Atlas BF16 tanh-GELU: 0.5 z (1 + tanh(root (z + cubic VCUBE(z))))."""
        inner = self.binary(
            self.binary(z, self.binary(self.unary(z, "cube"), self.const(GELU_CUBIC), "mul"), "add"),
            self.const(GELU_ROOT),
            "mul",
        )
        outer = self.binary(self.const(GELU_ONE), self.unary(inner, "tanh"), "add")
        return self.binary(self.binary(z, self.const(GELU_HALF), "mul"), outer, "mul")

    def finish(self) -> str:
        return self.p.finish()


class Codes:
    """FP8 codes and BF16 dequantization scales of one fixture."""

    def __init__(self, receipt: dict) -> None:
        plan = receipt["scale_codes"]
        maxima = receipt["reference_max_abs"]
        self.plan = plan
        self.x = plan["q_proj"][0]
        self.o_act = plan["out_proj"][0]
        self.fc1_act = plan["fc1"][0]
        self.fc2_act = plan["fc2"][0]
        self.q = operand_code(maxima["q_fp32"])
        self.k = operand_code(maxima["k_fp32"])
        self.v = operand_code(maxima["v_fp32"])
        self.p = P_CODE

    def projection_scale(self, kind: str) -> int:
        activation, weight = self.plan[kind]
        return scale_bits(activation + weight - 254)

    @property
    def qk_scale_log2e(self) -> int:
        """BF16 bits of 2**(q+k-254) * BF16(log2(e)/8): exact, the product of a power of two and a BF16."""
        return BF16_LOG2E_OVER_SQRT_D + ((self.q + self.k - 254) << 7)

    @property
    def pv_scale(self) -> int:
        return scale_bits(self.p + self.v - 254)

    def record(self) -> dict:
        return {
            "plan_activation_weight": self.plan,
            "atlas_attention_operands": {"q": self.q, "k": self.k, "v": self.v, "p": self.p},
            "softmax_exponent_factor_bits": self.qk_scale_log2e,
            "pv_scale_bits": self.pv_scale,
        }


def ln1_phase(m0: int, codes: Codes) -> str:
    e = Emitter(
        f"siglip_ln1_m{m0:02d}",
        (
            f"SigLIP layer-0 LayerNorm1 rows {32 * m0}:{32 * (m0 + LN1_BLOCKS)}, BF16 VPU (mean, variance, eps 1e-6).",
            f"Writes the resident FP8 q/k/v projection operand (code {codes.x}).",
        ),
    )
    gamma = [e.slot(f"g{t}", "bf16", Layout.ln1_gamma(t), "input") for t in range(PANELS)]
    beta = [e.slot(f"b{t}", "bf16", Layout.ln1_beta(t), "input") for t in range(PANELS)]
    for b in range(LN1_BLOCKS):
        m = m0 + b
        h = [e.slot(f"x{b}_{t}", "bf16", Layout.ln1_x(b, t), "input") for t in range(PANELS)]
        out = [e.slot(f"y{b}_{t}", "fp8", Layout.x1(m, t), "output") for t in range(PANELS)]
        e.layer_norm(h, gamma, beta, lambda t, y, out=out: e.save(out[t], e.pack(y, codes.x), "fp8"))
    return e.finish()


def projection_phase(kind: str, head: int, half: int, codes: Codes) -> str:
    source = {"q": "q_proj", "k": "k_proj", "v": "v_proj"}[kind]
    code = {"q": codes.q, "k": codes.k, "v": codes.v}[kind]
    e = Emitter(
        f"siglip_{kind}_h{head}_n{half}",
        (
            f"SigLIP layer-0 {source} head {head} columns {64 * head + 32 * half}:+32: M1024 x N32 x K768 on MXU0, "
            f"TorchAO codes {codes.plan[source]}, BF16 bias.",
            f"FP8 code {code} result"
            + (" transposed on the XLU into the MXU1 PV weight layout." if kind == "v" else "."),
        ),
    )
    for p in range(PANELS):
        e.slot(f"w{p}", "fp8", Layout.bank_a(p), "input")
    bias = e.slot("bias", "bf16", Layout.BIAS_A, "input")
    for m in range(M_BLOCKS):
        for p in range(PANELS):
            e.slot(f"a{m}_{p}", "fp8", Layout.x1(m, p), "input")
        target = {"q": Layout.q(m, half), "k": Layout.k(m, half), "v": Layout.vt(half, m)}[kind]
        e.slot(f"out{m}", "fp8", target, "output")
    scale = e.const(codes.projection_scale(source))

    def epilogue(m: int, _n: int, raw: str) -> None:
        packed = e.pack(e.binary(e.binary(raw, scale, "mul"), e.load(bias, "bf16"), "add"), code)
        e.save(f"out{m}", e.transpose(packed) if kind == "v" else packed, "fp8")

    e.gemm(list(range(M_BLOCKS)), [0], PANELS, lambda m, k: f"a{m}_{k}", lambda _n, k: f"w{k}", epilogue)
    return e.finish()


def attention_phase(head: int, m0: int, codes: Codes) -> str:
    """Two-pass softmax: pass 1 finds the raw-score row maximum (a positive power-of-two scale
    commutes with max), pass 2 recomputes QK, exponentiates, sums and runs MXU1 PV on the
    unnormalized FP8 exponentials; the reciprocal sum scales the PV result."""
    e = Emitter(
        f"siglip_attn_h{head}_m{m0:02d}",
        (
            f"SigLIP layer-0 head {head} query rows {32 * m0}:{32 * (m0 + ATTN_BLOCKS)} over all 1024 keys: "
            "MXU0 QK (twice), BF16 exp2 softmax, MXU1 PV.",
            f"Writes the FP8 out_proj operand (code {codes.o_act}) over Q rows the previous phase consumed.",
        ),
    )
    blocks = list(range(m0, m0 + ATTN_BLOCKS))
    for m in blocks:
        for half in range(2):
            e.slot(f"q{m}_{half}", "fp8", Layout.q(m, half), "input")
    for t in range(M_BLOCKS):
        for half in range(2):
            e.slot(f"k{t}_{half}", "fp8", Layout.k(t, half), "input")
    for half in range(2):
        for t in range(M_BLOCKS):
            e.slot(f"vt{half}_{t}", "fp8", Layout.vt(half, t), "input")
    for m in blocks:
        for half in range(2):
            e.slot(f"o{m}_{half}", "fp8", Layout.attention_out(m, half), "output")
    factor, pv_scale = e.const(codes.qk_scale_log2e), e.const(codes.pv_scale)

    def qk(pair: list[int], tile: int) -> dict:
        acc: dict = {}
        for half in range(2):
            weight = e.p.weight(e.fresh("kw"), e.load(f"k{tile}_{half}", "fp8"), 0)
            for m in pair:
                acc[m] = e.p.matmul(e.fresh("qk"), e.load(f"q{m}_{half}", "fp8"), weight, 0, acc.get(m))
        return {m: e.p.readout(e.fresh("s"), acc[m], 0) for m in pair}

    for start in range(0, ATTN_BLOCKS, 2):
        pair = blocks[start : start + 2]
        running: dict = {}
        for tile in range(M_BLOCKS):
            for m, raw in qk(pair, tile).items():
                running[m] = e.binary(running[m], raw, "max") if m in running else raw
        row_max = {m: e.reduce(running[m], "row_max") for m in pair}
        for m in pair:
            total, pv = None, [None, None]
            for tile in range(M_BLOCKS):
                raw = qk([m], tile)[m]
                exp = e.unary(e.binary(e.binary(raw, row_max[m], "sub"), factor, "mul"), "exp2")
                row_sum = e.reduce(exp, "row_sum")
                total = row_sum if total is None else e.binary(total, row_sum, "add")
                packed = e.pack(exp, codes.p)
                for half in range(2):
                    weight = e.p.weight(e.fresh("vw"), e.load(f"vt{half}_{tile}", "fp8"), 1)
                    pv[half] = e.p.matmul(e.fresh("pv"), packed, weight, 1, pv[half])
            reciprocal = e.unary(total, "recip")
            for half in range(2):
                value = e.binary(e.binary(e.p.readout(e.fresh("o"), pv[half], 1), pv_scale, "mul"), reciprocal, "mul")
                e.save(f"o{m}_{half}", e.pack(value, codes.o_act), "fp8")
    return e.finish()


def o_projection_phase(group: int, n0: int, codes: Codes) -> str:
    e = Emitter(
        f"siglip_o_g{group}_n{n0:02d}",
        (
            f"SigLIP layer-0 out_proj rows {128 * group}:+128 columns {32 * n0}:{32 * (n0 + O_TILES)} on MXU0, "
            f"TorchAO codes {codes.plan['out_proj']}, BF16 bias.",
            "Adds the BF16 residual (source layer input) and writes the attention-half output.",
        ),
    )
    n_tiles = list(range(n0, n0 + O_TILES))
    for i, n in enumerate(n_tiles):
        for p in range(PANELS):
            e.slot(f"w{n}_{p}", "fp8", Layout.wbank(i * PANELS + p), "input")
        e.slot(f"bias{n}", "bf16", Layout.bias_b(i), "input")
    for m in range(GROUP_BLOCKS):
        global_m = group * GROUP_BLOCKS + m
        for panel in range(2 * HEADS):
            byte = (
                Layout.o_stage(m, panel)
                if panel < STAGED_PANELS
                else Layout.attention_out(global_m, panel - STAGED_PANELS)
            )
            e.slot(f"a{m}_{panel}", "fp8", byte, "input")
        for n in n_tiles:
            e.slot(f"h{m}_{n}", "bf16", Layout.x_in(m, n), "input")
            e.slot(f"out{m}_{n}", "bf16", Layout.h(m, n), "output")
    scale = e.const(codes.projection_scale("out_proj"))

    def epilogue(m: int, n: int, raw: str) -> None:
        projected = e.binary(e.binary(raw, scale, "mul"), e.load(f"bias{n}", "bf16"), "add")
        e.save(f"out{m}_{n}", e.binary(e.load(f"h{m}_{n}", "bf16"), projected, "add"), "bf16")

    e.gemm(list(range(GROUP_BLOCKS)), n_tiles, PANELS, lambda m, k: f"a{m}_{k}", lambda n, k: f"w{n}_{k}", epilogue)
    return e.finish()


def ln2_phase(group: int, codes: Codes) -> str:
    e = Emitter(
        f"siglip_ln2_g{group}",
        (
            f"SigLIP layer-0 LayerNorm2 rows {128 * group}:+128, BF16 VPU (mean, variance, eps 1e-6).",
            f"Writes the FP8 fc1 operand (code {codes.fc1_act}).",
        ),
    )
    gamma = [e.slot(f"g{t}", "bf16", Layout.ln2_gamma(t), "input") for t in range(PANELS)]
    beta = [e.slot(f"b{t}", "bf16", Layout.ln2_beta(t), "input") for t in range(PANELS)]
    for m in range(GROUP_BLOCKS):
        h = [e.slot(f"h{m}_{t}", "bf16", Layout.h(m, t), "input") for t in range(PANELS)]
        out = [e.slot(f"y{m}_{t}", "fp8", Layout.x2(m, t), "output") for t in range(PANELS)]
        e.layer_norm(h, gamma, beta, lambda t, y, out=out: e.save(out[t], e.pack(y, codes.fc1_act), "fp8"))
    return e.finish()


def fc1_phase(group: int, n0: int, codes: Codes) -> str:
    e = Emitter(
        f"siglip_fc1_g{group}_n{n0:02d}",
        (
            f"SigLIP layer-0 fc1 rows {128 * group}:+128 columns {32 * n0}:{32 * (n0 + FC1_PHASE_TILES)} on MXU0, "
            f"TorchAO codes {codes.plan['fc1']}, BF16 bias, BF16 VPU tanh-GELU (VCUBE).",
            f"Writes the FP8 fc2 operand (code {codes.fc2_act}).",
        ),
    )
    n_tiles = list(range(n0, n0 + FC1_PHASE_TILES))
    for i, n in enumerate(n_tiles):
        for p in range(PANELS):
            e.slot(f"w{n}_{p}", "fp8", Layout.wbank(i * PANELS + p), "input")
        e.slot(f"bias{n}", "bf16", Layout.bias_b(i), "input")
    for m in range(GROUP_BLOCKS):
        for p in range(PANELS):
            e.slot(f"a{m}_{p}", "fp8", Layout.x2(m, p), "input")
        for n in n_tiles:
            e.slot(f"out{m}_{n}", "fp8", Layout.a(m, n), "output")
    scale = e.const(codes.projection_scale("fc1"))

    def epilogue(m: int, n: int, raw: str) -> None:
        z = e.binary(e.binary(raw, scale, "mul"), e.load(f"bias{n}", "bf16"), "add")
        e.save(f"out{m}_{n}", e.pack(e.gelu(z), codes.fc2_act), "fp8")

    e.gemm(list(range(GROUP_BLOCKS)), n_tiles, PANELS, lambda m, k: f"a{m}_{k}", lambda n, k: f"w{n}_{k}", epilogue)
    return e.finish()


def fc2_phase(group: int, n0: int, codes: Codes) -> str:
    e = Emitter(
        f"siglip_fc2_g{group}_n{n0:02d}",
        (
            f"SigLIP layer-0 fc2 rows {128 * group}:+128 columns {32 * n0}:{32 * (n0 + FC2_PHASE_TILES)}: "
            f"ordered K3072 on MXU0, TorchAO codes {codes.plan['fc2']}, BF16 bias.",
            "Adds the BF16 attention-half residual; the output lands on tiles the previous phase consumed.",
        ),
    )
    n_tiles = list(range(n0, n0 + FC2_PHASE_TILES))
    for i, n in enumerate(n_tiles):
        for p in range(FC1_TILES):
            e.slot(f"w{n}_{p}", "fp8", Layout.wbank(i * FC1_TILES + p), "input")
        e.slot(f"bias{n}", "bf16", Layout.bias_b(i), "input")
    for m in range(GROUP_BLOCKS):
        for p in range(FC1_TILES):
            e.slot(f"a{m}_{p}", "fp8", Layout.a(m, p), "input")
        for n in n_tiles:
            e.slot(f"h{m}_{n}", "bf16", Layout.h(m, n), "input")
            e.slot(f"out{m}_{n}", "bf16", Layout.layer_out(m, n), "output")
    scale = e.const(codes.projection_scale("fc2"))

    def epilogue(m: int, n: int, raw: str) -> None:
        projected = e.binary(e.binary(raw, scale, "mul"), e.load(f"bias{n}", "bf16"), "add")
        e.save(f"out{m}_{n}", e.binary(e.load(f"h{m}_{n}", "bf16"), projected, "add"), "bf16")

    e.gemm(list(range(GROUP_BLOCKS)), n_tiles, FC1_TILES, lambda m, k: f"a{m}_{k}", lambda n, k: f"w{n}_{k}", epilogue)
    return e.finish()


def phase_source(name: str, codes: Codes) -> tuple[str, dict]:
    kind, *rest = name.split("_")
    fields = {part[0]: int(part[1:]) for part in rest}
    if kind == "ln1":
        return ln1_phase(fields["m"], codes), {"kind": "layer_norm1_fp8_prepack", "m_block": fields["m"]}
    if kind in ("q", "k", "v"):
        return projection_phase(kind, fields["h"], fields["n"], codes), {
            "kind": f"{kind}_projection_bias",
            "head": fields["h"],
            "half": fields["n"],
        }
    if kind == "attn":
        return attention_phase(fields["h"], fields["m"], codes), {
            "kind": "two_pass_softmax_attention",
            "head": fields["h"],
            "m_block": fields["m"],
        }
    group = fields["g"]
    if kind == "o":
        return o_projection_phase(group, fields["n"], codes), {"kind": "out_proj_bias_residual", "group": group}
    if kind == "ln2":
        return ln2_phase(group, codes), {"kind": "layer_norm2_fp8_prepack", "group": group}
    if kind == "fc1":
        return fc1_phase(group, fields["n"], codes), {"kind": "fc1_bias_gelu", "group": group}
    return fc2_phase(group, fields["n"], codes), {"kind": "fc2_bias_residual", "group": group}


def load_fixture(fixture: Path, receipt_path: Path) -> tuple[bytes, dict, dict[str, np.ndarray]]:
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    if (
        receipt.get("schema") != FIXTURE_SCHEMA
        or receipt.get("quantization_id") != QUANTIZATION_ID
        or receipt.get("source_module") != SOURCE_MODULE
        or (receipt["tokens"], receipt["hidden"], receipt["heads"], receipt["head_dim"], receipt["intermediate"])
        != (TOKENS, HIDDEN, HEADS, HEAD_DIM, INTERMEDIATE)
        or sha(fixture.read_bytes()) != receipt["fixture_sha256"]
        or not all(value for key, value in receipt["cross_checks"].items() if isinstance(value, bool))
    ):
        raise ValueError("not the pinned true-chain SigLIP layer-0 fixture")
    with np.load(fixture, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    for name, value in arrays.items():
        row = receipt["arrays"][name]
        if (
            list(value.shape) != row["shape"]
            or str(value.dtype) != row["dtype"]
            or sha(value.tobytes()) != row["sha256"]
        ):
            raise ValueError(f"vision layer source array changed: {name}")
    return receipt_raw, receipt, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--only", default="", help="comma-separated phase names (diagnostic partial emission)")
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    check_layout()
    receipt_raw, receipt, _ = load_fixture(args.fixture, args.receipt)
    codes = Codes(receipt)
    names = phase_names()
    selected = args.only.split(",") if args.only else names
    args.out_dir.mkdir(parents=True)
    common = {
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "quantization_id": QUANTIZATION_ID,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    sources, source_receipts = {}, {}
    for name in selected:
        content, record = phase_source(name, codes)
        path = args.out_dir / f"{name}.mlir"
        path.write_text(content)
        sources[path.name] = sha(content.encode())
        record = {
            "schema": "merlin.smolvla_quantized_chain_vision_phase_source.v1",
            "phase": name,
            **record,
            "virtual_sha256": sources[path.name],
            **common,
        }
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        source_receipts[name] = sha(record_path.read_bytes())
    abi = {
        "schema": SCHEMA,
        "layer_type": LAYER_TYPE,
        "source_module": SOURCE_MODULE,
        "source_invocation": "prefix_encode",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "phase_names": selected,
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "source_shape": {
            "tokens": TOKENS,
            "hidden": HIDDEN,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "intermediate": INTERMEDIATE,
            "qkv_out_mnk_each": [TOKENS, HIDDEN, HIDDEN],
            "fc1_mnk": [TOKENS, INTERMEDIATE, HIDDEN],
            "fc2_mnk": [TOKENS, HIDDEN, INTERMEDIATE],
        },
        "fp8_codes": codes.record(),
        "bf16_constants": {
            "inverse_hidden": BF16_INV_HIDDEN,
            "layer_norm_eps": BF16_LN_EPS,
            "gelu_half_one_cubic_root": [GELU_HALF, GELU_ONE, GELU_CUBIC, GELU_ROOT],
        },
        "vmem_regions": Layout.regions(),
        "vmem_capacity_bytes": VMEM_BYTES,
        "vmem_external_window_bytes": list(EXTERNAL),
        "practical_imem_limit_bytes": 65536,
        "phase_order": "16 LayerNorm1 (2 blocks); per head 6 q/k/v N32 projections over 1024 tokens and 8 "
        "attention phases (4 query blocks); per 128-token group 3 out_proj+residual, 1 LayerNorm2, "
        "12 fc1+GELU, 12 fc2+residual",
        "upload_policy": "weights_in: FP8 weight panels, BF16 bias/norm-parameter tiles; activation_in: the source "
        "layer input (LayerNorm1 operand, then the residual of each group); board_staging: attention outputs "
        "of heads 0..10 that the device wrote and the next head's Q overwrote, restored byte-exact per group",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"phase_count": len(selected), "end_a": hex(Layout.END_A), "end_b": hex(Layout.END_B)}))


if __name__ == "__main__":
    main()
