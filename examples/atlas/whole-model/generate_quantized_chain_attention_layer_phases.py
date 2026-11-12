#!/usr/bin/env python3
"""Generate the TorchAO-chain expert layer-0 attention half as no-DRAM phases.

The first flow step's expert attention half runs on resident VMEM: input
RMSNorm, the complete q/k/v projections for all 15 query heads and 5 KV heads,
BF16 RoPE, masked softmax over all 163 attended keys (113 cached prefix keys
and 50 expert keys) with MXU0 QK and MXU1 PV, the complete o_proj, and the
residual add. Every numerical intermediate stays in VMEM. Between halted
phases the host writes only the next program, immutable FP8 weight panels,
and the source layer's cached prefix K/V rows for the next KV head.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from build_attention_fullkeys_virtual import VirtualProgram

QUANTIZATION_ID = "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
SCHEMA = "merlin.atlas_layer_phase_sequence.v1"
FIXTURE_SCHEMA = "smolvla.atlas_quantized_chain_expert_attention_fixture.v1"
VMEM_BYTES = 1048576
VMEM_EXTERNAL = (0x1000, 0xF9000)
QUERIES, PREFIX_KEYS, HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 50, 113, 720, 15, 5, 64
M_BLOCKS = 2
PANELS = 23  # K720 padded to 736
O_PANELS = 30  # K960
O_TILES = 23  # N720 padded to 736
KEY_TILES = 6  # 4 prefix tiles (113 keys + 15 masked) then 2 expert tiles (50 keys + 14 masked)
PREFIX_TILES = 4
# E8M0 codes. Projections follow the pinned plan; the attention operand codes are
# Atlas lowering choices (TorchAO keeps QK/PV in FP32): the smallest code keeping
# each operand's source maximum inside MXU0's admitted FP8 range, P inside E4M3.
X_CODE, W_CODE, O_ACT_CODE = 121, 115, 120
Q_CODE, K_CODE, V_CODE, P_CODE = 122, 123, 121, 119
BF16_ONE_OVER_HIDDEN = 0x3AB6  # BF16(1/720)
BF16_RMS_EPS = 0x3728  # BF16(1e-5)
BF16_LOG2E_OVER_SQRT_D = 0x3E39  # BF16(log2(e) / 8)
BF16_NEG_INF = 0xFF80


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def scale_bits(power: int) -> int:
    """BF16 bits of the exact power of two 2**power."""
    return (127 + power) << 7


PROJECTION_SCALE = scale_bits(X_CODE + W_CODE - 254)
O_SCALE = scale_bits(O_ACT_CODE + W_CODE - 254)
QK_SCALE = scale_bits(Q_CODE + K_CODE - 254)
PV_SCALE = scale_bits(P_CODE + V_CODE - 254)

# Byte layout, every region inside the full-resident external window.
_REGION_SIZES = (
    ("residual_bf16", M_BLOCKS * PANELS * 2048),
    ("attention_input_bf16", M_BLOCKS * PANELS * 2048),
    ("attention_input_fp8", M_BLOCKS * PANELS * 1024),
    ("weight_bank", 2 * PANELS * 1024),
    ("rope_tables_bf16", M_BLOCKS * 2 * 2048),
    ("mask_bf16", M_BLOCKS * KEY_TILES * 2048),
    ("prefix_kv_stage_bf16", PREFIX_TILES * 2 * 2048),
    ("q_fp8", HEADS * M_BLOCKS * 2 * 1024),
    ("k_fp8", KV_HEADS * KEY_TILES * 2 * 1024),
    ("v_transposed_fp8", KV_HEADS * 2 * KEY_TILES * 1024),
    ("attention_output_bf16", M_BLOCKS * O_PANELS * 2048),
    ("attention_output_fp8", M_BLOCKS * O_PANELS * 1024),
    ("layer_output_bf16", M_BLOCKS * O_TILES * 2048),
)


def layout() -> dict[str, dict[str, int]]:
    regions, byte = {}, VMEM_EXTERNAL[0]
    for name, size in _REGION_SIZES:
        regions[name] = {"byte": byte, "bytes": size}
        byte += size
    if byte > VMEM_EXTERNAL[1] or any(row["byte"] % 2048 for row in regions.values()):
        raise ValueError("attention layer VMEM admission failed")
    return regions


REGIONS = layout()


def base(name: str) -> int:
    return REGIONS[name]["byte"]


def residual_byte(m: int, tile: int) -> int:
    return base("residual_bf16") + (m * PANELS + tile) * 2048


def x_bf16_byte(m: int, tile: int) -> int:
    return base("attention_input_bf16") + (m * PANELS + tile) * 2048


def x_fp8_byte(m: int, panel: int) -> int:
    return base("attention_input_fp8") + (m * PANELS + panel) * 1024


def bank_byte(index: int) -> int:
    return base("weight_bank") + index * 1024


def rope_byte(m: int, kind: str) -> int:
    return base("rope_tables_bf16") + (m * 2 + ("cos", "sin").index(kind)) * 2048


def mask_byte(m: int, tile: int) -> int:
    return base("mask_bf16") + (m * KEY_TILES + tile) * 2048


def stage_byte(tile: int, half: int) -> int:
    return base("prefix_kv_stage_bf16") + (tile * 2 + half) * 2048


def q_byte(head: int, m: int, half: int) -> int:
    return base("q_fp8") + ((head * M_BLOCKS + m) * 2 + half) * 1024


def k_byte(group: int, tile: int, half: int) -> int:
    return base("k_fp8") + ((group * KEY_TILES + tile) * 2 + half) * 1024


def vt_byte(group: int, half: int, tile: int) -> int:
    return base("v_transposed_fp8") + ((group * 2 + half) * KEY_TILES + tile) * 1024


def att_bf16_byte(m: int, panel: int) -> int:
    return base("attention_output_bf16") + (m * O_PANELS + panel) * 2048


def att_fp8_byte(m: int, panel: int) -> int:
    return base("attention_output_fp8") + (m * O_PANELS + panel) * 1024


def out_byte(m: int, tile: int) -> int:
    return base("layer_output_bf16") + (m * O_TILES + tile) * 2048


def phase_names() -> list[str]:
    names = [f"norm_m{m}" for m in range(M_BLOCKS)]
    names += [f"q_h{h:02d}" for h in range(HEADS)]
    names += [f"k_g{g}" for g in range(KV_HEADS)]
    names += [f"v_g{g}" for g in range(KV_HEADS)]
    names += [f"attn_h{h:02d}_m{m}" for h in range(HEADS) for m in range(M_BLOCKS)]
    names += [f"o_n{n:02d}" for n in range(O_TILES)]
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


def norm_phase(m: int) -> str:
    p = Program(
        f"smolvla_expert_attention_norm_m{m}",
        (
            f"Expert layer-0 input RMSNorm rows {32 * m}:{min(32 * (m + 1), QUERIES)}, BF16 VPU.",
            "Writes the BF16 attention input and its FP8 projection operand (code 121).",
        ),
    )
    for t in range(PANELS):
        p.at(f"h{t}", "bf16", residual_byte(m, t), "input")
        p.at(f"x{t}", "bf16", x_bf16_byte(m, t), "output")
        p.at(f"x8_{t}", "fp8", x_fp8_byte(m, t), "output")
    # Pairwise (binary-counter) sum of the 23 per-tile row sums: the same tree as a
    # balanced reduction for the power-of-two prefix, with at most five live partials.
    stack: list[tuple[int, str]] = []
    for t in range(PANELS):
        h = p.load(f"h{t}", "bf16")
        level, value = 0, p.reduce(f"row_square_sum{t}", p.binary(f"square{t}", h, h, "mul"), "row_sum")
        while stack and stack[-1][0] == level:
            value = p.binary(f"sum{t}_l{level}", stack.pop()[1], value, "add")
            level += 1
        stack.append((level, value))
    total = stack.pop()[1]
    while stack:
        total = p.binary(f"sum_tail{len(stack)}", stack.pop()[1], total, "add")
    mean = p.binary("mean_square", total, p.scale("one_over_hidden", BF16_ONE_OVER_HIDDEN), "mul")
    variance = p.binary("variance_eps", mean, p.scale("rms_eps", BF16_RMS_EPS), "add")
    inverse = p.unary("inverse_rms", p.unary("rms", variance, "sqrt"), "recip")
    for t in range(PANELS):
        x = p.binary(f"normed{t}", p.load(f"h{t}", "bf16"), inverse, "mul")
        p.save(f"x{t}", x, "bf16")
        p.save(f"x8_{t}", p.pack(f"x_fp8_{t}", x, X_CODE), "fp8")
    return p.finish()


def projection_phase(kind: str, head: int) -> str:
    """Q head, K head or V head: both M32 blocks x both 32-column halves, complete K720."""
    p = Program(
        f"smolvla_expert_attention_{kind}_{head}",
        (
            f"Expert layer-0 {kind}_proj head {head}: M50 x N64 x K720 on MXU0, TorchAO codes 121/115.",
            "RoPE uses resident BF16 tables; FP8 results are the resident attention operands."
            if kind != "v"
            else "V packs to FP8 and transposes on the XLU into the MXU1 PV weight layout.",
        ),
    )
    for m in range(M_BLOCKS):
        for panel in range(PANELS):
            p.at(f"a{m}_{panel}", "fp8", x_fp8_byte(m, panel), "input")
    for half in range(2):
        for panel in range(PANELS):
            p.at(f"w{half}_{panel}", "fp8", bank_byte(half * PANELS + panel), "input")
    if kind in ("q", "k"):
        for m in range(M_BLOCKS):
            p.at(f"cos{m}", "bf16", rope_byte(m, "cos"), "input")
            p.at(f"sin{m}", "bf16", rope_byte(m, "sin"), "input")
    if kind in ("k", "v"):
        for tile in range(PREFIX_TILES):
            for half in range(2):
                p.at(f"prefix{tile}_{half}", "bf16", stage_byte(tile, half), "input")
    for m in range(M_BLOCKS):
        for half in range(2):
            if kind == "q":
                p.at(f"out{m}_{half}", "fp8", q_byte(head, m, half), "output")
            elif kind == "k":
                p.at(f"out{m}_{half}", "fp8", k_byte(head, PREFIX_TILES + m, half), "output")
            else:
                p.at(f"out{m}_{half}", "fp8", vt_byte(head, half, PREFIX_TILES + m), "output")
    if kind in ("k", "v"):
        for tile in range(PREFIX_TILES):
            for half in range(2):
                byte = k_byte(head, tile, half) if kind == "k" else vt_byte(head, half, tile)
                p.at(f"prefix_out{tile}_{half}", "fp8", byte, "output")
    code = {"q": Q_CODE, "k": K_CODE, "v": V_CODE}[kind]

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
        for tile in range(PREFIX_TILES):
            for half in range(2):
                store(f"prefix_out{tile}_{half}", p.load(f"prefix{tile}_{half}", "bf16"), f"prefix{tile}_{half}")
    factor = p.scale("projection_scale", PROJECTION_SCALE)
    projected = {}
    for half in range(2):
        acc = {}
        for panel in range(PANELS):
            weight = p.weight(f"weight{half}_{panel}", p.load(f"w{half}_{panel}", "fp8"), 0)
            for m in range(M_BLOCKS):
                activation = p.load(f"a{m}_{panel}", "fp8")
                acc[m] = p.matmul(f"acc{half}_{panel}_m{m}", activation, weight, 0, acc.get(m))
        for m in range(M_BLOCKS):
            raw = p.readout(f"raw{half}_m{m}", acc[m], 0)
            projected[m, half] = p.binary(f"projected{half}_m{m}", raw, factor, "mul")
    for m in range(M_BLOCKS):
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


def attention_phase(head: int, m: int) -> str:
    group = head // (HEADS // KV_HEADS)
    p = Program(
        f"smolvla_expert_attention_h{head}_m{m}",
        (
            f"Expert layer-0 head {head} (KV head {group}) query rows {32 * m}:{min(32 * (m + 1), QUERIES)}: "
            "MXU0 QK over 163 masked keys, BF16 softmax, MXU1 PV.",
            "Output BF16 and its FP8 o_proj operand (code 120) stay resident.",
        ),
    )
    for half in range(2):
        p.at(f"q{half}", "fp8", q_byte(head, m, half), "input")
    for tile in range(KEY_TILES):
        for half in range(2):
            p.at(f"k{tile}_{half}", "fp8", k_byte(group, tile, half), "input")
        p.at(f"mask{tile}", "bf16", mask_byte(m, tile), "input")
    for half in range(2):
        for tile in range(KEY_TILES):
            p.at(f"vt{half}_{tile}", "fp8", vt_byte(group, half, tile), "input")
    for half in range(2):
        p.at(f"att{half}", "bf16", att_bf16_byte(m, 2 * head + half), "output")
        p.at(f"att8_{half}", "fp8", att_fp8_byte(m, 2 * head + half), "output")
    q = [p.load(f"q{half}", "fp8") for half in range(2)]
    qk_scale = p.scale("qk_scale", QK_SCALE)
    softmax_scale = p.scale("softmax_scale", BF16_LOG2E_OVER_SQRT_D)
    pv_scale = p.scale("pv_scale", PV_SCALE)
    scores, global_max = [], None
    for tile in range(KEY_TILES):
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
        packed = p.pack(f"p_fp8_{tile}", p.binary(f"p_bf16_{tile}", exp, reciprocal, "mul"), P_CODE)
        for half in range(2):
            weight = p.weight(f"vw{half}_{tile}", p.load(f"vt{half}_{tile}", "fp8"), 1)
            pv[half] = p.matmul(f"pv_acc{half}_{tile}", packed, weight, 1, pv[half])
    for half in range(2):
        out = p.binary(f"out_bf16_{half}", p.readout(f"pv_raw{half}", pv[half], 1), pv_scale, "mul")
        p.save(f"att{half}", out, "bf16")
        p.save(f"att8_{half}", p.pack(f"out_fp8_{half}", out, O_ACT_CODE), "fp8")
    return p.finish()


def o_projection_phase(n: int) -> str:
    p = Program(
        f"smolvla_expert_attention_o_n{n}",
        (
            f"Expert layer-0 o_proj output columns {32 * n}:{min(32 * (n + 1), HIDDEN)}: M50 x K960 on MXU0, "
            "TorchAO codes 120/115.",
            "Adds the BF16 residual input and writes the attention-half output tile.",
        ),
    )
    for m in range(M_BLOCKS):
        for panel in range(O_PANELS):
            p.at(f"a{m}_{panel}", "fp8", att_fp8_byte(m, panel), "input")
    for panel in range(O_PANELS):
        p.at(f"w{panel}", "fp8", bank_byte(panel), "input")
    for m in range(M_BLOCKS):
        p.at(f"residual{m}", "bf16", residual_byte(m, n), "input")
        p.at(f"out{m}", "bf16", out_byte(m, n), "output")
    factor = p.scale("o_scale", O_SCALE)
    acc = {}
    for panel in range(O_PANELS):
        weight = p.weight(f"weight{panel}", p.load(f"w{panel}", "fp8"), 0)
        for m in range(M_BLOCKS):
            acc[m] = p.matmul(f"acc{panel}_m{m}", p.load(f"a{m}_{panel}", "fp8"), weight, 0, acc.get(m))
    for m in range(M_BLOCKS):
        projected = p.binary(f"o_m{m}", p.readout(f"raw_m{m}", acc[m], 0), factor, "mul")
        p.save(f"out{m}", p.binary(f"residual_sum_m{m}", projected, p.load(f"residual{m}", "bf16"), "add"), "bf16")
    return p.finish()


def check_fixture(fixture: Path, receipt_path: Path) -> tuple[dict, bytes, dict[str, np.ndarray]]:
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    if (
        receipt.get("schema") != FIXTURE_SCHEMA
        or receipt.get("quantization_id") != QUANTIZATION_ID
        or receipt["scale_codes"] != {"q": [121, 115], "k": [121, 115], "v": [121, 115], "o": [120, 115]}
        or sha(fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("not the pinned true-chain expert attention fixture")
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
    if not np.all(arrays["input_norm_weight_fp32"] == 1.0):
        raise ValueError("input RMSNorm weight is not identically one; the norm phase omits the weight multiply")
    if not np.array_equal(arrays["position_ids"], np.arange(PREFIX_KEYS, PREFIX_KEYS + QUERIES)):
        raise ValueError("expert RoPE positions differ")
    if not arrays["prefix_pad_mask"].all():
        raise ValueError("prefix key padding differs from the admitted all-visible prefix")
    maxima = {
        "q": (np.abs(arrays["q_rope_fp32"]).max(), Q_CODE),
        "k": (max(np.abs(arrays["prefix_key_fp32"]).max(), np.abs(arrays["k_rope_fp32"]).max()), K_CODE),
        "v": (max(np.abs(arrays["prefix_value_fp32"]).max(), np.abs(arrays["v_proj_output_fp32"]).max()), V_CODE),
        "attention_output": (np.abs(arrays["attention_output_fp32"]).max(), O_ACT_CODE),
    }
    for name, (maximum, code) in maxima.items():
        if not maximum * 2.0 ** (127 - code) <= 224.0:
            raise ValueError(f"{name} source maximum leaves the admitted FP8 range at code {code}")
    return receipt, receipt_raw, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    receipt, receipt_raw, _ = check_fixture(args.fixture, args.receipt)
    args.out_dir.mkdir(parents=True)
    common = {
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "quantization_id": QUANTIZATION_ID,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    sources, source_receipts = {}, {}

    def emit(name: str, content: str, record: dict) -> None:
        path = args.out_dir / f"{name}.mlir"
        path.write_text(content)
        sources[path.name] = sha(content.encode())
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record = {
            "schema": "merlin.smolvla_quantized_chain_attention_phase_source.v1",
            "phase": name,
            **record,
            "virtual_sha256": sources[path.name],
            **common,
        }
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        source_receipts[name] = sha(record_path.read_bytes())

    for m in range(M_BLOCKS):
        emit(f"norm_m{m}", norm_phase(m), {"kind": "input_rmsnorm_and_fp8_prepack", "m_block": m, "x_code": X_CODE})
    for h in range(HEADS):
        emit(f"q_h{h:02d}", projection_phase("q", h), {"kind": "q_projection_rope", "head": h, "q_code": Q_CODE})
    for g in range(KV_HEADS):
        emit(f"k_g{g}", projection_phase("k", g), {"kind": "k_projection_rope_prefix_pack", "kv_head": g})
    for g in range(KV_HEADS):
        emit(f"v_g{g}", projection_phase("v", g), {"kind": "v_projection_prefix_pack_xlu", "kv_head": g})
    for h in range(HEADS):
        for m in range(M_BLOCKS):
            emit(
                f"attn_h{h:02d}_m{m}",
                attention_phase(h, m),
                {"kind": "masked_softmax_attention", "head": h, "kv_head": h // 3, "m_block": m},
            )
    for n in range(O_TILES):
        emit(f"o_n{n:02d}", o_projection_phase(n), {"kind": "o_projection_residual", "output_tile": n})
    names = phase_names()
    if sorted(names) != sorted(source_receipts):
        raise AssertionError("phase emission order differs")
    abi = {
        "schema": SCHEMA,
        "layer_type": "smolvla_action_expert_attention",
        "source_module": "vlm_with_expert.lm_expert.layers.0 (input_layernorm, self_attn, residual)",
        "source_invocation": "first_flow_step",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "phase_names": names,
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "source_shape": {
            "queries": QUERIES,
            "keys": PREFIX_KEYS + QUERIES,
            "hidden": HIDDEN,
            "heads": HEADS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "q_proj_mnk": [QUERIES, HEADS * HEAD_DIM, HIDDEN],
            "k_proj_mnk": [QUERIES, KV_HEADS * HEAD_DIM, HIDDEN],
            "v_proj_mnk": [QUERIES, KV_HEADS * HEAD_DIM, HIDDEN],
            "o_proj_mnk": [QUERIES, HIDDEN, HEADS * HEAD_DIM],
        },
        "fp8_codes": {
            "x": X_CODE,
            "weights": W_CODE,
            "o_activation": O_ACT_CODE,
            "q": Q_CODE,
            "k": K_CODE,
            "v": V_CODE,
            "p": P_CODE,
        },
        "key_slot_order": "tiles 0..3 prefix keys 0..127 (113 real), tiles 4..5 expert keys 0..63 (50 real); "
        "unused slots masked with BF16 -inf",
        "vmem_regions": REGIONS,
        "vmem_capacity_bytes": VMEM_BYTES,
        "practical_imem_limit_bytes": 65536,
        "phase_order": "2 input RMSNorm+FP8 prepacks, 15 Q heads, 5 K heads, 5 V heads, 30 (head, M32) "
        "attention calls, 23 o_proj+residual output tiles",
        "upload_policy": "initial image holds the source residual input, RoPE tables and mask; between halted "
        "phases only programs, immutable FP8 weight panels, and the cached prefix K/V rows of the next KV head "
        "upload; all numerical intermediates remain in VMEM",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phase_count": len(names),
                "regions": len(REGIONS),
                "vmem_end": max(row["byte"] + row["bytes"] for row in REGIONS.values()),
            }
        )
    )


if __name__ == "__main__":
    main()
