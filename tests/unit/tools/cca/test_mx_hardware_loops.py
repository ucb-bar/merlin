"""MX-Gemmini's stores, LOOP_WS and LOOP_CONV_WS footprints and unroll counts against the RTL's unrolling FSMs.

The reference below transliterates gemmini 6ef699ba (MxGen 0fe52bc6) for its 16-lane E3M2 configuration
(MxGemminiRocketConfig): the store units of LoopMatmul.scala (LoopMatmulStC, LoopMatmulStCSpadMx), its
load, execute, scale-load (LdS) and codebook-load (LdL) units, LoopConv.scala's store unit, and the
store path below them: StoreController.scala pairs accumulator rows by the store's mode tag and
WriteReqExpander (Scratchpad.scala) writes one 64-byte BF16 beat per row request, and a second one
half the request pitch further. The scale and codebook loads are decoded as the MX_LOAD_SCALES and
MX_LOAD_LUT loaders read them (Controller.scala). The declared footprints and counts must give the same
bytes and the same number of commands.
"""

import itertools
from pathlib import Path

import pytest

from merlin.contracts.io import load_design
from merlin.contracts.isa.command_binding import binding_document
from merlin.contracts.isa.command_effects import command_effects
from merlin.tools.cca.effects import LocalMemory, constants, footprints
from merlin.tools.cca.lifting import (
    _bank_names,
    _hardware_loops,
    _loop_env,
    _spec_layout,
)
from tests.assertions import raises

MX = Path(__file__).resolve().parents[4] / "examples" / "designs" / "mx_gemmini"
RTL_NAMES = {0: "CONFIG_CMD", 1: "LOAD2_CMD", 2: "LOAD_CMD", 3: "STORE_CMD", 4: "COMPUTE_AND_FLIP_CMD",
             5: "COMPUTE_AND_STAY_CMD", 6: "PRELOAD_CMD", 7: "FLUSH_CMD", 14: "LOAD3_CMD",
             23: "STORE_SPAD_CMD"}  # GemminiISA.scala; the rest share the spec's names
DIM, MASK = 16, (1 << 64) - 1
EX = "CONFIG_CMD.execute.strides_only0."


def test_requant_tiles_report_rows_and_scales_with_partial_scope(mx):
    _, writes, _, declared = mx
    design = load_design(MX / "spec")
    payload = next(row for row in design.isa["instructions"] if row["id"] == "SPAD_REQUANT")
    effects = binding_document(MX / "spec")["command_effects"]
    scratch = LocalMemory("vpu_scratchpad", 16384, 4, 4096, 16, 8, "scratchpad")
    commands = command_effects({"SPAD_REQUANT": effects["SPAD_REQUANT"]}, None,
                               {"SPAD_REQUANT": _spec_layout(payload, "host_gpr")}, set(declared), {}, writes,
                               {scratch.name: scratch}, operand_slices={}, spec_constants=declared)
    command = commands["SPAD_REQUANT"]
    env = {**declared, "m": 64, "n": 64, "src": 4096, "dst": 128, "fp4": 0, "fp6": 0, "alt": 0,
           "lut": 0, "tiled": 0, "scale_dram": 0xa000}
    scale = writes["SPAD_REQUANT"].evaluate(env, MASK)
    result = command.evaluate(env, set(), None, scale)
    assert result["scope"] == "operand_only"
    assert result["local_reads"][0]["rows"] == [4096, 4608]  # 64*64 BF16 elements, 8 per row
    assert result["local_writes"][0]["rows"] == [128, 384]  # 64*64 E4M3 elements, 16 per row
    assert result["host_writes"]["ranges"] == [[0xa000, 0xa080]]
    region, = result["host_writes"]["regions"]
    assert (region["name"], region["rows"], region["row_stride"], region["row_bytes"]) == (
        "scales [group][row]", 2, 64, 64,
    )
    assert "exceeds storage depth" in command.evaluate(env | {"dst": 16383}, set(), None, scale)["unknown"]
    narrow = env | {"m": 8, "n": 128}
    assert command.evaluate(narrow, set(), None, scale)["local_writes"][0]["rows"] == [128, 192]
    for packed in (0, 1):
        sparse = command.evaluate(narrow | {"tiled": 1, "fp4": packed}, set(), None, scale)
        assert [w["rows"] for w in sparse["local_writes"]] == [
            [row, row + (4 if packed else 8)] for row in range(128, 256, 16)
        ]
    for change in ({"n": 64}, {"m": 4, "n": 256}):
        assert "unknown" in command.evaluate(narrow | change, set(), None, scale)
    for mode in ({"fp4": 1}, {"fp6": 1, "lut": 1}):
        for tiled in (0, 1):
            packed = command.evaluate(env | mode | {"tiled": tiled}, set(), None, scale)
            assert packed["scope"] == "operand_only"
            assert packed["local_reads"] == result["local_reads"]
            assert packed["local_writes"][0]["rows"] == [128, 256]
            assert packed["host_writes"] == result["host_writes"]
    for mode in ({"lut": 1}, {"fp6": 1}, {"alt": 1}, {"fp4": 1, "lut": 1, "fp6": 1}):
        assert "requires" in command.evaluate(env | mode, set(), None, scale)["unknown"]


@pytest.fixture(scope="module")
def mx():
    doc = binding_document(MX / "spec")
    design = load_design(MX / "spec")
    layouts = {RTL_NAMES.get(i["match"] >> 25, i["id"]): _spec_layout(i, "host_gpr") for i in design.isa["instructions"]}
    names = set(layouts)
    banked = _bank_names(doc["config_banks"], layouts)
    common = {f"{n}.{f['name']}" for n, lay in layouts.items() for f in lay.fields} | set(constants(design)) | banked
    loops = _hardware_loops(doc["hardware_loops"], layouts, names, common)
    values = {n: {k for k, _ in hl.values} for n, hl in loops.items()}
    return (loops, footprints(doc["memory_writes"], layouts, names, design, banked, values),
            footprints(doc["memory_reads"], layouts, names, design, banked, values), constants(design))


def _launch(mx, name, config: dict, fields: dict, live: dict):
    loops, writes, reads, consts = mx
    bank = {"values": {**dict(loops[name].resets), **config}, "relative": set(), "pcs": {}}
    env, _ = _loop_env(loops[name], bank, {**consts, **live, **fields}, set())
    exact = loops[name].unrolls_when(env)  # as a loop operation states them
    counts = {k: e(env) if exact else None for k, e in loops[name].unrolls_to}
    return writes[name].evaluate(env, MASK), reads[name].evaluate(env, MASK), counts


def _floor_add(u, n, max_plus_one, en=True):
    """Util.floorAdd over 16-bit iterators."""
    return u if not en else 0 if u + n > (max_plus_one - 1) & 0xFFFF else u + n


def _union(spans) -> list:
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def code(fmt, alt, uselut):
    """The front mode tagger's operand code: Cat(lut, fmt, alt), 0 for direct FP6 (Controller.scala:1108-1113)."""
    return 0 if fmt == 1 and not uselut else (fmt << 1) | alt


def live(fmt_a=0, fmt_w=0, alt=0, uselut=0, xor=0, out=3, stride=128, scale=(0x9000, 4, 4, 0)):
    dram, i, j, g = scale
    return {EX + "a_format": fmt_a, EX + "b_format": fmt_w, EX + "alt_format": alt, EX + "lut": uselut,
            EX + "weight_alt_xor": xor, EX + "out_format": out, "CONFIG_CMD.store.byte_stride": stride,
            "CONFIG_CMD.store.pool_size": 0, "CONFIG_SCALE_MEM.dram": dram, "CONFIG_SCALE_MEM.i": i,
            "CONFIG_SCALE_MEM.j": j, "CONFIG_SCALE_MEM.lut_log2_rows": g,
            **{f"CONFIG_CMD.load.stream{s}.byte_stride": 64 for s in range(4)},
            **{f"CONFIG_CMD.load.stream{s}.shrunk": 0 for s in range(4)}}


# ---- the store path -----------------------------------------------------------------------------

def rtl_store(vaddr, n, cols, from_acc, stride, qa, qw, shared, bf16=True, nibbles=False):
    """Bytes one STORE_CMD writes: StoreController.scala:107-125,175-176,249-250 then WriteReqExpander, which puts
    the second row of a 4-bit code beat at the first's address (Scratchpad.scala:81-82)."""
    if not from_acc:
        return [(vaddr + r * stride, vaddr + r * stride + cols) for r in range(n)]
    pair_rows = (qw and not qa) or shared
    multi_act = qa or (qw and not qa) or shared
    requests = (n + 1) >> 1 if pair_rows else n
    row_stride = stride << 1 if pair_rows else stride
    odd_tail = pair_rows and n & 1
    length = (cols - 1) % 16 + 1  # one block of at most 16 accumulator entries
    beat = 64 if bf16 else 32
    out = []
    for r in range(requests):
        va = vaddr + r * row_stride
        out.append((va, va + beat))
        if multi_act and length >= 16 and not (odd_tail and r == requests - 1):
            second = va if nibbles and not bf16 else va + (row_stride >> 1)
            out.append((second, second + beat))
    return out


def rtl_scale_walk(tiles_i, tiles_j, act_quad, weight_quad):
    """The bytes past the live base the requantizer's [GN][M] scale walk reaches (MxRequantizer.scala:497-510),
    for a 4-bit or an 8-bit output, whichever is larger: the codebook flag that picks one is shown by no command."""
    rows_single_act, pair = not act_quad, not weight_quad  # Controller.scala:1243-1246
    out = 0
    for nibble in (False, True):
        pw = nibble or rows_single_act
        gn = (tiles_j * (DIM if pair else 2 * DIM)) >> 5 if pw else tiles_j >> 1
        m_rows = ((tiles_i + 1) >> 1 if rows_single_act else tiles_i) * (2 * DIM if pw else DIM)
        out = max(out, gn * m_rows)
    return -(-out // 32) * 32  # whole 32-byte Puts


MODES = [  # (fmt_a, fmt_w, alt, uselut, weight_alt_xor)
    (0, 0, 0, 0, 0),  # E4M3-single x E4M3-single: shared layout
    (2, 0, 0, 0, 0),  # FP4 activation (quad) x single weight
    (0, 2, 0, 0, 0),  # single activation x FP4 weight (quad)
    (2, 2, 0, 0, 0),  # quad x quad
    (1, 1, 0, 0, 0),  # direct FP6 is single
    (1, 1, 0, 1, 0),  # FP6 through codebooks is quad
    (0, 0, 1, 0, 1),  # E5M2 activation (alt), weight alt cancelled
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n, cols", [(16, 16), (16, 9), (7, 16), (1, 16), (32, 16), (13, 3)])
def test_an_accumulator_store_writes_the_beats_its_mode_pairs(mx, mode, n, cols):
    fmt_a, fmt_w, alt, uselut, xor = mode
    qa, qw = code(fmt_a, alt, uselut) != 0, code(fmt_w, (alt + xor) % 2, uselut) != 0
    store = mx[1]["STORE_CMD"]
    for stride in (128, 40, 7):
        env = {**mx[3], **live(*mode, stride=stride), "host_address": 0x4000, "source_is_accumulator": 1,
               "source_rows": n, "source_columns": cols}
        expected = _union(rtl_store(0x4000, n, cols, True, stride, qa, qw, not qw and not qa))
        assert store.evaluate(env, MASK)["ranges"] == expected
        # from the scratchpad: rows of columns bytes, whatever the mode
        out = store.evaluate({**env, "source_is_accumulator": 0, "source_columns": 48}, MASK)["ranges"]
        assert out == _union(rtl_store(0x4000, n, 48, False, stride, qa, qw, False))
        assert "c <= 64" in store.evaluate({**env, "source_is_accumulator": 0, "source_columns": 80}, MASK)["unbounded"]


def test_a_requantized_store_also_writes_its_scales_inside_the_live_walk(mx):
    store, spad_store, requant = mx[1]["STORE_CMD"], mx[1]["STORE_SPAD_CMD"], mx[1]["SPAD_REQUANT"]
    env = {**mx[3], **live(out=0, scale=(0x9000, 4, 4, 0)), "host_address": 0x4000, "source_is_accumulator": 1,
           "source_rows": 16, "source_columns": 16}
    out = store.evaluate(env, MASK)
    data = rtl_store(0x4000, 16, 16, True, 128, False, False, True, bf16=False)
    walk = rtl_scale_walk(4, 4, False, False)
    assert walk == 128 and out["ranges"] == _union(data + [(0x9000, 0x9000 + walk)])
    assert out["regions"][-1]["coverage"] == "upper_bound"
    # With live block columns, zero I wraps the scale writer's last-row comparison.
    empty = {**env, **live(out=0, scale=(0x9000, 0, 4, 0))}
    assert "unbounded" in store.evaluate(empty, MASK)
    assert "unbounded" in spad_store.evaluate(empty, MASK)
    for mode in MODES:  # 4-bit codes put a split beat's second row on its first
        fmt_a, fmt_w, alt, uselut, xor = mode
        qa, qw = code(fmt_a, alt, uselut) != 0, code(fmt_w, (alt + xor) % 2, uselut) != 0
        nibbles = store.evaluate({**env, **live(*mode, out=2, scale=(0x9000, 0, 0, 0))}, MASK)["ranges"]
        assert nibbles == _union(rtl_store(0x4000, 16, 16, True, 128, qa, qw, not qw and not qa, False, True))
    assert spad_store.evaluate({**env, "destination_row": 0, "stride": 0}, MASK)["ranges"] == [[0x9000, 0x9000 + walk]]
    for mode in MODES:
        fmt_a, fmt_w, alt, uselut, xor = mode
        qa, qw = code(fmt_a, alt, uselut) != 0, code(fmt_w, (alt + xor) % 2, uselut) != 0
        for tiles in ((4, 4), (3, 5), (1, 1), (7, 2)):
            state = {**env, **live(*mode, out=2, scale=(0x9000, *tiles, 0)), "destination_row": 0, "stride": 0}
            walk = rtl_scale_walk(*tiles, qa, qw)
            assert spad_store.evaluate(state, MASK)["ranges"] == ([[0x9000, 0x9000 + walk]] if walk else [])
    assert spad_store.evaluate({**env, **live(out=3)}, MASK)["ranges"] == []  # BF16 passes the requantizer unchanged
    assert "unbounded" in store.evaluate({**env, "CONFIG_SCALE_MEM.dram": None}, MASK)
    assert "unbounded" in store.evaluate({**env, EX + "out_format": None}, MASK)
    assert "pool_size" in store.evaluate({**env, "CONFIG_CMD.store.pool_size": 1}, MASK)["unbounded"]
    # SPAD_REQUANT: M*N/32 scale bytes in 32-byte words at its own aligned base (MxRequantizer.scala:650)
    fields = {"scale_dram": 0x7000, "m": 24, "n": 64}
    bound = requant.evaluate({**mx[3], **fields}, MASK)
    assert bound["ranges"] == [[0x7000, 0x7000 + 64]]
    assert bound["regions"][0]["name"] == "scale DMA byte bound"
    assert requant.evaluate({**mx[3], **fields, "n": 16}, MASK)["ranges"] == []
    assert "unbounded" in requant.evaluate({**mx[3], **fields, "scale_dram": 0x7008}, MASK)


# ---- LoopMatmul ---------------------------------------------------------------------------------

def rtl_stc(I, J, pad_i, pad_j, C, c_stride, full_c, out_fmt, na, nw):
    """MVOUTs LoopMatmulStC issues as (address, rows, columns): LoopMatmul.scala:681-749, 2072-2097."""
    shared = not nw and not na
    ipair, pair = (nw and not na) or shared, (na and not nw) or shared
    max_i = (I + 1) >> 1 if ipair else I
    st_pad_i = ((pad_i + (DIM if I & 1 else 0)) if ipair else pad_i) & 31  # a log2Up(2*DIM)-bit field
    iter_j = (J + 1) >> 1 if pair else J
    quad_nd = J if pair else J << 1
    pair_pad = DIM // 2 if pair and J & 1 else 0
    out, i, j = [], 0, 0
    while True:
        if full_c:
            offset = i * DIM * c_stride * 2 + j * (DIM // 2) * DIM
        elif out_fmt == 3:
            offset = (i * 2 * DIM * c_stride + j * 2 * DIM) * 2
        else:
            offset = i * quad_nd * DIM + j * (DIM // 8)
        rows = (2 * DIM if ipair else DIM) - (st_pad_i if i == max_i - 1 else 0)
        cols = DIM - ((pad_j & 15) + pair_pad if j + 1 >= iter_j else 0)
        out.append((C + (offset & 0xFFFFFFFF), rows, cols))
        ni = _floor_add(i, 1, max_i)
        nj = _floor_add(j, 1, iter_j, ni == 0)
        i, j = ni, nj
        if ni == 0 and nj == 0:
            return out


def rtl_stc_spad(I, J, pad_i, na, nw, tsplit):
    """STORE_SPAD_CMDs LoopMatmulStCSpadMx issues: LoopMatmul.scala:1039-1201."""
    shared = not nw and not na
    ipair, pair = (nw and not na) or shared, (na and not nw) or shared
    max_i = (I + 1) >> 1 if ipair else I
    st_pad_i = ((pad_i + (DIM if I & 1 else 0)) if ipair else pad_i) & 31
    iter_j = (J + 1) >> 1 if pair else J
    n, i, j, half = 0, 0, 0, 0
    while True:
        rows_full = (2 * DIM if ipair else DIM) - (st_pad_i if i == max_i - 1 else 0)
        rows = (min(rows_full, DIM) if half == 0 else max(rows_full - DIM, 0)) if tsplit else rows_full
        n += not (tsplit and rows == 0)
        if tsplit and half == 0:
            half = 1
            continue
        half = 0
        ni = _floor_add(i, 1, max_i)
        nj = _floor_add(j, 1, iter_j, ni == 0)
        i, j = ni, nj
        if ni == 0 and nj == 0:
            return n


def _config(I, J, K, pad_i=0, pad_j=0, pad_k=0, **kw):
    out = {"LOOP_WS_CONFIG_BOUNDS.i": I, "LOOP_WS_CONFIG_BOUNDS.j": J, "LOOP_WS_CONFIG_BOUNDS.k": K,
           "LOOP_WS_CONFIG_BOUNDS.pad_i": pad_i, "LOOP_WS_CONFIG_BOUNDS.pad_j": pad_j,
           "LOOP_WS_CONFIG_BOUNDS.pad_k": pad_k, "LOOP_WS_CONFIG_ADDRS_AB.a": 0, "LOOP_WS_CONFIG_ADDRS_AB.b": 0,
           "LOOP_WS_CONFIG_ADDRS_DC.d": 0, "LOOP_WS_CONFIG_ADDRS_DC.c": 0, "LOOP_WS_CONFIG_STRIDES_AB.a_stride": 1,
           "LOOP_WS_CONFIG_STRIDES_AB.b_stride": 1, "LOOP_WS_CONFIG_STRIDES_DC.d_stride": 1,
           "LOOP_WS_CONFIG_STRIDES_DC.c_stride": 1, "LOOP_WS_CONFIG_SCALE_STRIDES.a_stride": 0,
           "LOOP_WS_CONFIG_SCALE_STRIDES.b_stride": 0}
    return out | {f"LOOP_WS_CONFIG_{k}": v for k, v in kw.items()}


FLAGS = {"accumulate": 0, "full_c": 0, "low_d": 0, "activation": 0, "a_half": 0, "b_half": 0, "transpose_a": 0,
         "transpose_b": 0, "resadd": 0, "skip_stages": 0, "inc_acc_address": 0, "spad_only": 0, "reuse_tiled": 0,
         "lut_per_k_block": 0, "c_spad_row": 0}
SHAPES = [(1, 1, 0, 0), (2, 2, 0, 0), (4, 4, 0, 0), (3, 5, 7, 3), (5, 2, 0, 15), (2, 3, 12, 8), (6, 7, 1, 0)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("mode, luts", [(m, (0, 0)) for m in MODES] + [((0, 0, 0, 0, 0), (0x5000, 0)),
                                                                        ((0, 0, 0, 0, 0), (0, 0x6000)),
                                                                        ((2, 0, 0, 0, 0), (0, 0x6000))])
def test_loop_ws_writes_exactly_the_bf16_beats_its_store_unit_moves_out(mx, shape, mode, luts):
    I, J, pad_i, pad_j = shape
    fmt_a, fmt_w, alt, uselut, xor = mode
    qa, qw = code(fmt_a, alt, uselut) != 0, code(fmt_w, (alt + xor) % 2, uselut) != 0
    na, nw = qa or luts[0] != 0, qw or luts[1] != 0  # LoopMatmul.scala:1666-1682
    C = 0x8000_0000
    for full_c, c_stride, stride in [(0, J * 32, J * 64), (0, J * 32 + 40, 24), (1, 3, 1000), (0, 5, 8)]:
        config = _config(I, J, 2, pad_i, pad_j, **{"ADDRS_DC.c": C, "STRIDES_DC.c_stride": c_stride,
                                                     "LUTS.a": luts[0], "LUTS.b": luts[1], "SCALES.a": 0x100})
        written, _, counts = _launch(mx, "LOOP_WS", config, {**FLAGS, "full_c": full_c}, live(*mode, stride=stride))
        mvouts = rtl_stc(I, J, pad_i, pad_j, C, c_stride, full_c, 3, na, nw)
        if any(cols <= 0 for _, _, cols in mvouts):  # a column pad that empties the last MVOUT stalls its store
            assert "pad_J + pair_pad < DIM" in written["unbounded"] and "does not hold" in written["unbounded"]
            continue
        expected = [s for a, rows, cols in mvouts
                    for s in rtl_store(a, rows, cols, True, stride, qa, qw, not nw and not na)]
        assert written["ranges"] == _union(expected)
        assert counts["STORE_CMD"] == len(mvouts)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("mode", MODES[:4])
@pytest.mark.parametrize("out", [0, 2])  # E4M3 (8-bit) or FP4 (4-bit) codes
def test_loop_ws_requantized_writes_the_codes_and_the_loops_scale_walk(mx, shape, mode, out):
    I, J, pad_i, pad_j = shape
    fmt_a, fmt_w, alt, uselut, xor = mode
    qa, qw = code(fmt_a, alt, uselut) != 0, code(fmt_w, (alt + xor) % 2, uselut) != 0
    C = 0x8000_0000
    config = _config(I, J, 2, pad_i, pad_j, **{"ADDRS_DC.c": C, "SCALES.a": 0x100})
    written, _, _ = _launch(mx, "LOOP_WS", config, FLAGS, live(*mode, out=out, stride=96))
    mvouts = rtl_stc(I, J, pad_i, pad_j, C, 1, 0, out, qa, qw)
    if any(cols <= 0 for _, _, cols in mvouts):
        assert "unbounded" in written
        return
    codes = _union(s for a, rows, cols in mvouts for s in rtl_store(a, rows, cols, True, 96, qa, qw,
                                                                    not qw and not qa, bf16=False, nibbles=out == 2))
    assert [r for r in written["ranges"] if r[0] >= C] == codes
    # a loop that manages its scales points the walk at 0 with its own bounds (LoopMatmul.scala:542-550)
    scales = [r for r in written["regions"] if r["name"] == "requantizer scales"]
    walk = rtl_scale_walk(I, J, qa, qw)
    assert [(r["address"], r["row_bytes"]) for r in scales] == ([(0, walk)] if walk else [])
    unmanaged, _, _ = _launch(mx, "LOOP_WS", {**config, "LOOP_WS_CONFIG_SCALES.a": 0}, FLAGS, live(*mode, out=0))
    walk = rtl_scale_walk(4, 4, qa, qw)  # the program's CONFIG_SCALE_MEM
    assert [(r["address"], r["row_bytes"]) for r in unmanaged["regions"] if r["name"] == "requantizer scales"] == \
        [(0x9000, walk)]


def test_loop_ws_flags_and_unmodelled_modes(mx):
    config = _config(2, 2, 2, **{"ADDRS_DC.c": 0x1000, "STRIDES_DC.c_stride": 64})
    written, _, counts = _launch(mx, "LOOP_WS", config, FLAGS, live(stride=64))
    # single x single: one MVOUT of 32 rows as 16 row pairs, 128 bytes apart, each two 64-byte beats
    assert written["ranges"] == [[0x1000, 0x1000 + 16 * 128]] and counts["STORE_CMD"] == 1
    for flags in ({"skip_stages": 16}, {"spad_only": 1}):
        out, _, n = _launch(mx, "LOOP_WS", config, {**FLAGS, **flags}, live())
        assert out == {"ranges": [], "regions": []} and n["STORE_CMD"] == 0
    assert _launch(mx, "LOOP_WS", config, {**FLAGS, "spad_only": 1}, live())[2]["STORE_SPAD_CMD"] == 1
    # a scratchpad loop never configures C: its BF16 stores write no host memory
    spad = {k: v for k, v in config.items() if not k.startswith(("LOOP_WS_CONFIG_ADDRS", "LOOP_WS_CONFIG_STRIDES"))}
    assert _launch(mx, "LOOP_WS", spad, {**FLAGS, "spad_only": 1}, live())[0] == {"ranges": [], "regions": []}
    assert _launch(mx, "LOOP_WS", {**config, "LOOP_WS_CONFIG_ADDRS_DC.c": 0}, FLAGS, live())[0]["ranges"] == []
    for flags, why in (({"resadd": 1}, "not resadd"), ({"activation": 2}, "not layernorm")):
        assert why in _launch(mx, "LOOP_WS", config, {**FLAGS, **flags}, live())[0]["unbounded"]
    assert "pool_size" in _launch(mx, "LOOP_WS", config, FLAGS, {**live(), "CONFIG_CMD.store.pool_size": 1})[0]["unbounded"]
    assert "unbounded" in _launch(mx, "LOOP_WS", config, FLAGS, {**live(), EX + "out_format": None})[0]
    wide = {**config, "LOOP_WS_CONFIG_BOUNDS.i": 4, "LOOP_WS_CONFIG_STRIDES_DC.c_stride": 1 << 27}  # castDramOffset wraps
    assert "1 << 32 does not hold" in _launch(mx, "LOOP_WS", wide, FLAGS, live())[0]["unbounded"]
    # mixed-K loops read alternate operands not modelled; their stores are
    kmix = {**config, "LOOP_WS_CONFIG_KMIX": 1}
    out, read, n = _launch(mx, "LOOP_WS", kmix, FLAGS, live(stride=64))
    assert out["ranges"] == written["ranges"] and "not kmix" in read["unbounded"] and n["STORE_CMD"] is None


def rtl_loads(inner_max, inner_step, outer_max, outer_step):
    """Commands of a LoopMatmul load unit: its inner iterator moves first, then its outer one."""
    n, inner, outer = 0, 0, 0
    while True:
        n += 1
        inner = _floor_add(inner, inner_step, inner_max)
        outer = _floor_add(outer, outer_step, outer_max, inner == 0)
        if inner == 0 and outer == 0:
            return n


def rtl_execute(I, J, K, scale_cfg):
    """LoopMatmulExecute without mixed K: CONFIG_SCALE_MEM, then a preload and a compute per (k, j, i)."""
    cmds, i, j, k = ["CONFIG_SCALE_MEM"] if scale_cfg else [], 0, 0, 0
    while True:
        cmds += ["PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD" if i == 0 else "COMPUTE_AND_STAY_CMD"]
        ni = _floor_add(i, 1, I)
        nj = _floor_add(j, 1, J, ni == 0)
        nk = _floor_add(k, 1, K, nj == 0 and ni == 0)
        i, j, k = ni, nj, nk
        if ni == 0 and nj == 0 and nk == 0:
            return cmds


@pytest.mark.parametrize("I, J, K", [(1, 1, 1), (4, 4, 4), (3, 9, 5), (6, 2, 7)])
@pytest.mark.parametrize("ta, tb, low_d, managed", [(0, 0, 0, 1), (1, 0, 1, 0), (0, 1, 0, 1)])
def test_loop_ws_unrolls_into_the_commands_its_units_issue(mx, I, J, K, ta, tb, low_d, managed):
    flags = {**FLAGS, "transpose_a": ta, "transpose_b": tb, "low_d": low_d, "skip_stages": 16}
    config = _config(I, J, K, **{"ADDRS_AB.a": 0x100, "ADDRS_AB.b": 0x200, "ADDRS_DC.d": 0x300,
                                  "SCALES.a": 0x400 * managed, "SCALES.b": 0x500 * managed})
    _, _, counts = _launch(mx, "LOOP_WS", config, flags, live())
    # LdA steps i (inner) then k, in blocks of max_block_len = 64 / DIM tiles; transpose swaps the column iterator
    a_blocks = min(I if ta else K, 4)
    assert counts["LOAD_CMD"] == (rtl_loads(I, a_blocks, K, 1) if ta else rtl_loads(I, 1, K, a_blocks))
    b_blocks = min(K if tb else J, 4)  # LdB steps j (inner) then k
    assert counts["LOAD2_CMD"] == (rtl_loads(J, 1, K, b_blocks) if tb else rtl_loads(J, b_blocks, K, 1))
    # LdD: 8-byte accumulator entries make max_block_len_acc 64 / (DIM * 8) = 0, at least 1
    assert counts["LOAD3_CMD"] == rtl_loads(I, 1, J, min(J, 4 if low_d else 1))
    ex = rtl_execute(I, J, K, managed)
    for name in ("CONFIG_SCALE_MEM", "PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD"):
        assert counts[name] == ex.count(name)
    assert counts["MX_LOAD_SCALES"] == 2 * managed and counts["MX_LOAD_LUT"] == 0
    # an A-resident loop (A = 0) reuses the A-scale slice its slot still holds unless a non-loop command came in between
    resident = _launch(mx, "LOOP_WS", {**config, "LOOP_WS_CONFIG_ADDRS_AB.a": 0}, flags, live())[2]
    assert resident["MX_LOAD_SCALES"] is None if managed else resident["MX_LOAD_SCALES"] == 0


@pytest.mark.parametrize("I, J, pad_i", [(1, 1, 0), (4, 3, 0), (3, 5, 7), (5, 2, 12), (2, 4, 0)])
@pytest.mark.parametrize("mode", MODES[:4])
@pytest.mark.parametrize("reuse_tiled, out", [(0, 3), (1, 3), (1, 1), (0, 0)])
def test_loop_ws_spad_stores_unroll_into_the_commands_their_unit_issues(mx, I, J, pad_i, mode, reuse_tiled, out):
    fmt_a, fmt_w, alt, uselut, xor = mode
    qa, qw = code(fmt_a, alt, uselut) != 0, code(fmt_w, (alt + xor) % 2, uselut) != 0
    flags = {**FLAGS, "spad_only": 1, "reuse_tiled": reuse_tiled}
    _, _, counts = _launch(mx, "LOOP_WS", _config(I, J, 1, pad_i), flags, live(*mode, out=out))
    byte_codes = out == 1  # direct FP6 output: 8-bit codes (Controller.scala:1228-1229)
    assert counts["STORE_SPAD_CMD"] == rtl_stc_spad(I, J, pad_i, qa, qw, reuse_tiled and byte_codes)
    # E4M3 codes are 8-bit only while no codebook is in use, which no command shows; a quad activation never splits
    e4m3 = _launch(mx, "LOOP_WS", _config(I, J, 1, pad_i), {**flags, "reuse_tiled": 1}, live(*mode, out=0))[2]
    assert e4m3["STORE_SPAD_CMD"] == (rtl_stc_spad(I, J, pad_i, qa, qw, False) if qa else None)


def rtl_scale_loads(I, J, K, a_scale, b_scale, a_stride, b_stride, na, nw):
    """LdS's two MX_LOAD_SCALES (LoopMatmul.scala:1924-1933), read as the scale loader does (Controller.scala:456-474)."""
    spans = []
    for addr, stride, tiles, quad, is_b in ((a_scale, a_stride, I, na, 0), (b_scale, b_stride, J, nw, 1)):
        rs1 = ((stride & 0xFFFFFF) << 40) | (addr & (1 << 40) - 1)
        rs2 = (1 << 54) | (((K // 2) & 0xFF) << 46) | (is_b << 32) | (((tiles << quad) * DIM) & 0xFFFFFFFF)
        base, pitch, length, rows = rs1 & (1 << 40) - 1, rs1 >> 40, rs2 & 0xFFFFFFF8, max(rs2 >> 46 & 0xFF, 1)
        step = pitch or length
        spans += [(base + r * step, base + r * step + length) for r in range(rows) if length]
    return spans


def rtl_lut_loads(I, J, K, a_lut, b_lut, na, nw, fmt_a, fmt_w, g, per_k_block):
    """LdL's MX_LOAD_LUTs (LoopMatmul.scala:1952-1972), read as the codebook loader does (Controller.scala:688-750)."""
    spans = []
    if a_lut:
        books, bits = ((I * DIM) << na) >> g, 6 if fmt_a == 1 else 8
        spans.append((a_lut, a_lut + 8 * -(-books * 2 * bits // 8)))
    if b_lut:
        books = max(((J * DIM) << nw) >> g, 1) * (K // 2 if per_k_block else 1)
        bits = 6 if fmt_w == 1 else 8
        spans.append((b_lut, b_lut + 8 * -(-books * 2 * bits // 8)))
    return [s for s in spans if s[1] > s[0]]


def test_direct_table_read_includes_zero_and_rounds_once(mx):
    load = mx[2]["MX_LOAD_LUT"]
    fields = {**mx[3], "books": 3, "entry_bits": 6, "half_mode": 0, "gated": 0}
    for base in (0, (1 << 32) - 40):
        assert load.evaluate({**fields, "dram": base}, MASK)["ranges"] == [[base, base + 40]]
    for base in (4, (1 << 32) - 32):
        assert "unbounded" in load.evaluate({**fields, "dram": base}, MASK)


@pytest.mark.parametrize("I, J, K", [(2, 2, 2), (4, 1, 8), (3, 5, 1), (1, 8, 6)])
@pytest.mark.parametrize("mode", [MODES[0], MODES[1], MODES[2], MODES[5]])
@pytest.mark.parametrize("scale_strides, g, per_k_block", [((0, 0), 4, 0), ((104, 264), 5, 1), ((24, 0), 6, 0)])
def test_loop_ws_reads_the_scale_and_codebook_slices_its_loaders_fetch(mx, I, J, K, mode, scale_strides, g, per_k_block):
    fmt_a, fmt_w, alt, uselut, xor = mode
    a_lut, b_lut = 0x70000, 0x78000
    config = _config(I, J, K, **{"ADDRS_AB.a": 0x10000, "SCALES.a": 0x20000, "SCALES.b": 0x30000,
                                  "SCALE_STRIDES.a_stride": scale_strides[0], "SCALE_STRIDES.b_stride": scale_strides[1],
                                  "LUTS.a": a_lut, "LUTS.b": b_lut})
    flags = {**FLAGS, "skip_stages": 0b10110, "lut_per_k_block": per_k_block}  # A loads only
    _, read, counts = _launch(mx, "LOOP_WS", config, flags, live(*mode, scale=(0, 1, 1, g)))
    # loop-managed codebooks make both operands narrow; the codebook width follows the tag's format bits
    expected = rtl_scale_loads(I, J, K, 0x20000, 0x30000, *scale_strides, True, True)
    expected += rtl_lut_loads(I, J, K, a_lut, b_lut, True, True, code(fmt_a, alt, uselut) >> 1 & 3,
                              code(fmt_w, (alt + xor) % 2, uselut) >> 1 & 3, g, per_k_block)
    assert counts["MX_LOAD_LUT"] == 2 and counts["MX_LOAD_SCALES"] == 2
    assert {r["name"] for r in read["regions"]} >= {"A last row tile", "A scales", "B scales"}
    assert _union([lo, hi] for lo, hi in read["ranges"] if lo >= 0x20000) == _union(expected)


@pytest.mark.parametrize(("address", "pitch_a", "pitch_b", "k", "failed"), [
    (0x20004, 0, 0, 2, "A scales"),
    (0x20000, 100, 260, 8, "A scales"),
    (0x20000, 104, 260, 8, "B scales"),
    (0x20000, 0, 0, 512, "LOOP_WS_CONFIG_BOUNDS.k // 2 < 256"),
])
def test_loop_scale_dma_rejects_misaligned_and_overflowing_requests(mx, address, pitch_a, pitch_b, k, failed):
    # Controller.scala:461-462 and LoopMatmul.scala:1933 assert on issue.
    cfg = _config(2, 2, k, **{"ADDRS_AB.a": 0x10000, "SCALES.a": address, "SCALES.b": 0x30000,
                              "SCALE_STRIDES.a_stride": pitch_a, "SCALE_STRIDES.b_stride": pitch_b})
    # Skip execution to isolate the eight-bit DMA row limit from the nine-bit execution bounds.
    flags = {**FLAGS, "skip_stages": 0b11110}
    _, read, _ = _launch(mx, "LOOP_WS", cfg, flags, live())
    assert failed in read["unbounded"] and "does not hold" in read["unbounded"]
    # The same bad pitch is irrelevant when the loader does not issue.
    cfg["LOOP_WS_CONFIG_SCALES.a"] = 0
    _, inactive, _ = _launch(mx, "LOOP_WS", cfg, flags, live())
    assert "unbounded" not in inactive


def test_loop_ws_reads_a_b_and_d_tiles_with_the_live_load_strides(mx):
    config = _config(2, 1, 2, 4, 8, 0, **{"ADDRS_AB.a": 0x10000, "ADDRS_AB.b": 0x20000, "ADDRS_DC.d": 0x30000,
                                           "STRIDES_AB.a_stride": 2, "STRIDES_AB.b_stride": 8,
                                           "STRIDES_DC.d_stride": 1})
    state = {**live(), "CONFIG_CMD.load.stream0.byte_stride": 32, "CONFIG_CMD.load.stream1.byte_stride": 8,
             "CONFIG_CMD.load.stream2.byte_stride": 256}
    _, read, _ = _launch(mx, "LOOP_WS", config, {**FLAGS, "skip_stages": 16}, state)
    by_name = {r["name"]: r for r in read["regions"]}
    # A: 16 + 12 rows of 32 bytes; B: 2 tiles of 16 whole rows of 8 bytes; D: 16 + 12 rows of 8 eight-byte entries
    assert by_name["A"]["bytes"] + by_name["A last row tile"]["bytes"] == 28 * 32
    assert by_name["B"]["bytes"] == 32 * 8 and by_name["B"]["rows"] == 16
    assert by_name["D"]["row_bytes"] == 8 * 8 and by_name["D last row tile"]["rows"] == 12
    assert "unbounded" in _launch(mx, "LOOP_WS", config, FLAGS, {**state, "CONFIG_CMD.load.stream2.shrunk": 1})[1]


def test_a_retired_loop_slot_forgets_its_scale_codebook_and_mixed_k_configuration(mx):
    loops = mx[0]
    resets = dict(loops["LOOP_WS"].resets)
    # LoopMatmulState.reset (LoopMatmul.scala:1300-1339) clears these; bounds, addresses and strides persist
    assert {k for k, v in resets.items() if v == 0} == set(resets)
    assert {"LOOP_WS_CONFIG_SCALES.a", "LOOP_WS_CONFIG_SCALES.b", "LOOP_WS_CONFIG_LUTS.a", "LOOP_WS_CONFIG_LUTS.b",
            "LOOP_WS_CONFIG_KMIX", "LOOP_WS_CONFIG_KMIX_A", "LOOP_WS_CONFIG_KMASK.low64",
            "LOOP_WS_CONFIG_KMASK.high64"} <= set(resets)
    assert not {k for k in resets if k.startswith(("LOOP_WS_CONFIG_BOUNDS", "LOOP_WS_CONFIG_SCALE_STRIDES",
                                                   "LOOP_WS_CONFIG_ADDRS", "LOOP_WS_CONFIG_STRIDES"))}
    assert "LOOP_WS_CONFIG_KMIX.b" not in resets  # b_alt_addr is not reset
    assert dict(loops["LOOP_WS"].overwrites).keys() == {"CONFIG_SCALE_MEM", "CONFIG_CMD.norm"}


# ---- LoopConv -----------------------------------------------------------------------------------

def rtl_conv_st(c):
    """LoopConvSt's MVOUTs without pooling or transposes (forced off in this build), LoopConv.scala:891-894."""
    out = []
    if c["output"] == 0:
        return out
    for b, orow, ocol, och in itertools.product(range(c["batches"]), range(c["orows"]),
                                                range(0, c["ocols"], DIM), range(0, c["pochs"], DIM)):
        rows, cols = min(DIM, c["ocols"] - ocol), min(DIM, c["pochs"] - och)
        off = (b * c["out_rows"] * c["out_cols"] + orow * c["out_cols"] + ocol) * c["out_stride"] + och
        out.append((c["output"] + (off & 0xFFFFFFFF), rows, cols))
    return out


CONV = {"batch_size": 2, "out_channels": 20, "out_rows": 5, "out_cols": 7, "batches": 2, "orows": 5, "ocols": 7,
        "pochs": 20, "out_stride": 24, "output": 0x40000}
CONFIG_OF = {"batch_size": "1.batch", "out_channels": "1.output_channels", "out_rows": "1.output_rows",
             "out_cols": "1.output_columns", "batches": "2.batches", "pochs": "2.channels", "orows": "4.output_rows",
             "ocols": "4.output_cols", "out_stride": "4.output_stride", "output": "5.output"}
CONV_FLAGS = {"no_bias": 0, "rotate_weights": 0, "transpose_output": 0, "transpose_weights_1203": 0,
              "transpose_weights_0132": 0, "transpose_input": 0, "depthwise": 0, "pixels_per_row": 0, "b_half": 0,
              "a_half": 0, "no_pool": 1, "downsample": 0, "input_dilated": 0, "activation": 0}


def _conv(mx, c, state, **flags):
    config = {f"LOOP_CONV_WS_CONFIG_{CONFIG_OF[k]}": v for k, v in c.items() if k in CONFIG_OF}
    config |= {"LOOP_CONV_WS_CONFIG_6.input": 0, "LOOP_CONV_WS_CONFIG_5.weights": 0, "LOOP_CONV_WS_CONFIG_6.bias": 0,
               "LOOP_CONV_WS_CONFIG_3.kernel_rows": 1, "LOOP_CONV_WS_CONFIG_3.kernel_cols": 1,
               "LOOP_CONV_WS_CONFIG_3.kernel_channels": 1}
    return _launch(mx, "LOOP_CONV_WS", config, {**CONV_FLAGS, **flags}, state)


@pytest.mark.parametrize("change", [{}, {"ocols": 16}, {"ocols": 35, "out_cols": 40}, {"pochs": 33, "out_channels": 40},
                                    {"pochs": 16, "ocols": 1}, {"output": 0}])
@pytest.mark.parametrize("mode", MODES[:4])
def test_loop_conv_ws_writes_exactly_the_beats_its_store_unit_moves_out(mx, change, mode):
    c = {**CONV, **change}
    fmt_a, fmt_w, alt, uselut, xor = mode
    qa, qw = code(fmt_a, alt, uselut) != 0, code(fmt_w, (alt + xor) % 2, uselut) != 0
    for stride in (c["out_stride"], 9, 200):
        written, _, counts = _conv(mx, c, live(*mode, stride=stride))
        mvouts = rtl_conv_st(c)
        expected = [s for a, rows, cols in mvouts for s in rtl_store(a, rows, cols, True, stride, qa, qw,
                                                                    not qw and not qa)]
        assert written["ranges"] == _union(expected)
        assert counts["STORE_CMD"] == len(mvouts)
    # pooling and the training transposes are forced off in this build (LoopConv.scala:1299-1367)
    forced, _, _ = _conv(mx, c, live(*mode), no_pool=0, transpose_output=1, input_dilated=1)
    assert forced["ranges"] == _conv(mx, c, live(*mode))[0]["ranges"]


def test_convolution_product_needs_distinct_accumulator_rows(mx):
    loops, _, _, constants = mx
    guard = loops["LOOP_CONV_WS"].product_when
    for rows, cols, channels, supported in [(1, 2, 16, True), (2, 2, 16, False), (2, 18, 16, False),
                                            (8, 16, 32, True), (9, 16, 32, False)]:
        layout = {"DIM": DIM, "batches": 1, "orows": rows, "ocols": cols, "pochs": channels}
        assert guard(constants | layout) == supported


def rtl_conv_counts(c):
    """Commands of LoopConvLdBias, LoopConvLdWeight and LoopConvExecute in this build (no transposes)."""
    ochs, kchs, mppr = c["pochs"], c["kchs"], max(c["pixels_per_row"], 1)
    bias = sum(1 for _ in itertools.product(range(c["batches"]), range(c["orows"]), range(0, c["ocols"], DIM),
                                            range(0, ochs, min(ochs, 1 * DIM))))
    weights = len(range(0, ochs, min(ochs, 4 * DIM))) * c["krows"] * c["kcols"] * len(range(0, kchs, DIM))
    flips = len(range(0, ochs, DIM)) * c["krows"] * len(range(0, c["kcols"], mppr)) * len(range(0, kchs, DIM))
    return bias, weights, flips, flips * c["batches"] * c["orows"] * len(range(0, c["ocols"], DIM))


@pytest.mark.parametrize("c", [
    {"pochs": 20, "kchs": 3, "krows": 3, "kcols": 3, "batches": 2, "orows": 5, "ocols": 7, "pixels_per_row": 0},
    {"pochs": 70, "kchs": 90, "krows": 1, "kcols": 7, "batches": 17, "orows": 2, "ocols": 33, "pixels_per_row": 3}])
def test_loop_conv_ws_unrolls_into_the_commands_its_units_issue(mx, c):
    config = {"LOOP_CONV_WS_CONFIG_2.channels": c["pochs"], "LOOP_CONV_WS_CONFIG_3.kernel_channels": c["kchs"],
              "LOOP_CONV_WS_CONFIG_3.kernel_rows": c["krows"], "LOOP_CONV_WS_CONFIG_3.kernel_cols": c["kcols"],
              "LOOP_CONV_WS_CONFIG_2.batches": c["batches"], "LOOP_CONV_WS_CONFIG_4.output_rows": c["orows"],
              "LOOP_CONV_WS_CONFIG_4.output_cols": c["ocols"], "LOOP_CONV_WS_CONFIG_5.weights": 1,
              "LOOP_CONV_WS_CONFIG_6.bias": 1, "LOOP_CONV_WS_CONFIG_6.input": 1, "LOOP_CONV_WS_CONFIG_5.output": 0}
    _, _, counts = _launch(mx, "LOOP_CONV_WS", config, {**CONV_FLAGS, "pixels_per_row": c["pixels_per_row"]}, live())
    bias, weights, flips, matmuls = rtl_conv_counts(c)
    assert (counts["LOAD3_CMD"], counts["LOAD2_CMD"]) == (bias, weights)
    assert (counts["COMPUTE_AND_FLIP_CMD"], counts["PRELOAD_CMD"], counts["COMPUTE_AND_STAY_CMD"]) == \
        (flips, matmuls, matmuls - flips)
    assert counts["CONFIG_CMD"] == 3


# ---- local addresses ----------------------------------------------------------------------------

def storage(instances, depth, width, slices=1):
    return {"instances": instances, "banks": 1, "slices": slices, "depth": depth, "width": width}


def test_local_rows_decode_the_way_localaddr_lays_them_out():
    """Every local-address register is a LocalAddr (LocalAddr.scala:21-31): 14 row bits (4 x 4096 scratchpad rows,
    2 x 256 accumulator rows: ConfigsMx.scala:145, GemminiConfigs.scala:145-151), the garbage bit, then norm_cmd,
    read_full, accumulate and is_acc from bit 26 up. Rows and columns sit at 48 and 32 as the decoders slice them
    (ExecuteController.scala:305-334, ReservationStation.scala:286-348, GemminiISA.scala:90-124)."""
    from merlin.tools.cca.effects import EffectError, local_addresses
    from merlin.tools.circt.facts import Fact, FactSet

    design = load_design(MX / "spec")
    doc = binding_document(MX / "spec")["local_addresses"]
    facts = FactSet("gemmini-mx", "Gemmini", {}, [
        Fact("storage.ScratchpadBank.mem", "storage", "", storage(4, 4096, 128)),
        Fact("storage.AsymmetricTwoPortSyncMem.banks", "storage", "", storage(2, 256, 1024, slices=2))])
    local = local_addresses(doc, design, facts)
    # the spec leaves the accumulator's partition undeclared; the RTL's two 256-row arrays of 2 slices give it
    assert [(m.name, m.rows, m.banks, m.bank_rows) for m in local.memories] == [
        ("scratchpad", 16384, 4, 4096), ("accumulator", 512, 2, 256)]
    layouts = {i["id"]: _spec_layout(i, "host_gpr") for i in design.isa["instructions"]}

    def fields(name, **registers):
        return {f["name"]: (registers[f["from"]] >> f["bits"][0]) & ((1 << f["bits"][1]) - 1)
                for f in layouts[name].fields if f["from"] in registers}

    def operand(address, cols=16, rows=16):  # gemmini.h: rows << 48 | cols << 32 | local address
        return rows << 48 | cols << 32 | address

    acc, accumulate, garbage = 1 << 31, 1 << 30, 0xFFFFFFFF
    preload = fields("PRELOAD", rs1=operand(garbage), rs2=operand(acc | accumulate | 300, rows=12))
    assert (preload["destination_accumulate"], preload["destination_rows"]) == (1, 12)
    compute = fields("COMPUTE_PRELOADED", rs1=operand(4100), rs2=operand(garbage))
    assert local.decode({**preload, **compute}) == ({
        "preload_row": {"garbage": True}, "destination_row": {"memory": "accumulator", "bank": 1, "row": 44},
        "a_row": {"memory": "scratchpad", "bank": 1, "row": 4}, "b_row": {"garbage": True}}, [])
    assert local.decode(fields("COMPUTE_ACCUMULATE", rs1=operand(16383), rs2=operand(acc | 511)))[0] == {
        "a_row": {"memory": "scratchpad", "bank": 3, "row": 4095},
        "b_row": {"memory": "accumulator", "bank": 1, "row": 255}}
    # moves: a destination row of MVIN and STORE_SPAD, a source row of MVOUT and STORE_SPAD; past a memory's end
    mvin = fields("MVIN", rs1=0x8000_0000, rs2=operand(acc | 64, cols=64, rows=32))
    assert (mvin["destination_columns"], mvin["destination_rows"]) == (64, 32)
    mvout = fields("MVOUT", rs1=0x8000_0000, rs2=operand(acc | 600) | 5 << 54 | 1 << 57)
    assert (mvout["mx_chunk_id"], mvout["reuse_tiled"], mvout["source_rows"]) == (5, 1, 16)
    decoded, outside = local.decode(mvout)
    assert decoded["source_row"]["outside"] and [(f, m.name) for f, m in outside] == [("source_row", "accumulator")]
    spad = fields("STORE_SPAD", rs1=8 << 32 | 12300, rs2=operand(acc | 32))
    assert local.decode(spad)[0] == {"destination_row": {"memory": "scratchpad", "bank": 3, "row": 12},
                                     "source_row": {"memory": "accumulator", "bank": 0, "row": 32}}
    # an RTL word narrower than the spec's row is not one row
    facts.facts[1] = Fact("storage.AsymmetricTwoPortSyncMem.banks", "storage", "", storage(2, 512, 512))
    with raises(EffectError, contains="rows per bank 256 (spec) vs 512 (RTL); row bits 1024 (spec) vs 512"):
        local_addresses(doc, design, facts)


@pytest.mark.parametrize(("dim", "fold"), [(4, 4), (8, 2), (16, 1), (32, 1)])
@pytest.mark.parametrize("paired", [False, True])
def test_store_column_step_from_accumulator_geometry(mx, dim, fold, paired):
    # Sweep the symbolic sequencer. The host byte oracle above remains specific to DIM16.
    state = live(*(MODES[0] if paired else MODES[3]))
    state["sw.mesh_dim"] = dim
    for col in range(1, 17):
        cfg = _config(3, col, 2, **{"ADDRS_DC.c": 0x10000})
        write, _, counts = _launch(mx, "LOOP_WS", cfg, FLAGS, state)
        rows, cols = ((2, (col + 1) // 2) if paired else (3, col))
        if fold > 1:
            assert "unbounded" in write
        local = _launch(mx, "LOOP_WS", cfg, {**FLAGS, "spad_only": 1}, state)[2]
        if cols % fold:
            # LoopMatmul.scala:812-815,1148-1150. Both store engines assert before checking C.
            cfg["LOOP_WS_CONFIG_ADDRS_DC.c"] = 0
            null = _launch(mx, "LOOP_WS", cfg, FLAGS, state)[2]
            assert all(n is None for launch in (counts, local, null) for n in launch.values())
            skipped = _launch(mx, "LOOP_WS", cfg, {**FLAGS, "skip_stages": 1 << 4}, state)[2]
            assert skipped["STORE_CMD"] == skipped["STORE_SPAD_CMD"] == 0
            continue
        expected = sum(rows for _ in range(0, cols, fold))
        assert counts["STORE_CMD"] == expected
        assert counts["STORE_SPAD_CMD"] == 0
        assert local["STORE_SPAD_CMD"] == expected
        assert local["STORE_CMD"] == 0


def test_managed_setup_must_fit_destination_fields(mx):
    for axis in range(3):
        shape = [2, 2, 2]
        shape[axis] = 512
        cfg = _config(*shape, **{"SCALES.a": 0x1000, "SCALES.b": 0x2000})
        counts = _launch(mx, "LOOP_WS", cfg, FLAGS, live())[2]
        assert counts["CONFIG_SCALE_MEM"] is None
        cfg["LOOP_WS_CONFIG_SCALES.a"] = 0
        assert _launch(mx, "LOOP_WS", cfg, FLAGS, live())[2]["CONFIG_SCALE_MEM"] == 0


def test_codebook_half_checks_actual_packed_bytes(mx):
    # LoopMatmul.scala:2021 checks both LUT addresses against the activation scale address.
    for port in ("LUTS.a", "LUTS.b"):
        cfg = _config(1, 1, 2, **{port: 0x70000, "SCALES.b": 0x80000})
        written, read, counts = _launch(mx, "LOOP_WS", cfg, FLAGS, live())
        assert counts["MX_LOAD_LUT"] is None
        assert "unbounded" in read and "unbounded" in written
    # At six bits per entry, 32 tables fit exactly. The next table exceeds the physical half.
    for tiles in (32, 33):
        cfg = _config(tiles, 1, 2, **{"ADDRS_AB.a": 0x10000, "LUTS.a": 0x70000,
                                      "SCALES.a": 0x80000, "SCALES.b": 0x90000})
        _, read, _ = _launch(mx, "LOOP_WS", cfg, FLAGS, live(*MODES[5], scale=(0, 1, 1, 5)))
        if tiles == 32:
            assert [0x70000, 0x70000 + 384] in read["ranges"]
        else:
            assert "activation codebooks" in read["unbounded"]
