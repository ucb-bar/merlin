"""Gemmini's LOOP_WS and LOOP_CONV_WS footprints and unroll counts against the RTL's unrolling FSMs.

The reference below transliterates the iterators of LoopMatmul.scala and LoopConv.scala (gemmini
8c3f9923) for the 16x16 int8 configuration: ``floorAdd`` steps, tile sizes, the 32-bit DRAM offset
cast, and each primitive command a loop issues. A primitive MVOUT writes ``rows`` rows of ``cols``
elements, one store stride apart; a pooled one writes each output pixel ``pool_out_dim`` columns
per row (StoreController.scala). The declared footprints and counts must give the same bytes and
the same number of commands.
"""

import itertools
import json
from pathlib import Path

import pytest

from merlin.contracts.io import load_design
from merlin.tools.cca.effects import constants, footprints
from merlin.tools.cca.lifting import _bank_names, _hardware_loops, _loop_env, _spec_layout

GEMMINI = Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini"
RTL_NAMES = {0: "CONFIG_CMD", 1: "LOAD2_CMD", 2: "LOAD_CMD", 3: "STORE_CMD", 4: "COMPUTE_AND_FLIP_CMD",
             5: "COMPUTE_AND_STAY_CMD", 6: "PRELOAD_CMD", 7: "FLUSH_CMD", 14: "LOAD3_CMD", 22: "CLKGATE_EN",
             23: "STORE_SPAD_CMD", 126: "COUNTER_OP"}  # GemminiISA.scala; the rest share the spec's names
DIM, MASK = 16, (1 << 64) - 1


@pytest.fixture(scope="module")
def gemmini():
    doc = json.loads((GEMMINI / "cca.json").read_text())
    design = load_design(GEMMINI / "spec")
    layouts = {RTL_NAMES.get(i["match"] >> 25, i["id"]): _spec_layout(i, "host_gpr") for i in design.isa["instructions"]}
    names = set(layouts)
    banked = _bank_names(doc["config_banks"], layouts)
    common = {f"{n}.{f['name']}" for n, lay in layouts.items() for f in lay.fields} | set(constants(design)) | banked
    loops = _hardware_loops(doc["hardware_loops"], layouts, names, common)
    values = {n: {k for k, _ in hl.values} for n, hl in loops.items()}
    return (loops, footprints(doc["memory_writes"], layouts, names, design, banked, values),
            footprints(doc["memory_reads"], layouts, names, design, banked, values), constants(design))


def _launch(gemmini, name, config: dict, fields: dict, live: dict):
    loops, writes, reads, consts = gemmini
    bank = {"values": config, "relative": set(), "pcs": {}}
    env, _ = _loop_env(loops[name], bank, {**consts, **live, **fields}, set())
    counts = {k: e(env) for k, e in loops[name].unrolls_to}
    return writes[name].evaluate(env, MASK), reads[name].evaluate(env, MASK), counts


def _floor_add(u, n, max_plus_one, en=True):
    """Util.floorAdd over 16-bit iterators."""
    return u if not en else 0 if u + n > (max_plus_one - 1) & 0xFFFF else u + n


def _union(rows) -> list:
    out = []
    for lo, hi in sorted(rows):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def _mvout_bytes(mvouts, stride):
    return _union((a + r * stride, a + r * stride + cols * eb) for a, rows, cols, eb in mvouts for r in range(rows))


# ---- LoopMatmul ---------------------------------------------------------------------------------

def rtl_loop_ws(I, J, K, pad_i, pad_j, pad_k, C, c_stride, full_c, act, *, mbl=4, mbl_acc=1):
    """Commands LoopMatmulStC issues (STORE_CMD as address, rows, cols, element bytes; CONFIG_CMD)."""
    pi, pj = pad_i & 0xF, pad_j & 0xF  # LoopMatmulStCReq pads are log2Up(block_size) bits
    max_blocks = 1 if full_c else min(J, mbl)
    eb = 4 if full_c else 1
    out, i, j, ln_row, ln_cmd, ln_stat = [], 0, 0, 0, 0, 0
    if C == 0:
        return out
    layernorm, configure = act in (2, 4), act in (2, 4)
    while True:
        blocks = max_blocks if j + max_blocks <= J else J - j
        cols = blocks * DIM - (pj if j + blocks >= J else 0)
        rows = DIM - (pi if i == I - 1 else 0)
        if not layernorm:
            out.append(("STORE_CMD", C + (((i * c_stride + j) * DIM * eb) & 0xFFFFFFFF), rows, cols, eb))
            ni = _floor_add(i, 1, I)
            nj = _floor_add(j, max_blocks, J, ni == 0)
            i, j = ni, nj
            if ni == 0 and nj == 0:
                return out
            continue
        if configure:
            out.append(("CONFIG_CMD",))
            configure = False
            continue
        stat_ids = min(2, rows - ln_row)
        r = ln_row + ln_stat
        out.append(("STORE_CMD", C + ((((i * c_stride + j) * DIM + r * c_stride) * 1) & 0xFFFFFFFF), 1, cols, eb))
        nj = _floor_add(j, max_blocks, J)
        ns = _floor_add(ln_stat, 1, stat_ids, nj == 0)
        nc = _floor_add(ln_cmd, 1, 3, nj == 0 and ns == 0)
        nr = _floor_add(ln_row, 2, rows, nj == 0 and ns == 0 and nc == 0)
        ni = _floor_add(i, 1, I, nj == 0 and ns == 0 and nc == 0 and nr == 0)
        j, ln_stat, ln_cmd, ln_row, i = nj, ns, nc, nr, ni
        if ni == 0 and nr == 0 and nc == 0 and ns == 0 and nj == 0:
            return out
        configure = nj == 0


def rtl_loads(inner_max, inner_step, outer_max, outer_step):
    """Commands of a LoopMatmul load unit: its inner iterator moves first, then its outer one."""
    n, inner, outer = 0, 0, 0
    while True:
        n += 1
        inner = _floor_add(inner, inner_step, inner_max)
        outer = _floor_add(outer, outer_step, outer_max, inner == 0)
        if inner == 0 and outer == 0:
            return n


SHAPES = [(1, 1, 1, 0, 0, 0), (4, 4, 4, 0, 0, 0), (3, 5, 2, 7, 3, 1), (2, 9, 3, 0, 15, 0), (1, 6, 1, 17, 18, 0)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("full_c, act", [(0, 0), (1, 0), (0, 2), (1, 4), (0, 1)])
def test_loop_ws_writes_exactly_the_c_rows_its_store_unit_moves_out(gemmini, shape, full_c, act):
    I, J, K, pad_i, pad_j, pad_k = shape
    C, base = 0x8000_0000, {"skip_load_a": 0, "skip_load_b": 0, "skip_load_d": 0, "skip_execute": 0,
                            "skip_store": 0, "scratchpad_only": 0, "residual_add": 0, "transpose_a": 0,
                            "transpose_b": 0, "low_d": 0, "activation": act, "full_c": full_c}
    for c_stride, store_stride in [(J * DIM, J * DIM * (4 if full_c else 1)), (J * DIM + 40, 24), (3, 1000)]:
        config = {"LOOP_WS_CONFIG_BOUNDS.max_i": I, "LOOP_WS_CONFIG_BOUNDS.max_j": J, "LOOP_WS_CONFIG_BOUNDS.max_k": K,
                  "LOOP_WS_CONFIG_BOUNDS.pad_i": pad_i, "LOOP_WS_CONFIG_BOUNDS.pad_j": pad_j,
                  "LOOP_WS_CONFIG_BOUNDS.pad_k": pad_k, "LOOP_WS_CONFIG_ADDRS_DC.c_address": C,
                  "LOOP_WS_CONFIG_ADDRS_DC.d_address": 0, "LOOP_WS_CONFIG_STRIDES_DC.c_stride": c_stride,
                  "LOOP_WS_CONFIG_ADDRS_AB.a_address": 0, "LOOP_WS_CONFIG_ADDRS_AB.b_address": 0}
        live = {"CONFIG_CMD.store.host_stride_bytes": store_stride, "CONFIG_CMD.store.pool_stride": 0,
                "CONFIG_CMD.store.pool_size": 0}
        written, _, counts = _launch(gemmini, "LOOP_WS", config, base, live)
        cmds = rtl_loop_ws(I, J, K, pad_i, pad_j, pad_k, C, c_stride, full_c, act)
        mvouts = [c[1:] for c in cmds if c[0] == "STORE_CMD"]
        assert written["ranges"] == _mvout_bytes(mvouts, store_stride)
        assert counts["STORE_CMD"] == len(mvouts)
        assert counts["CONFIG_CMD"] == sum(c[0] == "CONFIG_CMD" for c in cmds)


def test_loop_ws_flags_and_live_configuration_decide_whether_c_is_written(gemmini):
    config = {"LOOP_WS_CONFIG_BOUNDS.max_i": 2, "LOOP_WS_CONFIG_BOUNDS.max_j": 2, "LOOP_WS_CONFIG_BOUNDS.max_k": 2,
              "LOOP_WS_CONFIG_BOUNDS.pad_i": 0, "LOOP_WS_CONFIG_BOUNDS.pad_j": 0, "LOOP_WS_CONFIG_BOUNDS.pad_k": 0,
              "LOOP_WS_CONFIG_ADDRS_DC.c_address": 0x1000, "LOOP_WS_CONFIG_STRIDES_DC.c_stride": 32}
    flags = {k: 0 for k in ("skip_store", "scratchpad_only", "residual_add", "full_c", "activation", "low_d",
                            "skip_load_a", "skip_load_b", "skip_load_d", "skip_execute", "transpose_a", "transpose_b")}
    live = {"CONFIG_CMD.store.host_stride_bytes": 32, "CONFIG_CMD.store.pool_stride": 0, "CONFIG_CMD.store.pool_size": 0}
    written, _, _ = _launch(gemmini, "LOOP_WS", config, flags, live)
    assert written["ranges"] == [[0x1000, 0x1400]]  # 2 x 2 tiles of 16 x 16 bytes, rows 32 apart
    for flag in ("skip_store", "scratchpad_only"):
        written, _, counts = _launch(gemmini, "LOOP_WS", config, {**flags, flag: 1}, live)
        assert written == {"ranges": [], "regions": []} and counts["STORE_CMD"] == 0
    assert _launch(gemmini, "LOOP_WS", config, {**flags, "scratchpad_only": 1}, live)[2]["STORE_SPAD_CMD"] == 4
    assert _launch(gemmini, "LOOP_WS", {**config, "LOOP_WS_CONFIG_ADDRS_DC.c_address": 0}, flags, live)[0]["ranges"] == []
    # residual add with scratchpad_only races the two store units: unbounded
    assert "unbounded" in _launch(gemmini, "LOOP_WS", config, {**flags, "residual_add": 1, "scratchpad_only": 1}, live)[0]
    assert "pool_stride" in _launch(gemmini, "LOOP_WS", config, flags, {**live, "CONFIG_CMD.store.pool_stride": 1})[0]["unbounded"]
    assert "unbounded" in _launch(gemmini, "LOOP_WS", {**config, "LOOP_WS_CONFIG_BOUNDS.max_i": 0}, flags, live)[0]
    missing = {k: v for k, v in config.items() if not k.startswith("LOOP_WS_CONFIG_STRIDES_DC")}
    assert "C_stride" in _launch(gemmini, "LOOP_WS", missing, flags, live)[0]["unbounded"]
    # an offset past 32 bits wraps in the RTL's castDramOffset: not modelled
    wide = {**config, "LOOP_WS_CONFIG_STRIDES_DC.c_stride": 1 << 28}
    assert "1 << 32 does not hold" in _launch(gemmini, "LOOP_WS", wide, flags, live)[0]["unbounded"]


@pytest.mark.parametrize("I, J, K", [(1, 1, 1), (4, 4, 4), (3, 9, 5), (6, 2, 7)])
@pytest.mark.parametrize("ta, tb, low_d", [(0, 0, 0), (1, 0, 1), (0, 1, 0)])
def test_loop_ws_unrolls_into_the_commands_its_units_issue(gemmini, I, J, K, ta, tb, low_d):
    flags = {"transpose_a": ta, "transpose_b": tb, "low_d": low_d, "residual_add": 0, "skip_load_a": 0,
             "skip_load_b": 0, "skip_load_d": 0, "skip_execute": 0, "skip_store": 1, "scratchpad_only": 0,
             "full_c": 0, "activation": 0}
    config = {"LOOP_WS_CONFIG_BOUNDS.max_i": I, "LOOP_WS_CONFIG_BOUNDS.max_j": J, "LOOP_WS_CONFIG_BOUNDS.max_k": K,
              "LOOP_WS_CONFIG_BOUNDS.pad_i": 0, "LOOP_WS_CONFIG_BOUNDS.pad_j": 0, "LOOP_WS_CONFIG_BOUNDS.pad_k": 0,
              "LOOP_WS_CONFIG_ADDRS_AB.a_address": 0x100, "LOOP_WS_CONFIG_ADDRS_AB.b_address": 0x200,
              "LOOP_WS_CONFIG_ADDRS_DC.d_address": 0x300, "LOOP_WS_CONFIG_ADDRS_DC.c_address": 0}
    _, _, counts = _launch(gemmini, "LOOP_WS", config, flags, {})
    # LdA steps i (inner) then k, by blocks along the column iterator; transpose swaps which that is
    a_blocks = min(I if ta else K, 4)
    assert counts["LOAD_CMD"] == (rtl_loads(I, a_blocks, K, 1) if ta else rtl_loads(I, 1, K, a_blocks))
    b_blocks = min(K if tb else J, 4)  # LdB steps j (inner) then k
    assert counts["LOAD2_CMD"] == (rtl_loads(J, 1, K, b_blocks) if tb else rtl_loads(J, b_blocks, K, 1))
    assert counts["LOAD3_CMD"] == rtl_loads(I, 1, J, min(J, 4 if low_d else 1))  # LdD steps i then j
    # LoopMatmulExecute issues a preload and a compute per (i, j, k); compute flips when i == 0
    assert (counts["PRELOAD_CMD"], counts["COMPUTE_AND_FLIP_CMD"], counts["COMPUTE_AND_STAY_CMD"]) == \
        (I * J * K, J * K, (I - 1) * J * K)


def test_loop_ws_reads_a_b_and_d_tiles_with_the_live_load_strides(gemmini):
    flags = {"transpose_a": 0, "transpose_b": 0, "low_d": 0, "residual_add": 0, "skip_load_a": 0, "skip_load_b": 0,
             "skip_load_d": 0, "skip_execute": 0, "skip_store": 1, "scratchpad_only": 0, "full_c": 0, "activation": 0}
    config = {"LOOP_WS_CONFIG_BOUNDS.max_i": 2, "LOOP_WS_CONFIG_BOUNDS.max_j": 1, "LOOP_WS_CONFIG_BOUNDS.max_k": 2,
              "LOOP_WS_CONFIG_BOUNDS.pad_i": 4, "LOOP_WS_CONFIG_BOUNDS.pad_j": 8, "LOOP_WS_CONFIG_BOUNDS.pad_k": 0,
              "LOOP_WS_CONFIG_ADDRS_AB.a_address": 0x10000, "LOOP_WS_CONFIG_ADDRS_AB.b_address": 0x20000,
              "LOOP_WS_CONFIG_ADDRS_DC.d_address": 0x30000, "LOOP_WS_CONFIG_STRIDES_AB.a_stride": 32,
              "LOOP_WS_CONFIG_STRIDES_AB.b_stride": 8, "LOOP_WS_CONFIG_STRIDES_DC.d_stride": 8}
    live = {"CONFIG_CMD.load.state0.host_stride_bytes": 32, "CONFIG_CMD.load.state1.host_stride_bytes": 8,
            "CONFIG_CMD.load.state2.host_stride_bytes": 32, "CONFIG_CMD.load.state2.shrink": 0}
    _, read, _ = _launch(gemmini, "LOOP_WS", config, flags, live)
    by_name = {r["name"]: r for r in read["regions"]}
    # A: 16 + 12 rows of 32 elements; B: 2 tiles of 16 full rows (LdB never pads rows) of 8 elements;
    # D: 16 + 12 rows of 8 accumulator elements
    assert by_name["A"]["bytes"] + by_name["A last row tile"]["bytes"] == 28 * 32
    assert by_name["B"]["bytes"] == 32 * 8 and by_name["B"]["rows"] == 16
    assert by_name["D"]["element_bytes"] == 4 and by_name["D last row tile"]["rows"] == 12
    assert [0x30000, 0x30000 + 27 * 32 + 32] in read["ranges"]
    # a D shrink that disagrees with low_d mixes element widths: not modelled
    assert "unbounded" in _launch(gemmini, "LOOP_WS", config, flags, {**live, "CONFIG_CMD.load.state2.shrink": 1})[1]


# ---- LoopConv -----------------------------------------------------------------------------------

def rtl_conv_st(c, store_stride):
    """LoopConvSt's MVOUTs as written bytes, through StoreController's pooling for pooled ones."""
    out, ochs = [], c["pochs"]
    if c["output"] == 0:
        return [], 0
    if c["no_pool"]:
        n = 0
        for b, orow, ocol, och in itertools.product(range(c["batches"]), range(c["orows"]),
                                                    range(0, c["ocols"], DIM), range(0, ochs, DIM)):
            I, J = min(DIM, c["ocols"] - ocol), min(DIM, ochs - och)
            if c["trans_output_1203"]:
                off = ((orow * c["out_cols"] * c["batch_size"] + ocol * c["batch_size"] + b) * c["out_channels"] + och)
            else:
                off = (b * c["out_rows"] * c["out_cols"] + orow * c["out_cols"] + ocol) * c["out_stride"] + och
            out.append((c["output"] + (off & 0xFFFFFFFF), I, J, 1))
            n += 1
        return _mvout_bytes(out, store_stride), n
    spans, n = [], 0
    pool_out_dim, porows, pocols = c["pool_out_cols"] & 0xFF, c["porows"] & 0xFF, c["pocols"] & 0xFF
    for b, och in itertools.product(range(c["batches"]), range(0, ochs, DIM)):
        base = c["output"] + (b * c["pool_out_cols"] * c["pool_out_rows"]) * c["out_stride"] + och
        J = min(DIM, ochs - och)
        n += 1
        for porow, pocol in itertools.product(range(porows), range(pocols)):
            a = base + (porow * pool_out_dim + pocol) * c["out_stride"]  # StoreController pool_vaddr
            spans.append((a, a + J))
    return _union(spans), n


CONV = {"batch_size": 2, "out_channels": 20, "out_rows": 5, "out_cols": 7, "pool_out_rows": 3, "pool_out_cols": 4,
        "batches": 2, "orows": 5, "ocols": 7, "pochs": 20, "out_stride": 24, "output": 0x40000, "porows": 3,
        "pocols": 4, "trans_output_1203": 0, "no_pool": 1}
CONFIG_OF = {"batch_size": "1.batch", "out_channels": "1.output_channels", "out_rows": "1.output_rows",
             "out_cols": "1.output_columns", "pool_out_rows": "1.pool_output_rows", "pool_out_cols": "2.pool_output_columns",
             "batches": "2.batches", "pochs": "2.channels", "porows": "2.rows", "pocols": "2.columns",
             "orows": "4.output_rows", "ocols": "4.output_columns", "out_stride": "4.output_stride",
             "output": "5.output_address"}


def _conv(gemmini, c, store_stride, **flags):
    config = {f"LOOP_CONV_WS_CONFIG_{CONFIG_OF[k]}": v for k, v in c.items() if k in CONFIG_OF}
    config |= {"LOOP_CONV_WS_CONFIG_2.pool_stride": 2, "LOOP_CONV_WS_CONFIG_2.pool_size": 3,
               "LOOP_CONV_WS_CONFIG_6.input_address": 0, "LOOP_CONV_WS_CONFIG_5.weight_address": 0,
               "LOOP_CONV_WS_CONFIG_6.bias_address": 0}
    fields = {"no_pool": c["no_pool"], "transpose_output_1203": c["trans_output_1203"], "max_pixels_per_row": 0,
              "transpose_input_3120": 0, "transpose_weight_0132": 0, "transpose_weight_1203": 0, "depthwise": 0,
              "input_dilated": 0, "downsample": 0, "no_bias": 0, **flags}
    live = {"CONFIG_CMD.store.host_stride_bytes": store_stride, "CONFIG_CMD.store.pool_stride": 0,
            "CONFIG_CMD.store.pool_size": 0}
    return _launch(gemmini, "LOOP_CONV_WS", config, fields, live)


@pytest.mark.parametrize("change", [{}, {"ocols": 16}, {"ocols": 35, "out_cols": 40}, {"pochs": 33, "out_channels": 40},
                                    {"trans_output_1203": 1}, {"trans_output_1203": 1, "ocols": 20, "out_cols": 20},
                                    {"no_pool": 0}, {"no_pool": 0, "pocols": 260, "pool_out_cols": 300},
                                    {"output": 0}])
def test_loop_conv_ws_writes_exactly_the_pixels_its_store_unit_moves_out(gemmini, change):
    c = {**CONV, **change}
    for store_stride in (c["out_stride"], 9, 200):
        written, _, counts = _conv(gemmini, c, store_stride)
        expected, n = rtl_conv_st(c, store_stride)
        assert written["ranges"] == expected
        assert counts["STORE_CMD"] == n


def rtl_conv_counts(c):
    """Commands of LoopConvLdBias, LoopConvLdWeight and LoopConvExecute without dilation."""
    ochs, kchs, mppr = c["pochs"], c["kchs"], max(c["max_pixels_per_row"], 1)
    bias = sum(1 for _ in itertools.product(range(c["batches"]), range(c["orows"]), range(0, c["ocols"], DIM),
                                            range(0, ochs, min(ochs, 1 * DIM))))
    t = c["transpose_weight_0132"]
    och_it, kch_it = (DIM, min(kchs, 4 * DIM)) if t else (min(ochs, 4 * DIM), DIM)
    weights = len(range(0, ochs, och_it)) * c["krows"] * c["kcols"] * len(range(0, kchs, kch_it))
    flips = len(range(0, ochs, DIM)) * c["krows"] * len(range(0, c["kcols"], mppr)) * len(range(0, kchs, DIM))
    b_it, ocol_it = (DIM, 1) if c["transpose_input_3120"] else (1, DIM)
    return bias, weights, flips, flips * len(range(0, c["batches"], b_it)) * c["orows"] * len(range(0, c["ocols"], ocol_it))


@pytest.mark.parametrize("c", [
    {"pochs": 20, "kchs": 3, "krows": 3, "kcols": 3, "batches": 2, "orows": 5, "ocols": 7, "max_pixels_per_row": 0,
     "transpose_weight_0132": 0, "transpose_input_3120": 0},
    {"pochs": 70, "kchs": 90, "krows": 1, "kcols": 7, "batches": 17, "orows": 2, "ocols": 33, "max_pixels_per_row": 3,
     "transpose_weight_0132": 1, "transpose_input_3120": 1}])
def test_loop_conv_ws_unrolls_into_the_commands_its_units_issue(gemmini, c):
    config = {"LOOP_CONV_WS_CONFIG_2.channels": c["pochs"], "LOOP_CONV_WS_CONFIG_3.kernel_channels": c["kchs"],
              "LOOP_CONV_WS_CONFIG_3.kernel_rows": c["krows"], "LOOP_CONV_WS_CONFIG_3.kernel_columns": c["kcols"],
              "LOOP_CONV_WS_CONFIG_2.batches": c["batches"], "LOOP_CONV_WS_CONFIG_4.output_rows": c["orows"],
              "LOOP_CONV_WS_CONFIG_4.output_columns": c["ocols"], "LOOP_CONV_WS_CONFIG_5.weight_address": 1,
              "LOOP_CONV_WS_CONFIG_6.bias_address": 1, "LOOP_CONV_WS_CONFIG_6.input_address": 1,
              "LOOP_CONV_WS_CONFIG_5.output_address": 0}
    fields = {k: c[k] for k in ("max_pixels_per_row", "transpose_weight_0132", "transpose_input_3120")}
    fields |= {"input_dilated": 0, "no_pool": 1, "depthwise": 0, "transpose_weight_1203": 0, "no_bias": 0}
    _, _, counts = _launch(gemmini, "LOOP_CONV_WS", config, fields, {})
    bias, weights, flips, matmuls = rtl_conv_counts(c)
    assert (counts["LOAD3_CMD"], counts["LOAD2_CMD"]) == (bias, weights)
    assert (counts["COMPUTE_AND_FLIP_CMD"], counts["PRELOAD_CMD"], counts["COMPUTE_AND_STAY_CMD"]) == \
        (flips, matmuls, matmuls - flips)
    assert counts["CONFIG_CMD"] == 3 + c["transpose_input_3120"]
