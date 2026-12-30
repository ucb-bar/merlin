"""Gemmini's MVOUT, LOOP_WS and LOOP_CONV_WS footprints and unroll counts against the RTL's FSMs.

The reference below transliterates, for the 16x16 int8 configuration of gemmini 8c3f9923, the
iterators of LoopMatmul.scala and LoopConv.scala (``floorAdd`` and ``sFloorAdd`` steps, tile
sizes, the 32-bit DRAM offset cast, input dilation's skipped iterations, and each primitive
command a loop issues), the request counters of StoreController.scala (plain, pooled and
one-dimensional MVOUTs, with ``wrappingAdd`` in each register's width) and the rows LoadController.scala
reads for an MVIN. The declared footprints and counts must give the same bytes and the same number
of commands.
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
    from merlin.contracts.isa.controller import controller_binding

    from merlin.contracts.isa.command_binding import binding_document

    from tests.fixtures.cca.gemmini import extend

    # This checks the archived equations against reference RTL iterators.
    # Production command binding is tested separately below.
    doc = extend(binding_document(GEMMINI / "spec"))
    design = load_design(GEMMINI / "spec")
    layouts = {RTL_NAMES.get(i["match"] >> 25, i["id"]): _spec_layout(i, "host_gpr") for i in design.isa["instructions"]}
    doc = controller_binding(doc, design, layouts)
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


# ---- StoreController ----------------------------------------------------------------------------

def _wrap_add(u, n, max_plus_one, max_bits, u_bits, en=True):
    """Util.wrappingAdd (Util.scala:17-31): ``max_plus_one - 1`` wraps in its width, the sum in the register's."""
    if not en:
        return u
    m = (1 << max_bits) - 1
    top = (max_plus_one - 1) & m
    if top == 0:
        return 0
    if n != 0 and u >= (top - n + 1) & m:
        return (n - (top - u) - 1) & ((1 << u_bits) - 1)
    return (u + n) & ((1 << u_bits) - 1)


def rtl_mvout(address, rows, cols, acc, full, st, counters=(0, 0)):
    """``(address, bytes)`` of each memory write one MVOUT makes, and the pooling pixel counters it leaves.

    StoreController.scala: ``rows`` is 5 bits and ``cols`` 7 (MvoutRs2), the pool registers 2 and
    8 bits (GemminiISA.scala:124-135), the row counter 12 bits and the block counter 8 (:54-55).
    A plain MVOUT sends a request per column block of each row, ``stride`` apart (:127); pooling
    (``pool_stride`` set, :73) sends one per window position of each ``porows x pocols`` output
    pixel; one-dimensional mode (``pool_size`` without ``pool_stride``, :74) one per pixel of the
    ``orows x ocols`` grid, its row counter counting to their product (:144, :217). Pooled and
    one-dimensional requests go to ``(porow * pool_out_dim + pocol) * stride`` from the address
    (:136, :167). Counters move on each request (:207-223) and the command ends as :230-309 say.
    A request writes when ``store_en`` (:184-186): StreamWriter writes ``block * 16`` bytes plus
    ``len`` elements (DMA.scala:606), full accumulator elements only from an accumulator row read
    full that is not garbage, as a pooling window position outside the grid is (:131-134,
    Scratchpad.scala:312-317).
    """
    stride = st["stride"]
    pooling = st["pool_stride"] != 0
    one_d = st["pool_size"] != 0 and not pooling
    blocks = (cols // DIM + (cols % DIM != 0)) & 0x7F
    last_block = (blocks - 1) & 0x7F
    m1d = st["orows"] * st["ocols"]
    size_last = (st["pool_size"] - 1) & 3
    rc = bc = wr = wc = 0
    pr, pc = counters
    writes = []

    def fire():
        nonlocal rc, bc, wr, wc, pr, pc
        vaddr = address + ((pr * st["pool_out_dim"] + pc) * stride if pooling or one_d else rc * stride)
        length = ((cols - 1) & 0x7F) % DIM + 1 if bc == last_block else DIM
        garbage = False
        if pooling:
            orow, ocol = pr * st["pool_stride"] + wr - st["upad"], pc * st["pool_stride"] + wc - st["lpad"]
            garbage = orow < 0 or ocol < 0 or orow >= st["orows"] or ocol >= st["ocols"]
        wide = acc and full and not garbage
        if (wr == size_last and wc == size_last) if pooling else bc == last_block:
            writes.append((vaddr, bc * DIM + length * (4 if wide else 1)))
        if not pooling:
            if one_d:
                pc, pr = _wrap_add(pc, 1, st["ocols"], 8, 8), _wrap_add(pr, 1, st["orows"], 8, 8,
                                                                        pc == (st["ocols"] - 1) & 0xFF)
            rc = _wrap_add(rc, 1, m1d, 16, 12) if one_d else _wrap_add(rc, 1, rows, 5, 12, bc == last_block)
            bc = _wrap_add(bc, 1, blocks, 7, 8)
        else:
            window_done = wr == size_last and wc == size_last
            pixel_row_done = pc == (st["pocols"] - 1) & 0xFF and window_done
            wc, wr = _wrap_add(wc, 1, st["pool_size"], 2, 2), _wrap_add(wr, 1, st["pool_size"], 2, 2, wc == size_last)
            pc, pr = (_wrap_add(pc, 1, st["pocols"], 8, 8, window_done),
                      _wrap_add(pr, 1, st["porows"], 8, 8, pixel_row_done))

    fire()  # waiting_for_command sends the first request
    for _ in range(1 << 20):
        if pooling:
            idle = pr == 0 and pc == 0 and wr == 0 and wc == 0
            last = idle or (pr == (st["porows"] - 1) & 0xFF and pc == (st["pocols"] - 1) & 0xFF
                            and wr == size_last and wc == size_last)
            if not idle:
                fire()
            if last:
                return writes, (pr, pc)
        else:
            only = bc == 0 and rc == 0
            last = bc == last_block and (rc == (m1d - 1) & 0xFFFF if one_d else rc == (rows - 1) & 0x1F)
            if not only:
                fire()
            if last or only:
                return writes, (pr, pc)
    raise AssertionError("the MVOUT did not end")


PLAIN = {"stride": 40, "pool_stride": 0, "pool_size": 0, "pool_out_dim": 0, "porows": 0, "pocols": 0, "orows": 0,
         "ocols": 0, "upad": 0, "lpad": 0}
STORE_CONFIG = {"stride": "host_stride_bytes", "pool_stride": "pool_stride", "pool_size": "pool_size",
                "pool_out_dim": "pool_out_dim", "porows": "pool_out_rows", "pocols": "pool_out_columns",
                "orows": "out_rows", "ocols": "out_columns", "upad": "upper_padding", "lpad": "left_padding"}
ONE_D = {**PLAIN, "pool_size": 1, "orows": 3, "ocols": 5, "pool_out_dim": 7}
POOLED = {**PLAIN, "pool_stride": 2, "pool_size": 3, "pool_out_dim": 9, "porows": 4, "pocols": 3, "orows": 7,
          "ocols": 6, "upad": 1, "lpad": 1}


@pytest.mark.parametrize("st, rows, cols, acc, full", [
    (PLAIN, 16, 16, 1, 0), (PLAIN, 5, 40, 0, 0), (PLAIN, 0, 3, 1, 0), (PLAIN, 7, 20, 1, 1), (PLAIN, 3, 0, 1, 0),
    (ONE_D, 16, 16, 1, 0), (ONE_D, 0, 9, 1, 1), ({**ONE_D, "orows": 0}, 1, 16, 1, 0),
    ({**ONE_D, "orows": 100, "ocols": 100}, 1, 16, 1, 0), (ONE_D, 1, 17, 1, 0), ({**ONE_D, "pool_size": 3}, 1, 4, 0, 0),
    (POOLED, 16, 16, 1, 0), (POOLED, 16, 12, 1, 1), (POOLED, 16, 0, 1, 0), (POOLED, 16, 40, 1, 0),
    ({**POOLED, "porows": 0, "pocols": 2}, 16, 8, 1, 0), ({**POOLED, "pool_size": 0, "upad": 3}, 16, 8, 1, 1),
    ({**POOLED, "pool_stride": 1, "pool_size": 2, "orows": 3, "ocols": 0}, 16, 8, 1, 1)])
def test_mvout_writes_exactly_the_bytes_its_store_controller_writes(gemmini, st, rows, cols, acc, full):
    """Unbounded only for an MVOUT of no columns (its blocks wrap), and a one-dimensional one wider
    than a block (the RTL asserts it is not, :226) or past the 12-bit row counter."""
    _, writes, _, consts = gemmini
    env = {**consts, "host_address": 0x9000, "source_rows": rows, "source_columns": cols,
           "source_is_accumulator": acc, "source_read_full": full,
           "source_norm_command": 0, "CONFIG_CMD.store.activation": 0,
           **{f"CONFIG_CMD.store.{STORE_CONFIG[k]}": v for k, v in st.items()}}
    written = writes["STORE_CMD"].evaluate(env, MASK)
    rtl, counters = rtl_mvout(0x9000, rows, cols, acc, full, st)
    one_d = st["pool_size"] and not st["pool_stride"]
    if not st["pool_stride"] and cols == 0 or one_d and (cols > DIM or not 0 < st["orows"] * st["ocols"] <= 1 << 12):
        assert "unbounded" in written
        return
    assert written["ranges"] == _union((a, a + n) for a, n in rtl)
    assert counters == (0, 0)  # the next pooled or one-dimensional MVOUT starts from its first pixel


def test_a_one_dimensional_mvout_past_the_row_counter_stops_at_4096_pixels_mid_grid():
    writes, counters = rtl_mvout(0, 1, 16, 1, 0, {**ONE_D, "orows": 100, "ocols": 100})
    assert len(writes) == 4096 and counters == (40, 96)  # hence unbounded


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


def test_loop_ws_after_a_launch_that_set_residual_add_otherwise_is_unbounded(gemmini):
    """LoopMatmul.scala:924 keeps one is_resadd register, which each LOOP_WS sets (:1105) and every unit
    reads when it takes a loop (:1121-1238): a launch that changes it changes how a loop still running
    in the other slot loads, executes and stores."""
    config = {"LOOP_WS_CONFIG_BOUNDS.max_i": 2, "LOOP_WS_CONFIG_BOUNDS.max_j": 2, "LOOP_WS_CONFIG_BOUNDS.max_k": 1,
              "LOOP_WS_CONFIG_BOUNDS.pad_i": 0, "LOOP_WS_CONFIG_BOUNDS.pad_j": 0, "LOOP_WS_CONFIG_BOUNDS.pad_k": 0,
              "LOOP_WS_CONFIG_ADDRS_AB.a_address": 0x10000, "LOOP_WS_CONFIG_ADDRS_AB.b_address": 0x20000,
              "LOOP_WS_CONFIG_ADDRS_DC.d_address": 0, "LOOP_WS_CONFIG_ADDRS_DC.c_address": 0x1000,
              "LOOP_WS_CONFIG_STRIDES_DC.c_stride": 32, "LOOP_WS_CONFIG_STRIDES_AB.a_stride": 32,
              "LOOP_WS_CONFIG_STRIDES_AB.b_stride": 32}
    flags = {k: 0 for k in ("skip_store", "scratchpad_only", "full_c", "activation", "low_d", "skip_load_a",
                            "skip_load_b", "skip_load_d", "skip_execute", "transpose_a", "transpose_b")}
    live = {"CONFIG_CMD.store.host_stride_bytes": 32, "CONFIG_CMD.store.pool_stride": 0,
            "CONFIG_CMD.store.pool_size": 0}
    for resadd in (0, 1):
        own = {**flags, "residual_add": resadd}
        first = _launch(gemmini, "LOOP_WS", config, own, live)[0]  # no LOOP_WS before: no loop is running
        assert first["ranges"] == [[0x1000, 0x1400]]
        assert _launch(gemmini, "LOOP_WS", config, own, {**live, "LOOP_WS.residual_add": resadd})[0] == first
        changed = _launch(gemmini, "LOOP_WS", config, own, {**live, "LOOP_WS.residual_add": 1 - resadd})[0]
        assert "resadd_steady" in changed["unbounded"]
        stays = _launch(gemmini, "LOOP_WS", config, {**own, "skip_store": 1},
                        {**live, "LOOP_WS.residual_add": 1 - resadd})
        assert "unbounded" in stays[0]  # even a launch that stores nothing
    assert "unbounded" in _launch(gemmini, "LOOP_WS", config, {**flags, "residual_add": 0},
                                  {**live, "LOOP_WS.residual_add": None})[0]


# ---- LoopConv -----------------------------------------------------------------------------------

def rtl_conv_st(c, store_stride):
    """LoopConvSt's MVOUTs (LoopConv.scala:885-1059) as the bytes StoreController writes for them.

    A pooled conv first sends a store-form CONFIG of its pooling (:928-951), which ConfigMvoutRs1 cuts
    to 2 and 8 bits; ``None`` when that CONFIG sets neither pool_stride nor pool_size, as each MVOUT
    then moves out the rows its unset (DontCare) row count says.
    """
    out, ochs, n = [], c["pochs"], 0
    if c["output"] == 0:
        return [], 0
    if c["no_pool"]:
        st = {**PLAIN, "stride": store_stride}
        for b, orow, ocol, och in itertools.product(range(c["batches"]), range(c["orows"]),
                                                    range(0, c["ocols"], DIM), range(0, ochs, DIM)):
            I, J = min(DIM, c["ocols"] - ocol), min(DIM, ochs - och)
            if c["trans_output_1203"]:
                off = ((orow * c["out_cols"] * c["batch_size"] + ocol * c["batch_size"] + b) * c["out_channels"] + och)
            else:
                off = (b * c["out_rows"] * c["out_cols"] + orow * c["out_cols"] + ocol) * c["out_stride"] + och
            out += rtl_mvout(c["output"] + (off & 0xFFFFFFFF), I, J, 1, 0, st)[0]
            n += 1
        return _union((a, a + k) for a, k in out), n
    st = {"stride": c["out_stride"] & 0xFFFFFFFF, "pool_stride": c["pool_stride"] & 3, "pool_size": c["pool_size"] & 3,
          "pool_out_dim": c["pool_out_cols"] & 0xFF, "porows": c["porows"] & 0xFF, "pocols": c["pocols"] & 0xFF,
          "orows": c["orows"] & 0xFF, "ocols": c["ocols"] & 0xFF, "upad": c["pupad"] & 3, "lpad": c["plpad"] & 3}
    if not st["pool_stride"] and not st["pool_size"]:
        return None, None
    counters = (0, 0)
    for b, och in itertools.product(range(c["batches"]), range(0, ochs, DIM)):
        base = c["output"] + (b * c["pool_out_cols"] * c["pool_out_rows"]) * c["out_stride"] + och
        writes, counters = rtl_mvout(base, 0, min(DIM, ochs - och), 1, 0, st, counters)
        out += writes
        n += 1
    return _union((a, a + k) for a, k in out), n


CONV = {"batch_size": 2, "out_channels": 20, "out_rows": 5, "out_cols": 7, "pool_out_rows": 3, "pool_out_cols": 4,
        "batches": 2, "orows": 5, "ocols": 7, "pochs": 20, "out_stride": 24, "output": 0x40000, "porows": 3,
        "pocols": 4, "pool_stride": 2, "pool_size": 3, "pupad": 1, "plpad": 0, "trans_output_1203": 0, "no_pool": 1}
CONFIG_OF = {"batch_size": "1.batch", "out_channels": "1.output_channels", "out_rows": "1.output_rows",
             "out_cols": "1.output_columns", "pool_out_rows": "1.pool_output_rows", "pool_out_cols": "2.pool_output_columns",
             "batches": "2.batches", "pochs": "2.channels", "porows": "2.rows", "pocols": "2.columns",
             "pool_stride": "2.pool_stride", "pool_size": "2.pool_size", "orows": "4.output_rows",
             "ocols": "4.output_columns", "out_stride": "4.output_stride", "output": "5.output_address"}


def _conv(gemmini, c, store_stride, **flags):
    config = {f"LOOP_CONV_WS_CONFIG_{CONFIG_OF[k]}": v for k, v in c.items() if k in CONFIG_OF}
    config |= {"LOOP_CONV_WS_CONFIG_6.input_address": 0, "LOOP_CONV_WS_CONFIG_5.weight_address": 0,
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
                                    {"no_pool": 0, "porows": 256, "pool_size": 4}, {"no_pool": 0, "pool_stride": 5},
                                    {"no_pool": 0, "pool_stride": 4, "pool_size": 1},
                                    {"no_pool": 0, "pool_stride": 4, "pool_size": 1, "orows": 300, "ocols": 3},
                                    {"no_pool": 0, "pool_stride": 4, "pool_size": 4}, {"output": 0}])
def test_loop_conv_ws_writes_exactly_the_pixels_its_store_unit_moves_out(gemmini, change):
    c = {**CONV, **change}
    for store_stride in (c["out_stride"], 9, 200):
        written, _, counts = _conv(gemmini, c, store_stride)
        expected, n = rtl_conv_st(c, store_stride)
        if expected is None:  # neither pooling nor one-dimensional: the MVOUTs' row counts are unset
            assert "pool_size" in written["unbounded"]
            continue
        assert written["ranges"] == expected
        assert counts["STORE_CMD"] == n


def _s_floor_add(u, n, max_plus_one, low, en=True):
    """Util.sFloorAdd (Util.scala:47-54)."""
    return u if not en else low if u + n > max_plus_one - 1 else u + n


def _conv_sizes(c):
    """LoopConvState.derived_params (LoopConv.scala:1110-1129): unpadded input rows and columns."""
    dil = c["input_dilated"]
    kd = c["kernel_dilation"]
    rows = c["orows"] * c["stride"] + c["krows"] + (kd - 1) * (c["krows"] - 1) - 1 - c["upad"] - c["dpad"]
    cols = c["ocols"] * c["stride"] + c["kcols"] + (kd - 1) * (c["kcols"] - 1) - 1 - c["lpad"] - c["rpad"]
    return (rows + dil) >> dil, (cols + dil) >> dil


def rtl_conv_input(c):
    """LoopConvLdInput's MVINs (LoopConv.scala:258-399) and the bytes LoadController reads for them.

    The iterators walk ich, then icol by the block's pixels ``I``, then irow by ``1 << downsample``,
    then b, from the (undilated) padding; a block that starts outside the image moves in zeros from
    address 0, which LoadController does not read (LoadController.scala:72, Scratchpad.scala:362).
    The rest read ``I >> downsample`` rows of ``K`` bytes, the stride its CONFIG gives apart (:281,
    :329); LoadController's 4-bit row counter reads 16 rows for a count of 0 (LoadController.scala:40,
    96-170) and one row for stride 0. Returns the MVIN count and the bytes read.
    """
    dil, ds, tr = c["input_dilated"], c["downsample"], c["transpose_input_3120"]

    def und(x):
        return (x + dil) >> dil

    irows, icols = _conv_sizes(c)
    ichs, batches = c["kchs"], c["batches"]
    max_chs = min(batches if tr else ichs, 4 * DIM)
    stride = (c["batch_size"] if tr else c["in_stride"]) << ds
    b, irow, icol, ich, n, reads = 0, -und(c["upad"]), -und(c["lpad"]), 0, 0, []
    while True:
        zeros = irow < 0 or irow >= irows or icol < 0 or icol >= icols
        if tr:
            off = ((ich * c["in_cols"] * c["in_rows"] + irow * c["in_cols"] + icol) * batches + b)
        else:
            off = ((b * c["in_rows"] * c["in_cols"] + irow * c["in_cols"] + icol) * c["in_stride"] + ich)
        if icol < 0:
            I = min(-icol, DIM)
        elif icol >= icols:
            I = min(icols + und(c["rpad"]) - icol, DIM)
        else:
            I = min(icols - icol, DIM << ds)
        K = min(batches - b, max_chs) if tr else min(ichs - ich, max_chs)
        n += 1
        if not zeros:
            address, rows = c["input"] + (off & 0xFFFFFFFF), (I >> ds) & 0x1F
            reads += [(address + r * stride, address + r * stride + K)
                      for r in range(1 if stride == 0 else rows or 16)]
        nich = _s_floor_add(ich, 1 if tr else max_chs, ichs, 0)
        nicol = _s_floor_add(icol, I, icols + und(c["rpad"]), -und(c["lpad"]), nich == 0)
        nirow = _s_floor_add(irow, 1 << ds, irows + und(c["dpad"]), -und(c["upad"]),
                             nicol == -und(c["lpad"]) and nich == 0)
        nb = _s_floor_add(b, max_chs if tr else 1, batches, 0,
                          nirow == -und(c["upad"]) and nicol == -und(c["lpad"]) and nich == 0)
        ich, icol, irow, b = nich, nicol, nirow, nb
        if b == 0 and irow == -und(c["upad"]) and icol == -und(c["lpad"]) and ich == 0:
            return n, _union(reads)


def rtl_conv_execute(c):
    """LoopConvExecute's PRELOADs, COMPUTE_AND_FLIPs and COMPUTE_AND_STAYs (LoopConv.scala:646-836).

    With input dilation an iteration whose input row or column is odd is skipped: it issues nothing
    and moves the column by 1 (:646-647, :790-792); otherwise the column moves a block, doubled when
    dilated. A COMPUTE flips the weights when it is the first since the output pixels last wrapped.
    """
    dil, tr, kd = c["input_dilated"], c["transpose_input_3120"], c["kernel_dilation"]
    ppr = max(c["max_pixels_per_row"], 1)
    och = krow = kcol = kch = b = orow = ocol = 0
    new_weights, pre, flips, stays, state = True, 0, 0, 0, "pre"
    while True:
        skip = dil and ((krow * kd + orow - c["upad"]) % 2 or (kcol * kd + ocol - c["lpad"]) % 2)
        if state == "pre":
            pre += not skip
            state = "comp"
            continue
        if not skip:
            flips, stays, new_weights = flips + new_weights, stays + (not new_weights), False
        ocol_it = 1 if skip or tr else DIM << dil
        nocol = _floor_add(ocol, ocol_it, c["ocols"])
        norow = _floor_add(orow, 1, c["orows"], nocol == 0)
        nb = _floor_add(b, DIM if tr else 1, c["batches"], norow == 0 and nocol == 0)
        wrapped = nb == 0 and norow == 0 and nocol == 0
        nkch = _floor_add(kch, DIM, c["kchs"], wrapped)
        nkcol = _floor_add(kcol, ppr, c["kcols"], nkch == 0 and wrapped)
        nkrow = _floor_add(krow, 1, c["krows"], nkcol == 0 and nkch == 0 and wrapped)
        noch = _floor_add(och, DIM, c["pochs"], nkrow == 0 and nkcol == 0 and nkch == 0 and wrapped)
        new_weights = new_weights or wrapped
        och, krow, kcol, kch, b, orow, ocol = noch, nkrow, nkcol, nkch, nb, norow, nocol
        if wrapped and not (och or krow or kcol or kch):
            return pre, flips, stays
        state = "pre"


def rtl_conv_counts(c):
    """Commands of LoopConvLdBias and LoopConvLdWeight."""
    ochs, kchs = c["pochs"], c["kchs"]
    bias = sum(1 for _ in itertools.product(range(c["batches"]), range(c["orows"]), range(0, c["ocols"], DIM),
                                            range(0, ochs, min(ochs, 1 * DIM))))
    t = c["transpose_weight_0132"]
    och_it, kch_it = (DIM, min(kchs, 4 * DIM)) if t else (min(ochs, 4 * DIM), DIM)
    weights = len(range(0, ochs, och_it)) * c["krows"] * c["kcols"] * len(range(0, kchs, kch_it))
    return bias, weights


CONV_IN = {"batch_size": 2, "batches": 2, "in_rows": 9, "in_cols": 9, "in_stride": 3, "kchs": 3, "krows": 3,
           "kcols": 3, "kernel_dilation": 1, "stride": 1, "orows": 7, "ocols": 7, "upad": 0, "dpad": 0, "lpad": 0,
           "rpad": 0, "pochs": 20, "input": 0x100000, "transpose_input_3120": 0, "downsample": 0, "input_dilated": 0,
           "max_pixels_per_row": 0, "transpose_weight_0132": 0}
IN_CONFIG = {"batch_size": "1.batch", "in_rows": "1.input_rows", "stride": "1.stride", "batches": "2.batches",
             "pochs": "2.channels", "kchs": "3.kernel_channels", "krows": "3.kernel_rows", "kcols": "3.kernel_columns",
             "lpad": "3.left_padding", "in_cols": "3.input_columns", "dpad": "3.down_padding", "upad": "3.up_padding",
             "rpad": "3.right_padding", "kernel_dilation": "4.kernel_dilation", "orows": "4.output_rows",
             "ocols": "4.output_columns", "in_stride": "4.input_stride", "input": "6.input_address"}
CONV_INPUTS = [
    {}, {"upad": 1, "dpad": 1, "lpad": 1, "rpad": 1, "orows": 9, "ocols": 9, "in_stride": 70, "kchs": 70},
    {"ocols": 40, "in_cols": 42, "lpad": 17, "rpad": 2, "batches": 3, "batch_size": 4},
    {"downsample": 1, "stride": 2, "krows": 1, "kcols": 1, "orows": 5, "ocols": 20, "in_rows": 10, "in_cols": 40},
    {"downsample": 1, "stride": 2, "krows": 2, "kcols": 2, "orows": 5, "ocols": 16, "in_rows": 11, "in_cols": 33,
     "upad": 1, "rpad": 0, "in_cols": 64},
    {"input_dilated": 1, "orows": 9, "ocols": 9, "upad": 1, "dpad": 1, "lpad": 2, "rpad": 1, "in_rows": 5,
     "in_cols": 5},
    {"input_dilated": 1, "orows": 6, "ocols": 40, "upad": 2, "dpad": 0, "lpad": 1, "rpad": 2, "in_rows": 4,
     "in_cols": 21, "kernel_dilation": 2, "krows": 2, "max_pixels_per_row": 2},
    {"transpose_input_3120": 1, "batches": 20, "batch_size": 24, "kchs": 5, "in_rows": 9, "in_cols": 9},
    {"transpose_input_3120": 1, "batches": 70, "batch_size": 70, "ocols": 30, "in_cols": 32, "upad": 1, "lpad": 1},
    {"transpose_input_3120": 1, "downsample": 1, "stride": 2, "krows": 1, "kcols": 1, "orows": 4, "ocols": 17,
     "in_rows": 8, "in_cols": 34, "batches": 5, "batch_size": 5},
    {"transpose_input_3120": 1, "input_dilated": 1, "batches": 18, "batch_size": 18, "orows": 7, "ocols": 7,
     "upad": 1, "lpad": 1, "dpad": 1, "rpad": 1, "in_rows": 4, "in_cols": 4, "kernel_dilation": 3},
]


def _conv_input(gemmini, c):
    config = {f"LOOP_CONV_WS_CONFIG_{IN_CONFIG[k]}": v for k, v in c.items() if k in IN_CONFIG}
    config |= {"LOOP_CONV_WS_CONFIG_5.weight_address": 0, "LOOP_CONV_WS_CONFIG_5.output_address": 0,
               "LOOP_CONV_WS_CONFIG_6.bias_address": 0}
    fields = {k: c[k] for k in ("transpose_input_3120", "downsample", "input_dilated", "max_pixels_per_row",
                                "transpose_weight_0132")}
    fields |= {"no_pool": 1, "depthwise": 0, "transpose_weight_1203": 0, "transpose_output_1203": 0, "no_bias": 0}
    return _launch(gemmini, "LOOP_CONV_WS", config, fields, {})


@pytest.mark.parametrize("change", CONV_INPUTS)
def test_loop_conv_ws_reads_exactly_the_input_its_load_unit_moves_in(gemmini, change):
    c = {**CONV_IN, **change}
    _, read, counts = _conv_input(gemmini, c)
    mvins, expected = rtl_conv_input(c)
    assert read["ranges"] == expected
    assert counts["LOAD_CMD"] == mvins
    _, read, counts = _conv_input(gemmini, {**c, "input": 0})
    assert read["ranges"] == [] and counts["LOAD_CMD"] == 0


def test_a_downsampled_input_block_of_one_pixel_reads_sixteen_rows():
    c = {**CONV_IN, **CONV_INPUTS[4]}
    assert _conv_sizes(c)[1] == 33  # pixels 0, 2, .., 30, then a block of pixel 32 alone, moved in as 0 rows
    _, reads = rtl_conv_input(c)
    assert max((a - c["input"]) // c["in_stride"] % c["in_cols"] for a, _ in reads) == 32 + 2 * 15


def test_loop_conv_ws_input_offsets_past_32_bits_are_unbounded(gemmini):
    c = {**CONV_IN, "in_stride": 1 << 16, "in_rows": 1 << 10, "in_cols": 1 << 10}
    assert "1 << 32 does not hold" in _conv_input(gemmini, c)[1]["unbounded"]


@pytest.mark.parametrize("c", CONV_INPUTS + [
    {"pochs": 70, "kchs": 90, "krows": 1, "kcols": 7, "batches": 17, "orows": 2, "ocols": 33, "max_pixels_per_row": 3,
     "transpose_weight_0132": 1, "transpose_input_3120": 1},
    {"input_dilated": 1, "pochs": 40, "kchs": 20, "krows": 4, "kcols": 5, "orows": 3, "ocols": 70, "upad": 3,
     "lpad": 0, "kernel_dilation": 3, "max_pixels_per_row": 3},
    {"input_dilated": 1, "transpose_input_3120": 1, "batches": 33, "orows": 1, "ocols": 2, "krows": 2, "kcols": 2,
     "upad": 1, "lpad": 1, "kernel_dilation": 2},
    {"input_dilated": 1, "orows": 1, "ocols": 1, "krows": 3, "kcols": 3}])  # odd kernel rows and columns all skipped
def test_loop_conv_ws_unrolls_into_the_commands_its_units_issue(gemmini, c):
    c = {**CONV_IN, **c}
    config = {f"LOOP_CONV_WS_CONFIG_{IN_CONFIG[k]}": v for k, v in c.items() if k in IN_CONFIG}
    config |= {"LOOP_CONV_WS_CONFIG_5.weight_address": 1, "LOOP_CONV_WS_CONFIG_6.bias_address": 1,
               "LOOP_CONV_WS_CONFIG_5.output_address": 0}
    fields = {k: c[k] for k in ("max_pixels_per_row", "transpose_weight_0132", "transpose_input_3120", "input_dilated",
                                "downsample")}
    fields |= {"no_pool": 1, "depthwise": 0, "transpose_weight_1203": 0, "no_bias": 0}
    _, _, counts = _launch(gemmini, "LOOP_CONV_WS", config, fields, {})
    bias, weights = rtl_conv_counts(c)
    preloads, flips, stays = rtl_conv_execute(c)
    assert (counts["LOAD3_CMD"], counts["LOAD2_CMD"]) == (bias, weights)
    assert (counts["COMPUTE_AND_FLIP_CMD"], counts["PRELOAD_CMD"], counts["COMPUTE_AND_STAY_CMD"]) == \
        (flips, preloads, stays)
    assert counts["LOAD_CMD"] == rtl_conv_input(c)[0]
    assert counts["CONFIG_CMD"] == 3 + c["transpose_input_3120"]


@pytest.mark.parametrize(("name", "state"), [("LOAD_CMD", 0), ("LOAD2_CMD", 1), ("LOAD3_CMD", 2)])
def test_primitive_zero_fill_and_stride_zero_bias_match_load_controller(gemmini, name, state):
    _, _, reads, constants = gemmini
    prefix = f"CONFIG_CMD.load.state{state}."
    env = constants | {"host_address": 0x9000, "destination_rows": 16, "destination_columns": 5,
                       "destination_is_accumulator": 1, prefix + "pixel_repeats": 1,
                       prefix + "host_stride_bytes": 0, prefix + "shrink": 0}
    bias = reads[name].evaluate(env, MASK)
    assert bias["ranges"] == [[0x9000, 0x9014]] and bias["regions"][0]["rows"] == 1
    assert reads[name].evaluate(env | {prefix + "shrink": 1}, MASK)["ranges"] == [[0x9000, 0x9005]]
    assert reads[name].evaluate({"host_address": 0}, MASK)["ranges"] == []
    assert "unbounded" in reads[name].evaluate(env | {prefix + "shrink": None}, MASK)


def test_controller_uses_operand_references_and_rejects_missing_or_ambiguous_banks():
    from types import SimpleNamespace

    from merlin.contracts.isa.command_binding import Layout
    from merlin.contracts.isa.controller import controller_binding

    setup = dict(name="channel", bank="lane", cases=[dict(op="config", reads=[], writes=[])])
    access = dict(memory="host", at=["this", "pointer"], stride=["last", "channel", 2, "step"],
                  null_is_zero=True, transposed=False, format=None)
    write = dict(memory="cache", at=["this", "buf_base"], rows=["this", "height"], columns=["this", "width"],
                 block_stride=["last", "channel", 2, "distance"], transposed=False)
    transfer = dict(name="transfer", cases=[dict(op="move", reads=[access], writes=[write])])
    design = SimpleNamespace(isa={"instructions": [dict(id="setup", payloads=[setup]),
                                                    dict(id="fetch", payloads=[transfer])]},
                             software={"mappings": {}, "memories": {"cache": {"format": "word"}}})
    layouts = {"CTRL": Layout(spec="setup"), "SEND": Layout(spec="fetch")}
    doc = {"local_addresses": {"row": "_base"},
           "transfer_limits": {"transfer": dict(requires="height <= 8", address_bits="32",
                                                broadcast_zero_stride=False, copy_when="1", copy_fields=[])}}
    result = controller_binding(doc, design, layouts)
    assert result["roles"] == {"config": ["CTRL"], "load": ["SEND"]}
    read = result["memory_reads"]["SEND"]
    assert read["regions"][0]["row_stride"] == "CTRL.channel.lane2.step"
    assert read["regions"][0]["address"] == "pointer"
    assert read["element_bytes"] == [{"format": "word"}]
    assert result["command_effects"]["SEND"]["block_stride"] == "CTRL.channel.lane2.distance"
    assert result["command_effects"]["SEND"]["writes"] == ["buf"]
    with pytest.raises(ValueError, match="ambiguous configuration"):
        controller_binding(doc, design, layouts | {"MORE": Layout(spec="setup")})
    with pytest.raises(ValueError, match="unique banked load"):
        controller_binding(doc, design, {"SEND": layouts["SEND"]})


def test_design_has_one_hardware_binding_and_no_cca_provider():
    from merlin.contracts.isa.command_binding import binding_path

    spec = GEMMINI / "spec"
    assert binding_path(GEMMINI) == binding_path(spec) == spec / "isa.py"
    assert not (GEMMINI / "providers").exists()
    for path in (GEMMINI / "cca.json", GEMMINI / "circt.json", spec / "cca.json", spec / "cca"):
        assert not path.exists() and not path.is_symlink()


def test_portable_binding_roundtrip_and_untrusted_controller_refusal(tmp_path):
    from merlin.common.digest import sha256_file
    from merlin.contracts.cli import main
    from merlin.contracts.isa.command_binding import CommandBindingError, binding_document

    spec = GEMMINI / "spec"
    out = tmp_path / "export"
    assert main(["export", str(spec), "--out", str(out)]) == 0
    assert binding_document(out) == binding_document(spec)
    copy = tmp_path / "second"
    assert main(["export", str(out), "--out", str(copy)]) == 0
    assert binding_document(copy) == binding_document(out)
    assert load_design(out).sha256 == load_design(spec).sha256
    receipt = json.loads((out / "sources.json").read_text())
    assert receipt["binding_sha256"] == sha256_file(out / "command-binding.json")
    # Controller equations are portable data. The Python defining them remains untrusted.
    from merlin.contracts.isa.effect_expression import Expr

    loops = binding_document(copy)["hardware_loops"]
    assert set(loops) == {"LOOP_WS", "LOOP_CONV_WS"}
    matrix = loops["LOOP_WS"]
    env = {"i": 2, "j": 3, "k": 5}
    assert [Expr(matrix["unrolls_to"][cmd], set(env))(env) for cmd in matrix["product_order"]] == [30, 15, 15]
    (out / "isa.py").write_text("raise AssertionError('external code executed')")
    with pytest.raises(CommandBindingError, match="only bundled designs"):
        binding_document(out / "isa.py")
