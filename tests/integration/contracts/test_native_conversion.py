"""Requantizer arithmetic, physical order, scale visibility and drain with independent references."""

import itertools
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from merlin.common.digest import sha256_bytes
from merlin.contracts import load_design
from merlin.contracts.isa.block_stream import BlockDrain
from merlin.contracts.isa.blocks import BlockWalk
from merlin.contracts.isa.command_binding import binding_document
from merlin.contracts.isa.projections import cases
from merlin.verification.block_trace import BlockCycle, check_conversion
from merlin.verification.tile_numerics import conversion_agreement, quantize_blocks
from tests.integration.contracts.test_native_streams import pinned

HERE = Path(__file__).parent / "conversion_reference"
SPEC = Path("examples/designs/mx_gemmini/spec")
MODES = {"e4m3": "e4m3fn", "fp4": "e2m1_via_e3m1", "lut": "e3m2_index"}
SRC, DST = 4065, 12288


@pytest.fixture(scope="module")
def hardware(tmp_path_factory):
    rtl = pinned("MERLIN_TEST_REQUANT_RTL", "mx_gemmini", "requant_rtl")
    work = tmp_path_factory.mktemp("conversion")
    files = ("SpadRequant128.sv", "MxRequantizer.sv")
    for path in files:
        shutil.copyfile(rtl / path, work / path)
    subprocess.run([sys.executable, HERE / "wrap.py"], cwd=work, check=True, timeout=10)
    subprocess.run([
        "verilator", "-j", "3", "--cc", "--exe", "--build", "-MAKEFLAGS", "CFG_CXXFLAGS_PCH_I=-include",
        "--assert", "--x-initial", "0", "--prefix", "VChain", "--top-module", "Chain", "-Wno-fatal",
        *files, "Chain.sv", HERE / "chain.cc",
    ], cwd=work, check=True, timeout=180)
    return work / "obj_dir/VChain"


@pytest.fixture(scope="module")
def arithmetic(tmp_path_factory):
    root = pinned("MERLIN_TEST_MX_MODEL", "mx_gemmini", "software")
    work = tmp_path_factory.mktemp("conversion_header")
    exe = work / "spike"
    subprocess.run(["g++", "-std=c++17", "-O1", "-I", root / "libgemmini/spike", HERE / "spike.cc", "-o", exe],
                   cwd=work, check=True, timeout=60)
    return exe


def events(trace):
    for line in trace.splitlines():
        rd, reply, accept, discard, wr, put, mask, mirror, flush, outstanding, idle = map(int, line.split())
        yield BlockCycle(
            read=None if rd < 0 else rd, reply=None if reply < 0 else reply,
            accept=bool(accept), discard=None if discard < 0 else bool(discard),
            write=None if wr < 0 else wr, put=None if put < 0 else (put, mask),
            mirror=None if mirror < 0 else mirror, flushing=bool(flush),
            outstanding=bool(outstanding), idle=bool(idle),
        )


def compare(exe, model, mode, words, *, tiled=1, resident=1, hold=17, books=None):
    design = load_design(SPEC)
    scope = binding_document(SPEC)["dataflow"]["protocol"]["conversion"]
    variants = cases(design.isa["instructions"], scope["instruction"])
    case, = [c for c in variants if c["block"]["codec"] == MODES[mode] and bool(c["block"]["tile"]) == tiled
             and bool(c["block"]["mirror"]) == resident]
    block = case["block"]
    if books is None:
        books = np.random.default_rng(965).integers(0, 64, (2, 16))
    packed = [sum(int(k) << (6 * i) for i, k in enumerate(b)) for b in books]
    m, n = words.shape
    operands = (
        words, design.numerics["policy"], (m, n), block["elements"], block,
        {"base": 0, "bits": 6, "entries": 16, "log_rows": 2}, lambda key: packed[(key[1] // 12) % 2],
    )
    report = conversion_agreement(*operands)
    codes, scales = quantize_blocks(*operands, driver=model)
    assert report["codes_sha256"][model] == sha256_bytes(codes.tobytes())
    assert report["scale_sha256"] == sha256_bytes(scales.tobytes())
    raw = b"".join(p.to_bytes(12, "little") for p in packed) + words.tobytes()
    run = subprocess.run([exe, *map(str, (m, n, mode, tiled, resident, 2, hold))], cwd=exe.parent,
                         input=raw, capture_output=True, check=True, timeout=15)
    if model == "spike":
        assert run.stdout == codes.tobytes() + scales.tobytes()
        return
    walk = BlockWalk(m, n, block["elements"], case["reads"][0]["columns"], case["writes"][0]["columns"],
                     block["packing"], block["tile"])
    drain = BlockDrain(read_slots=scope["read_slots"], delay=scope["delay"])
    receipt = check_conversion(events(run.stdout), walk, drain, lanes=block["column_step"], src=SRC, dst=DST,
                               host_bytes=scope["host_bytes"], mirror_bytes=scope["mirror_bytes"] if resident else None)
    rows = {DST + walk.codes.offset(i): row.tobytes() for i, row in enumerate(codes.reshape(-1, walk.output_lanes))}
    scale = scales.tobytes()
    with (exe.parent / "values").open("rb") as data:
        for step in events(run.stdout):
            if step.write is not None:
                assert data.read(16) == rows.pop(step.write)
            if step.put is not None:
                base, mask = step.put
                for lane, value in enumerate(data.read(32)):
                    if mask & (1 << lane):
                        assert value == scale[base + lane]
            if step.mirror is not None:
                assert data.read(8) == scale[step.mirror:step.mirror + 8]
        assert not rows and not data.read()
    return receipt


@pytest.mark.parametrize("model", ["spike", "verilator"])
def test_all_bf16_words(request, model):
    exe = request.getfixturevalue("arithmetic" if model == "spike" else "hardware")
    raw = np.arange(65536, dtype="<u2")
    rng = np.random.default_rng(965)
    for data in (raw, raw.reshape(32, -1).T.copy(), rng.permutation(raw)):
        for mode in MODES:
            compare(exe, model, mode, data.reshape(128, 512))
    # The upper magnitude bit and the poisoned low nibble distinguish the two models.
    words = np.zeros((32, 32), dtype="<u2")
    books = np.zeros((2, 16), dtype="u1")
    books[:, 0] = 28
    compare(exe, model, "lut", words, books=books)
    words[:, 0] = 0x7FC0
    for mode in ("fp4", "lut"):
        compare(exe, model, mode, words, books=books)


def test_stalled_partial_rows(hardware):
    rng = np.random.default_rng(1173)
    for mode, m, tiled, resident in itertools.product(MODES, (8, 24, 40), range(2), range(2)):
        words = rng.integers(0, 65536, size=(m, 128), dtype="<u2")
        compare(hardware, "verilator", mode, words, tiled=tiled, resident=resident, hold=0)
    observed = compare(hardware, "verilator", "lut", words[:8], hold=23)
    assert (observed.last_write, observed.idle) == (153, 176)
