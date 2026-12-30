"""Compare local lane provenance to generated controllers on two captured window workloads.

Controllers run in isolation. DMA uses identity translation, in-order synthetic data and
two sink policies. Returning credits here does not establish a system completion event.
"""

import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from merlin.contracts.controllers import WindowCopies
from merlin.contracts.isa.access import LocalTiles
from merlin.tools.cca.row_versions import RowVersions
from merlin.tools.circt.controller import decode, run_controller
from tests.integration.contracts.row_reference.window import reader, zero_fill
from tests.integration.contracts.test_controller_service import (
    PINS,
    _simulators,
    command_target,
    convolution_inputs,
)
from tests.integration.contracts.test_native_streams import pinned

HERE = Path(__file__).parent / "row_reference"


def build(tmp_path, rtl, name, prefix, source=None):
    work = tmp_path / name
    work.mkdir(parents=True)
    top = (work if source else rtl) / f"{name}.sv"
    if source:
        top.write_text(source)
    subprocess.run([
        "verilator", "--cc", "--exe", "--build", "--assert", "--x-initial", "0",
        "--prefix", prefix, "--top-module", name, "-Wno-fatal", "-y", rtl, top, HERE / f"{name}.cpp",
    ], cwd=work, check=True, timeout=180)
    return work / "obj_dir" / prefix


def simulate(executable, inputs, *args):
    data = "".join(" ".join(map(str, values)) + "\n" for values in inputs)
    return subprocess.run([executable, *args], cwd=executable.parent, text=True, input=data,
                          capture_output=True, check=True, timeout=60).stdout.splitlines()


def move_commands(raw):
    """Select the first input port and retain its live context."""
    config = None
    for tick, fn, a, b in raw:
        if fn == 0 and a & 31 == 1:
            config = (a >> 8 & 31) or 1, a >> 16 & 16383, b
            yield tick, (fn, a, b), []
        if fn == 2:
            copies, stride, pitch = config
            row, width, height = b & 16383, b >> 32 & 127, b >> 48 & 31
            assert copies > 1 and width * copies <= 16 and not (b >> 31 & 1)
            requests = [(a + pitch * i, row + i, width, int(a == 0), copies, stride, 0, 0x3F800000)
                        for i in range(height)]
            yield tick, (fn, a, b), requests


def observe(records, writes, masks):
    """Attribute physical writes using the controller's tags and returned byte credits."""
    n = credit = 0
    for row, mask, last, size, tag, *_ in writes:
        tick, request = records[n]
        assert tag == request[-1] and not (masks[tick][row] & mask)
        masks[tick][row] |= mask
        if last:
            credit += size
            assert credit <= request[2]
            if credit == request[2]:
                n += 1
                credit = 0
    assert n == len(records)


def compare_producers(events, observed, counts):
    """Compare each reaching definition with a lane-at-a-time oracle from accepted RTL writes."""
    history = RowVersions()
    owners = {}
    for event in events:
        tick, effect = event["tick"], event["effects"]
        assert "unknown" not in effect and "copy_unknown" not in effect
        if tick in observed:
            assert "copy" not in effect
            counts["commands"] += 1
            declared = defaultdict(int)
            for w in effect["local_writes"]:
                mask = ((1 << w["columns"]) - 1) << w["column_start"]
                for row in range(*w["rows"]):
                    assert not declared[row] & mask
                    declared[row] |= mask
            assert declared == observed[tick]
            for row, mask in observed[tick].items():
                counts["lanes"] += mask.bit_count()
                for i in range(16):
                    if mask >> i & 1:
                        owners[row, i] = tick
        for read in effect["local_reads"]:
            if read["field"] != "a" or read["memory"] != "scratchpad":
                continue
            for row in range(*read["rows"]):
                expected = {owners[row, lane] for lane in range(read["columns"])}
                actual, reason = history.read(tick, dict(read, rows=[row, row + 1]))
                assert not reason and actual == {(producer, producer) for producer in expected}
                counts[len(expected)] += 1
        for write in effect["local_writes"]:
            history.write(tick, write, None)


def reader_requests(loads):
    for address, row, width, zero, copies, stride, repeats, scale, tag in loads:
        assert scale == 0x3F800000
        yield address, row, width, copies, stride, repeats, tag


def packets(address, width):
    """Pick the smallest aligned beat group with the largest useful payload."""
    offset = 0
    while offset < width:
        start = address + offset
        useful, lg = max(((min(width - offset, (1 << n) - start % (1 << n)), n)
                          for n in (4, 5, 6)), key=lambda p: p[0])
        yield start, useful, lg, offset
        offset += useful


def read_chain(executable, loads, *, zero=False):
    expected = defaultdict(list)
    for address, row, width, copies, stride, repeats, tag in reader_requests(loads):
        for start, useful, lg, offset in ([(0, width, 0, 0)] if zero else packets(address, width)):
            if zero:
                data = (0,) * width
            else:
                expected["A"].append((start - start % (1 << lg), lg))
                data = tuple(((i * 37) ^ (i >> 8) ^ 91) & 255 for i in range(start, start + useful))
            for delta in reversed(range(repeats + 1)):
                tile = LocalTiles(row + delta, 1, width, 16384, 16, stride)
                for lo, _, lane in WindowCopies(2).intervals(tile, copies):
                    mask = ((1 << useful) - 1) << (offset + lane)
                    expected["W"].append((lo, mask, int(not lane and not delta), useful, tag, *data))
    for period in ("1", "7"):
        actual = defaultdict(list)
        for line in simulate(executable, reader_requests(loads), period):
            op, *fields = line.split()
            actual[op].append(tuple(map(int, fields)))
        for op in expected.keys() | actual.keys():
            for got, wanted in zip(actual[op], expected[op], strict=True):
                assert got == wanted
    return len(actual["A"]), actual["W"]


def test_window_provenance(tmp_path):
    _, binding = command_target()
    corpus = convolution_inputs()
    rtl = pinned("MERLIN_TEST_CONTROLLER_RTL", "gemmini", "controller_rtl")
    conv = _simulators(tmp_path, "LoopConv", ((1, 1),))[1, 1]
    load = build(tmp_path, rtl, "LoadController", "Vload")
    chain = build(tmp_path, rtl, "Chain", "Vchain", reader(rtl))
    fill = build(tmp_path / "zero", rtl, "Chain", "Vchain", zero_fill())
    counts = Counter()
    for label in ("conv_first_layer", "conv_dw"):
        rows = [(int(c["word"], 0) >> 25, int(c["rs1"], 0), int(c["rs2"], 0)) for c in corpus[label][1:]]
        raw, _ = run_controller(conv, PINS, rows, 500000, tmp_path)
        moves = list(move_commands(raw))
        expected = [(tick, req) for tick, _, requests in moves for req in requests]
        actual = simulate(load, [cmd for _, cmd, _ in moves])
        records = []
        for line, (tick, request) in zip(actual, expected, strict=True):
            got = tuple(map(int, line.split()))
            assert got[:-1] == request
            records.append((tick, got))
        masks = defaultdict(lambda: defaultdict(int))
        for zero, executable in ((False, chain), (True, fill)):
            subset = [(t, r) for t, r in records if bool(r[3]) == zero]
            beats, writes = read_chain(executable, [r for _, r in subset], zero=zero)
            observe(subset, writes, masks)
            counts.update(requests=len(subset), beats=beats, writes=len(writes))
        compare_producers(decode(binding, PINS, raw), masks, counts)
    assert counts == {"commands": 3760, "requests": 18800, "beats": 13601, "writes": 56406,
                      "lanes": 61146, 1: 9261, 2: 1323, 3: 1323}
    # Unaligned packets, all fitting repeat counts and broadcast rows crossing a partition.
    extra = [(addr, row, w, 0, copies, 64, delta, 0x3F800000, delta % 2)
             for addr in (4096, 4111, 4159) for row in (0, 1, 8191, 8192) for w in range(1, 9)
             for copies in range(2, 1 + 16 // w) for delta in (0, 3)]
    beats, writes = read_chain(chain, extra)
    assert (beats, len(writes)) == (968, 6173)
