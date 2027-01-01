"""Replay resident launches through the pinned execute and scratchpad-store issue engines."""

import json
import os
from collections import Counter
from itertools import product
from pathlib import Path
from typing import NamedTuple

import pytest

from merlin.contracts.authored import load_systems
from merlin.verification.mailbox import packet_bounds
from tests.integration.contracts.chisel import build, pinned_sources, template
from tests.integration.contracts.test_native_mailbox import drive
from tests.integration.contracts.test_system_issuer import DESIGN, physical_packets

REFERENCE = Path(__file__).parent / "product_reference"


def compile_rtl(out):
    root = os.getenv("MERLIN_TEST_MAILBOX_MATRIX")
    if not root:
        pytest.skip(f"set MERLIN_TEST_MAILBOX_MATRIX to the source checkout that {DESIGN}/provenance/sources.json pins")
    pins = json.loads((DESIGN / "provenance/sources.json").read_bytes())["capacity_review"]
    sources = pinned_sources(root, pins["receiver"])
    for name in ("Activation", "NormCmd", "LocalAddr", "GemminiISA"):
        (out / f"{name}.scala").write_text(sources[name])
    (out / "Panels.scala").write_text(template(REFERENCE / "Panels.scala.in", sources))
    build(out, REFERENCE, "gemmini.Emit", "Panels", "StoreRows", "OrderedPair")


@pytest.fixture(scope="module")
def rtl(tmp_path_factory):
    out = tmp_path_factory.mktemp("panels")
    compile_rtl(out)
    return out


class Cycle(NamedTuple):
    busy: int
    overlap: int
    span: int
    execute: int
    store: int
    complete: int
    i: int
    j: int
    k: int
    op: int
    first: int
    second: int
    eligible: int


def replay(rtl, setup, *, expanded=False, hold=(), pattern=(1,), steps=3000, loads=(0, 0, 0, 0)):
    ticks = []
    for t in range(-4, steps):
        ticks.append((int(t < 0), int(t == 0), int(expanded), *setup, pattern[t % len(pattern)],
                      int(t in hold), *loads))
    return [Cycle(*r) for r in drive(rtl, "Panels", ticks)[4:]]


def stores(rtl, requests, quad):
    """One cycle for each accepted BF16 chunk. Source rows and backpressure are supplied."""
    if not requests:
        return []
    ticks = []
    for request in requests:
        assert request.op == 23 and request.first >> 63 == request.second >> 63 == 1
        assert request.second >> 48 & 63 == 16 and request.second >> 32 & 65535 == 16
        for row in range(16):
            ticks.extend([(0, quad, request.first, request.second, row)] * (1 + quad))
    result = drive(rtl, "StoreRows", [(1, *ticks[0][1:])] * 4 + ticks)[4:]
    width = 16 * (1 + quad)
    groups = []
    for index, request in enumerate(requests):
        group = result[index * width:(index + 1) * width]
        for r, (_, last, chunk) in enumerate(group):
            assert last == (not quad or r % 2)
            assert chunk == (r % 2 if quad else request.second >> 54 & 7)
        # Scratchpad.scala 1053–1060 drains a flat 512-bit chunk in four bank-local 128-bit beats.
        assert all(start % 4 == 0 for start, _, _ in group)
        groups.append([a for start, _, _ in group for a in range(start, start + 4)])
    return groups


def verify_operands(ops, setup, limit):
    quad, bounds, a, end, flags, _ = setup
    m, n, k = ((bounds >> shift) & 65535 for shift in (0, 16, 32))
    assert len(ops) == 2 * m * n * k
    physical = {"lhs": set(), "rhs": set(), "acc": set()}
    for (z, x, y), preload, compute in zip(product(range(k), range(n), range(m)), ops[::2], ops[1::2], strict=True):
        assert (preload.k, preload.j, preload.i) == (compute.k, compute.j, compute.i) == (z, x, y)
        assert preload.op == 6 and compute.op == (4 if y == 0 else 5)
        assert preload.first >> 32 == compute.first >> 32 == 0x100010
        assert preload.first >> 31 & 1 == int(y != 0)
        if not y:
            start = preload.first % limit
            assert start == (end - n * k * 16 + (z * n + x) * 16) % limit
            physical["rhs"].update(range(start, start + 16))
        left = compute.first % limit
        assert left == (a + (y * k + z) * 16) % limit
        physical["lhs"].update(range(left, left + 16))
        assert preload.second >> 31 & 1 and preload.second >> 30 & 1 == int(bool(z or flags & 1))
        unit = 16 if quad else 4
        seed = preload.second % (limit // 32)
        assert seed == (y * n + x) * unit
        physical["acc"].update(range(seed, seed + unit))
    assert physical.pop("acc") == set(range(256))
    return physical


@pytest.mark.parametrize("fmt,count", [("fp8", 4), ("fp4", 8)])
@pytest.mark.parametrize("mode", ["selected", "expanded", "rebased"])
def test_archived_launches(rtl, fmt, count, mode):
    sources = []
    (system,), _ = load_systems(DESIGN / "spec", components=sources)
    _, _, packets = physical_packets(fmt)
    report = packet_bounds(system, sources, packets)
    assert report["launch_rows"]["launches"] == count
    quad = int(fmt == "fp4")
    accept = (1, 0, 1, 1, 1, 0, 1, 1)
    for launch in report["launch_rows"]["examples"]:
        pos = launch["index"]
        shape, local, run = packets[pos - 2:pos + 1]
        assert [op[0] >> 25 for op in (shape, local, run)] == [9, 24, 8]
        assert not shape[1]
        setup = (quad, shape[2], local[1], local[2] - (8192 if mode == "rebased" else 0), *run[1:])
        trace = replay(rtl, setup, expanded=mode == "expanded", pattern=accept)
        assert trace[1].busy and not trace[-1].busy and not trace[1].overlap
        fired = [r for t, r in enumerate(trace) if accept[t % len(accept)]]
        limit = 16384 if mode == "expanded" else 8192
        physical = verify_operands([r for r in fired if r.execute], setup, limit)
        for use in launch["uses"][:2]:
            rows = physical[use["operand"]]
            logical = set(range(*use["rows"]))
            assert rows == {x % limit for x in logical}
            assert (rows == logical) == (mode == "expanded" or use["operand"] == "lhs")
        writes = [r for r in fired if r.store]
        assert all(r.complete for r in writes)
        result = launch["uses"][2]
        if result["status"] == "inactive":
            assert not writes
        else:
            actual = Counter(row for group in stores(rtl, writes, quad) for row in group)
            assert actual == Counter(range(*result["rows"]))
            assert len(actual) == 2048


@pytest.mark.parametrize("quad,config,m,n", [(1, 0x1E804, 4, 4), (0, 0x1C004, 8, 8)])
def test_private_capacity_even_when_shared_operands_fit(rtl, quad, config, m, n):
    sources = []
    (system,), _ = load_systems(DESIGN / "spec", components=sources)
    for rows in (m, m + m // 4):
        setup = (quad, 8 << 32 | n << 16 | rows, 0, 8192, 0, 0x40000000238)
        commands = [(0, config, 1 << 48), (9, 0, setup[1]), (24, 0, 8192), (8, *setup[-2:])]
        packets = [[fn << 25 | 0x20B07B, x, y] for fn, x, y in commands]
        report = packet_bounds(system, sources, packets)
        launch, = report["launch_rows"]["examples"]
        assert all(use["in_bounds"] for use in launch["uses"])
        sums, = launch["capacity"]
        assert sums["limit"] == 256 and sums["required_rows"] == (256 if rows == m else 320)
        first = [r.second % 256 for r in replay(rtl, setup) if r.execute and r.op == 6 and r.k == 0]
        assert len(first) == rows * n
        assert (len(set(first)) != len(first)) == (rows > m) == (report["status"] == "out_of_range")


def test_overlap_at_the_predicate_boundary(rtl):
    """Change the base by one tile. The early path now releases stores ahead of conflicting reads."""
    sources = []
    (system,), _ = load_systems(DESIGN / "spec", components=sources)
    for a in (1008, 1024, 2560):
        setup = (1, 0x800040004, a, 4096, 0, 0x20000000238)
        commands = [(0, 0x1E804, 1 << 48), (9, 0, setup[1]), (24, a, 4096), (8, *setup[-2:])]
        packets = [[fn << 25 | 0x20B07B, x, y] for fn, x, y in commands]
        report = packet_bounds(system, sources, packets)
        launch, = report["launch_rows"]["examples"]
        assert bool(launch["reused_rows"]) == (a < 2560)
        # Pin the stall to a point in the last reduction sweep, after two rows of output tiles are ready.
        normal = replay(rtl, setup, steps=400)
        assert all(r.complete for r in normal if r.store)
        cut = next(t for t, r in enumerate(normal) if (r.k, r.j, r.i) == (7, 0, 2))
        trace = replay(rtl, setup, steps=400, hold=range(cut, cut + 20))
        for sample in (normal, trace):
            evidence = observations(rtl, sample, report["launch_rows"]["batch_sha256"])
            checked = packet_bounds(system, sources, packets, order_trace=evidence)
            order = checked["launch_rows"]["order"]
            assert order["scope"] == "supplied_row_issue"
            assert order["early_writes"] == (16 if sample is trace and a == 1024 else 0)
            assert order["row_pairs"] == (512 if a < 2560 else 0)
            assert checked["status"] == "partial" and not checked["device_executed"]
        assert trace[cut].span == 512 and trace[cut].overlap == (a < 1024)
        early = [r for r in trace if r.store and not r.complete]
        assert len(early) == (0 if a < 1024 else 2)
        output = stores(rtl, early, 1)
        inputs = {x for r in trace[cut:] if r.execute and r.op in (4, 5)
                  for x in range(r.first % 8192, r.first % 8192 + 16)}
        conflict = {x for rows in output for x in rows} & inputs
        assert conflict == ({1136 + 128 * i + offset for i in range(4) for offset in range(4)}
                            if a == 1024 else set())
        if a == 1024:
            # The older store writes [1024, 1536) sparsely. Compare the
            # reservation station's actual dependency bit for every later reader.
            writer = early[1]
            reads = [r for r in trace[cut:] if r.execute and r.op in (4, 5)]
            checks = [(writer.op, writer.first, writer.second, r.op, r.first, r.second) for r in reads]
            decisions = drive(rtl, "OrderedPair", checks)
            seen = set()
            for reader, (depends, low, high, wraps) in zip(reads, decisions, strict=True):
                base = reader.first % 8192
                assert (low, high, wraps) == (1024, 1512, 0)
                assert set(range(base, base + 16)) & conflict
                seen.add((base, depends))
            assert seen == {(1136, 1), (1264, 1), (1392, 1), (1520, 0)}


def observations(rtl, trace, batch):
    """Attach rows to their issue cycle, preserving repeated input visits."""
    groups = iter(stores(rtl, [r for r in trace if r.store], 1))
    events = []
    for cycle, r in enumerate(trace):
        if r.store:
            rows = next(groups)
            assert len(rows) == 128
            for i in range(0, len(rows), 4):
                events.append({"cycle": cycle, "operand": "out", "rows": [rows[i], rows[i] + 4]})
        elif r.execute and (r.op in (4, 5) or r.op == 6 and r.i == 0):
            start = r.first % 8192
            events.append({"cycle": cycle, "operand": "rhs" if r.op == 6 else "lhs", "rows": [start, start + 16]})
    return {"batch_sha256": batch, "launch": 3, "point": "issue", "events": events}
