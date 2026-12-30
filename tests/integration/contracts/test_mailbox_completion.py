"""Isolate the receiver's two write paths. Grant, input and arbitration are supplied."""

import json
import os
import subprocess
from dataclasses import asdict
from itertools import permutations, product
from pathlib import Path
from typing import NamedTuple

import pytest

from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.systems import PostedRows
from merlin.verification.mailbox import packet_bounds
from merlin.verification.posted import RowWrite, check_writes
from tests.integration.contracts.chisel import build, pinned_sources, template
from tests.integration.contracts.test_system_issuer import DESIGN, physical_packets

HARNESS = Path(__file__).parent / "mailbox_reference"


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    pins = json.loads((DESIGN / "provenance/sources.json").read_bytes())["capacity_review"]
    roots = {"radiance": "MERLIN_TEST_MAILBOX_SIMT", "receiver": "MERLIN_TEST_MAILBOX_MATRIX"}
    out = tmp_path_factory.mktemp("drain")
    sources = {}
    for name, root in roots.items():
        if not os.getenv(root):
            pytest.skip(f"set {root} to a source checkout at the revision {DESIGN}/provenance/sources.json pins")
        sources.update(pinned_sources(os.environ[root], pins[name]))
    assert "use_tl_ext_mem = true" in sources["Configs"]
    assert "use_shared_ext_mem = true" in sources["Configs"]
    assert "new Queue(ext_mem.write_req.bits.cloneType, 2)" in sources["Scratchpad"]
    assert "buf = TLBuffer(BufferParams.pipe, BufferParams(0))" in sources["RadianceSharedMemComponents"]
    assert "0x20 -> Seq(RegField.r(32, gemminiBusyReg" in sources["GemminiTile"]
    assert "0x28 -> Seq(RegField.r(32, gemminiRunningLoopsReg" in sources["GemminiTile"]
    assert "completion_io.completed := loop_completed" in sources["Controller"]
    assert "val unrolled = loop_completed.asUInt.orR" in sources["Controller"]
    (out / "DMACommandTracker.scala").write_text(sources["DMACommandTracker"])
    (out / "Probe.scala").write_text(template(HARNESS / "DrainProbe.scala.in", sources))
    build(out, HARNESS, "probe.Emit", "DrainProbe")
    return out / "objDrainProbe/VDrainProbe"


class Tick(NamedTuple):
    reset: int = 0
    alloc: int = 0
    send: int = 0
    marker: int = 0
    grant: int = 1
    admit: int = 1
    sink: int = 1
    put: int = 0
    ack: int = 0
    source: int = 0
    loop: int = 0
    unrolled: int = 0
    rows: int = 1


class State(NamedTuple):
    accepted: int
    returned: int
    retired: int
    issued: int
    committed: int
    value: int
    queued: int
    busy: int
    loops: int
    direct: int
    outstanding: int


def run(probe, tests):
    data = []
    for case in tests:
        data.extend([Tick(reset=1)] * 3)
        data.extend(case)
    inputs = "".join(" ".join(str(int(v)) for v in t) + "\n" for t in data)
    result = subprocess.check_output([probe], text=True, input=inputs, timeout=20)
    lines = result.splitlines()
    assert len(lines) == len(data)
    stream = iter(State(*map(int, line.split())) for line in lines)
    for case in tests:
        for _ in range(3):
            next(stream)
        yield [next(stream) for _ in case]


def test_idle_can_precede_visible_bank_write(probe):
    # Vary the bank grant, downstream admission and the ROB grant independently.
    timings = list(product(range(8), repeat=3))
    cases = [[Tick(alloc=t == 0, send=t == 1, marker=42, grant=t >= 2 + grant,
                   admit=t >= 2 + bank, sink=t >= 3 + bank + link) for t in range(21)]
             for bank, link, grant in timings]
    lag = []
    in_queue = 0
    for states, (bank, link, grant) in zip(run(probe, cases), timings, strict=True):
        def at(name, samples=states):
            event, = [t for t, state in enumerate(samples) if getattr(state, name)]
            return event

        assert at("accepted") == at("returned") == 1
        assert at("retired") == 2 + grant
        assert at("issued") == 2 + bank
        assert at("committed") == 4 + bank + link
        assert states[at("committed")].value == 42
        assert [t for t, s in enumerate(states) if s.busy] == list(range(1, 3 + grant))
        # The commit edge updates the row. Consumers see the new value on the next cycle.
        lag.append(at("committed") + 1 - (at("retired") + 1))
        idle = at("retired") + 1
        write = RowWrite(0, 0, at("accepted"), at("issued"), at("committed") + 1)
        report = check_writes(PostedRows(2), RowLayout(1), [(0, range(1))], [write], idle=idle, use=idle)
        assert report["queued_at_idle"] == states[idle].queued
        assert report["pending_at_idle"] == int(lag[-1] > 0)
        in_queue += report["queued_at_idle"]
    assert in_queue == 224
    assert min(lag) == -5 and max(lag) == 16
    assert sum(v > 0 for v in lag) == 456


def test_third_row_stalls_and_order_is_preserved(probe):
    case = [Tick(alloc=t in (0, 2, 4), send=t in (1, 3) or 5 <= t <= 9,
                 marker=1 if t == 1 else 2 if t == 3 else 3, admit=t >= 8, sink=t >= 12) for t in range(18)]
    states, = run(probe, [case])
    assert [i for i, s in enumerate(states) if s.accepted] == [1, 3, 9]
    assert [s.accepted for s in states] == [s.returned for s in states]
    assert all(states[i].queued == 2 and states[i].busy for i in range(5, 9))
    assert [s.value for s in states if s.committed] == [1, 2, 3]
    assert not states[11].busy and states[11].queued == 2


def test_store_tracks_each_response_in_all_orders(probe):
    orders = list(permutations(range(4)))
    cases = [[Tick(put=1)] * 4 + [Tick()] * 3 + [Tick(ack=1, source=i) for i in order] + [Tick()]
             for order in orders]
    for states, inputs in zip(run(probe, cases), cases, strict=True):
        mask = 0
        for state, ports in zip(states, inputs, strict=True):
            assert state.direct == state.busy == bool(mask)
            assert state.outstanding == mask
            if ports.put:
                mask |= (~mask & (mask + 1))
            if ports.ack:
                mask &= ~(1 << ports.source)
        assert mask == 0


def test_loop_counter_tracks_valid_and_unrolling_not_write_drain(probe):
    once = [Tick(loop=1), Tick(put=1), Tick(unrolled=1), Tick(), Tick(ack=1), Tick()]
    repeated = [Tick(loop=1)] * 3 + [Tick(unrolled=1), Tick()]
    a, b = run(probe, [once, repeated])
    assert a[3].loops == 0 and a[3].busy and a[3].outstanding == 1
    assert not a[-1].busy
    # Inputs are RegMapper callback pulses. No inference about actual host retries.
    assert [s.loops for s in b] == [0, 1, 2, 3, 2]


def test_archived_destination_rows_against_isolated_writes(probe):
    """Supply row markers at the bank interface, withhold the final bank grant."""
    sources = []
    (system,), _ = load_systems(DESIGN / "spec", components=sources)
    _, _, packets = physical_packets("fp8")
    batch = packets[7:136]
    decoded = system.fabric.mailbox.port.inspect(sources[1], tuple(map(tuple, batch)))
    assert decoded[0]["form"] == "load"
    commands = []
    inputs = []
    for i, command in enumerate(decoded[1:], 1):
        dst = command["fields"]["rs2"]
        assert command["form"] == "mvin" and dst["destination_rows"] == dst["destination_columns"] == 16
        first = dst["destination_row"]
        assert first == len(commands)
        inputs.append(Tick(alloc=1, rows=16))
        for row in range(first, first + 16):
            commands.append((i, row))
            inputs.append(Tick(send=1, marker=row + 1))
        if i < len(decoded) - 1:
            inputs.append(Tick())
    final = len(inputs)
    inputs.extend([Tick(admit=0)] * 8 + [Tick()] * 6)
    states, = run(probe, [inputs])
    enq = [i for i, s in enumerate(states) if s.accepted]
    sent = [i for i, s in enumerate(states) if s.issued]
    done = [(i + 1, s.value) for i, s in enumerate(states) if s.committed]
    assert len(enq) == len(sent) == len(done) == len(commands) == 2048
    assert sum(s.retired for s in states) == 128
    writes = []
    for (cmd, row), a, b, (visible, marker) in zip(commands, enq, sent, done, strict=True):
        assert marker == row + 1
        writes.append(asdict(RowWrite(cmd, row, a, b, visible)))
    idle = next(i for i in range(final, len(inputs)) if not states[i].busy)
    assert states[idle].queued == 1
    info = packet_bounds(system, sources, batch)["visibility"]
    assert info["status"] == "needs_row_trace" and not info["idle_implies_visibility"]
    trace = {"batch_sha256": info["batch_sha256"], "writes": writes, "idle": idle, "use": idle}
    early = packet_bounds(system, sources, batch, write_trace=trace)["visibility"]
    assert early["status"] == "early_use" and early["queued_at_idle"] == 1
    assert early["late_examples"][-1]["row"] == 2047
    trace["use"] = early["all_visible"]
    safe = packet_bounds(system, sources, batch, write_trace=trace)["visibility"]
    assert safe["status"] == "visible_at_use" and safe["pending_at_use"] == 0
    assert safe["trace_sha256"] != early["trace_sha256"]
    with pytest.raises(ValueError, match="packet batch"):
        packet_bounds(system, sources, batch[:-1], write_trace=trace)
