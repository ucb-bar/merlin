"""Two revisions of a DMA sequencer, driven without the surrounding processor."""

import json
import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.plane_transfer import PlaneTransfer
from merlin.verification.command_stream import Machine
from tests.integration.contracts.chisel import build, pinned_sources, template
from tests.integration.contracts.test_system_issuer import DESIGN, physical_packets

REFERENCE = Path(__file__).parent / "plane_reference"
BASE = Path("examples/designs/mx_gemmini")


@pytest.fixture(scope="module", params=["cluster", "standalone"])
def loader(request, tmp_path_factory):
    variant = request.param
    if variant == "cluster":
        root = os.getenv("MERLIN_TEST_MAILBOX_MATRIX")
        record = json.loads((DESIGN / "provenance/sources.json").read_bytes())
        pin = record["capacity_review"]["receiver"]
    else:
        root = os.getenv("MERLIN_EXT_MX_GEMMINI")
        record = json.loads((BASE / "provenance/sources.json").read_bytes())
        pin = record["sources"]["plane_loader"]
    if not root:
        pytest.skip("set MERLIN_TEST_MAILBOX_MATRIX (cluster) or MERLIN_EXT_MX_GEMMINI (standalone) to the source "
                    "checkout that the design's provenance/sources.json pins")
    sources = pinned_sources(root, pin)
    path = tmp_path_factory.mktemp("plane")
    source = (REFERENCE / "PlaneProbe.scala.in").read_text().replace(f"// {variant} ", "// include ")
    if variant == "standalone":
        source = source.replace("// standalone-inputs", "half_busy := held.asBools\n  scale_wanted := wanted.asBools")
    (path / "body.in").write_text(source)
    (path / "Probe.scala").write_text(template(path / "body.in", sources))
    build(path, REFERENCE, "probe.Emit", "PlaneProbe")
    return variant, path / "objPlaneProbe/VPlaneProbe"


class Tick(NamedTuple):
    reset: int = 0
    command: int = 0
    rs1: int = 0
    rs2: int = 0
    configure: int = 0
    cfg1: int = 0
    cfg2: int = 0
    held: int = 0
    wanted: int = 0
    pressure: int = 1


class State(NamedTuple):
    enqueued: int
    started: int
    configured: int
    request: int
    address: int
    size: int
    tag: int
    written: int
    plane: int
    destination: int
    data: int
    live: int
    busy: int
    landed: int
    available: int
    banks: int
    beat: int
    source: int


def run(loader, cases):
    _, binary = loader
    inputs = [t for ticks in cases for t in [Tick(reset=1)] * 4 + ticks]
    data = "".join(" ".join(map(str, map(int, tick))) + "\n" for tick in inputs)
    lines = subprocess.check_output([binary], input=data, text=True, timeout=30).splitlines()
    assert len(lines) == len(inputs)
    rows = iter(State(*map(int, line.split())) for line in lines)
    for case in cases:
        for _ in range(4):
            next(rows)
        yield [next(rows) for _ in case]


@pytest.fixture(scope="module")
def spec():
    design = load_design(BASE / "spec")
    load = next(item for item in design.isa["instructions"] if item["id"] == "MX_LOAD_SCALES")
    return load, Machine(design).issue_effects["MX_LOAD_SCALES.mx_load_scales"]


def resolve(spec, first, second):
    from merlin.contracts.isa.encoding import decode_payload

    instruction, rule = spec
    _, ports = decode_payload(instruction, {"rs1": first, "rs2": second})
    fields = {k: v for reg in ports.values() for k, v in reg.items()}
    # PlaneProbe.scala.in exposes the 40-bit Get before the system TileLink connection.
    return PlaneTransfer.resolve(rule, fields, address_bits=40)


def check_output(loader, spec, requests):
    cases = [[Tick(command=1, rs1=a, rs2=b)] + [Tick()] * 340 for a, b in requests]
    bytes_written = 0
    reordered = False
    for states, (a, b) in zip(run(loader, cases), requests, strict=True):
        transfer = resolve(spec, a, b)
        expected = [(src + col, dst + col) for src, dst, width in transfer.spans() for col in range(0, width, 8)]
        observed = [(s.data, s.destination) for s in states if s.written]
        assert observed == expected
        assert all(s.plane == (b >> 32 & 1) for s in states if s.written)
        # The link emits naturally aligned Gets. Address markers in the responses
        # make an incorrect lane or an out-of-order retirement directly observable.
        reads = []
        for s in states:
            if s.request:
                assert s.size in (8, 16, 32) and s.address % s.size == 0
                reads.extend(range(s.address, s.address + s.size, 8))
        assert reads == [source for source, _ in expected]
        assert sum(s.enqueued for s in states) == sum(s.started for s in states) == 1
        assert states[-1].landed == 15 and not states[-1].busy
        assert states[-1].live == 0
        reordered |= next(s.source for s in states if s.beat) != 0
        bytes_written += len(observed) * 8
    assert reordered
    return bytes_written


@pytest.mark.parametrize("fmt,count", [("fp8", 8), ("fp4", 16)])
def test_archived_scale_windows(loader, spec, fmt, count):
    _, _, packets = physical_packets(fmt)
    requests = [(a, b) for header, a, b in packets if header >> 25 == 27]
    assert len(requests) == count
    assert check_output(loader, spec, requests) == 8192


def test_overlapping_rows_and_first_lane_selection(loader, spec):
    requests = [(0x900008 | (pitch << 40), width | (3 << 46) | (4096 << 33))
                for pitch in (0, 8, 128) for width in (16, 24, 56, 80)]
    assert check_output(loader, spec, requests) == 1584


def test_gated_acquisition_waits_for_the_last_write(loader, spec):
    # A resident activation omits the activation transfer. The weight remains mandatory.
    first = Tick(command=1, rs1=256, rs2=(1 << 32) | (1 << 54) | 16)
    sample = Tick(configure=1, cfg2=7 << 16)
    requests = [[first] + [Tick()] * delay + [sample] + [Tick()] * (45 - delay) for delay in range(40)]
    for cycle, states in enumerate(run(loader, requests), start=1):
        first_ready = next(i for i, s in enumerate(states) if s.available & 4)
        assert first_ready > max(i for i, s in enumerate(states) if s.written)
        assert bool(states[cycle].configured) == (cycle >= first_ready)
        if states[cycle].configured:
            assert states[cycle + 1].banks == 0b00100010


def _ownership(transition):
    ticks = [Tick() for _ in range(150)]
    ticks[0] = Tick(command=1, rs1=256, rs2=(1 << 32) | (1 << 54) | 16)
    ticks[40] = Tick(configure=1, cfg2=7 << 16)
    ticks[45] = Tick(command=1, rs1=1024, rs2=(1 << 54) | 16)
    for t in range(46, len(ticks)):
        # Holding a bank and requesting same-bank reuse are supplied mesh signals.
        ticks[t] = Tick(held=t < 94, wanted=transition == "wanted",
                        configure=t == 70 and transition == "deselect", cfg1=1 << 60)
    return ticks


def test_resident_ownership_and_backpressure(loader):
    from merlin.verification.command_stream import Abstained, Refuted

    held, other, wanted = run(loader, [_ownership(name) for name in ("hold", "deselect", "wanted")])
    for states in (held, other, wanted):
        assert states[40].configured and states[41].banks == 0b00100010
        assert states[45].enqueued and not any(s.written for s in states[45:70])
    assert held[-1].busy and not any(s.written for s in held[45:])
    assert [s.data for s in other[45:] if s.written] == [1024, 1032]
    if loader[0] == "cluster":
        assert not any(s.request for s in held[45:])
        assert not any(s.written for s in wanted[45:])
        assert other[71].started and other[71].banks & 3 == 0
    else:
        assert any(s.request for s in held[45:70])
        assert [s.data for s in wanted[45:] if s.written] == [1024, 1032]
        assert not any(s.written for s in other[45:94] + wanted[45:94])
        assert other[95].banks & 3 == 0

    # Replay just the observed claims and completions, independent of prefetch time.
    machine = Machine(load_design(BASE / "spec"))
    op = "MX_LOAD_SCALES.mx_load_scales"
    fields = {"select": 1, "destination": 0, "dram": 256, "pitch": 0, "rows": 0, "row_bytes": 16, "gated": 1}
    machine.begin_plane(1, op, fields)
    assert other[40].available & 4
    machine.complete_plane(1)
    machine.issue(40, "CONFIG_SCALE_MEM.config_scale_mem",
                  {"managed": 1, "wait": 1, "act_in_place": 1, "act_half": 0, "weight_half": 0,
                   "lut_log2_rows": 1, "weight_codebooks_in_half": 0, "act_codebooks_in_half": 0})
    second = fields | {"dram": 1024, "select": 0}
    with pytest.raises(Abstained, match="release"):
        machine.begin_plane(2, op, second)
    with pytest.raises(Refuted, match="active plane"):
        machine.release_plane("activation_scales", 1)
    released = next(i for i in range(46, len(other)) if other[i].banks & 3 == 0)
    claimed = next(i for i in range(released, len(other)) if other[i].banks & 3 == 1)
    assert released < claimed and other[-1].available & 1
    machine.release_plane("activation_scales", 0)
    machine.begin_plane(2, op, second)
    machine.complete_plane(2)
    assert len(machine.planes["activation_scales"]) == 16


def test_zero_length_cannot_prove_completion(loader, spec):
    with pytest.raises(ValueError, match="invalid plane"):
        resolve(spec, 256, 0)
    states, = run(loader, [[Tick(command=1, rs1=256)] + [Tick()] * 25])
    assert states[0].enqueued and not any(s.written or s.request for s in states)
    assert not states[-1].busy
    # The old implementation enters idle before decrementing its pending count.
    assert states[-1].landed == (14 if loader[0] == "cluster" else 15)
