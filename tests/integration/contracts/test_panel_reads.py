"""Compare the declared read windows with one isolated, age-ordered register bank."""

import hashlib
import itertools
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts.hardware.tiles import PanelReads
from tests.integration.contracts.chisel import build, template
from tests.integration.contracts.test_native_streams import pinned
from tests.integration.contracts.test_native_tiles import HARNESS, geometry


def sources():
    if "MERLIN_TEST_TILE_BACKEND" not in os.environ:
        pytest.skip("set MERLIN_TEST_TILE_BACKEND to the pinned src/main/scala/backend directory")
    root = pinned("MERLIN_TEST_KODIAK_DECODER", "kodiak", "saturn-vectors")
    backend = Path(os.environ["MERLIN_TEST_TILE_BACKEND"])
    pins = json.loads(Path("examples/designs/kodiak/provenance/sources.json").read_bytes())
    core = pins["sources"]["saturn-vectors"]
    extra = pins["reference_replay"]["saturn-vectors"]
    assert core["revision"] == extra["revision"]
    bodies = {Path(p).stem: (root / p).read_text() for p in core["sha256"] if p.endswith(".scala")}
    for path, digest in extra["sha256"].items():
        raw = (backend / Path(path).name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        bodies[Path(path).stem] = raw.decode()
    return template(HARNESS / "Hazard.scala.in", bodies)


@pytest.fixture(scope="module", params=("original", "hold_until_last"))
def bank(request, tmp_path_factory):
    probe = sources()
    tile = geometry("kodiak")
    assert (tile.vector.register_bits, tile.vector.dlen) == (512, 256)
    if request.param == "hold_until_last":
        # Causal control on the temporary fragment only. No upstream files are changed.
        update = "rvs1_mask := rvs1_mask & ~UIntToOH(io.rvs1.bits.eg)"
        assert probe.count(update) == 1
        probe = probe.replace(update, "when (!macc || col_idx_tail) { " + update + " }")
        tile = replace(tile, unit=replace(tile.unit, panel_reads=PanelReads("rhs", "last", "last")))
    out = tmp_path_factory.mktemp("register-bank")
    (out / "Hazard.scala").write_text(probe)
    build(out, HARNESS, "probe.HazardEmit", "Hazard")
    return out / "objHazard/VHazard", tile, request.param


def trials(pending):
    # In the older-write experiment only beat 1 can wait for the second
    # right group. A different run drives read port backpressure on any beat.
    for a, b in itertools.product(range(32), repeat=2):
        for dest, beat in itertools.product((a, b, (a + 1) % 32), (1,) if pending else range(4)):
            for wrap, present, blocked in itertools.product(range(2), repeat=3):
                yield a, b, dest, beat, wrap, present, blocked, int(pending)


@pytest.mark.parametrize("pending", [False, True], ids=["read_stall", "older_write"])
def test_stalled_read_with_younger_load(bank, pending):
    rtl, tile, variant = bank
    data = "".join(" ".join(map(str, t)) + "\n" for t in trials(pending))
    rows = subprocess.check_output([rtl], input=data, text=True, timeout=60).splitlines()
    assert len(rows) == (24576 if pending else 98304)
    changed = 0
    for trial, output in zip(trials(pending), rows, strict=True):
        a, b, dest, beat, _, present, blocked, _ = trial
        mask, left, right, write, war, fired, value = map(int, output.split())
        assert (left, right, write) == (a * 2 + beat // 2, b * 2 + beat % 2, dest * 2 + beat // 2)
        groups = tile.read_windows(a, b)
        protected = sum(1 << (g.register * 2 + g.group) for g in groups if beat <= g.protected_through)
        assert mask == protected
        assert war == bool(protected & (1 << write))
        assert fired == (present and not war)
        at_risk = any(beat in g.exposed and g.register == dest and g.group == beat // 2 for g in groups)
        assert value == (0x22 if present and blocked and at_risk else 0x11)
        changed += value != 0x11
    assert changed == (0 if variant == "hold_until_last" else 1984 if pending else 3968)
