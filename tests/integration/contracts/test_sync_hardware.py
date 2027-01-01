"""Two isolated synchronization pipelines, shared counters and observed queue/flush inputs."""

import json
import os
import subprocess

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_systems
from merlin.contracts.isa.encoding import encode
from merlin.verification.warp_block import WarpBlock
from tests.integration.contracts.chisel import build, pinned_sources, template
from tests.integration.contracts.test_native_mailbox import DESIGN, HARNESS


@pytest.fixture(scope="module")
def observations(tmp_path_factory):
    source = os.getenv("MERLIN_TEST_MAILBOX_SIMT")
    if not source:
        pytest.skip("set MERLIN_TEST_MAILBOX_SIMT to a repository with the pinned synchronization hardware")
    pin = json.loads((DESIGN / "provenance/sources.json").read_bytes())["capacity_review"]["radiance"]
    sources = pinned_sources(source, pin)
    directory = tmp_path_factory.mktemp("sync")
    (directory / "SyncProbe.scala").write_text(template(HARNESS / "SyncProbe.scala.in", sources))
    build(directory, HARNESS, "probe.Emit", "SyncProbe")
    out = subprocess.check_output([directory / "objSyncProbe/VSyncProbe"], text=True, timeout=30)
    return out.splitlines()


def test_counter_broadcast_and_encoded_arrivals(observations):
    (cluster,), _ = load_systems(DESIGN / "spec")
    design = load_design("examples/designs/muon/spec")
    name = cluster.fabric.collective.instruction
    issuer = cluster.component(cluster.fabric.issuer)
    barrier = dict(issuer.barriers)[name]
    word = encode(design.isa["instructions"], name, {barrier.selector: 1, barrier.count: 2})
    releases = {}
    for line in observations:
        if line.startswith("release "):
            slot, n, phase, left, right = map(int, line.split()[1:])
            assert (slot, n, phase) not in releases
            releases[slot, n, phase] = left | right << 8
    assert len(releases) == 512
    arrivals = encoded = 0
    for count in range(1, 17):
        block = WarpBlock(design, [1] * 16, cluster=cluster)
        assert block.warps_per_core == 8 and block.limits.barrier_ids == 16 and barrier.slots == 8
        ids = tuple((i % 2) * 8 + i // 2 for i in range(count))
        for slot in range(block.limits.barrier_ids):
            block.bind(0, slot, ids)
            for phase in (0, 1):
                for i, wid in enumerate(ids[::1 if phase == 0 else -1]):
                    cpu = block.warps[wid].cpu
                    if slot < barrier.slots:
                        cpu.registers["scalar_register", 1] = (slot,) * cpu.warp.width
                        cpu.registers["scalar_register", 2] = (count,) * cpu.warp.width
                        result = block.barrier(wid, word, ready={}, generation=phase)
                        encoded += 1
                    else:
                        # Hardware-only IDs have no portable task encoding.
                        result = block.arrive(wid, 0, slot, phase)
                    expected = releases[slot, count, phase] if i == count - 1 else 0
                    assert sum(1 << w for w in result.released) == expected
                    arrivals += 1
        block.finish()
    assert (arrivals, encoded) == (4352, 2176)


def test_flush_snapshots_and_writeback(observations):
    block = WarpBlock(load_design("examples/designs/muon/spec"), [1] * 8)
    queue, = block.fences

    def issue(wid, name="FENCE_RW"):
        word = encode(block.warps[wid].cpu.modes, name, {})
        return block.issue(wid, word, 0x8000 + block.warps[wid].stride * wid)

    expected = [int(line.split()[1]) for line in observations if line.startswith("batch ")]
    assert expected == [3, 28]
    empty = {"global": True, "shared": True}
    requests = [issue(0), issue(1)]
    for space in empty:
        with pytest.raises(ValueError, match="drained"):
            queue.start(0, empty={**empty, space: False})
    first = queue.start(0, empty=empty)
    # A request sampled on the same edge as the start belongs to the next batch.
    requests.extend((issue(2), issue(3)))
    queue.complete(first)
    requests.append(issue(4))
    assert queue.completed == {0, 1}
    second = queue.start(2, empty=empty)
    assert [sum(1 << w for w in batch.warps) for batch in (first, second)] == expected
    queue.complete(second)
    assert block.waiting == {0, 1, 2, 3, 4}
    assert [queue.retire(i) for i in range(5)] == requests

    request = issue(6, "FENCE_I")
    data = queue.start(6, empty=empty)
    assert data.phase == "data"
    queue.complete(data)
    assert 6 not in queue.completed
    fetch = queue.start(6, empty={})
    assert fetch.phase == "fetch"
    queue.complete(fetch)
    assert queue.retire(6) == request
    shared = issue(5, "FENCE_SHARED")
    assert queue.start(5, empty={"shared": True}) is None
    assert queue.retire(5) == shared
    block.finish()


def test_sweep_and_external_acknowledgements(tmp_path):
    source = os.getenv("MERLIN_TEST_MAILBOX_SIMT")
    if not source:
        pytest.skip("set MERLIN_TEST_MAILBOX_SIMT to the pinned hardware source tree")
    pin = json.loads((DESIGN / "provenance/sources.json").read_bytes())["capacity_review"]["radiance"]
    sources = pinned_sources(source, pin)
    assert "nSets = 64" in sources["RadianceConfigs"].split("object L0dCacheConfig")[1].split(")")[0]
    assert "nWays = 1" in sources["RadianceConfigs"].split("object L0dCacheConfig")[1].split(")")[0]
    assert "new TLULNBDCache" in sources["MuonTile"]
    assert "new MuonNonBlockingDCache" in sources["TLNBDCache"]
    assert "node.done := RegNext(node.start, false.B)" in sources["CyclotronTLMem"]
    (tmp_path / "SweepProbe.scala").write_text(template(HARNESS / "SweepProbe.scala.in", sources))
    build(tmp_path, HARNESS, "probe.Emit", "SweepProbe")
    output = subprocess.check_output([tmp_path / "objSweepProbe/VSweepProbe"], text=True, timeout=30)
    rows = {}
    for line in output.splitlines():
        if line.startswith("sweep "):
            pattern, pressure, sweeps, reads, clears, writes, acks, peak = map(int, line.split()[1:])
            # Empty, alternating clean permissions, dirty, dirty tail, mixed.
            assert (clears, writes) == [(0, 0), (64, 0), (64, 64), (1, 1), (48, 16)][pattern]
            assert reads == 64 * sweeps and writes == acks
            assert peak <= 4
            if pressure == 2 and pattern in (2, 4):
                assert peak == 4
            rows[pattern, pressure, sweeps] = (reads, clears, writes)
    assert len(rows) == 30
    assert tuple(map(sum, zip(*rows.values(), strict=True))) == (2880, 1062, 486)

    block = WarpBlock(load_design("examples/designs/muon/spec"), [1])
    for name in ["FENCE_RW", "FENCE_I"]:
        instruction = encode(block.warps[0].cpu.modes, name, {})
        request = block.issue(0, instruction, 0)
        port, = block.fences
        sweep = port.start(0, empty={"global": True, "shared": True})
        assert sweep.spaces == sweep.acquire == ("global",)
        port.complete(sweep)
        if name == "FENCE_I":
            port.complete(port.start(0, empty={}))
        assert port.retire(0) == request
    block.finish()
