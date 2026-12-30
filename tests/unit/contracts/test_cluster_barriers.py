"""Participants, slot ownership and generations must agree across all cores."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.divergence import BlockLimits
from merlin.contracts.isa.encoding import encode
from merlin.testgen.qualification.masks import qualify_cluster
from merlin.verification.warp_block import WarpBlock


@pytest.fixture(scope="module")
def cluster():
    (system,), _ = load_systems(Path("examples/designs/radiance/spec"))
    return system, load_design("examples/designs/muon/spec")


def arrive(block, wid, slot, count, phase=0):
    cpu = block.warps[wid].cpu
    cpu.registers["scalar_register", 1] = (slot,) * cpu.warp.width
    cpu.registers["scalar_register", 2] = (count,) * cpu.warp.width
    word = encode(cpu.modes, "NU_SYNC_WARPS", {"rs1": 1, "rs2": 2})
    return block.barrier(wid, word, ready={}, generation=phase)


def test_no_implicit_sharing_or_count_truncation():
    limits = BlockLimits(3, 5, 4)
    with pytest.raises(ValueError, match="scope"):
        limits.barrier(2, 1, (0, 2), cores=2)
    shared = replace(limits, barrier_scope="cluster")
    state = shared.barrier(2, 1, (0, 2, 5), cores=3)
    for i in (2, 0):
        assert not state.arrive(i, 0)
    assert state.arrive(5, 0)
    for invalid in ((0, 2, 6), (0, 1, 2, 3, 4), (0, 2, 2)):
        with pytest.raises(ValueError):
            shared.barrier(2, 1, invalid, cores=3)
    with pytest.raises(ValueError, match="scope"):
        replace(limits, barrier_scope="unknown")


def test_cluster_handoff_binds_the_issuer_and_instruction(cluster):
    system, design = cluster
    with pytest.raises(ValueError, match="uniform"):
        WarpBlock(design, [1] * 3, cluster=system)
    with pytest.raises(ValueError, match="occupancy"):
        WarpBlock(design, [1] * 18, cluster=system)
    with pytest.raises(ValueError, match="wrong cluster issuer"):
        WarpBlock(load_design("examples/designs/vortex/spec"), [1, 1], cluster=system)
    wrong = replace(system.fabric.collective, instruction="SW_SHARED")
    with pytest.raises(ValueError, match="barrier instruction"):
        replace(system, fabric=replace(system.fabric, collective=wrong))
    renamed = replace(system, name="bridge", cores=tuple(replace(core, name=f"unit{i}")
                                                       for i, core in enumerate(system.cores)))
    assert qualify_cluster(renamed, design) == qualify_cluster(system, design)
    receipt = qualify_cluster(renamed, design)
    assert receipt["physical_slots"] == 16 and receipt["portable_slots"] == 8
    assert [(row["slot"], row["participants"]) for row in receipt["cases"]] == [(0, 2), (7, 2), (0, 16), (7, 16)]
    assert not receipt["memory_visibility_checked"] and not receipt["device_executed"]


def test_disjoint_groups_cannot_share_one_physical_counter(cluster):
    system, design = cluster
    block = WarpBlock(design, (1, 3, 1, 3), cluster=system)
    assert block.cores == ("core0", "core1") and block.warps_per_core == 2
    block.bind(0, 4, (0, 1))
    with pytest.raises(ValueError, match="retire"):
        block.bind(0, 4, (2, 3))
    with pytest.raises(ValueError, match="aliases"):
        block.bind(1, 4, (2, 3))
    block.bind(0, 5, (2, 3))
    assert not arrive(block, 0, 4, 2).released
    with pytest.raises(ValueError, match="unexpected warp"):
        arrive(block, 2, 4, 2)
    assert not arrive(block, 2, 5, 2).released
    assert arrive(block, 1, 4, 2).released == {0, 1} and block.waiting == {2}
    assert arrive(block, 3, 5, 2).released == {2, 3}
    block.retire(0)
    block.bind(0, 4, (0, 2))
    with pytest.raises(ValueError, match="phase"):
        arrive(block, 0, 4, 2)
    assert not arrive(block, 0, 4, 2, 1).released
    for count in (0, 1, 8, 16, 17, 32):
        with pytest.raises(ValueError, match="arrival count"):
            arrive(block, 2, 4, count, 1)
    for slot in (8, 16, 20):
        with pytest.raises(ValueError, match="noncanonical"):
            arrive(block, 2, slot, 2, 1)
    assert block.waiting == {0}
    assert arrive(block, 2, 4, 2, 1).released == {0, 2}
    block.finish()
