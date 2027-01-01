"""A later flush cannot retire earlier or foreign fence requests."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_systems
from merlin.contracts.formulas import Formula
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.lane_memory import LaneFence, NoMemoryOrder
from merlin.testgen.qualification.warp_fences import qualify_fences
from merlin.verification.warp_block import WarpBlock
from merlin.verification.warp_fences import Fence, FenceQueue


def test_independent_port_serials_and_scopes():
    port = FenceQueue(2)
    rule = LaneFence(("spill", "tile"), flush=("spill",), coalesce=True)
    ready = {"spill": True, "tile": True}
    request = Fence(1, 8, "clean", rule)
    port.accept(request)
    port.accept(Fence(2, 16, "refetch", replace(rule, invalidate_fetch=True)))
    port.accept(Fence(3, 24, "single", replace(rule, coalesce=False)))
    port.accept(Fence(4, 64, "tile_drain", LaneFence(("tile",))))
    for invalid in ({"spill": True}, {"tile": True, "spill": 1}, {**ready, "extra": False}):
        with pytest.raises(ValueError, match="queue observations"):
            port.start(1, empty=invalid)
    data = port.start(1, empty=ready)
    assert data.warps == {1, 2} and data.spaces == ("spill",)
    assert port.start(4, empty={"tile": True}) is None
    assert port.completed == {4}
    with pytest.raises(ValueError, match="busy"):
        port.start(3, empty=ready)
    with pytest.raises(ValueError, match="mismatched"):
        port.complete(replace(data, core=3))
    with pytest.raises(ValueError, match="mismatched"):
        port.complete(replace(data, phase="fetch"))
    with pytest.raises(ValueError, match="not ready"):
        port.retire(1)
    port.complete(data)
    assert port.completed == {1, 4}
    with pytest.raises(ValueError, match="outstanding"):
        port.accept(request)
    assert port.retire(1) == request
    fetch = port.start(2, empty={})
    assert fetch.warps == {2} and fetch.phase == "fetch" and not fetch.spaces
    port.complete(fetch)
    port.accept(request)
    current = port.start(1, empty=ready)
    with pytest.raises(ValueError, match="stale"):
        port.complete(data)
    port.complete(current)
    with pytest.raises(ValueError, match="unfinished"):
        port.finish()
    port.complete(port.start(3, empty=ready))
    assert [port.retire(w).pc for w in range(1, 5)] == [8, 16, 24, 64]
    port.finish()


def test_cache_policy_is_typed():
    for config in ({"invalidate_fetch": 1}, {"coalesce": True}, {"drains": "tile"}, {"flush": ("other",)}):
        with pytest.raises(ValueError):
            LaneFence(**{"drains": ("tile",), **config})


def test_cluster_fences_are_per_core_and_do_not_replace_barriers():
    design = load_design("examples/designs/muon/spec")
    (cluster,), _ = load_systems(Path("examples/designs/radiance/spec"))
    block = WarpBlock(design, [1, 1], cluster=cluster)
    block.bind(0, 0, (0, 1))
    clean = encode(design.isa["instructions"], "FENCE_RW", {})
    for wid in (0, 1):
        block.issue(wid, clean, 0x80)
    left, right = block.fences
    ready = {"global": True, "shared": True}
    first, second = left.start(0, empty=ready), right.start(1, empty=ready)
    assert first.warps == {0} and second.warps == {1}
    with pytest.raises(ValueError, match="mismatched"):
        right.complete(first)
    left.complete(first)
    with pytest.raises(ValueError, match="outstanding"):
        block.arrive(0, 0, 0, 0)
    left.retire(0)
    assert not block.arrive(0, 0, 0, 0).released
    right.complete(second)
    right.retire(1)
    assert block.arrive(1, 0, 0, 0).released == {0, 1}
    block.finish()


def test_generated_fences_have_bounded_completion_witnesses():
    rows = qualify_fences(load_design("examples/designs/muon/spec"))
    assert {key: row["phases"] for key, row in rows.items()} == {
        "FENCE_RW": ["data"], "FENCE_I": ["data", "fetch"], "FENCE_SHARED": [],
    }
    assert all(row["status"] == "checked_cpu" and not row["device_executed"] for row in rows.values())
    assert rows["FENCE_SHARED"]["drain_holds"] == ["shared"]


def test_field_selected_maintenance():
    action = Formula.symbol("action")
    rule = LaneFence.ordered("local", release=action == 2, acquire=action == 1)
    mode = {"id": "maintain", "lane_fence": rule.record(), "operands": [{"name": "action"}]}
    assert LaneFence.read(mode) == rule
    with pytest.raises(ValueError, match="invalid lane fence"):
        LaneFence.read({**mode, "operands": [{"name": "wrong"}]})
    with pytest.raises(ValueError, match="fixed fence effects"):
        replace(rule, drains=("other",))
    with pytest.raises(ValueError, match="indeterminate"):
        LaneFence.ordered("local", release=action, acquire=action).resolve({"action": 2})
    with pytest.raises(NoMemoryOrder):
        rule.resolve({"action": 0})

    port = FenceQueue(0)
    with pytest.raises(ValueError, match="fence rule"):
        port.accept(Fence(0, 0, "unresolved", rule))
    port.accept(Fence(0, 0, "maintain", rule.resolve({"action": 1})))
    port.accept(Fence(1, 0, "maintain", rule.resolve({"action": 2})))
    batch = port.start(0, empty={})
    assert batch.acquire == ("local",) and not batch.spaces and batch.warps == {0}
    with pytest.raises(ValueError, match="stale"):
        port.complete(replace(batch))
    port.complete(batch)
    port.retire(0)
    batch = port.start(1, empty={})
    assert batch.spaces == ("local",) and not batch.acquire and batch.warps == {1}
    port.complete(batch)
    port.retire(1)
    port.finish()


def test_all_canonical_order_masks():
    design = load_design("examples/designs/vortex/spec")
    fences = qualify_fences(design)
    wait = fences["WSYNC"]
    assert wait["status"] == "checked_cpu" and wait["word"] == "0x700b"
    assert wait["drain_holds"] == ["pending"] and wait["phases"] == []
    row = fences["FENCE"]
    assert row["status"] == "checked_cpu" and row["without_memory_order"] == 16
    assert {(bool(case["effects"]["flush"]), bool(case["effects"].get("acquire"))): case["count"]
            for case in row["cases"]} == {(True, False): 28, (True, True): 196, (False, True): 16}
    block = WarpBlock(design, [1])
    with pytest.raises(NoMemoryOrder):
        block.issue(0, 0x0000000F, 0)
    for bit in (7, 15, 28):
        with pytest.raises(ValueError):
            block.issue(0, 0x0330000F | (1 << bit), 0)
    block.finish()
