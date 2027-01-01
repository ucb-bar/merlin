"""Posted writes are private until published, even across an observed rendezvous."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_systems
from merlin.contracts.isa.encoding import encode
from merlin.verification.visibility import Visibility
from merlin.verification.warp_block import WarpBlock


def transfer(block, wid, name, bases, values=()):
    cpu = block.warps[wid].cpu
    mode = next(m for m in cpu.modes if m["id"] == name)
    args = dict.fromkeys((f["name"] for f in mode["operands"]), 0)
    args["rs1"] = 1
    args["rs2" if values else "rd"] = 2
    for reg, data in enumerate((bases, values), 1):
        if data:
            cpu.registers["scalar_register", reg] = tuple(data) + (None,) * (cpu.warp.width - len(data))
    word = encode(cpu.modes, name, args)
    return tuple(a.value for a in block.issue(wid, word, 0))


def test_cluster_rendezvous_does_not_publish():
    design = load_design("examples/designs/muon/spec")
    (cluster,), _ = load_systems(Path("examples/designs/radiance/spec"))
    block = WarpBlock(design, [1, 1], cluster=cluster, visibility=Visibility("global"))
    block.bind(0, 0, (0, 1))
    writer, reader = block.views
    block.data.update({("global", 0x10000 + i): 0 for i in range(4)})
    transfer(block, 0, "SW", [0x10000], [37])
    assert not block.arrive(0, 0, 0, 0).released
    assert block.arrive(1, 0, 0, 0).released == {0, 1}
    assert transfer(block, 0, "LW", [0x10000]) == (37,)
    assert transfer(block, 1, "LW", [0x10000]) == (0,)
    fence = encode(design.isa["instructions"], "FENCE_RW", {})
    with pytest.raises(ValueError, match="unaligned"):
        block.issue(0, fence, 4)
    block.issue(0, fence, 8)
    port = block.fences[0]
    batch = port.start(0, empty={"global": True, "shared": True})
    with pytest.raises(ValueError, match="precedes"):
        port.complete(batch)
    post, = writer.pending
    with pytest.raises(ValueError, match="unissued"):
        reader.publish(post)
    with pytest.raises(ValueError, match="unissued"):
        writer.publish(replace(post))
    writer.publish(post)
    port.complete(batch)
    port.retire(0)
    # This opt-in view models retained clean reads. The writer's flush
    # makes the bytes public and gives no proof that the reader discarded them.
    assert block.data["global", 0x10000] == 37
    assert transfer(block, 1, "LW", [0x10000]) == (0,)
    block.issue(1, fence, 8)
    port = block.fences[1]
    batch = port.start(1, empty={"global": True, "shared": True})
    assert batch.acquire == ("global",)
    port.complete(batch)
    port.retire(1)
    assert transfer(block, 1, "LW", [0x10000]) == (37,)
    block.finish()


def test_partial_overlap_and_release_cutoff():
    design = load_design("examples/designs/vortex/spec")
    block = WarpBlock(design, [1, 1], visibility=Visibility("global"))
    view, = block.views
    port, = block.fences
    transfer(block, 0, "SW", [0x10000], [0xAABBCCDD])
    block.issue(0, 0x0310000F, 4)
    transfer(block, 1, "SB", [0x10001], [0x33])
    transfer(block, 1, "SW", [0x10004], [4])
    first, second, third = view.pending
    view.publish(third)
    with pytest.raises(ValueError, match="older overlapping"):
        view.publish(second)
    with pytest.raises(ValueError, match="already published"):
        view.publish(third)
    batch = port.start(0, empty={})
    with pytest.raises(ValueError, match="precedes"):
        port.complete(batch)
    view.publish(first)
    port.complete(batch)
    port.retire(0)
    assert view.pending == (second,)
    with pytest.raises(ValueError, match="unfinished external"):
        block.finish()
    block.issue(1, 0x0230000F, 8)
    port.complete(port.start(1, empty={}))
    port.retire(1)
    assert transfer(block, 1, "LW", [0x10000]) == (0xAABB33DD,)
    assert block.data["global", 0x10001] == 0xCC
    view.publish(second)
    assert block.data["global", 0x10001] == 0x33
    block.finish()


def test_no_partial_transfer_on_unobserved_space():
    design = load_design("examples/designs/vortex/spec")
    with pytest.raises(ValueError, match="undeclared"):
        WarpBlock(design, [3], visibility=Visibility("io"))
    block = WarpBlock(design, [3], visibility=Visibility("global"))
    mode = next(m for m in design.isa["instructions"] if m["id"] == "SW")
    shared = next(w["start"] for w in mode["lane_transfer"]["space"]["windows"] if w["name"] == "shared")
    with pytest.raises(ValueError, match="outside"):
        transfer(block, 0, "SW", [0x10000, shared], [17, 19])
    assert not block.views[0].pending and not block.data
    block.finish()


@pytest.mark.parametrize(("target", "missing", "counts"), [
    ("vortex", [], [1, 2, 2, 4]), ("muon", [], [1, 2, 2, 4]),
])
def test_generated_visibility(target, missing, counts):
    from merlin.testgen.qualification.warp_fences import qualify_fences
    from merlin.testgen.qualification.warp_visibility import qualify_visibility

    design = load_design(f"examples/designs/{target}/spec")
    row = qualify_visibility(design, qualify_fences(design))["global"]
    assert row["scope"] == "hypothetical_private_views" and not row["device_executed"]
    assert row["missing"] == missing and row["width"] == 4
    assert row["status"] == ("partial" if missing else "checked_cpu")
    assert [variant["fresh"] for variant in row["variants"]] == counts
    assert all(len(v["trials"]) == 4 for v in row["variants"])
