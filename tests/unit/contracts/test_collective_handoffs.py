"""A barrier count must agree with the launch, even if both are individually legal."""

from pathlib import Path

import pytest

from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.mailbox import Access
from merlin.verification.handoffs import check_collectives


@pytest.fixture(scope="module")
def system():
    (profile,), _ = load_systems(Path("examples/designs/radiance/spec"))
    return profile


def example(system):
    profile = system.fabric.collective
    return f'''module attributes {{
      radiance.profile = "{profile.profile}", radiance.profile_sha256 = "{profile.sha256}"
    }} {{
      func.func @exchange(%args: !llvm.ptr, %x: memref<4xf32>) -> tensor<4xf32> {{
        "mx_gemmini.readout_to_smem"(%x) {{site_id = "score"}} : (memref<4xf32>) -> ()
        "mx_gemmini.wait"() {{site_id = "score"}} : () -> ()
        "muon.smem_fence"() : () -> ()
        "muon.barrier"() {{barrier_id = 1 : i32, num_warps = 8 : i32}} : () -> ()
        "muon.launch"(%args) {{warps_per_core = 4 : i32}} : (!llvm.ptr) -> ()
        "muon.barrier"() {{barrier_id = 2 : i32, num_warps = 8 : i32}} : () -> ()
        "muon.smem_fence"() : () -> ()
        %y = bufferization.to_tensor %x restrict : memref<4xf32> to tensor<4xf32>
        func.return %y : tensor<4xf32>
      }}
    }}'''


def test_profile_bound_collective(system):
    text = example(system)
    result = check_collectives(system, text)
    assert result["barrier"] == {"instruction": "NU_SYNC_WARPS", "scope": "cluster",
                                  "physical_slots": 16, "portable_slots": 8}
    assert result["sites"] == [{"function": "exchange", "site": "score", "cores": 2, "warps_per_core": 4, "participants": 8}]
    assert not result["buffer_identity_verified"] and not result["device_executed"]
    for before, after, reason in (
        ("num_warps = 8 : i32", "num_warps = 8 : index", "missing integer"),
        ("num_warps = 8", "num_warps = 1", "participating"),
        ("num_warps = 8", "num_warps = 16", "participating"),
        ("warps_per_core = 4", "warps_per_core = 9", "occupancy"),
        ("barrier_id = 2", "barrier_id = 16", "slot"),
        ("barrier_id = 2", "barrier_id = 8", "slot"),
        ("smem_fence", "fence", "order"),
        ('"score"', '"other"', "site"),
        ("single-cluster-full-mx", "other", "profile"),
        ('"mx_gemmini.wait"()', '"other.call"() : () -> ()\n "mx_gemmini.wait"()', "order"),
        ('"muon.launch"', '"other.launch"', "order"),
    ):
        with pytest.raises(ValueError, match=reason):
            check_collectives(system, text.replace(before, after, 1))


def test_word_order_and_completion_are_independent(system):
    box = system.fabric.mailbox
    writes = tuple(Access("SW_SHARED", offset, value)
                   for offset, value in zip((16, 20, 24, 28, 0), (1, 2, 3, 4, 0x3620B07B), strict=True))
    fences = (Access("FENCE_RW"), Access("FENCE_SHARED"))
    busy = Access("LW_SHARED", 32, 1)
    done = Access("LW_SHARED", 32, 0)
    assert box.completed(writes * 2 + fences + (busy, busy, done)) == ((0x3620B07B, 2**33 + 1, 2**34 + 3),) * 2
    for wrong in (writes + fences + (busy,), writes + fences[::-1] + (done,),
                  writes[1:] + fences + (done,), writes + (done,), writes + fences + (Access("LW_SHARED", 32),),
                  writes + fences + (Access("LW_SHARED", 16, 0),)):
        with pytest.raises(ValueError):
            box.completed(wrong)


@pytest.mark.parametrize("split", [
    """cf.cond_br %flag, ^left, ^right
      ^left:
        {wait}
        cf.br ^join
      ^right:
        {other}
        cf.br ^join
      ^join:""",
    """scf.if %flag {{
          {wait}
          scf.yield
        }} else {{
          {other}
          scf.yield
        }}""",
])
def test_check_both_paths_at_join(system, split):
    text = example(system).replace("@exchange(", "@exchange(%flag: i1, ")
    wait = next(line for line in text.splitlines() if "mx_gemmini.wait" in line)
    joined = text.replace(wait, split.format(wait=wait, other=wait))
    result = check_collectives(system, joined)
    assert len(result["sites"]) == 1 and result["checked_sequences"] == 2
    with pytest.raises(ValueError, match="order"):
        check_collectives(system, text.replace(wait, split.format(wait=wait, other="")))
    with pytest.raises(ValueError, match="different site"):
        check_collectives(system, text.replace(wait, split.format(wait=wait, other=wait.replace("score", "next"))))


def test_outstanding_work_cannot_spin_or_skip(system):
    text = example(system).replace("@exchange(", "@exchange(%flag: i1, ")
    wait = next(line for line in text.splitlines() if "mx_gemmini.wait" in line)
    loop = """cf.br ^spin
      ^spin:
        cf.cond_br %flag, ^spin, ^ready
      ^ready:
    """
    with pytest.raises(ValueError, match="outstanding"):
        check_collectives(system, text.replace(wait, loop + wait))
    begin = text.index('"mx_gemmini.readout')
    end = text.index("%y =")
    with pytest.raises(ValueError, match="without a completed"):
        check_collectives(system, text[:begin] + "scf.if %flag {\n" + text[begin:end] + "scf.yield\n}\n" + text[end:])


def test_nested_loop_can_repeat_whole_handoff(system):
    text = example(system).replace(" -> tensor<4xf32>", "")
    begin = text.index('"mx_gemmini.readout')
    end = text.index("func.return")
    body = text[begin:end]
    loop = """%lb = arith.constant 0 : index
        %ub = arith.constant 8 : index
        %s = arith.constant 1 : index
        scf.for %i = %lb to %ub step %s {
          scf.for %j = %lb to %ub step %s {
    """
    nested = text[:begin] + loop + body + "}\n}\nfunc.return\n} }"
    assert check_collectives(system, nested)["checked_sequences"] == 1
