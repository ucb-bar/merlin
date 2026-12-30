import pytest

from merlin.contracts.hardware.divergence import MaskTrace, Rendezvous, Warp


def test_partition_and_reconvergence() -> None:
    group = Warp(6, 1, first="smaller")
    for active in range(1, 64):
        for predicate in range(64):
            trace = MaskTrace(group, active)
            marker = trace.split(predicate)
            taken = active & predicate
            other = active ^ taken
            first = trace.active
            assert marker == 0
            if taken and other:
                assert first == (taken if taken.bit_count() <= other.bit_count() else other)
                assert not trace.join(marker)
                assert first & trace.active == 0 and first | trace.active == active
            else:
                assert first == active
            assert trace.join(marker)
            assert trace.active == active
            trace.finish()


def test_nested_mask_and_unfinished_path() -> None:
    trace = MaskTrace(Warp(8, 2, first="smaller"), 0xFF)
    outer = trace.split(0x0F)
    assert trace.active == 0x0F
    inner = trace.split(0xF3)
    with pytest.raises(ValueError, match="unmatched"):
        trace.join(outer)
    with pytest.raises(ValueError, match="full"):
        trace.split(1)
    assert trace.join(trace.split(0))  # Uniform even at full depth.
    assert not trace.join(inner) and trace.active == 0x0C
    assert trace.join(inner) and trace.active == 0x0F
    assert not trace.join(outer) and trace.active == 0xF0
    with pytest.raises(ValueError, match="unfinished"):
        trace.finish()
    assert trace.join(outer) and trace.active == 0xFF
    trace.finish()
    with pytest.raises(ValueError, match="predicate"):
        trace.split(256)
    assert Warp(4, 1, "taken").partition(15, 7) == (7, 8)
    assert Warp(4, 1, "larger").partition(15, 8) == (7, 8)


def test_barrier_membership_and_phase() -> None:
    barrier = Rendezvous((0, 3))
    assert not barrier.arrive(3, 0)
    for i in (1, 3):
        with pytest.raises(ValueError, match="participant"):
            barrier.arrive(i, 0)
    with pytest.raises(ValueError, match="missing"):
        barrier.finish()
    assert barrier.arrive(0, 0)
    with pytest.raises(ValueError, match="phase"):
        barrier.arrive(0, 0)
    assert not barrier.arrive(0, 1)
    assert barrier.arrive(3, 1)
    barrier.finish()


def test_predicated_arithmetic_and_canonical_words() -> None:
    import numpy as np

    from merlin.contracts import load_design
    from merlin.contracts.hardware.families import read_family
    from merlin.contracts.hardware.lanes import Activity
    from merlin.contracts.isa.encoding import decode
    from merlin.contracts.kernels import kernels
    from merlin.testgen.qualification.indexed import evaluate_lanes

    design = load_design("examples/designs/vortex/spec")
    for word, expected in (
        (0x002081B3, "ADD"), (0x402081B3, "SUB"), (0x022081B3, "MUL"),
        (0x0002218B, "WARP_SPLIT"), (0x0012218B, "WARP_SPLIT_NOT"),
        (0x0001B00B, "WARP_JOIN"), (0x0052500B, "PRED"), (0x0052508B, "PRED_NOT"), (0x0052400B, "BAR"),
    ):
        assert decode(design.isa["instructions"], word)[0] == expected
    group = read_family(design.software["dataflow"]["families"]["threads"])
    values = (2, 3, 1, 4)
    mask = group.predicate(0b1011, values)
    assert mask == 2 and group.predicate(0b1011, values, invert=True) == 9
    assert group.predicate(9, values, fallback=0x15) == 5
    eq = next(k.equation for k in kernels(design) if k.name == "add")
    x = np.full(4, 2**31 - 1, np.int32)
    ones = np.ones_like(x)
    actual = evaluate_lanes(eq, (x, ones), -ones, Activity(4, mask))
    assert actual.tolist() == [-1, -(2**31), -1, -1]
