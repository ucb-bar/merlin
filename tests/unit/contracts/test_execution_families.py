"""Independent execution geometry and cross-view binding checks."""

from fractions import Fraction
from pathlib import Path

import pytest

from examples.designs.rvv.spec import config, sw
from merlin.contracts.authored import _load_bundled, load_systems
from merlin.contracts.dataflow import Engine, dataflow, validate
from merlin.contracts.hardware.components import Component
from merlin.contracts.hardware.divergence import LanePredicate, MaskTrace, Warp
from merlin.contracts.hardware.families import describe, read_family
from merlin.contracts.hardware.lanes import SIMD, Activity, ScalableVector, Vector
from merlin.contracts.io import load_design, write_design
from merlin.testgen.qualification.lanes import component_probes, probes
from merlin.testgen.qualification.resources import describe as resources


def test_shared_grouping_keeps_tail_positions() -> None:
    unit = SIMD(3)
    vector = Vector(8, simd=unit)
    group = Warp(8, 2, first="smaller", simd=unit)
    active = 0b11000101
    trace = MaskTrace(group, active)
    assert vector.activity(active) == trace.activity
    assert unit.groups(trace.activity) == (5, 0, 3)
    assert unit.groups(vector.activity()) == (7, 7, 3)
    assert trace.activity.preserved == 0b00111010
    assert read_family(describe(group)) == group
    assert read_family(describe(vector)) == vector
    assert describe(Warp(32)) == {"family": "simt", "threads": 32}
    with pytest.raises(ValueError, match="unspecified"):
        MaskTrace(Warp(32), 1)
    with pytest.raises(ValueError, match="overlapping"):
        Activity(3, 4, 4)
    with pytest.raises(ValueError, match="masks"):
        vector.activity(256)


def test_fractional_groups_and_balanced_final_iterations() -> None:
    vector = ScalableVector(registers=16)
    small = vector.mode(register_bits=64, element_bits=8, group=Fraction(1, 2))
    assert small.capacity == 4 and tuple(small.registers(15)) == (15,)
    assert small.activity(3, start=1, predicate=0b101, tail_agnostic=True) == Activity(8, 4, 248)
    assert small.activity(3, start=1, predicate=0b101, mask_agnostic=True) == Activity(8, 4, 2)
    for start, length in ((0, 0), (3, 3), (7, 3)):
        assert small.activity(length, start=start, tail_agnostic=True, mask_agnostic=True) == Activity(8, 0)
    assert [list(small.balanced_lengths(n)) for n in (0, 4, 5, 7, 8, 23)] == [[0], [4], [3, 4], [4], [4], [4]]
    large = vector.mode(register_bits=128, element_bits=16, group=4)
    assert large.capacity == 32 and tuple(large.registers(12)) == (12, 13, 14, 15)
    for n in (-1, 3, 16):
        with pytest.raises(ValueError, match="group"):
            large.registers(n)
    with pytest.raises(ValueError, match="length"):
        small.activity(5)
    with pytest.raises(ValueError, match="whole elements"):
        vector.mode(register_bits=64, element_bits=32, group=Fraction(1, 4))


def test_mask_partitions_against_independent_lane_loop() -> None:
    mode = ScalableVector(8).mode(register_bits=40, element_bits=8)
    for start in range(7):
        for length in range(6):
            for predicate in range(32):
                for mask, tail in ((True, False), (False, True), (True, True), (False, False)):
                    state = mode.activity(length, start=start, predicate=predicate,
                                          mask_agnostic=mask, tail_agnostic=tail)
                    for lane in range(5):
                        bit = 1 << lane
                        if start >= length or lane < start:
                            expected = state.preserved
                        elif lane >= length:
                            expected = state.agnostic if tail else state.preserved
                        elif predicate & bit:
                            expected = state.active
                        else:
                            expected = state.agnostic if mask else state.preserved
                        assert expected & bit


def test_engine_family_is_checked_and_serialized(tmp_path: Path) -> None:
    engine = Engine("math", ("sum",))
    flow = dataflow(engine.on(Warp(16, simd=SIMD(4)))).record()
    assert flow["families"]["math"] == {"family": "simt", "threads": 16, "simd_lanes": 4}
    with pytest.raises(ValueError, match="conflicting"):
        dataflow(engine.on(Warp(16)), engine.on(Vector(16))).record()
    with pytest.raises(ValueError, match="engines"):
        validate(dict(flow, families={"other": describe(Vector(2))}), {"sum"})
    for invalid in ({"family": "vector", "elements": 8, "registers": 12},
                    {"family": "vector", "elements": True}, {"family": "simt", "threads": 0}):
        with pytest.raises(ValueError):
            validate(dict(flow, families={"math": invalid}), {"sum"})

    design = load_design(write_design(load_design("examples/designs/atlas/spec"), tmp_path / "snapshot"))
    report = resources(design)["lane_probes"]["vpu"]
    assert report["declaration"] == {"family": "vector", "elements": 32, "simd_lanes": 16}
    assert report["cases"][0]["simd_groups"] == ["0xffff", "0xffff"]
    design.software["dataflow"]["families"]["vpu"]["elements"] = 16
    with pytest.raises(ValueError, match="logical vector width"):
        design.validate()


def test_instance_probes_require_the_matching_engine() -> None:
    design = _load_bundled(Path(sw.__file__).parent)
    assert resources(design)["lane_probes"]["vector"]["requires"] == "selected vector mode"
    first, second = (load_systems(Path("examples/designs") / name / "spec")[0][0] for name in ("kodiak", "iris"))
    for system, width in ((first, 64), (second, 32)):
        component = system.cores[0].components[0]
        row = component.record()
        assert row["families"]["vector"]["registers"] == 32
        assert row["vector_modes"]["vector"]["capacity"] == width
        report = component_probes(component)["vector"]
        assert [c["case"] for c in report["cases"]] == ["length_0", "length_1", f"length_{width-1}", f"length_{width}"]
    with pytest.raises(ValueError, match="matching scalable"):
        Component.bind("vector", design, modes={"nonexistent": config.RVV.mode(register_bits=512, element_bits=8)})
    group = Warp(7, 2, first="smaller", simd=SIMD(4), selection=LanePredicate(0, fallback=True))
    assert {c["case"]: c["active"] for c in probes(group)["cases"]} == {
        "all_threads": "0x7f", "predicate": "0x2a", "predicate_inverted": "0x55", "empty_selection": "0x7f",
        "first_path": "0x1", "second_path": "0x7e", "reconverged": "0x7f",
    }
    assert probes(Warp(7))["requires"] == "divergence policy"


def test_equal_capacity_does_not_establish_equal_vector_mode() -> None:
    from merlin.contracts.hardware.components import Core, System

    design = _load_bundled(Path(sw.__file__).parent)

    def system(element_bits: int, group: int) -> System:
        selected = config.RVV.mode(register_bits=256, element_bits=element_bits, group=group)
        engine = Component.bind("vector", design, modes={"vector": selected})
        return System("one", (Core("core", (engine,)),))

    difference = system(16, 2).compare(system(8, 1))
    assert difference["work"][0]["sources"][0]["action"] == "review_contract"
