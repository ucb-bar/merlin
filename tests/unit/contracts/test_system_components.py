from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from examples.designs.rvv.spec import config, nums, sw
from merlin.contracts.authored import _load_bundled, load_systems
from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.io import load_design, write_design
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.kernels import identity
from merlin.contracts.model import Design
from merlin.contracts.structure import component_specs
from merlin.testgen.qualification.indexed import evaluate

SPEC = Path(sw.__file__).parent


def test_active_slice_and_incremental_work(tmp_path: Path) -> None:
    design = load_design(write_design(_load_bundled(SPEC), tmp_path / "snapshot"))
    base, one, two = (load_systems(SPEC.parents[1] / name / "spec")[0][0] for name in ("saturn", "kodiak", "iris"))
    cfg = config.CONFIG
    vector = nums.RvvMath.lanes(vl=cfg.vl, sew=cfg.sew)[0]
    product = one.component("matrix").equations[0]
    assert one.candidates(vector) == ("compute0", "compute1")
    assert two.candidates(vector) == ("hart0", "hart1", "hart2")
    assert two.candidates(vector, product) == ("hart0", "hart1")
    assert not base.candidates(product)
    assert one.compare(base)["work"][1]["sources"] == []
    vector_work, matrix_work = two.compare(one)["work"][:2]
    assert vector_work["sources"][0]["action"] == "retarget_geometry"
    assert matrix_work["sources"][0] == {
        "core": "compute0", "action": "replace_interface", "changed_dependencies": ["vector"],
        "changed": ["commands", "outer_accumulator", "unresolved"], "shared_equations": [identity(product)],
    }
    assert two.record()["cores"]["hart0"]["matrix"]["implementation_sha256"] is None
    assert not two.candidates(replace(vector, numerical_policy="exact"))
    # llvm-mc -triple=riscv64 -mattr=+v -show-encoding, vadd.vv v3, v1, v2
    modes = design.isa["instructions"]
    fields = {"vd": 3, "vs2": 1, "vs1": 2, "vm": 1}
    assert encode(modes, "VADD_VV", fields) == 0x021101D7
    assert decode(modes, 0x001101D7) == ("VADD_VV", {**fields, "vm": 0})
    with pytest.raises(ValueError, match="no instruction"):
        decode(modes, 0x041101D7)  # Reserved funct6.
    full = np.full(8, 127, dtype=np.int8)
    np.testing.assert_array_equal(evaluate(vector, (full, full)), np.full(8, -2, dtype=np.int8))
    x = np.array([-128, 127, -3, 4, 0, 1, 9, -1], dtype=np.int8)
    y = x[::-1]
    expected = x.astype(np.int32)[:, None] @ y.astype(np.int32)[None, :]
    np.testing.assert_array_equal(evaluate(product, (x, y)), expected)


def test_invalidation_preserves_locality_and_transitive_dependencies() -> None:
    design: Design = _load_bundled(SPEC)
    root = Component.bind("root", design)
    mid = Component.bind("middle", design, requires=("root",))
    leaf = Component.bind("leaf", design, requires=("middle",))
    other = Component.bind("independent", design)

    def system(unit: Component) -> System:
        return System("example", (Core("a", (unit, mid, leaf, other)),))

    before = system(root)
    after = system(replace(root, parameters=(("width", 2),)))
    changes = [entry["sources"][0] for entry in after.compare(before)["work"]]
    assert [c["action"] for c in changes] == [
        "retarget_geometry", "review_contract", "review_contract", "inspect_existing_source",
    ]
    assert changes[2]["changed_dependencies"] == ["root"]
    with pytest.raises(ValueError, match="missing or cyclic"):
        Core("b", (mid, leaf))
    with pytest.raises(ValueError, match="missing or cyclic"):
        system(replace(root, requires=("leaf",)))
    with pytest.raises(ValueError, match="unique"):
        Core("c", (mid, mid))
    with pytest.raises(ValueError, match="missing evidence"):
        Component("unverified", ("CMD",), ())


@pytest.mark.parametrize("spec", component_specs(Path("examples/designs")))
def test_existing_numerical_contracts_participate(spec: Path) -> None:
    from merlin.contracts.numerics.identity import contracts

    design = load_design(spec)
    expected = contracts(design)
    component = Component.bind("engine", design)
    assert expected
    assert component.record()["mappings"] == {k: v["semantics_sha256"] for k, v in expected.items()}
    system = System("test", (Core("single", (component,)),))
    assert system.candidates(*component.signatures) == ("single",)


def test_active_length_is_part_of_the_mode_contract() -> None:
    (base, _), _ = load_systems(SPEC.parents[1] / "saturn/spec")
    vector = base.component("vector")
    shorter = vector.vector_mode("vector", register_bits=512, element_bits=8, active=1)
    assert vector.record()["vector_modes"]["vector"]["active"] == 8
    assert shorter.record()["vector_modes"]["vector"]["active"] == 1
    child = base.derive("short", cores=(Core("vector", (shorter,)),))
    change = child.compare(base)["work"][0]["sources"][0]
    assert change["changed"] == ["vector_modes"]
    assert change["action"] == "review_contract"


def test_selected_mode_filters_only_incompatible_indexed_equations() -> None:
    from fractions import Fraction

    from merlin.testgen.qualification.systems import qualify_component, qualify_system

    definitions: list[Design] = []
    (base, rtl), _ = load_systems(SPEC.parents[1] / "saturn/spec", components=definitions)
    unit = rtl.component("vector")
    cfg = config.CONFIG
    eq = nums.RvvMath.lanes(vl=cfg.vl, sew=cfg.sew)[0]
    for group in (1, Fraction(1, 4), 4):
        chosen = unit.vector_mode("vector", register_bits=256, element_bits=8, active=8, group=group, dlen=128)
        mode = dict(chosen.modes)["vector"]
        assert mode.group == group and mode.capacity == 32 * group
        report = qualify_component(chosen, definitions)
        assert all(c["status"] == "checked_cpu" and c["group"] == str(group) for c in report["indexed"].values())
        assert len(report["indexed"]) == 5
        full = report["lanes"]["vector"]["cases"][-1]
        assert len(full["simd_groups"]) == max(2, int(group * 2))
        assert System("selected", (Core("worker", (chosen,)),)).candidates(eq) == ("worker",)
    for bits, length in ((8, 1), (8, 0), (8, 9), (16, 8)):
        mismatch = unit.vector_mode("vector", register_bits=256, element_bits=bits, active=length)
        assert not System("mismatch", (Core("worker", (mismatch,)),)).candidates(eq)
        rejected = qualify_component(mismatch, definitions)["indexed"]["vector/vector_add"]
        assert rejected["status"] == "blocked" and "8 active 8-bit" in rejected["reason"]
    with pytest.raises(ValueError, match="no matching component"):
        qualify_system(base, [])
    with pytest.raises(ValueError, match="no matching component"):
        qualify_component(replace(unit, commands=("drift",)), definitions)
    (standalone,), _ = load_systems(SPEC)
    pending = qualify_component(standalone.component("vector"), definitions)["indexed"]
    assert len(pending) == 5 and all(row["status"] == "blocked" for row in pending.values())


def test_datapath_and_group_are_typed_geometry() -> None:
    (_, rtl), _ = load_systems(SPEC.parents[1] / "saturn/spec")
    unit = rtl.component("vector")
    mode = dict(unit.modes)["vector"]
    assert mode.dlen == 128 and mode.bank_row(31, 1) == (3, 15)
    assert mode.bank_row(2, 0) == (0, 1)
    with pytest.raises(ValueError, match="interleaved banks"):
        unit.vector_mode(interleaved_banks=3)
    with pytest.raises(ValueError, match="unspecified"):
        dict(unit.vector_mode(dlen=None).modes)["vector"].bank_row(0, 0)
    family = dict(unit.families)["vector"]
    simple = Component("test", ("sum",), (), families=(("lanes", family),), unresolved=("example",))
    with pytest.raises(ValueError, match="first vector selection"):
        simple.vector_mode(dlen=64)
    selected = simple.vector_mode(register_bits=128, element_bits=16, active=0, group=2, dlen=64)
    striped = selected.vector_mode(interleaved_banks=2)
    assert dict(striped.modes)["lanes"].bank_row(7, 1) == (1, 7)
    assert selected.vector_mode(active=4) == simple.vector_mode(
        "lanes", register_bits=128, element_bits=16, active=4, group=2, dlen=64,
    )
    assert dict(selected.vector_mode(dlen=None).modes)["lanes"].dlen is None
    with pytest.raises(ValueError, match="unambiguous"):
        replace(selected, families=(("lanes", family), ("peer", family))).vector_mode(active=1)
    for dlen in (0, True, 3, 4, 24, 512):
        with pytest.raises(ValueError, match="datapath"):
            unit.vector_mode("vector", element_bits=8, active=8, register_bits=256, dlen=dlen)
    with pytest.raises(ValueError, match="group"):
        unit.vector_mode("vector", element_bits=8, active=8, register_bits=256, group=3)
    with pytest.raises(ValueError, match="vector_mode"):
        replace(unit, parameters=(("group", 4),))
