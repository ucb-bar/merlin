"""Public instance qualification executes contiguous producer-consumer words."""

from pathlib import Path

import pytest

from merlin.contracts.authored import load_systems
from merlin.testgen.qualification.systems import qualify_system


@pytest.mark.parametrize("target,checks", [
    ("vortex", 3), ("muon", 6), ("radiance", 12), ("rvv", 5),
    ("saturn", 5), ("iris", 15), ("kodiak", 10),
])
def test_register_chains(target, checks):
    sources = []
    systems, _ = load_systems(Path("examples/designs") / target / "spec", components=sources)
    for system in systems:
        report = qualify_system(system, sources)
        cases = [c for row in report["components"].values() for c in row.get("register_chains", {}).values()]
        assert len(cases) == checks
        for case in cases:
            assert case["design_sha256"] in {source.sha256 for source in sources}
            if target == "rvv":
                assert case["status"] == "blocked" and "unselected" in case["reason"]
            else:
                assert case["status"] == "checked_cpu" and len(case["words"]) == 2
                handoff, = case["handoffs"]
                assert handoff["producer"] == "p" and handoff["consumer"] == "q" and handoff["port"] == 0


def test_unavailable_vector_setup_blocks_slice_and_chain():
    from merlin.contracts import load_design
    from merlin.contracts.hardware.components import Component
    from merlin.contracts.isa.policy import forbid
    from merlin.testgen.qualification.systems import qualify_component
    from merlin.testgen.qualification.vectors import _setters
    from merlin.verification.vector_registers import VectorRegisters

    design = load_design("examples/designs/rvv/spec")
    setters = _setters(VectorRegisters(design, register_bits=128))
    for instruction in design.isa["instructions"]:
        if instruction["id"] in setters:
            instruction["compiler_use"] = forbid("configuration disabled")
    component = Component.bind("core", design).vector_mode("vector", register_bits=128, element_bits=8, active=8)
    row = qualify_component(component, [design])
    for key in ("indexed", "register_chains"):
        assert len(row[key]) == 5
        assert all(r["status"] == "blocked" and "setter" in r["reason"] for r in row[key].values())
