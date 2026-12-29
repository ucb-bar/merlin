from types import SimpleNamespace

import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import regions
from merlin.contracts import load_design
from merlin.oot import designs
from merlin.oot.grading import code_growth

GEMMINI = load_design(designs.root() / "gemmini/spec")
MANIFEST = SimpleNamespace(accepts=("dispatch", "dispatch_batched", "dispatch_tile", "dispatch_region"),
                           region_mappings=tuple(GEMMINI.software["region_mappings"]), outlined_dispatches=True,
                           target="gemmini")


def test_every_form_and_region_row_has_one_computation_at_any_size():
    found = code_growth.computations(GEMMINI, MANIFEST)
    assert set(found) == {"dispatch", "dispatch_batched", *GEMMINI.software["region_mappings"]}
    for name, program in found.items():
        small, large = (ir.parse(program(side).text) for side in (17, 65))
        assert [op.name for op in small.walk()] == [op.name for op in large.walk()]
        if name in GEMMINI.software["region_mappings"]:
            body = next(op for op in small.walk() if "merlin.placement" in op.attributes).body.block
            decoded = regions.decode(GEMMINI, body)
            assert next(iter(regions.matches(GEMMINI, decoded, [arg.type for arg in body.args]))) == name


@pytest.mark.parametrize("sizes,passed,said", [
    ((1000, 2000), True, "2.00 times"), ((1000, 2001), False, "counted loops"),
    ((1000, "compile: timed out"), False, "side 513: compile: timed out"),
])
def test_the_large_program_may_hold_twice_the_code(sizes, passed, said, monkeypatch, tmp_path):
    monkeypatch.setattr(code_growth, "load", lambda _: MANIFEST)
    monkeypatch.setattr(code_growth, "resolve", lambda _: None)
    monkeypatch.setattr(code_growth, "_size", lambda _repo, _manifest, _plan, program, *_: sizes["513" in program.text])
    checks = code_growth.check(tmp_path, tools=object())
    assert len(checks) == 6 and all(check["passed"] is passed and said in check["detail"] for check in checks)


def test_the_task_states_the_limit_and_the_sizes():
    task = (designs.root().parent / "experiments/gemmini/functional/task.md").read_text()
    small, large = code_growth.TILES
    assert f"every dimension is {small} tiles and one element, then {large} tiles" in task
    assert f"at most {code_growth.LIMIT} times the bytes" in task
