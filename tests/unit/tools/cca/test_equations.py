"""Independent static compute forms and command-stream evidence."""

from types import SimpleNamespace

from merlin.contracts.indexed import Axis, Equation, Tensor, max_zero
from merlin.contracts.isa.semantics import describe
from merlin.contracts.kernels import Kernel, identity
from merlin.tools.cca import schedule


def _stream(*, mapping="clip", width=5, policy="exact", ambiguous=False, declared=(), complete=True):
    axis = Axis("lane", width)
    x, y = (Tensor(name, (width,), "i8") for name in ("x", "y"))
    equation = Equation(y[axis], max_zero(x[axis]), policy)
    kernel = Kernel(mapping, equation, "STEP", ("a",), "b")
    bindings = {mapping: kernel.record()}
    if ambiguous:
        bindings["alternate"] = kernel.record()
    design = SimpleNamespace(
        software={"indexed": bindings},
        isa={"instructions": [{"id": "STEP", "operand_domains": [], "operands": []}]},
    )
    spec = {"names": {"issue": "STEP"}, "semantics": {"instructions": describe(design)}}
    event = {"name": "issue", "pc": 40, "operands": {}, "effects": {}}
    lift = {"target": {"spec": spec}, "compiler": {"math_matches": declared}, "program": {},
            "events": [dict(event, seq=i) for i in range(2)], "status": {"commands": 2}}
    result = {"path": {"complete": complete}, "barriers": [], "hardware_loop_launches": []}
    result["schedule"] = schedule.project(lift, {40: {"role": "compute"}}, result, [])
    source = {"site": "gate", "mapping": mapping, "equation_sha256": identity(equation), "operation": equation.op}
    return result, source


def test_declared_equation_joins_lifted_form_without_assuming_execution():
    expert, source = _stream()
    compiler, _ = _stream(declared=[source])
    row = compiler["schedule"]["indexed"]
    assert row["declarations"][0]["status"] == "candidate_observed"
    assert row["declarations"][0]["candidates"][0]["first_event"] == 0
    assert row["forms"][0]["count"] == 2
    comparison = schedule.compare(compiler, expert)["indexed"]
    assert comparison == {"status": "same_candidates", "different_multisets": [],
                          "same_order": True, "equivalence": "unverified"}
    renamed, _ = _stream(mapping="positive")
    assert schedule.compare(compiler, renamed)["indexed"] == comparison


def test_unresolved_and_changed_signatures():
    expert, source = _stream()
    for options in ({"ambiguous": True}, {"complete": False}):
        candidate, _ = _stream(**options, declared=[source])
        assert schedule.compare(candidate, expert)["indexed"]["status"] == "inconclusive"
        assert candidate["schedule"]["indexed"]["declarations"][0]["status"] == "inconclusive"
    for field, options in (("shape", {"width": 6}), ("policy", {"policy": "truncate"})):
        changed, other = _stream(**options, declared=[source])
        comparison = schedule.compare(changed, expert)["indexed"]
        assert comparison["different_multisets"] == [field, "equation"]
        assert comparison["status"] == "declaration_disagreement"
        assert changed["schedule"]["indexed"]["declarations"][0]["status"] == "absent"
        multiple, _ = _stream(declared=[source, other])
        assert multiple["schedule"]["indexed"]["declarations"][0]["status"] == "ambiguous_declaration"
        assert schedule.compare(multiple, expert)["indexed"]["status"] == "inconclusive"
