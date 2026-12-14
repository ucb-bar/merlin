from dataclasses import replace
from operator import add, mul

from tests.assertions import raises

from merlin.compiler.global_opt.session_hoisting import split_session
from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType
from merlin.runtime.graph import link_calls


def _request():
    scalar = TensorType((), "i32", "exact")
    return KernelRequest(
        nodes=(
            SemanticNode("state", "input", (), scalar, effect="input"),
            SemanticNode("cache", "input", (), scalar, effect="input"),
            SemanticNode("weight", "input", (), scalar, effect="input"),
            SemanticNode("project", "mul", ("cache", "weight"), scalar),
            SemanticNode("prepare", "add", ("project", "cache"), scalar),
            SemanticNode("step", "add", ("state", "prepare"), scalar),
        ),
        outputs=("step", "project"),
        input_storages=(
            ("state", "external"),
            ("cache", "external"),
            ("weight", "external"),
        ),
        output_storages=("external", "external"),
        target_identity="test",
    )


def _evaluate(request, inputs):
    values = dict(inputs)
    arithmetic = {"add": add, "mul": mul}
    for node in request.nodes:
        if node.effect == "pure":
            values[node.id] = arithmetic[node.op](*(values[key] for key in node.inputs))
    return tuple(values[key] for key in request.outputs)


def test_hoisted_edges_execute_once_and_preserve_the_three_step_session():
    source = _request()
    plan = split_session(source, ("weight", "cache"))
    assert plan is not None
    plan.verify(source)
    assert plan.frontier == ("project", "prepare")
    assert plan.invariant_inputs == ("cache", "weight")
    assert plan.step.node("prepare").type == source.node("prepare").type
    assert plan.step.node("prepare").effect == "input"
    with raises(ValueError, contains="differs from the original"):
        replace(plan, frontier=tuple(reversed(plan.frontier))).verify(source)

    evaluations = []

    def prepare(values, _):
        evaluations.append("preamble")
        return _evaluate(plan.preamble, zip(("cache", "weight"), values, strict=True))

    def run_step(values, _):
        evaluations.append("step")
        keys = ("state", "cache", "weight", *plan.frontier)
        return _evaluate(plan.step, zip(keys, values, strict=True))

    calls = [("prepare", ("cache", "weight"), plan.frontier, prepare)]
    for step in range(3):
        args = (f"state{step}", "cache", "weight", *plan.frontier)
        results = (f"state{step + 1}", f"project{step + 1}")
        calls.append((f"step{step}", args, results, run_step))
    graph = link_calls(
        calls, inputs=("state0", "cache", "weight"), returns=("state3", "project3")
    )
    state, cache, weight = 7, -2, 5
    expected = state
    for _ in range(3):
        expected, projection = _evaluate(
            source, {"state": expected, "cache": cache, "weight": weight}
        )
    frame = graph.run({"state0": state, "cache": cache, "weight": weight}, None)
    assert (frame["state3"], frame["project3"]) == (expected, projection)
    assert evaluations == ["preamble", "step", "step", "step"]


def test_hoisting_respects_variant_inputs_and_storage_preservation():
    source = _request()
    assert split_session(source, ("cache",)) is None
    with raises(ValueError, contains="declared runtime inputs"):
        split_session(source, ("prepare",))
    cache = replace(source.node("cache"), attrs=(("input_retention", "reusable"),))
    reusable = replace(
        source,
        nodes=tuple(cache if node.id == cache.id else node for node in source.nodes),
    )
    with raises(ValueError, contains="preserve their storage"):
        split_session(reusable, ("cache", "weight"))
