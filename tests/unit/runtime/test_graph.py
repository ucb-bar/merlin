import pytest

from tests.assertions import raises

from merlin.runtime import assemble_regions, link_calls, link_regions


def op(key, target, reads, writes, *, intrinsic=False):
    return {"key": key, "target": target, "reads": reads, "writes": writes, "intrinsic": intrinsic}


def test_assembly_live_values_and_effects():
    commands = [op("a", "host", ["x", "x"], ["a"]), op("b", "host", ["a"], ["b"]),
                op("d", "device", ["b"], ["p", "unused"]), op("effect", "device", ["p"], []),
                op("end", "host", ["p", "x"], ["y"])]
    regions = assemble_regions(commands, ["x", "b", "y"], inputs=["x"])
    assert regions == [
        {"target": "host", "operations": ["a", "b"], "inputs": ["x"], "outputs": ["b"]},
        {"target": "device", "operations": ["d"], "inputs": ["b"], "outputs": ["p"]},
        {"target": "device", "operations": ["effect"], "inputs": ["p"], "outputs": []},
        {"target": "host", "operations": ["end"], "inputs": ["p", "x"], "outputs": ["y"]},
    ]

    def bind(region):
        def run(args, trace):
            trace.append(region["operations"][0])
            return [sum(args)] if region["outputs"] else []
        return run

    linked = link_regions(regions, ["x", "b", "y"], bind, inputs=["x"])
    for x in (2, 7):
        trace = []
        assert linked.run({"x": x}, trace) == {"x": x, "b": x, "y": 2*x}
        assert trace == ["a", "d", "effect", "end"]


def test_bad_program_refused_before_invocation():
    calls = [("one", ["in"], ["a"], None), ("two", ["typo"], ["b"], None)]
    with raises(ValueError, contains="undefined"):
        link_calls(calls, inputs=["in"], returns=["b"])
    with raises(ValueError, contains="overwrites"):
        link_calls([("one", ["in"], ["in"], None)], inputs=["in"], returns=["in"])
    with raises(ValueError, contains="multiple definitions"):
        link_calls([("one", [], ["a", "a"], None)], inputs=[], returns=["a"])
    with raises(ValueError, contains="undefined graph returns"):
        link_calls([], inputs=["x"], returns=["missing"])


def test_live_state_is_passed_between_compiled_calls():
    def phase(args, _context):
        state, delta = args
        return (state + delta, delta)

    steps = [("first", ["initial", "delta"], ["s1", "d1"], phase),
             ("second", ["s1", "d1"], ["s2", "d2"], phase)]
    program = link_calls(steps, inputs=["initial", "delta"], returns=["s1", "s2"])
    assert program.run({"initial": 10, "delta": 3}, None) == {"s1": 13, "s2": 16}
    with raises(ValueError, contains="missing graph inputs"):
        program.run({"initial": 10}, None)


def test_wrong_region_result_arity_does_not_publish_partial_outputs():
    program = link_calls([("pair", ["x"], ["a", "b"], lambda *_: [5])], inputs=["x"], returns=["a", "b"])
    frame = {"x": 1}
    with pytest.raises(ValueError):
        program.run(frame, None)
    assert frame == {"x": 1}
