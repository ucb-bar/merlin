"""Workload calls as suite partitions: read from the bound trace, reduced to one per regime, reproduced exactly."""

from __future__ import annotations

import hashlib
import importlib.util
import json

import pytest

from merlin.targetgen.core_aten_bounded import BoundedCoverageProfile, _one_overload_pool
from merlin.targetgen.core_aten_cases import case_document, core_aten_cases, decode_arguments
from merlin.targetgen.op_form_regimes import Bound, FormBounds
from merlin.targetgen.workload_calls import captured_calls, distinct_calls, distinct_scalars, dropped_calls

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="requires torch")

SPEC = {"numerical_semantics": {"operand_dtype": "int8", "accumulator_dtype": "i32"}}
BOUNDS = FormBounds(
    "toy",
    array_rows=Bound("array_rows", 8, "test"),
    array_cols=Bound("array_cols", 8, "test"),
    dma_max_bytes=Bound("dma_max_bytes", 32, "test"),
    element_bits=Bound("element_bits", 8, "test"),
)


def _tensor(*shape: int) -> dict:
    return {"shape": list(shape), "dtype": "float32"}


def _inventory(tmp_path, *calls: tuple) -> dict:
    """An inventory row bound to a trace that holds ``(overload, positional arguments)`` calls."""
    nodes = []

    def reference(value):
        if isinstance(value, dict) and "shape" in value:
            identity = f"n{len(nodes)}:v0"
            nodes.append({"op": "placeholder", "target": "x", "results": [{"id": identity, **value}]})
            return {"node_id": identity[:-3], "value_id": identity}
        return [reference(item) for item in value] if isinstance(value, list) else value

    for overload, args, kwargs in calls:
        args = [reference(value) for value in args]
        nodes.append({"op": "call_function", "target": overload, "args": args, "kwargs": kwargs, "results": []})
    path = tmp_path / "frontend-trace.json"
    path.write_text(json.dumps({"mlir": {"sha256": "c0"}, "graphs": {"prepared": {"nodes": nodes}}}))
    trace = {"source_path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"applications": {"toy_model": {"frontend_trace": trace, "capture_sha256": "c0"}}}


def test_calls_keep_shapes_and_scalars_and_leave_the_dtype_to_the_suite(tmp_path) -> None:
    kwargs = {"alpha": 3, "dtype": {"kind": "dtype", "value": "torch.int8"}}
    inventory = _inventory(tmp_path, ("aten.sub.Scalar", [_tensor(4, 9), 0.7], kwargs), ("aten.neg.default", [], {}))
    calls = list(captured_calls(inventory, ["aten.sub.Scalar"]))
    assert calls == [("toy_model", "aten.sub.Scalar", {"self": _tensor(4, 9), "other": 0.7, "alpha": 3})]
    assert distinct_scalars(calls) == (("aten.sub.Scalar", "alpha", (3,)), ("aten.sub.Scalar", "other", (0.7,)))


def test_a_trace_of_another_capture_is_refused(tmp_path) -> None:
    inventory = _inventory(tmp_path, ("aten.neg.default", [_tensor(2)], {}))
    inventory["applications"]["toy_model"]["capture_sha256"] = "c1"
    with pytest.raises(ValueError, match="does not belong"):
        list(captured_calls(inventory, ["aten.neg.default"]))


def test_a_call_is_kept_only_for_a_regime_no_derived_shape_shows() -> None:
    def product(m, k, n):
        return "model", "aten.mm.default", {"self": _tensor(m, k), "mat2": _tensor(k, n)}

    shapes = [(8, 8, 8), (16, 16, 16), (8, 16, 8), (8, 24, 8)]
    # The derived contractions show every regime of these, so only the long row of the last one is new.
    assert distinct_calls([product(*shape) for shape in shapes], BOUNDS) == ()
    kept = distinct_calls([product(*shape) for shape in [*shapes, (8, 40, 16), (8, 40, 8)]], BOUNDS)
    assert [json.loads(call)["self"]["shape"] for _overload, _name, call in kept] == [[8, 40]]


def test_calls_no_case_can_hold_are_recorded_once_for_each_reason() -> None:
    large = [("model", "aten.neg.default", {"self": _tensor(1 << 10, size)}) for size in (512, 1024)]
    calls = [*large, ("model", "aten.relu.default", {"self": _tensor(0, 4)}), ("model", "aten.neg.default", {})]
    assert distinct_calls(calls, BOUNDS) == ()
    dropped = {reason: rest for reason, *rest in dropped_calls(calls)}
    assert sorted(dropped.values()) == [[1, ("aten.relu.default",)], [2, ("aten.neg.default",)]]
    assert any("elements a case stores" in reason for reason in dropped)
    profile = BoundedCoverageProfile.for_target(SPEC, BOUNDS, ["aten.neg.default"], dropped_calls=dropped_calls(calls))
    assert BoundedCoverageProfile.from_dict(json.loads(json.dumps(profile.to_dict()))) == profile


@pytest.mark.parametrize(
    ("overload", "call"),
    [
        ("aten._to_copy.default", {"self": {"shape": [2, 3], "dtype": "bool"}}),
        ("aten.addmm.default", {"self": _tensor(4), "mat1": _tensor(2, 8), "mat2": _tensor(8, 4)}),
    ],
)
def test_a_call_with_special_operands_runs_in_every_dtype(overload: str, call: dict) -> None:
    calls = distinct_calls([("model", overload, call)], BOUNDS)
    profile = BoundedCoverageProfile.for_target(SPEC, BOUNDS, [overload], calls)
    pool = _one_overload_pool(overload, case_document(core_aten_cases()[overload]), profile)
    selected = [pool["candidates"][name]["partition_assignment"] for name in pool["selected_case_ids"]]
    assert sorted(case["dtype"] for case in selected if case["shape"] == "model_1") == ["int32", "int8"]


def test_a_workload_call_becomes_one_case_with_all_its_arguments() -> None:
    overload = "aten.permute.default"
    call = {"self": _tensor(1, 8, 16, 8), "dims": [0, 2, 1, 3]}
    calls = distinct_calls([("model", overload, call)], BOUNDS)
    profile = BoundedCoverageProfile.for_target(SPEC, BOUNDS, [overload], calls)
    assert BoundedCoverageProfile.from_dict(json.loads(json.dumps(profile.to_dict()))) == profile
    pool = _one_overload_pool(overload, case_document(core_aten_cases()[overload]), profile)
    selected = [pool["candidates"][name] for name in pool["selected_case_ids"]]
    cases = [case for case in selected if case["partition_assignment"]["shape"] == "model_1"]
    assert [case["partition_assignment"]["dtype"] for case in cases] == ["int8"]
    for case in cases:
        (tensor, dims), _kwargs = decode_arguments(case["arguments"])
        assert tuple(tensor.shape) == (1, 8, 16, 8) and list(dims) == [0, 2, 1, 3]
        assert case["expected"]["shape"] == [1, 16, 8, 8]


def test_workload_scalars_join_the_scalar_controls() -> None:
    overload = "aten.div.Scalar"
    profile = BoundedCoverageProfile.for_target(SPEC, BOUNDS, [overload], (), ((overload, "other", (0.7,)),))
    pool = _one_overload_pool(overload, case_document(core_aten_cases()[overload]), profile)
    assert {"0.7", "0.1"} <= set(pool["feasible_domains"]["control:other"])
