"""Fresh draws: decided by the seed alone, legal in eager, and with scalars of every kind."""

from __future__ import annotations

import importlib.util
import json

import pytest

from merlin.targetgen.core_aten_bounded import BoundedCoverageProfile
from merlin.targetgen.core_aten_cases import case_document, core_aten_cases, decode_arguments, eager_case_observation
from merlin.targetgen.fresh_draw import MAX_DRAWN_ELEMENTS, SCALAR_KINDS, Refusals, fresh_cases
from merlin.targetgen.op_form_regimes import Bound, FormBounds

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="requires torch")

SPEC = {"numerical_semantics": {"operand_dtype": "int8", "accumulator_dtype": "i32"}}
BOUNDS = FormBounds("toy", array_rows=Bound("array_rows", 8, "test"), array_cols=Bound("array_cols", 8, "test"))


def _draw(overload: str, seed: int, calls: tuple = (), refusals: Refusals | None = None) -> list[dict]:
    profile = BoundedCoverageProfile.for_target(SPEC, BOUNDS, [overload], calls)
    return fresh_cases(overload, case_document(core_aten_cases()[overload]), profile, seed, refusals)


@pytest.mark.parametrize(
    "overload", ["aten.mul.Scalar", "aten.mm.default", "aten.slice.Tensor", "aten.permute.default"]
)
def test_the_seed_decides_the_cases(overload: str) -> None:
    first = _draw(overload, 1)
    assert first == _draw(overload, 1)
    other = _draw(overload, 2)
    assert len(first) == len(other)
    assert all(case["arguments"] not in [seen["arguments"] for seen in first] for case in other)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_drawn_scalars_span_every_kind_in_each_dtype(seed: int) -> None:
    cases = _draw("aten.mul.Scalar", seed)
    for dtype in ("int8", "int32"):
        given = [case for case in cases if case["partition_assignment"]["dtype"] == dtype]
        scalars = [decode_arguments(case["arguments"])[0][1] for case in given]
        assert len(scalars) == len(SCALAR_KINDS)
        assert any(scalar < 0 for scalar in scalars)
        assert any(type(scalar) is int for scalar in scalars)
        assert any(0.01 <= scalar <= 100 and scalar % 1 for scalar in scalars)
        assert any(0 < abs(scalar) < 1e-5 for scalar in scalars)
        assert any(abs(scalar) >= 1e5 for scalar in scalars)


@pytest.mark.parametrize("overload", ["aten.div.Scalar", "aten.cat.default", "aten.scalar_tensor.default"])
def test_a_drawn_case_replays_and_stays_small(overload: str) -> None:
    cases = _draw(overload, 3)
    assert {case["partition_assignment"]["dtype"] for case in cases} == {"int8", "int32"}
    for case in cases:
        assert eager_case_observation(case)["output"] == case["expected"]
        tensors = json.dumps(case["expected"])
        assert tensors.count(",") < 2 * MAX_DRAWN_ELEMENTS


def test_drawn_axes_are_sometimes_a_part_and_sometimes_all() -> None:
    def parts(overload: str) -> set[bool]:
        calls = (decode_arguments(case["arguments"])[0] for seed in range(8) for case in _draw(overload, seed))
        return {len(axes) < tensor.ndim for tensor, axes, *_rest in calls if tensor.ndim > 1}

    assert parts("aten.flip.default") == parts("aten.sum.dim_IntList") == {True, False}
    assert parts("aten.permute.default") == {False}


@pytest.mark.parametrize("overload", ["aten.mm.default", "aten.sub.Tensor", "aten.relu.default"])
def test_a_draw_reads_every_operand_or_says_which_one_it_ignores(overload: str) -> None:
    for seed in range(6):
        for case in _draw(overload, seed):
            alpha = decode_arguments(case["arguments"])[1].get("alpha", 1)
            assert set(case.get("not_shown", {})) == (set() if alpha else {"other"})


def test_the_first_case_starts_from_a_workload_call() -> None:
    call = json.dumps({"self": {"shape": [1, 7, 3], "dtype": "float32"}})
    cases = _draw("aten.neg.default", 5, (("aten.neg.default", "model_1", call),))
    first = [case for case in cases if case["partition_assignment"]["shape"] == "draw_0"]
    assert [case["expected"]["shape"] for case in first] == [[1, 7, 3], [1, 7, 3]]


def test_an_operation_without_an_integer_form_draws_nothing_and_says_why() -> None:
    refusals = Refusals()
    assert _draw("aten.avg_pool2d.default", 0, refusals=refusals) == []
    recorded = refusals.to_list()
    assert recorded and all(entry["reason"] and entry["count"] >= len(entry["calls"]) for entry in recorded)
    assert {call for entry in recorded for call in entry["calls"]} == {
        "aten.avg_pool2d.default/int8",
        "aten.avg_pool2d.default/int32",
    }


def test_a_draw_records_each_distinct_refusal_once() -> None:
    refusals = Refusals()
    for seed in range(6):
        _draw("aten.reflection_pad2d.default", seed, refusals=refusals)
    recorded = refusals.to_list()
    assert max(entry["count"] for entry in recorded) > 1
    assert len({entry["reason"] for entry in recorded}) == len(recorded) < 8


@pytest.mark.parametrize("overload", ["aten.sum.dim_IntList", "aten.cumsum.default", "aten.full.default"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_draw_leaves_the_result_type_out_where_the_accumulator_holds_the_values(overload: str, seed: int) -> None:
    cases = _draw(overload, seed)
    default = [case for case in cases if case["partition_assignment"].get("control:dtype") == "none"]
    assert default and len(cases) - len(default) == 2 * (len(SCALAR_KINDS) if "full" in overload else 3)
    for case in default:
        args, kwargs = decode_arguments(case["arguments"])
        assert kwargs.get("dtype") is None and case["expected"]["dtype"] == "int64"
        # An int32 operand can already fill the accumulator, so no draw uses one.
        assert "full" in overload or str(args[0].dtype) == "torch.int8"


def test_a_draw_without_integers_leaves_no_result_type_out() -> None:
    spec = {"numerical_semantics": {"operand_dtype": "fp16", "accumulator_dtype": "f32"}}
    for overload in ("aten.sum.dim_IntList", "aten.full.default"):
        profile = BoundedCoverageProfile.for_target(spec, BOUNDS, [overload])
        cases = fresh_cases(overload, case_document(core_aten_cases()[overload]), profile, 0)
        assert cases and all("control:dtype" not in case["partition_assignment"] for case in cases)
