from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from merlin.targetgen.core_aten_bounded import (
    CANONICAL_CONTRACTION,
    BoundedCoverageProfile,
    _greedy_pairwise_rows,
    _one_overload_pool,
    bounded_summary,
    contraction_regimes,
    leave_result_type_out,
    require_shown,
    what_a_result_hides,
)
from merlin.targetgen.core_aten_cases import (
    case_document,
    case_document_from_arguments,
    core_aten_cases,
    decode_arguments,
    eager_case_observation,
)
from merlin.targetgen.core_aten_eval import _validate_observation
from merlin.targetgen.op_form_regimes import Bound, FormBounds, bounds_for_target
from merlin.targetgen.software_spec import load_software_spec

requires_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="requires torch")


def test_pairwise_rows_cover_every_nonbaseline_value_pair() -> None:
    domains = {"a": ["a0", "a1", "a2"], "b": ["b0", "b1"], "c": ["c0", "c1", "c2"]}
    baseline = {"a": "a0", "b": "b0", "c": "c0"}
    rows = _greedy_pairwise_rows(domains, baseline)
    for left, right in (("a", "b"), ("a", "c"), ("b", "c")):
        for left_value in domains[left][1:]:
            for right_value in domains[right][1:]:
                assert any(row[left] == left_value and row[right] == right_value for row in rows)


@requires_torch
def test_bounded_pool_is_deterministic_exact_and_smaller_than_candidates() -> None:
    overload = "aten.add.Tensor"
    canonical = case_document(core_aten_cases()[overload])
    profile = BoundedCoverageProfile()
    first = _one_overload_pool(overload, canonical, profile)
    second = _one_overload_pool(overload, canonical, profile)
    assert first["selected_case_ids"] == second["selected_case_ids"]
    assert first["cover"]["status"] == "optimal"
    assert first["cover"]["selected_union_matches_denominator"] is True
    assert first["selected_count"] < first["candidate_count"]
    assert {"dtype", "shape", "layout", "values", "control:alpha"} <= set(first["feasible_domains"])
    assert "broadcast_pair" in first["feasible_domains"]["shape"]


def test_v2_profile_includes_int8_and_refuses_a_misleading_custom_bound() -> None:
    dtypes = ("bool", "int8", "int32", "int64", "float16", "bfloat16", "float32", "complex64")
    assert BoundedCoverageProfile().dtypes == dtypes
    with pytest.raises(ValueError, match="fixed ranks"):
        BoundedCoverageProfile(ranks=(0,))


SPEC = {"numerical_semantics": {"operand_dtype": "int8", "accumulator_dtype": "i32"}}


def _bounds(edge: int = 8, transfer: int | None = 32) -> FormBounds:
    def bound(name, value):
        return Bound(name, value, "test") if value else Bound(name, None, "", reason="not declared")

    return FormBounds(
        "toy", array_rows=bound("array_rows", edge), array_cols=bound("array_cols", edge),
        dma_max_bytes=bound("dma_max_bytes", transfer),
    )  # fmt: skip


def _target_pool(overload: str, bounds: FormBounds | None = None) -> dict:
    profile = BoundedCoverageProfile.for_target(SPEC, bounds or _bounds(), [overload])
    return _one_overload_pool(overload, case_document(core_aten_cases()[overload]), profile)


def test_target_fields_leave_the_general_profile_digest_alone() -> None:
    document = BoundedCoverageProfile().to_dict()
    assert "target" not in document and "contraction_shapes" not in document
    profile = BoundedCoverageProfile.for_target(SPEC, _bounds(), ["aten.mm.default"])
    assert BoundedCoverageProfile.from_dict(json.loads(json.dumps(profile.to_dict()))) == profile


@pytest.mark.parametrize("edge", [4, 8])
def test_target_shapes_follow_the_hardware_bounds(edge: int) -> None:
    profile = BoundedCoverageProfile.for_target(SPEC, _bounds(edge, 32), ["aten.mm.default"])
    ((_name, (rows, row_length)),) = profile.target_shapes
    assert edge < rows < 2 * edge and row_length == 33


@pytest.mark.parametrize("edge", [4, 8])
def test_two_contractions_and_the_canonical_one_show_every_regime(edge: int) -> None:
    bounds = _bounds(edge)
    profile = BoundedCoverageProfile.for_target(SPEC, bounds, ["aten.mm.default"])
    assert len(profile.contraction_shapes) == 2
    shapes = [CANONICAL_CONTRACTION, *(shape for _name, shape in profile.contraction_shapes)]
    shown = [contraction_regimes(*shape, bounds) for shape in shapes]
    assert {regimes["occupancy"] for regimes in shown} == {"aligned", "partial", "sub_tile"}
    assert {regimes["aspect"] for regimes in shown} == {"square", "tall_thin", "wide"}
    assert {regimes["reduction_depth"] for regimes in shown} == {"single_pass", "multi_pass"}


@requires_torch
@pytest.mark.parametrize("overload", ["aten.mm.default", "aten.bmm.default", "aten.addmm.default"])
def test_the_registry_products_have_the_canonical_extents(overload: str) -> None:
    args, _kwargs = decode_arguments(case_document(core_aten_cases()[overload])["arguments"])
    left, right = args[-2:]
    assert (*left.shape[-2:], right.shape[-1]) == CANONICAL_CONTRACTION


def test_contractions_overflow_each_store_the_facts_size() -> None:
    bounds = _bounds()
    bounds.operand_rows = Bound("operand_rows", 100, "test")
    bounds.accumulator_rows = Bound("accumulator_rows", 10, "test")
    without_width = dict(BoundedCoverageProfile.for_target(SPEC, bounds, ["aten.mm.default"]).store_shapes)
    assert without_width["past_operand_store"] == (1, 101, 1)
    assert "past_accumulator" not in without_width
    bounds.accumulator_row_elements = 8
    profile = BoundedCoverageProfile.for_target(SPEC, bounds, ["aten.mm.default", "aten.bmm.default"])
    m, _k, n = dict(profile.store_shapes)["past_accumulator"]
    assert m * n > 80 >= m * (n - 1)
    assert set(profile.fixed_shapes("aten.mm.default")) == {"past_accumulator", "past_operand_store"}
    assert set(profile.fixed_shapes("aten.bmm.default")) == {"past_operand_store"}


@requires_torch
@pytest.mark.parametrize("bits", [20, 18])
def test_one_contraction_overflows_the_multiply_accumulate_result(bits: int) -> None:
    arithmetic = {
        "signed_operand_bits": 8,
        "mac_result_bits": bits,
        "mac_result_overflow": f"wrap_to_{bits}_bits",
        "full_operation_overflow_policy": "bounded_exact_requires_each_partial_sum",
    }
    spec = {"numerical_semantics": {**SPEC["numerical_semantics"], "internal_arithmetic": arithmetic}}
    profile = BoundedCoverageProfile.for_target(spec, _bounds(), ["aten.mm.default"])
    pool = _one_overload_pool("aten.mm.default", case_document(core_aten_cases()["aten.mm.default"]), profile)
    constant = [case for case in pool["candidates"].values() if case["partition_assignment"]["values"] != "varied"]
    assert {case["partition_assignment"]["dtype"] for case in constant} == {"int8", "int32"}
    for case in constant:
        assert {value for values in _payload_leaves(case) for value in values} == {-128}
        (left, _right), _kwargs = decode_arguments(case["arguments"])
        depth = left.shape[1]
        assert depth * 128 * 128 >= 1 << (bits - 1) > (depth - 1) * 128 * 128


def test_a_bound_the_target_does_not_state_is_recorded_and_not_guessed() -> None:
    profile = BoundedCoverageProfile.for_target(SPEC, _bounds(8, None), ["aten.mm.default"])
    assert profile.missing_bounds == ("dma_max_bytes", "int32_operand_default_result", "mac_result_bits")
    assert profile.target_shapes == (("past_bounds", (10, 10)),)


@requires_torch
@pytest.mark.parametrize("overload", ["aten.mm.default", "aten.bmm.default", "aten.addmm.default"])
def test_contractions_reach_every_derived_shape(overload: str) -> None:
    pool = _target_pool(overload)
    profile = BoundedCoverageProfile.for_target(SPEC, _bounds(), [overload])
    assert {name for name, _shape in profile.contraction_shapes} <= set(pool["feasible_domains"]["shape"])


@requires_torch
@pytest.mark.parametrize(
    ("overload", "integers"),
    [
        ("aten.permute.default", None),
        ("aten.reflection_pad2d.default", None),
        ("aten.squeeze.dims", None),
        ("aten.expand.default", [2, 33]),
        ("aten.view.default", [33, 20]),
        ("aten.split_with_sizes.default", [13, 20]),
    ],
)
def test_an_operator_with_tied_extents_grows_past_the_bounds(overload: str, integers) -> None:
    pool = _target_pool(overload)
    assert "past_bounds" in pool["feasible_domains"]["shape"]
    for case in pool["candidates"].values():
        if case["partition_assignment"]["shape"] == "past_bounds":
            (tensor, *rest), _kwargs = decode_arguments(case["arguments"])
            assert tensor.shape[-1] == 33
            if integers:
                assert list(rest[0]) == integers


def _selected(pool: dict) -> list[dict]:
    return [pool["candidates"][name] for name in pool["selected_case_ids"]]


def _same_result_with(case: dict, position: int, value) -> bool:
    """Whether eager gives a case the same result after one of its positional arguments changes."""
    args, kwargs = decode_arguments(case["arguments"])
    changed = [*args[:position], value, *args[position + 1 :]]
    try:
        other = case_document_from_arguments(case["overload"], changed, kwargs, comparison="exact", rng_seed=0)
    except Exception:  # noqa: BLE001 -- a refused call is no equal result
        return False
    return other["expected"] == case["expected"]


@requires_torch
@pytest.mark.parametrize(
    ("overload", "position"),
    [
        ("aten.constant_pad_nd.default", 1),
        ("aten.reflection_pad1d.default", 1),
        ("aten.reflection_pad2d.default", 1),
        ("aten.replication_pad3d.default", 1),
        ("aten.as_strided.default", 1),
        ("aten.convolution.default", 3),
        ("aten.convolution.default", 4),
    ],
)
def test_no_case_survives_two_swapped_integers_that_can_differ(overload: str, position: int) -> None:
    for case in _selected(_target_pool(overload)):
        values = decode_arguments(case["arguments"])[0][position]
        assert not _same_result_with(case, position, values[::-1])
        for index in range(0, len(values) - 1, 2):
            swapped = [*values[:index], values[index + 1], values[index], *values[index + 2 :]]
            assert not _same_result_with(case, position, swapped)


@requires_torch
def test_no_case_survives_an_integer_read_as_its_default() -> None:
    cases = _selected(_target_pool("aten.diagonal.default"))
    assert cases and not any(_same_result_with(case, 1, 0) for case in cases)


@requires_torch
def test_a_grown_call_keeps_a_changed_control() -> None:
    pool = _target_pool("aten.cat.default")
    shapes = {
        case["partition_assignment"]["control:dim"]: [tuple(tensor.shape) for tensor in tensors]
        for case in pool["candidates"].values()
        if case["partition_assignment"]["shape"] == "past_bounds"
        for tensors in [decode_arguments(case["arguments"])[0][0]]
    }
    assert set(shapes) == {"-2", "0", "1"}
    assert shapes["0"][1][1] == 33 and shapes["1"][1][0] == 10


@requires_torch
def test_every_shape_is_covered_by_a_case_whose_scalars_keep_all_operands() -> None:
    pool = _target_pool("aten.addmm.default")
    selected = [pool["candidates"][name]["partition_assignment"] for name in pool["selected_case_ids"]]
    # Integer addmm truncates a scale of one half to zero.
    kept = [case for case in selected if not {"0", "0.5"} & {case["control:alpha"], case["control:beta"]}]
    covered = {(case["shape"], case["dtype"]) for case in kept}
    shapes = [name for name, _shape in BoundedCoverageProfile.for_target(SPEC, _bounds(), []).contraction_shapes]
    assert {(shape, dtype) for shape in shapes for dtype in ("int8", "int32")} <= covered


@requires_torch
@pytest.mark.parametrize("overload", ["aten.constant_pad_nd.default", "aten.add.Scalar", "aten.fill.Scalar"])
def test_a_shape_past_the_bounds_runs_in_every_dtype(overload: str) -> None:
    pool = _target_pool(overload)
    selected = [pool["candidates"][name]["partition_assignment"] for name in pool["selected_case_ids"]]
    assert {case["dtype"] for case in selected if case["shape"] == "past_bounds"} == {"int8", "int32"}


@requires_torch
def test_an_empty_input_is_kept_only_where_it_gives_a_result() -> None:
    assert "empty" in _target_pool("aten.sum.dim_IntList")["feasible_domains"]["shape"]
    assert "empty" not in _target_pool("aten.neg.default")["feasible_domains"]["shape"]


@requires_torch
def test_a_scalar_counts_only_where_the_other_scalars_keep_it() -> None:
    pool = _target_pool("aten.add.Scalar")
    selected = [pool["candidates"][name]["partition_assignment"] for name in pool["selected_case_ids"]]
    kept = {(case["control:other"], case["dtype"]) for case in selected if case["control:alpha"] != "0"}
    assert {(other, dtype) for other in ("0.1", "3") for dtype in ("int8", "int32")} <= kept


def _payload_leaves(case: dict) -> list[list]:
    def leaves(value):
        return [leaf for item in value for leaf in leaves(item)] if isinstance(value, list) else [value]

    def tensors(value):
        if isinstance(value, list):
            return [tensor for item in value for tensor in tensors(item)]
        if not isinstance(value, dict):
            return []
        if value.get("kind") == "tensor":
            return [leaves(value["values"])]
        return [tensor for item in value.values() for tensor in tensors(item)]

    return tensors(case["arguments"])


@requires_torch
@pytest.mark.parametrize("overload", ["aten.add.Tensor", "aten.div.Scalar", "aten.neg.default", "aten.mm.default"])
def test_target_programs_vary_every_payload_and_only_program_factors(overload: str) -> None:
    pool = _target_pool(overload)
    assert pool["feasible_domains"]["dtype"] == ["int32", "int8"]
    assert pool["feasible_domains"]["values"] == ["varied"]
    assert pool["feasible_domains"]["layout"] == ["contiguous"]
    for case in pool["candidates"].values():
        for values in _payload_leaves(case):
            assert len(values) > 200 or len(set(values)) == len(values)
            assert len(values) == 0 or set(values) != {0}
        first, *rest = _payload_leaves(case)
        assert not first or first not in rest


@requires_torch
def test_scalar_controls_include_values_that_round() -> None:
    pool = _target_pool("aten.div.Scalar")
    assert {"0.1", "3"} <= set(pool["feasible_domains"]["control:other"])
    selected = [pool["candidates"][name] for name in pool["selected_case_ids"]]
    several = [case["partition_assignment"] for case in selected if len(_payload_leaves(case)[0]) > 1]
    for dtype in ("int8", "int32"):
        assert {"0.1", "3"} <= {case["control:other"] for case in several if case["dtype"] == dtype}
    # Exact scalars ride on cases that exist for a shape or a rounding scalar.
    domains = pool["feasible_domains"]
    assert len(selected) < len(domains["shape"]) * len(domains["control:other"])


@requires_torch
def test_integer_ties_are_repeated_nonzero_values() -> None:
    canonical = case_document(core_aten_cases()["aten.neg.default"])
    pool = _one_overload_pool("aten.neg.default", canonical, BoundedCoverageProfile())
    ties = [
        case
        for case in pool["candidates"].values()
        if case["partition_assignment"]["values"] == "ties" and case["partition_assignment"]["dtype"] == "int8"
    ]
    assert ties and all(0 not in values for case in ties for values in _payload_leaves(case))


def test_bounded_summary_qualifies_the_claim() -> None:
    document = {
        "complete": True,
        "pytorch_version": "test",
        "overload_count": 193,
        "raw_candidate_count": 110,
        "candidate_count": 100,
        "eqsat_eliminated_candidate_count": 10,
        "selected_count": 20,
        "witnessed_obligation_count": 500,
        "rejected_attempt_count": 7,
        "profile_sha256": "abc",
        "generator_sha256": "def",
        "engines": {"minimum_certificate": "unit-test certificate"},
        "candidate_budget_exhausted_overloads": [],
    }
    text = bounded_summary(document)
    assert "exact minimum" in text
    assert "does not prove correctness for arbitrary PyTorch models" in text


@requires_torch
@pytest.mark.parametrize(
    "overload,repeat,replay",
    [
        pytest.param("aten._native_batch_norm_legit.default", False, True, id="batch_norm_layout_variants"),
        pytest.param("aten.native_layer_norm_backward.default", True, False, id="layer_norm_backward"),
        pytest.param("aten.native_group_norm_backward.default", True, True, id="group_norm_backward"),
        pytest.param("aten.resize_.default", True, False, id="metadata_only_resize"),
    ],
)
def test_pools_are_reproducible_and_replayable(overload, repeat, replay) -> None:
    """Pools rebuild identically; selected cases replay (layout variants do not overlap running statistics)."""
    canonical = case_document(core_aten_cases()[overload])
    first = _one_overload_pool(overload, canonical, BoundedCoverageProfile())
    if repeat:
        assert first == _one_overload_pool(overload, canonical, BoundedCoverageProfile())
    for identifier in first["selected_case_ids"] if replay else ():
        case = first["candidates"][identifier]
        _validate_observation(case, eager_case_observation(case))
    if overload == "aten.resize_.default":
        assert all(
            "values" not in tensor
            for case in first["candidates"].values()
            for tensor in case["post_arguments"]["args"]
            if isinstance(tensor, dict) and tensor.get("kind") == "tensor"
        )


@requires_torch
@pytest.mark.parametrize(
    ("overload", "reason"),
    [
        ("aten._fft_c2r.default", "FFT overflow"),
        ("aten._fft_r2c.default", "FFT overflow"),
        ("aten.atan2.out", "mutation witness"),
    ],
)
def test_known_nonreplayable_cells_are_rejected(overload: str, reason: str) -> None:
    canonical = case_document(core_aten_cases()[overload])
    pool = _one_overload_pool(overload, canonical, BoundedCoverageProfile())
    assert any(reason in rejection["reason"] for rejection in pool["rejected"])


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("bad pointer 0x7f12ab34cd56ef here", "bad pointer 0x<runtime-address> here"),
        ("short 0x1234567 stays", "short 0x1234567 stays"),
        ("0xABCDEF0123 and 0xabcdef0123456789", "0x<runtime-address> and 0x<runtime-address>"),
        ("size 12345678901 bytes", "size <runtime-large-value> bytes"),
        ("value -12345678901;", "value <runtime-large-value>;"),
        ("value -12345678901.", "value -12345678901."),
        ("range [-1234567890, 9999999999]", "range [<runtime-large-value>, <runtime-large-value>]"),
        ("x-1234567890", "x-<runtime-large-value>"),
        ("1234567890.5 and v1234567890 and 1234567890abc", "1234567890.5 and v1234567890 and 1234567890abc"),
        ("small 123456789 stays", "small 123456789 stays"),
        ("", ""),
    ],
)
def test_runtime_value_masking_matches_the_documented_patterns(message: str, expected: str) -> None:
    from merlin.targetgen.core_aten_bounded import mask_runtime_values

    assert mask_runtime_values(message) == expected


PHANTOM = Path(__file__).parents[1] / "fixtures/phantom_target/phantom5"


@requires_torch
def test_the_public_inputs_of_another_target_give_its_own_shapes_and_dtypes() -> None:
    spec = load_software_spec(PHANTOM / "software-spec.yaml")
    facts = json.loads((PHANTOM / "contracts/rtl_facts/facts.json").read_text())
    contract = yaml.safe_load((PHANTOM / "contracts/target_contract.yaml").read_text())
    bounds = bounds_for_target(spec["target"], facts=facts, contract=contract)
    overload = "aten.mm.default"
    profile = BoundedCoverageProfile.for_target(spec, bounds, [overload])
    assert profile.dtypes == ("float32", "float16")
    assert profile.missing_bounds == ("dma_max_bytes", "mac_result_bits")
    assert dict(profile.store_shapes)["past_operand_store"][1] == bounds.operand_rows.value + 1
    pool = _one_overload_pool(overload, case_document(core_aten_cases()[overload]), profile)
    selected = [pool["candidates"][name] for name in pool["selected_case_ids"]]
    shapes = {tuple(decode_arguments(case["arguments"])[0][0].shape) for case in selected}
    assert {(m, k) for _name, (m, k, _n) in (*profile.contraction_shapes, *profile.store_shapes)} <= shapes
    assert bounds.tile_edge == 8 and profile.contraction_shapes[0][1] == (8, 8, 16)
    assert {case["expected"]["dtype"] for case in selected} == {"float32", "float16"}


def _without_result_type(pool: dict) -> list[dict]:
    selected = [pool["candidates"][name] for name in pool["selected_case_ids"]]
    return [case for case in selected if case["partition_assignment"].get("control:dtype") == "none"]


def _default_result_refusals(pool: dict) -> dict[str, str]:
    refused = [item for item in pool["rejected"] if item["phase"] == "default_result"]
    return {item["assignment"]["dtype"]: item["reason"] for item in refused}


@requires_torch
@pytest.mark.parametrize("overload", ["aten.sum.dim_IntList", "aten.cumsum.default"])
def test_one_narrow_sum_leaves_its_result_type_out(overload: str) -> None:
    pool = _target_pool(overload)
    (case,) = _without_result_type(pool)
    args, kwargs = decode_arguments(case["arguments"])
    assert kwargs.get("dtype") is None
    assert (str(args[0].dtype), case["expected"]["dtype"]) == ("torch.int8", "int64")
    assert case["partition_assignment"]["shape"] == "past_bounds"
    # It replaces no other case.
    assert all("control:dtype=none" in obligation for obligation in case["covered_obligations"])
    # Two int32 operands can already overflow an int32 accumulator, so that form is refused with the reason.
    assert "the accumulator holds less than 2^31" in _default_result_refusals(pool)["int32"]


def _operand_and_result_types(pool: dict) -> list[tuple]:
    """The element types of the operands and of the result, of each selected case where they are not all equal."""
    found = []
    for case in _selected(pool):
        args, _kwargs = decode_arguments(case["arguments"])
        tensors = [item for value in args for item in (value if isinstance(value, list) else [value])]
        types = [str(item.dtype).removeprefix("torch.") for item in tensors if hasattr(item, "dtype")]
        if {*types, case["expected"]["dtype"]} not in ({"int8"}, {"int32"}):
            found.append((*types, case["expected"]["dtype"]))
    return sorted(found)


@requires_torch
def test_a_conversion_to_a_narrower_type_shows_that_it_wraps() -> None:
    pool = _target_pool("aten._to_copy.default")
    assert _operand_and_result_types(pool) == [("int32", "int8")]
    (case,) = [case for case in _selected(pool) if case["partition_assignment"].get("control:dtype") == "int8"]
    (values,), result = _payload_leaves(case), case["expected"]["values"]
    wrapped = [(value + 128) % 256 - 128 for value in values]
    assert [value for row in result for value in row] == wrapped
    assert wrapped != [max(-128, min(127, value)) for value in values]
    # It replaces no case that keeps its type.
    assert all("control:dtype=int8" in obligation for obligation in case["covered_obligations"])


@requires_torch
def test_operands_of_two_types_give_the_type_pytorch_gives() -> None:
    assert _operand_and_result_types(_target_pool("aten.add.Tensor")) == [("int8", "int32", "int32")]
    assert _operand_and_result_types(_target_pool("aten.cat.default")) == [("int8", "int32", "int32")]
    # A copy and an insertion keep the type of the first operand, so the second one wraps.
    for overload in ("aten.copy.default", "aten.slice_scatter.default", "aten.select_scatter.default"):
        assert _operand_and_result_types(_target_pool(overload)) == [("int8", "int32", "int8")]
    # PyTorch refuses a product of two types, and a fill does not read its operand.
    assert _operand_and_result_types(_target_pool("aten.mm.default")) == []
    assert _operand_and_result_types(_target_pool("aten.full_like.default")) == []


@requires_torch
def test_one_convolution_has_groups() -> None:
    pool = _target_pool("aten.convolution.default")
    grouped = [case for case in _selected(pool) if decode_arguments(case["arguments"])[0][8] != 1]
    (case,) = grouped
    (image, weight, *_rest), _kwargs = decode_arguments(case["arguments"])
    assert decode_arguments(case["arguments"])[0][8] * weight.shape[1] == image.shape[1]
    ungrouped = [case for case in _selected(pool) if case not in grouped]
    shapes = {(case["partition_assignment"]["shape"], case["partition_assignment"]["dtype"]) for case in ungrouped}
    assert (case["partition_assignment"]["shape"], case["partition_assignment"]["dtype"]) in shapes


@requires_torch
def test_a_case_says_what_its_expected_result_cannot_show() -> None:
    def hidden(overload: str) -> dict[str, dict]:
        cases = _selected(_target_pool(overload))
        controls = ("control:alpha", "control:other")
        return {
            next((case["partition_assignment"][name] for name in controls if name in case["partition_assignment"]), "")
            + case["partition_assignment"]["dtype"]: case.get("not_shown", {})
            for case in cases
        }

    assert not any(hidden("aten.mm.default").values()) and not any(hidden("aten.cat.default").values())
    assert all(set(case) == {"self"} for case in hidden("aten.copy.default").values())
    assert all(set(case) == {"self", "result"} for case in hidden("aten.fill.Scalar").values())
    subtractions = hidden("aten.sub.Tensor")
    assert {alpha for alpha, case in subtractions.items() if case} <= {"0int8", "0int32"}


@requires_torch
def test_values_that_hide_an_operand_by_chance_are_refused() -> None:
    import torch

    def hides(operand: list, weight: list) -> dict[str, str]:
        tensors = [torch.tensor(values, dtype=torch.int8) for values in (operand, weight)]
        return what_a_result_hides("aten.mm.default", tuple(tensors), {})

    require_shown(hides([[1, 2]], [[3, 4], [5, 6]]))
    # Two products of 64 and 2 wrap to zero in eight bits, whatever the other operand looks like next to zeros.
    for operand, weight in (([[64, 64]], [[2, 4], [2, 4]]), ([[1, 1]], [[1, 2], [2, 1]])):
        with pytest.raises(ValueError, match="other values would show more"):
            require_shown(hides(operand, weight))


@requires_torch
def test_the_canonical_shape_shows_a_default_result_type_if_a_larger_one_cannot_be_stored() -> None:
    (case,) = _without_result_type(_target_pool("aten.sum.dim_IntList", _bounds(300)))
    assert case["partition_assignment"]["shape"] == "rectangular"


@requires_torch
def test_a_default_result_type_needs_a_sum_that_cannot_overflow_the_accumulator() -> None:
    import torch

    overload = "aten.sum.dim_IntList"
    spec = {"numerical_semantics": {"operand_dtype": "int8", "accumulator_dtype": "int16"}}
    profile = BoundedCoverageProfile.for_target(spec, _bounds(), [overload])
    # 255 values of -128 fit 16 bits, and 256 do not. The values of this call are ones, which would fit.
    fits, overflows = (torch.ones((rows, 3), dtype=torch.int8) for rows in (255, 256))
    leave_result_type_out(overload, (fits, [0]), {}, profile)
    with pytest.raises(ValueError, match="the accumulator holds less than"):
        leave_result_type_out(overload, (overflows, [0]), {}, profile)


@requires_torch
@pytest.mark.parametrize("overload", ["aten.full_like.default", "aten._to_copy.default"])
def test_a_default_result_type_that_is_declared_repeats_no_case(overload: str) -> None:
    pool = _target_pool(overload)
    assert not _without_result_type(pool)
    assert all("is a declared type" in reason for reason in _default_result_refusals(pool).values())


@requires_torch
def test_a_product_that_can_overflow_the_accumulator_keeps_its_result_type() -> None:
    import torch

    overload = "aten.prod.default"
    profile = BoundedCoverageProfile.for_target(SPEC, _bounds(), [overload])
    default = leave_result_type_out(overload, (torch.ones(4, dtype=torch.int8),), {}, profile)
    assert default[1] == {"dtype": None}
    with pytest.raises(ValueError, match="can reach 2\\^35.00, and the accumulator holds less than 2\\^31"):
        leave_result_type_out(overload, (torch.ones(5, dtype=torch.int8),), {}, profile)


@requires_torch
@pytest.mark.parametrize("overload", ["aten.sum.dim_IntList", "aten.cumsum.default", "aten.full.default"])
def test_another_target_gets_a_default_result_type_only_if_it_declares_integers(overload: str) -> None:
    spec = load_software_spec(PHANTOM / "software-spec.yaml")
    facts = json.loads((PHANTOM / "contracts/rtl_facts/facts.json").read_text())
    contract = yaml.safe_load((PHANTOM / "contracts/target_contract.yaml").read_text())
    bounds = bounds_for_target(spec["target"], facts=facts, contract=contract)
    canonical = case_document(core_aten_cases()[overload])
    # A half-precision sum stays half precision by default, and the target has no integer store.
    pool = _one_overload_pool(overload, canonical, BoundedCoverageProfile.for_target(spec, bounds, [overload]))
    assert not _without_result_type(pool)
    assert _default_result_refusals(pool)
    spec["numerical_semantics"] |= {"operand_dtype": "int16", "accumulator_dtype": "i32"}
    profile = BoundedCoverageProfile.for_target(spec, bounds, [overload])
    (case,) = _without_result_type(_one_overload_pool(overload, canonical, profile))
    assert case["expected"]["dtype"] == "int64"
