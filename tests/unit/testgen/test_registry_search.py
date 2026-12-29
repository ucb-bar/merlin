import math
import random
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from merlin.testgen.support.registry import (  # noqa: E402
    CLASSES, Call, Chained, FloatBoundary, Program, Slot, Typed, candidate_calls, drawn, elements, emptied, fitted, join_traced, matrix_calls,
    optioned, probe_shapes, rescaled, resized, runs, screen, told_apart, widened, window_of, workload_calls,
)
from merlin.contracts import load_design  # noqa: E402
from merlin.testgen.support.generate import _outcome, _refused_calls, _telling, _witness  # noqa: E402
from merlin.testgen.support.search import (  # noqa: E402
    FLOAT_FORMS, LARGEST, LARGEST_FLOAT, LIMIT_ELEMENTS, _draw, _limit_calls, _options, _past, attempt, eager, exact, float_inputs, fresh_draws, inputs,
    isolated, limit_witnesses, program, search, tile_edge,
)

TYPES = (torch.int8, torch.int32, torch.float32)
SHAPES = probe_shapes(16)


def found(overload):
    return screen(overload, SHAPES, TYPES, (torch.int32,))


def test_a_gradient_supplies_the_arguments_of_a_backward_operator():
    forward, backward = "aten.avg_pool2d.default", "aten.avg_pool2d_backward.default"
    screens = {forward: found(forward), backward: found(backward)}
    traced = [call for call in join_traced(screens)[backward] if call.source == forward]
    assert traced
    grad, source, window = traced[0].args[:3]
    assert len(grad.shape) == len(source.shape) and len(window) == 2


@pytest.mark.parametrize("overload", ["aten.addmv.default", "aten.baddbmm.default", "aten.conv3d.default",
                                      "aten.reflection_pad2d.default", "aten.index_select.default"])
def test_arguments_that_depend_on_each_other_are_solved(overload):
    assert found(overload).calls


def test_a_default_option_is_varied_only_after_the_default_is_accepted():
    calls = found("aten.sum.default").calls
    assert dict(calls[0].kwargs) == {"dtype": None}
    assert {"dtype": torch.int32} in [dict(call.kwargs) for call in calls]


def test_an_argument_without_a_source_is_reported():
    assert found("aten.einsum.default").refusals == {"unfillable:str": 1}
    assert not found("aten.rand_like.default").calls


def test_candidates_are_deterministic_and_start_from_the_first_probe_shape():
    first, second = (list(candidate_calls("aten.permute.default", SHAPES, (torch.int32,))) for _ in range(2))
    assert first == second and first[0].slots() == [Slot(SHAPES[0][0])]


def test_a_quantized_program_rounds_and_saturates():
    program = Program(Call("aten.mul.Scalar", (Slot((4,)), 1.5)), torch.int8, torch.float32)
    result = program(torch.tensor([1, 3, 100, -100], dtype=torch.int8))
    assert result.dtype == torch.int8 and result.tolist() == [2, 4, 127, -128]


def test_a_chain_feeds_the_rescaled_and_saturated_sums_to_the_second_call():
    add = Program(Call("aten.add.Tensor", (Slot((2, 2)), Slot((2, 2)))), torch.int8, torch.int32)
    total = Program(Call("aten.sum.dim_IntList", (Slot((4,)), (0,))), torch.int8, torch.int32)
    ones, last = torch.ones(2, 2, dtype=torch.int8), torch.tensor([[2, 0], [120, -128]], dtype=torch.int8)
    result = Chained(add, total, (4,), 1.5)(ones, last)  # 4.5, 1.5, 181.5 and -190.5, rounded half to even.
    assert result.tolist() == 4 + 2 + 127 - 128


def test_a_call_is_fitted_to_the_rows_of_another_tensor():
    product = Call("aten.mm.default", (Slot((17, 18)), Slot((18, 19))))
    assert [s.shape for s in fitted(product, torch.int32, (2, 5, 7)).slots()] == [(10, 18), (18, 7)]
    assert fitted(product, torch.int32, ()) is None
    assert fitted(Call("aten.sum.default", (Slot((17, 18)),)), torch.int32, (5, 7)) is None


def test_index_maps_are_computed_in_bounds_inside_the_program():
    call = Call("aten.index_select.default", (Slot((5, 3)), 1, Slot((4,), "index")))
    source = torch.arange(15, dtype=torch.int8).reshape(5, 3)
    assert Program(call, torch.int8, torch.int8)(source)[0].tolist() == [0, 1, 2, 2]


def test_matrix_calls_need_the_product_shape_and_type():
    names = ["aten.matmul.default", "aten.add.Tensor", "aten.mm.default"]
    calls, refusals = matrix_calls(names, (3, 5, 7), False, torch.float32, torch.float32)
    assert [str(op) for op in calls] == ["aten.matmul.default", "aten.mm.default"]
    assert refusals == {"meta_refused:RuntimeError": 1}


def test_every_number_argument_also_takes_each_class_of_scalar():
    call = Call("aten.add.Scalar", (Slot((4,)), 2, 1))
    assert [(name, c.args[1:]) for name, _, c in rescaled(call)] == [
        *(("other", (v, 1)) for v in CLASSES), *(("alpha", (2, v)) for v in CLASSES)]
    whole = np.float32(-CLASSES[0])
    assert whole * (np.float32(1) / whole) < 1 and whole / whole == 1
    limited = Call("aten.clamp.default", (Slot((4,)), None, 5))
    assert {c.args[1] for *_, c in rescaled(limited)} == {None, *CLASSES}
    assert not list(rescaled(Call("aten.permute.default", (Slot((4, 3)), (1, 0)))))


def test_a_traced_call_is_also_rescaled_from_the_defaults_that_it_omits():
    assert [c.args[1:] for *_, c in rescaled(Call("aten.add.Scalar", (Slot((4,)), 2)))] == [
        *((v, 1) for v in CLASSES), *((2, v) for v in CLASSES)]
    product = Call("aten.addmm.default", (Slot((3, 5)), Slot((3, 4)), Slot((4, 5))))
    assert [dict(c.kwargs) for *_, c in rescaled(product, (0,))] == [{"beta": 0, "alpha": 1}, {"beta": 1, "alpha": 0}]


def test_a_resized_call_keeps_equal_axes_equal():
    call = resized(Call("aten.view.default", (Slot((17, 18)), (18, 17))), {18: 5})
    assert call.args == (Slot((17, 5)), (5, 17)) and call(torch.zeros(17, 5)).shape == (5, 17)


def recorded(overload, *args, **kwargs):
    signature = pytest.importorskip("m2m.coverage").signature
    return {"overload": overload, "args": signature(args), "kwargs": signature(kwargs)}


def test_a_workloads_calls_are_read_back_from_its_inventory_smallest_first():
    image, step, index = torch.zeros(2, 3, 9, 9), torch.zeros(5, 4), torch.zeros(3, dtype=torch.int64)
    calls, dropped = workload_calls([
        recorded("aten.mean.dim", image, [2, 3], True, dtype=torch.float32),
        recorded("aten.index_select.default", step, 0, index),
        recorded("aten.index_select.default", step, 0, index),
        recorded("aten.relu.default", torch.zeros(1 << 9, 1 << 9)),
        {"overload": "aten.no_such_operator.default", "args": [], "kwargs": {}},
    ])
    assert [str(call) for call in calls] == [
        "aten.index_select.default(data[5, 4], 0, index[3])",
        "aten.mean.dim(data[2, 3, 9, 9], [2, 3], True, dtype=torch.float32)",
    ]
    assert dropped == {"more_than_65536_elements": {"aten.relu.default": 1},
                       "unreadable:AttributeError": {"aten.no_such_operator.default": 1}}


@pytest.mark.parametrize("name", ["gemmini", "atlas"])
def test_probe_shapes_cross_the_row_of_the_designs_own_memories(name):
    design = load_design(f"examples/designs/{name}/spec")
    edge = max(m["row_elements"] for m in design.software["memories"].values())
    assert tile_edge(design) == edge
    assert all(edge < extent < 2 * edge for shape in probe_shapes(edge)[0] for extent in shape)


def test_a_design_without_integer_memories_has_no_limit_witness():
    design = load_design("examples/designs/atlas/spec")
    assert search(design, ["aten.permute.default"]) == {} and limit_witnesses(design, []) == ([], [])


@pytest.mark.parametrize("scale", [1, 4])
def test_limit_calls_cross_each_store_and_running_sum_of_the_design(scale):
    design = load_design("examples/designs/gemmini/spec")
    for memory in design.software["memories"].values():
        memory["bytes"] //= scale
    (m, k), (_, n) = probe_shapes(tile_edge(design))[0][:2]
    crossed, largest = set(), 0
    for call in _limit_calls(design, Call("aten.matmul.default", (Slot((m, k)), Slot((k, n))))):
        lhs, rhs = inputs(call, 8)
        found = _past(design, [lhs, rhs], [lhs.astype("int64") @ rhs.astype("int64")])
        crossed.update(limit.partition(":")[0] for limit in found)
        largest = max(largest, *lhs.shape) if "scratchpad:input0" in found else largest
    assert crossed == {*design.software["memories"], "partial_sum"}
    memory = design.software["memories"]["scratchpad"]
    assert largest == memory["bytes"] // memory["row_elements"] + 1


def test_every_operator_that_holds_an_operand_crosses_the_operand_store():
    design = load_design("examples/designs/gemmini/spec")
    held = (Call("aten.mm.default", (Slot((17, 18)), Slot((18, 19)))), Call("aten.linear.default", (Slot((17, 18)), Slot((17, 18)))),
            Call("aten.conv2d.default", (Slot((2, 34, 7, 7)), Slot((18, 17, 3, 3)), None, (1, 2), (1, 2), (1, 2), 2)))
    passed = Call("aten.permute.default", (Slot((17, 18)), (1, 0))), Call("aten.t.default", (Slot((17, 18)),))
    record = {call: attempt(design, call, torch.int8, torch.int32, (torch.int8, torch.int32)) for call in held + passed}
    empty = Call("aten.mm.default", (Slot((0, 18)), Slot((18, 19)))), torch.int32, record[held[0]] | {"empty": [(0, 18)]}
    limited, lost = limit_witnesses(design, [empty, *((c, torch.int32, r) for c, r in record.items())])
    assert not lost
    crossed = {call.overload for call, _, r in limited if "scratchpad:input0" in r["past"]}
    assert crossed == {*(call.overload for call in held), "aten.permute.default"}
    assert max(elements(call, torch.int32) for call, *_ in limited) <= LIMIT_ELEMENTS


def test_an_input_with_room_for_every_value_of_its_type_holds_each_one():
    first, second, small = inputs(Call("aten.cat.default", ((Slot((2, 17, 18)), Slot((2, 17, 18)), Slot((5, 7))), 0)), 8)
    assert np.unique(first).size == np.unique(second).size == 256 and not np.array_equal(first, second)
    assert np.unique(small).size > 20 and small.min() < 0 < small.max()


def test_a_wide_input_holds_both_ends_of_its_type_and_the_values_around_zero():
    values, tiny = inputs(Call("aten.stack.default", ((Slot((17, 18), wide=True), Slot((3,), wide=True)), 0)), 8, 32)
    limits = np.iinfo(np.int32)
    assert {limits.min, limits.max, -1, 0, 1} <= set(values.flat) and values.dtype == np.int32 and tiny.shape == (3,)
    narrow = np.abs(values.astype(np.int64)) <= 128
    assert 1 / 5 < narrow.mean() < 1 / 2


def test_every_input_is_emptied_together_and_alone():
    call = Call("aten.cat.default", ((Slot((17, 18)), Slot((17, 18))), 0))
    shapes = [tuple(slot.shape for slot in empty.slots()) for empty in emptied(call)]
    assert shapes == [((0, 18), (0, 18)), ((17, 0), (17, 0)), ((0, 18), (17, 18)), ((17, 18), (0, 18))]
    assert len(list(emptied(replace(call, source="aten.stack.default")))) == 2


def test_a_returned_program_keeps_the_type_that_pytorch_chooses():
    total = Typed(Call("aten.sum.default", (Slot((3,)),), (("dtype", None),)))
    result = total(torch.tensor([127, 127, 127], dtype=torch.int8))
    assert result.dtype == torch.int64 and result.item() == 381
    ratio = Typed(Call("aten.div.Scalar", (Slot((2,)), 2)))
    result = ratio(torch.tensor([3, 1 << 30], dtype=torch.int32))
    assert result.dtype == torch.float32 and result.tolist() == [1.5, 2.0**29]


def test_a_float_boundary_rounds_to_steps_and_saturates():
    call = Call("aten.div.Scalar", (Slot((5,)), 2))
    result = FloatBoundary(call, torch.int8)(torch.tensor([2, 6, 3, 1000, -1000]) / 128)
    assert (result * 128).tolist() == [1, 3, 2, 64, -64]
    (values,) = float_inputs(call, 1 / 128)
    assert values.dtype == np.float32 and values.shape == (5,)


def test_a_product_without_an_integer_kernel_is_computed_exactly_in_binary64():
    call = Call("aten.convolution_backward.default", (
        Slot((2, 18, 5, 5)), Slot((2, 17, 7, 7)), Slot((18, 17, 3, 3)), (0,), (1, 1), (0, 0), (1, 1), False, (0, 0), 1,
        (True, True, False)))
    args = tuple(torch.from_numpy(a) for a in inputs(call, 8))
    (source, weight), made = eager(Program(call, torch.int8, torch.int32), args)
    grad, data, kernel = (a.to(torch.int32) for a in args)
    assert made == "pytorch_eager_binary64" and source.dtype == weight.dtype == np.int32
    assert np.array_equal(source, torch.nn.grad.conv2d_input(data.shape, kernel.double(), grad.double()).numpy())
    assert np.array_equal(weight, torch.nn.grad.conv2d_weight(data.double(), kernel.shape, grad.double()).numpy())


def test_a_call_that_scales_one_element_is_also_kept_in_float():
    outcome = search(load_design("examples/designs/gemmini/spec"), ["aten.div.Scalar"], jobs=1)["aten.div.Scalar"]
    forms = {(record["form"], str(compute)) for _, compute, record in outcome["witnesses"]}
    assert forms == {("raw", "torch.float32"), ("returned", "torch.int8"), ("returned", "torch.int32"),
                     ("boundary", "torch.float32")}


def test_the_suite_holds_a_tiny_a_whole_and_a_huge_scalar_whose_result_saturates():
    design, held = load_design("examples/designs/gemmini/spec"), torch.iinfo(torch.int64).max
    outcomes = search(design, ["aten.div.Scalar", "aten.mul.Scalar", "aten.true_divide.Scalar"], jobs=2)
    for overload in outcomes:
        saturated = {}
        for call, compute, record in _telling(design, outcomes)[0]:
            if call.overload == overload and "extreme" in record and record["form"] == "raw":
                model, arrays = program(call, torch.int8, compute)
                (result,), _ = eager(model, tuple(map(torch.from_numpy, arrays)))
                saturated.setdefault(call.args[1], set()).add(set(np.unique(result)) == {-128, 0, 127})
        tiny, whole, huge = sorted(saturated, key=abs)
        assert saturated[tiny] != saturated[huge] <= saturated[whole] and tiny < 0 < huge and isinstance(whole, int)
        assert (len(saturated[whole]) == 2) == (overload == "aten.mul.Scalar")
        assert abs(tiny) * held < 1 and huge > held


def test_rounded_floats_come_from_each_class_of_scalar_and_from_tensors_beyond_a_store():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.mul.Scalar"], jobs=1))
    floats = [(call, record) for call, compute, record in kept if record["form"] == "returned" and compute == torch.int32]
    past = {(record["form"], compute) for call, compute, record in kept
            if "scratchpad:input0" in record["past"] and math.frexp(call.args[1])[0] != 0.5}
    assert {scalar for scalar in CLASSES if isinstance(scalar, float)} <= {call.args[1] for call, _ in floats}
    assert past >= {("returned", torch.int8), ("returned", torch.int32), ("boundary", torch.float32)}


def test_only_a_product_scaled_in_floats_past_its_input_type_is_left_to_the_cpu(tmp_path):
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, ["aten.baddbmm.default"], jobs=1)
    drawn_calls, _ = _draw(design, 3, ("aten.baddbmm.default", outcomes["aten.baddbmm.default"]["witnesses"]))
    for index, witnesses in enumerate((_telling(design, outcomes)[0], drawn_calls)):
        rows = [(max(abs(dict(call.kwargs)[name]) for name in ("beta", "alpha")),
                 compute, _witness(tmp_path, design, (100 * index + i, call, compute, record)))
                for i, (call, compute, record) in enumerate(witnesses) if "terms" not in record]
        assert {size > 127 for size, *_ in rows} == {False, True}
        assert all(("host_only" in row) == (size > 127 and compute.is_floating_point) for size, compute, row in rows)


def test_the_suite_returns_floats_scaled_by_a_tiny_and_a_huge_scalar():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.mul.Scalar", "aten.div.Scalar"], jobs=2))
    returned = {(call.overload, compute, abs(call.args[1]) > 1) for call, compute, record in kept
                if "extreme" in record and record["form"] == "returned"}
    assert returned == {(overload, compute, huge) for overload in ("aten.mul.Scalar", "aten.div.Scalar")
                        for compute in (torch.int8, torch.int32) for huge in (False, True)}


def test_a_wide_sum_with_a_number_is_kept_for_each_size_of_the_number():
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, ["aten.sub.Scalar", "aten.rsub.Scalar"], jobs=2)
    for overload in outcomes:
        numbers = {call.args[1] for call, compute, record in _telling(design, outcomes)[0]
                   if call.overload == overload and record["form"] == "returned" and compute == torch.int32}
        assert any(1 < n < 128 and n % 1 for n in numbers) and any(2**24 < n < 2**31 for n in numbers)
        assert any(2**31 < abs(n) < 2**32 for n in numbers) and any(abs(n) > 2**32 for n in numbers)


def test_a_matrix_power_multiplies_the_result_of_a_product():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.matrix_power.default"], jobs=1))
    assert any(call.args[1] > 2 and "host_only" not in record for call, _, record in kept)


def test_only_a_wide_input_whose_product_is_rounded_before_a_sum_has_no_limit_on_host_work(tmp_path):
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.rsub.Scalar"], jobs=1))
    exempt = [witness for witness in kept if "host_only" in witness[2]]
    assert exempt and all(compute == torch.int32 and abs(call.args[2]) > 1 for call, compute, _ in exempt)
    assert _witness(tmp_path, design, (0, *exempt[0]))["host_only"] == "rounds_twice"
    assert any(compute == torch.int32 and record["form"] == "returned" for _, compute, record in kept if "host_only" not in record)


def test_a_sum_of_one_product_takes_the_place_of_no_other_call():
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, ["aten.mm.default"], jobs=1)
    without = {name: outcome | {"witnesses": [w for w in outcome["witnesses"] if "product" not in w[2]]}
               for name, outcome in outcomes.items()}
    kept, others = ({(str(call), str(compute), record["form"]) for call, compute, record in _telling(design, found)[0]
                     if "product" not in record} for found in (outcomes, without))
    assert kept == others and len(_telling(design, outcomes)[0]) > len(kept)


def test_a_choice_between_an_element_and_a_number_keeps_the_limit_on_host_work():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.where.ScalarOther"], jobs=1))
    assert any(compute == torch.int32 and record["form"] == "returned" for _, compute, record in kept)
    assert not any("host_only" in record for *_, record in kept)


def test_the_suite_copies_bools_and_leaves_the_limits_to_numbers():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten._to_copy.default", "aten.cat.default"], jobs=2))
    bools = [(dict(call.kwargs)["dtype"], record["past"]) for call, compute, record in kept if compute == torch.bool]
    assert sorted(bools, key=str) == [(torch.int32, []), (torch.int8, [])]


def test_a_convolution_gradient_of_a_single_output_is_kept():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.conv1d.default", "aten.convolution_backward.default"], jobs=2))
    lengths = {tuple(slot.shape[-1] == 1 for slot in call.slots()) for call, *_ in kept
               if call.overload == "aten.convolution_backward.default"}
    assert lengths >= {(True, False, False), (False, False, False)}


def test_a_sum_with_a_wide_input_is_kept_with_an_integer_clamp():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.addmm.default"], jobs=1))
    clamped = {tuple(slot.wide for slot in call.slots()): (call, compute) for call, compute, record in kept
               if record["form"] == "clamped"}
    assert clamped.keys() == {(False, False, False), (True, False, False)}
    model, arrays = program(*clamped[True, False, False][:1], torch.int8, torch.int32, "clamped")
    (result,), _ = eager(model, tuple(map(torch.from_numpy, arrays)))
    total = arrays[0].astype(np.int64) + arrays[1].astype(np.int64) @ arrays[2]
    assert result.dtype == np.int8 and np.array_equal(result, np.clip(total.astype(np.int32), -128, 127))
    assert 0.1 <= np.mean(abs(result.astype(int) * 2 + 1) < 255) < 1


def test_a_clamped_program_clamps_a_result_of_any_wider_integer():
    design = load_design("examples/designs/gemmini/spec")
    call = Call("aten.sum.dim_IntList", (Slot((17, 18)), (1,)))
    record = attempt(design, call, torch.int8, torch.int32, (torch.int8, torch.int32), form="clamped")
    assert record["written_as"].endswith("int8 -> int8") and record["exit"] == "scaled"


def test_a_call_whose_type_the_exporter_gets_wrong_is_refused():
    design = load_design("examples/designs/gemmini/spec")
    call = Call("aten.threshold_backward.default", (Slot((17, 18)), Slot((17, 18), "index"), 0.5))
    refused = attempt(design, call, torch.int8, torch.int32, (torch.int8, torch.int32), form="clamped")
    assert refused == "export_refused:RuntimeError"


def test_a_limit_whose_worker_is_lost_is_named(monkeypatch):
    from merlin.testgen.support import search as module

    design, call = load_design("examples/designs/gemmini/spec"), Call("aten.t.default", (Slot((17, 18)),))
    monkeypatch.setattr(module, "isolated", lambda function, items, **_: ["worker_lost"] * len(items))
    assert limit_witnesses(design, [(call, torch.int8, {"mapping": "transfer", "exit": "copy"})]) == ([], [str(call)])


@pytest.fixture(scope="module")
def pool_suite():
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, [
        "aten.avg_pool2d.default", "aten.avg_pool2d_backward.default", "aten.fill.Scalar", "aten.split_with_sizes.default"], jobs=4)
    return outcomes, _telling(design, outcomes)[0]


def test_an_option_is_kept_only_where_it_changes_the_result(pool_suite):
    outcomes, kept = pool_suite
    options = {record["option"]: call for call, _, record in kept
               if "option" in record and call.overload == "aten.avg_pool2d.default"}
    assert options.keys() == {"ceil_mode", "count_include_pad", "divisor_override"}
    for name, call in options.items():
        source = torch.randint(-128, 128, call.slots()[0].shape).float()
        if name != "divisor_override":  # None there: the other value would be any number
            other = next(trial for option, trial in optioned(call, torch.int8) if option == name)
            assert not torch.equal(call(source), other(source))
    assert outcomes["aten.avg_pool2d.default"]["reasons"]["same_result:count_include_pad"]


def test_each_class_of_scalar_and_uneven_split_sizes_reach_the_suite(pool_suite):
    _, kept = pool_suite
    assert set(CLASSES) <= {call.args[1] for call, *_ in kept if call.overload == "aten.fill.Scalar"}
    assert any(len(set(call.args[1])) > 1 for call, *_ in kept if call.overload == "aten.split_with_sizes.default")


def test_no_trial_of_a_call_with_two_tensors_that_must_fit_kills_its_worker(pool_suite):
    outcomes, kept = pool_suite
    assert not outcomes["aten.avg_pool2d_backward.default"]["reasons"]["worker_lost"]
    assert any(call.args[2] == (2, 4) for call, *_ in kept if call.overload == "aten.avg_pool2d_backward.default")


def test_no_kept_call_proves_only_what_the_others_do(pool_suite):
    _, kept = pool_suite
    for i, (*_, record) in enumerate(kept):
        others = {proof for j, (*_, other) in enumerate(kept) if i != j for proof in other["proves"]}
        assert record["past"] or set(record["proves"]) - others


def test_the_last_step_drops_no_call_that_crosses_a_limit(monkeypatch):
    from merlin.testgen.support import generate

    probed, deep, wide = (Call("aten.t.default", (Slot((n, 2)),)) for n in (3, 4, 5))
    record = {"mapping": "transfer", "exit": "copy", "form": "raw", "inputs": 1, "written_as": "", "past": [], "single": (), "small": False, "long": False}
    limited = [(deep, torch.int8, record | {"past": ["a"]}), (wide, torch.int8, record | {"past": ["a", "b"]})]
    monkeypatch.setattr(generate, "limit_witnesses", lambda *_: (limited, []))
    kept, _ = _telling(None, {"aten.t.default": {"witnesses": [(probed, torch.int8, record)]}})
    assert [call for call, *_ in kept] == [deep, wide]


def test_a_window_is_smaller_than_its_image_and_has_different_sides():
    call = Call("aten.conv2d.default", (Slot((2, 17, 7, 7)), Slot((2, 17, 7, 7))))
    image, window = (slot.shape for slot in told_apart(call, lambda c: runs(c, (torch.float32,))).slots()[:2])
    assert window[2] != window[3] and max(window[2:]) < min(image[2:])


def test_a_call_through_a_type_that_the_frontend_refuses_is_not_kept():
    design, held = load_design("examples/designs/gemmini/spec"), (torch.int8, torch.int32)
    refused = attempt(design, Call("aten._cast_Half.default", (Slot((17, 18)), False)), torch.int8, torch.float32, held)
    assert refused == "frontend_refused:f16"
    assert not isinstance(attempt(design, Call("aten._cast_Int.default", (Slot((17, 18)), False)), torch.int8, torch.int32, held), str)


def test_a_float_program_with_wrong_values_is_refused(monkeypatch):
    from merlin.testgen.support import search as module

    call = Call("aten.div.Scalar", (Slot((17, 18)), 3))
    design, held = load_design("examples/designs/gemmini/spec"), (torch.int8, torch.int32)
    record = attempt(design, call, torch.int8, torch.float32, held)
    assert attempt(design, call, torch.int8, torch.int8, held, form="returned", record=record)["form"] == "returned"
    evaluate = module.reference.evaluate
    monkeypatch.setattr(module.reference, "evaluate", lambda *args: [np.nextafter(v, 9) for v in evaluate(*args)])
    assert attempt(design, call, torch.int8, torch.int8, held, form="returned", record=record) == "mlir_numerical_mismatch"
    monkeypatch.setattr(module.reference, "evaluate", lambda *args: [np.where(v == 0, -v, v) for v in evaluate(*args)])
    assert attempt(design, call, torch.int8, torch.int8, held, form="returned", record=record) == "mlir_numerical_mismatch:zero_sign"


def test_two_zeros_of_different_sign_are_not_exact():
    zero = np.zeros(1, np.float32)
    assert exact([zero], [zero]) and not exact([zero], [-zero])


def test_a_seed_decides_every_part_of_a_drawn_call():
    call = Call("aten.add.Scalar", (Slot((17, 18)), 2, 1))

    def draw(seed):
        rng = random.Random(seed)
        return [drawn(call, rng, 16) for _ in range(20)]

    first, other = draw(1), draw(2)
    assert first == draw(1) and first != other
    assert len({c.slots()[0].shape for c in first}) > 10 and len({c.seed for c in first}) == 20
    assert not np.array_equal(inputs(replace(call, seed=1), 8)[0], inputs(replace(call, seed=2), 8)[0])
    changed = [c.args[1:] for c in first]
    assert all((other, alpha) != (2, 1) for other, alpha in changed) and any(value < 0 for pair in changed for value in pair)


def test_a_draw_makes_new_calls_of_the_matched_overloads():
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, ["aten.div.Scalar", "aten.sum.dim_IntList"], jobs=2)

    def draw(seed):
        return [(call, compute, record["form"]) for call, compute, record in fresh_draws(design, outcomes, seed, 2)[0]]

    first = draw(1)
    assert first == draw(1) and not {call for call, *_ in first} & {call for call, *_ in draw(2)}
    assert {call.overload for call, *_ in first} == {*outcomes}
    assert {form for call, _, form in first if call.overload == "aten.div.Scalar"} == {"raw", "returned", "boundary"}
    sizes = [min(call.slots()[0].shape) for call, *_ in first if call.overload == "aten.sum.dim_IntList"]
    assert min(sizes) == 0 and sum(size > 0 for size in sizes) == 3


def reserved(size):
    return len(bytearray(size))


def test_a_worker_that_needs_too_much_memory_loses_only_its_item():
    assert isolated(reserved, [64 << 30, 4], 1) == ["worker_lost", 4]


def accepts(call):
    return runs(call, TYPES)


@pytest.mark.parametrize("call,changed", [
    (Call("aten.constant_pad_nd.default", (Slot((4, 5)), (1, 1, 1, 1))), (1, 2, 3, 4)),
    (Call("aten.diagonal.default", (Slot((4, 5)),)), 1),
    (Call("aten.sum.dim_IntList", (Slot((4, 5)), None)), (1,)),
    (Call("aten.roll.default", (Slot((4, 5)), (8, 9), (0, 1))), (8, 9)),
], ids=["equal-entries", "omitted-default", "no-axis", "already-telling"])
def test_integers_that_a_lowering_could_ignore_are_changed(call, changed):
    apart = told_apart(call, accepts)
    assert apart.args[1] == changed and accepts(apart)
    assert (apart is call) == (call.args[1:] == ((8, 9), (0, 1)))


def test_a_convolution_gets_groups_and_two_different_numbers_and_sides_everywhere():
    call = Call("aten.conv2d.default", (Slot((2, 17, 7, 7)), Slot((18, 17, 3, 3)), None, (1, 1), (0, 0), (1, 1), 1))
    source, weight, _, stride, padding, dilation, groups = told_apart(call, accepts).args
    assert groups == 2 and source.shape[1] == 2 * weight.shape[1]
    assert all(first != second for first, second in (stride, padding, dilation, source.shape[2:], weight.shape[2:]))
    assert dict(optioned(told_apart(call, accepts), torch.int8))["bias"].args[2] in {Slot((n,)) for n in range(40)}


@pytest.mark.parametrize("call,padding", [
    (Call("aten.conv2d.default", (Slot((2, 34, 7, 7)), Slot((18, 17, 3, 3)), None, (1, 2), (1, 2), (1, 2), 2)), (1, 2)),
    (Call("aten.conv1d.padding", (Slot((2, 17, 7)), Slot((18, 17, 3)), None, (1,), "same", (2,), 1)), (2,)),
    (Call("aten.conv3d.default", (Slot((1, 3, 5, 5, 5)), Slot((4, 3, 3, 3, 3)))), (0, 0, 0)),
    (Call("aten.conv1d.padding", (Slot((2, 17, 7)), Slot((18, 17, 4)), None, (1,), "same", (1,), 1)), None),
    (Call("aten.convolution.default", (Slot((2, 18, 7, 7)), Slot((18, 17, 3, 3)), None, (1, 1), (0, 0), (1, 1), True, (0, 0), 1)), None),
    (Call("aten.matmul.default", (Slot((17, 18)), Slot((18, 19)))), None),
], ids=["grouped", "same", "volume", "uneven-same", "transposed", "matmul"])
def test_the_window_of_a_call_computes_its_results(call, padding):
    window = window_of(call)
    assert (window and window.padding) == padding
    if window:
        arrays = [np.random.default_rng(1).integers(-9, 10, size=slot.shape, dtype=np.int8) for slot in call.slots()]
        expected = call(*(torch.from_numpy(a).double() for a in arrays)).numpy()
        assert np.array_equal(window.evaluate(load_design("examples/designs/gemmini/spec"), "matmul", *arrays)[0], expected)


@pytest.fixture(scope="module")
def window_suite():
    design = load_design("examples/designs/gemmini/spec")
    return _telling(design, search(design, ["aten.conv2d.default"], jobs=4))[0]


def test_a_direct_window_is_told_apart_without_the_groups_that_rule_it_out(window_suite):
    kept = [(call, record) for call, _, record in window_suite if "told" in record and record["form"] == "raw"]
    direct = next(call for call, record in kept if record["direct"])
    _, weight, _, stride, padding, _, groups = direct.args
    assert groups == 1 and stride[0] != stride[1] and any(padding) and weight.shape[2] != weight.shape[3]
    assert any(call.args[-1] > 1 for call, _ in kept)


def test_a_direct_window_is_also_clamped_and_crosses_the_operand_store(window_suite):
    direct = [record for *_, record in window_suite if record.get("direct")]
    assert "clamped" in {record["form"] for record in direct}
    assert any("scratchpad:input0" in record["past"] for record in direct)


def test_the_windows_of_a_told_pool_overlap_and_each_option_changes_alone():
    pool = told_apart(Call("aten.avg_pool2d.default", (Slot((2, 17, 7, 7)), (1, 1))), accepts)
    _, window, stride, padding, ceil, counted, divisor = pool.args
    assert all(w > s > p >= 0 for w, s, p in zip(window, stride, padding, strict=True)) and any(padding) and divisor
    changed = {name: call.args for name, call in optioned(pool, torch.int8)}
    assert changed == {"ceil_mode": (*pool.args[:4], not ceil, counted, divisor),
                       "count_include_pad": (*pool.args[:5], not counted, divisor),
                       "divisor_override": (*pool.args[:6], None)}


def test_a_told_window_covers_two_axes_even_if_a_simpler_overload_supplies_one_row():
    overloads = ["aten.avg_pool1d.default", "aten.avg_pool2d.default"]
    found = search(load_design("examples/designs/gemmini/spec"), overloads, jobs=2)[overloads[1]]["witnesses"]
    assert any(min(call.args[1]) > 1 for call, _, record in found if "kernel_size" in record.get("told", ()))


def test_an_option_is_also_tried_together_with_another_one():
    pool = Call("aten.avg_pool3d.default", (Slot((2, 17, 6, 7)), (2, 4, 6), (1, 2, 3), (0, 1, 1), False, False, 3))
    found = _options(load_design("examples/designs/gemmini/spec"), TYPES, [pool], Counter())
    assert (True, None) in [call.args[5:] for call, *_ in found]


def test_an_average_whose_divisor_is_no_power_of_two_is_spread_over_overlapping_windows(pool_suite):
    found = pool_suite[0]["aten.avg_pool2d_backward.default"]["witnesses"]
    assert any(record["exit"] == "scaled" and record["terms"][1] > 1 and any(np.frexp(s)[0] != 0.5 for s in record["scales"])
               for *_, record in found)


@pytest.mark.parametrize("window, stride, expected", [((3, 1), (2, 2), [np.float32(1 / 3)]),
                                                      ((3, 2), (2, 1), "region_refused:rounding_decides")])
def test_an_average_is_kept_or_reports_that_rounding_decides_it(window, stride, expected):
    shape = 2, 17, *((7 - w) // s + 1 for w, s in zip(window, stride))
    call = Call("aten.avg_pool2d_backward.default",
                (Slot(shape), Slot((2, 17, 7, 7)), window, stride, (0, 0), False, True, None))
    result = attempt(load_design("examples/designs/gemmini/spec"), call, torch.int8, torch.float32, (torch.int8, torch.int32))
    assert (result if isinstance(result, str) else result["scales"]) == expected


def test_a_matched_overload_also_reports_why_its_other_calls_were_refused():
    call = Call("aten.neg.default", (Slot((3,)),))
    row = _outcome({"witnesses": [(call, torch.int8, {})], "reasons": Counter({"region_refused:rounding_decides": 2})})
    assert row["status"] == "matched" and row["reasons"] == {"region_refused:rounding_decides": 2}


def test_one_call_is_kept_for_each_reason_and_none_of_a_core_operation_with_a_mapping(tmp_path):
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, ["aten.div.Scalar", "aten.dot.default", "aten.exp.default", "aten.ger.default"], jobs=4)
    assert outcomes["aten.div.Scalar"]["witnesses"] and "region_refused:tail_domain" in outcomes["aten.div.Scalar"]["refused"]
    rows, unfit = _refused_calls(tmp_path, design, outcomes, 4, 0)
    kept = {row["host_only"]: row["overload"] for row in rows}
    assert len(kept) == len(rows) and kept["region_refused:product_of_inputs"] == "aten.ger.default"
    assert "aten.div.Scalar" not in kept.values() and "region_refused:tail_domain" not in unfit
    assert unfit["region_refused:product_of_inputs"] == {"aten.dot.default": "has_a_mapping"}
    assert unfit["region_refused:undefined_value"] == {"aten.exp.default": "depends_on_a_math_library"}
    assert all(row["mlir_exact"] and (tmp_path / row["directory"]).is_dir() for row in rows)


def test_the_suite_holds_large_programs_and_a_draw_holds_none_past_the_limit(monkeypatch):
    design, limit = load_design("examples/designs/gemmini/spec"), "merlin.testgen.support.search.LARGEST"
    outcomes = search(design, ["aten.kron.default", "aten.mul.Scalar"], jobs=2)
    large = {(r["mapping"], r["exit"], r["form"], r["large"]): (call, compute)
             for call, compute, r in _telling(design, outcomes)[0] if "large" in r}
    limits = {key: LARGEST_FLOAT if key[2] in FLOAT_FORMS else LARGEST for key in large}
    assert len(large) > 4 and all(limits[k] // 2 < elements(*witness) <= limits[k] for k, witness in large.items())
    assert {(form, kind) for *_, form, kind in large} >= {
        ("returned", "torch.int8"), ("returned", "torch.int32"), ("boundary", "torch.float32")}
    for form in (("raw", True), ("clamped", False)):
        assert large["accumulate", "scaled", *form][0].overload == "aten.kron.default"
    monkeypatch.setattr(limit, 1 << 16)
    found, reasons = _draw(design, 2, ("aten.kron.default", outcomes["aten.kron.default"]["witnesses"]))
    assert found and all(elements(call, compute) <= 1 << 16 for call, compute, _ in found) and reasons["too_large"]
    monkeypatch.setattr("merlin.testgen.support.search.LARGEST_FLOAT", 1 << 11)
    found, _ = _draw(design, 2, ("aten.mul.Scalar", outcomes["aten.mul.Scalar"]["witnesses"]))
    assert found and all(elements(call, compute) <= 1 << 10 for call, compute, record in found if record["form"] in FLOAT_FORMS)


def test_a_sum_that_leaves_the_accumulator_is_kept_under_the_limit_on_host_work(tmp_path):
    design, sums = load_design("examples/designs/gemmini/spec"), {"aten.cumsum.default", "aten.sum.dim_IntList"}
    outcomes = search(design, [*sums, "aten.div.Scalar"], jobs=3)
    assert all(outcome["witnesses"] and "region_refused:no_readout" in outcome["refused"] for outcome in outcomes.values())
    rows, _ = _refused_calls(tmp_path, design, outcomes, 2, 0)
    assert {row["overload"] for row in rows} == sums and not any("host_only" in row for row in rows)
    for row in rows:
        arrays = np.load(tmp_path / row["directory"] / "tensors.npz")
        assert arrays["arg0"].dtype == np.int32 and abs(arrays["out0"]).max() > np.iinfo(np.int32).max


def test_every_factor_of_a_told_call_is_different_and_its_second_operand_repeats():
    product = told_apart(Call("aten.addmm.default", (Slot((4, 6)), Slot((4, 5)), Slot((5, 6)))), accepts)
    beta, alpha = (dict(product.kwargs)[name] for name in ("beta", "alpha"))
    assert beta != alpha and not {beta, alpha} & {0, 1}
    assert told_apart(Call("aten.add.Tensor", (Slot((4, 5)), Slot((4, 5)))), accepts).args == (Slot((4, 5)), Slot((5,)))


def test_a_sum_is_also_kept_in_a_type_that_it_leaves():
    design = load_design("examples/designs/gemmini/spec")
    witnesses = search(design, ["aten.sum.dim_IntList"], jobs=1)["aten.sum.dim_IntList"]["witnesses"]
    (call, compute, record), = [w for w in witnesses if w[2].get("option") == "dtype"]
    assert dict(call.kwargs)["dtype"] == torch.int8 and record["exit"] == "wrapped"
    assert any(record["small"] for *_, record in witnesses)


def test_the_search_goes_on_until_a_call_is_small():
    overload = "aten.repeat.default"
    witnesses = search(load_design("examples/designs/gemmini/spec"), [overload], jobs=1)[overload]["witnesses"]
    assert any(record["small"] for *_, record in witnesses)


def test_a_gradient_is_traced_from_a_call_with_telling_arguments_first():
    screens = {name: found(name) for name in ("aten.avg_pool2d.default", "aten.avg_pool2d_backward.default")}
    first = join_traced(screens)["aten.avg_pool2d_backward.default"][0]
    assert first.source == "aten.avg_pool2d.default" and first.args[2] > first.args[3]


def test_calls_that_pytorch_refused_do_not_push_out_the_telling_ones_of_another_rank():
    general = "aten.convolution.default"
    calls = join_traced({name: found(name) for name in ("aten.conv1d.default", "aten.conv2d.default", general)})[general]
    assert {call.rank() for call in calls if call.source.startswith("aten.") and call.args[3][0] > 1} == {3, 4}


def test_a_start_moves_a_smaller_tensor_inside_the_larger_one():
    call = Call("aten.slice_scatter.default", (Slot((17, 18)), Slot((17, 18)), 0, None, None, 1))
    target, source, dim, start, *_ = told_apart(call, accepts).args
    assert start and source.shape[dim] < target.shape[dim]


def test_random_axis_lists_have_any_length_and_repeat_with_the_seed():
    call = Call("aten.sum.dim_IntList", (Slot((4, 5, 6)), (0,), False))
    drawn_axes = {told_apart(call, accepts, random.Random(seed)).args[1] for seed in range(30)}
    assert {len(axes) for axes in drawn_axes} == {1, 2, 3}
    assert told_apart(call, accepts, random.Random(3)) == told_apart(call, accepts, random.Random(3))


def test_the_search_keeps_a_call_with_telling_integers_and_names_unread_inputs():
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, ["aten.diagonal.default", "aten.view_as.default"], jobs=2)
    told = [call for call, _, record in outcomes["aten.diagonal.default"]["witnesses"] if "told" in record]
    assert told and told[0].args[1] != 0
    assert all(record["hidden"] for *_, record in outcomes["aten.view_as.default"]["witnesses"])
    assert not any(record["hidden"] for *_, record in outcomes["aten.diagonal.default"]["witnesses"])


def test_a_wide_program_reads_the_types_of_its_slots_and_returns_what_pytorch_does():
    design = load_design("examples/designs/gemmini/spec")
    call = Call("aten.add.Tensor", (Slot((4, 5)), Slot((4, 5))), (("alpha", 1),))
    both, first, second = widened(call)
    assert [[slot.wide for slot in c.slots()] for c in (both, first, second)] == [[True, True], [True, False], [False, True]]
    model, arrays = program(second, torch.int8, torch.int32, "wide")
    assert [str(a.dtype) for a in arrays] == ["int8", "int32"]
    assert exact(eager(model, [torch.from_numpy(a) for a in arrays])[0], [arrays[0].astype(np.int32) + arrays[1]])
    record = attempt(design, second, torch.int8, torch.int32, (torch.int8, torch.int32), form="wide")
    assert record["written_as"].endswith("int8 int32 -> int32")
    (alone,) = widened(Call("aten.neg.default", (Slot((4, 5)),)))
    assert alone.args[0].wide


@pytest.mark.parametrize("overload,args,mapping", [
    ("aten.mm.default", (Slot((5, 6)), Slot((6, 7))), "weighted_wide"),
    ("aten.bmm.default", (Slot((2, 5, 6)), Slot((2, 6, 7))), "weighted_wide"),
    ("aten.addmm.default", (Slot((5, 7)), Slot((5, 6)), Slot((6, 7))), "weighted_wide"),
    ("aten.convolution.default",
     (Slot((2, 3, 6, 6)), Slot((4, 3, 3, 3)), None, (1, 1), (1, 1), (1, 1), False, (0, 0), 1), "weighted_wide"),
    ("aten.sum.dim_IntList", (Slot((5, 6)), (1,)), "accumulate"),
    ("aten.cumsum.default", (Slot((5, 6)), 0), "accumulate"),
    ("aten.mul.Tensor", (Slot((5, 6)), Slot((5, 6))), None),
    ("aten.dot.default", (Slot((6,)), Slot((6,))), "weighted_wide"),
])
def test_only_matrix_products_and_sums_of_wide_inputs_have_a_mapping(overload, args, mapping):
    design = load_design("examples/designs/gemmini/spec")
    call = list(widened(Call(overload, args), (torch.int32,)))[mapping == "accumulate"]
    record = attempt(design, call, torch.int8, torch.int32, (torch.int8, torch.int32), form="wide")
    if mapping is None:
        assert record == "region_refused:product_of_inputs"
        return
    assert (record["mapping"], record["exit"]) == (mapping, "raw")
    model, arrays = program(call, torch.int8, torch.int32, "wide")
    (wanted,), _ = eager(model, list(map(torch.from_numpy, arrays)))
    (cut,), _ = eager(model, [torch.from_numpy(a & 0xFFFFFF) for a in arrays])
    assert (cut != wanted).any()


def test_wide_products_are_kept_beside_the_narrow_ones():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.bmm.default"], jobs=1))
    shown = {(r["mapping"], mark) for *_, r in kept for mark in ("small", "long", "past") if r[mark]}
    assert shown >= {(mapping, mark) for mapping in ("matmul", "weighted_wide") for mark in ("small", "long")}
    assert ("matmul", "past") in shown and {r["exit"] for *_, r in kept if r["mapping"] == "weighted_wide"} == {"raw", "wrapped"}


def test_a_scaled_sum_of_one_product_is_kept_in_each_integer_type():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.addmm.default"], jobs=1))
    weights = {compute: record["weights"] for _, compute, record in kept if record.get("terms") == [2, 2] and record["form"] == "wide"}
    assert set(weights) == {torch.int8, torch.int32} and all(1 not in w for w in weights.values())


def test_the_search_and_the_draw_keep_wide_inputs_and_rows_longer_than_a_transfer():
    design = load_design("examples/designs/gemmini/spec")
    outcomes = search(design, ["aten.cat.default"], jobs=1)
    found = [record for *_, record in outcomes["aten.cat.default"]["witnesses"]]
    assert {("int32 int32 -> int32" in r["written_as"], r["long"]) for r in found} >= {(True, False), (False, True)}
    drawn_records = [record for seed in range(6) for *_, record in fresh_draws(design, outcomes, seed, 1)[0]]
    assert {r["form"] for r in drawn_records} == {"raw", "wide", "clamped"} and any(r["long"] for r in drawn_records)


def test_a_long_row_is_kept_in_each_form_of_the_result_and_a_wide_input_beside_it():
    design = load_design("examples/designs/gemmini/spec")
    kept, _ = _telling(design, search(design, ["aten.native_dropout_backward.default"], jobs=1))
    assert {record["form"] for *_, record in kept if record["long"]} >= {"raw", "returned", "boundary"}
    assert torch.int32 in {compute for _, compute, record in kept if record["form"] == "returned"}


def test_a_draw_says_why_it_dropped_its_calls(monkeypatch):
    design = load_design("examples/designs/gemmini/spec")
    witness = Call("aten.neg.default", (Slot((17, 18)),)), torch.int8, {"form": "raw", "small": False}
    monkeypatch.setattr("merlin.testgen.support.search.attempt", lambda *_, **__: "result_type:bool")
    found, reasons = _draw(design, 1, ("aten.neg.default", [witness]))
    assert not found and reasons == {"result_type:bool": 24, "too_few_calls": 3}


def test_a_draw_whose_result_ignores_an_input_is_drawn_again(monkeypatch):
    design = load_design("examples/designs/gemmini/spec")
    witness = Call("aten.mul.Scalar", (Slot((17, 18)), 1e-17)), torch.float32, {"form": "raw", "small": False}
    monkeypatch.setattr("merlin.testgen.support.search.attempt", lambda *_, **__: {"form": "raw", "hidden": [0], "terms": (2,)})
    found, reasons = _draw(design, 1, ("aten.mul.Scalar", [witness]))
    assert not found and reasons["input_not_read"] == 24
