"""Programs of single ISA operations: their expected results, and what the graders accept."""

from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects import func
from xdsl.dialects.builtin import TensorType, bf16, f32

from merlin.compiler.frontend import ir
from merlin.compiler.interface.movement import Move
from merlin.compiler.interface.operation import WHOLE, Step
from merlin.compiler.interface.product import evaluator
from merlin.compiler.placement import outlined
from merlin.compiler.placement.outlined import dispatches
from merlin.contracts import load_design
from merlin.contracts.numerics.arrays import decode, encode
from merlin.contracts.numerics.data_format import BF16, E4M3
from merlin.oot.grading import image_panel, integer_programs, operation_programs, probe, run
from merlin.runtime.abi import signature
from merlin.verification import reference

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
OPERATIONS = {"mx_gemmini": ("vpu_muls", "vpu_expsum_broadcast", "vpu_rsum"), "atlas": ("exp", "pack", "column_max")}


MOVES = {"gemmini": ("accumulate_3_then_store_scaled", "move_in_then_move_out"), "mx_gemmini": ("vpu_add", "move_in_then_move_out"),
         "atlas": ("add", "mxu0_read_fp8", "unpack", "matmul", "transpose")}


def programs(target, count, operations=None, scales=False):
    manifest = SimpleNamespace(tile_mappings=(), outlined_dispatches=True, isa_operations=operations or OPERATIONS[target],
                               conversion_scales=scales)
    return probe.draw(count, 5, kinds=("dispatch_operation",), unit=target, manifest=manifest, design=DESIGNS / target / "spec")


@pytest.mark.parametrize("target", OPERATIONS)
def test_the_placed_arithmetic_gives_the_expected_results(target):
    for program in programs(target, 8):
        results = reference.evaluate(reference.parse(program.text), program.arguments)
        types = [SimpleNamespace(element_type=p.element, get_shape=lambda p=p: p.shape) for p in signature(program.text) if p.output]
        for found, wanted, kind in zip(results, program.expected, types, strict=True):
            assert np.mean(~np.isnan(np.asarray(wanted, float))) >= 0.5
            assert image_panel.difference(np.asarray(found).tobytes(), wanted, kind, program.tolerance) is None
            wrong = np.asarray(found).copy()
            wrong[...] = 3.5
            assert "elements differ" in image_panel.difference(wrong.tobytes(), wanted, kind, program.tolerance)


@pytest.mark.parametrize("target", MOVES)
def test_movements_come_alone_and_between_computations(target):
    alone, shared = (program for program in programs(target, len(MOVES[target]) + 1, MOVES[target]) if MOVES[target][-1] in program.name)
    for program in alone, shared:
        kinds = [TensorType(parameter.element, parameter.shape) for parameter in signature(program.text) if parameter.output]
        for found, wanted, kind in zip(reference.evaluate(reference.parse(program.text), program.arguments), program.expected, kinds, strict=True):
            assert image_panel.difference(found.tobytes(), wanted if program.tolerance else wanted.tobytes(), kind, program.tolerance) is None

    steps = [row.step() for row in dispatches(ir.parse(alone.text))]
    whole = {(step.kind, *(taken == size for taken, size in zip(step.part, step.shape))) for step in steps}
    assert target == "atlas" or whole >= {(kind, *axes) for kind in ("slice", "insert_slice") for axes in ((True, False), (False, True))}

    module = ir.parse(shared.text)
    moving = {row.function.sym_name.data for row in dispatches(module) if isinstance(row.step(), Move)}
    calls = [op for op in module.walk() if op.name == "func.call"]
    moves = [call for call in calls if call.callee.string_value() in moving]
    computations = [call for call in calls if call not in moves]
    computed, moved = ({value for call in some for value in call.results} for some in (computations, moves))
    assert any(value in computed for call in moves for value in call.operands)
    assert any(value in moved for call in computations for value in call.operands)
    assert {value for call in moves for value in call.operands} & {value for call in computations for value in call.operands}


def test_a_few_programs_are_long_and_the_others_stay_as_they_are(monkeypatch):
    """A long direction and a movement come on top. The other programs are those that a compiler without movements gets."""
    listed = *OPERATIONS["mx_gemmini"], "matmul", "move_in_then_move_out"
    drawn = programs("mx_gemmini", 60, listed)
    long = [program for program in drawn if "_long_" in program.name]
    sizes = [max(size for one in program.arguments for size in one.shape) for program in drawn]
    assert len(long) == 3 and all((size >= 64) == (program in long) for size, program in zip(sizes, drawn) if "matmul" not in program.name)
    rest = [program for program in drawn if program not in long and "move_in" not in program.name]
    monkeypatch.setattr(operation_programs, "LONG", 1000)
    assert [program.text for program in rest] == [program.text for program in programs("mx_gemmini", 55, listed[:-1])]


def test_conversions_come_with_every_scale_that_the_device_holds():
    """VFP8PACK divides by its scale and the others multiply. A subnormal number counts as 0."""
    kinds, scales = {"bf16": BF16, "f8E4M3FN": E4M3}, {}
    conversions = "pack", "unpack", "mxu0_read_fp8"
    for program in programs("atlas", 60, conversions, scales=True):
        steps = [row.step() for row in dispatches(ir.parse(program.text))]
        for step, x, wanted in zip(steps, program.arguments, program.expected, strict=True):
            scale, (before, after) = (*step.operands, 1.0)[1], (kinds[kind] for kind in step.elements)
            scales.setdefault(step.operation, set()).add(scale)
            x = np.where(np.abs(np.asarray(x, float)) < before.min_normal, 0, np.asarray(x, float))
            found, known = decode(encode(x / scale if step.operation == "pack" else x * scale, after), after), ~np.isnan(wanted)
            assert np.all(np.abs(found - wanted)[known] <= program.tolerance["absolute"])
            assert program.tolerance["absolute"] <= max(after.min_normal, 2.0**-6 * scale)
    assert len(scales) == 3 and all({2.0**-127, 1.0, 2.0**127} < found for found in scales.values())
    assert all(len(row.step().operands) == 1 for program in programs("atlas", 20, conversions)      # not in the manifest
               for row in dispatches(ir.parse(program.text)))


def test_a_number_may_be_that_of_either_array():
    kind = TensorType(bf16, [3])
    one, other, mixed, wrong = (np.array(row, reference.storage_dtype("bf16")).tobytes() for row in (
        [1, 2, 3], [1, 2.5, 4], [1, 2.5, 3], [1, 2.25, 4]))
    assert image_panel.difference(mixed, (one, other), kind) is None
    assert "1 of 3 elements differ" in image_panel.difference(wrong, (one, other), kind)


@pytest.mark.parametrize("found, right", [
    ([1.01, 2, -np.inf, np.nan], True), ([1.2, 2, -np.inf, np.nan], False), ([1, 2, 0, np.nan], False), ([1, 2, -np.inf, 7], False),
    ([1, np.inf, -np.inf, np.nan], False), ([1, 2, float(np.finfo(np.float32).min), np.nan], True),
    ([0, 0, 0], False)])
def test_the_tolerance_of_a_tensor_does_not_cover_infinite_numbers(found, right):
    kind = TensorType(f32, [len(found)])
    found, wanted = (np.array(row, np.float32).tobytes() for row in (found, [1, 2, -np.inf, np.nan][:len(found)]))
    assert (image_panel.difference(found, wanted, kind, {"l2": 0.0625}) is None) == right


@pytest.mark.parametrize("largest", [0, 400])
def test_a_drawn_product_accepts_what_an_array_gives(largest, monkeypatch):
    """The second array of Atlas adds up tile after tile, each from the partial sum before. Small programs also have rows of
    zeros, and two products that share a factor."""
    monkeypatch.setattr(operation_programs, "MULTIPLICATIONS", 1 << 15)
    design, zeros, shared = load_design(DESIGNS / "atlas/spec"), 0, 0
    for number in range(1 if largest else 3):
        _, text, _, arguments, expected, _ = operation_programs.draw(design, ["matmul"], number, 6, largest)
        module = ir.parse(text)
        results = reference.evaluate(module, arguments, evaluate_bound=evaluator(module, design))
        assert (max(arguments[0].shape + arguments[1].shape) > 96) == bool(largest)
        for found, wanted in zip(results, expected, strict=True):
            assert image_panel.difference(np.asarray(found).tobytes(), tuple(one.tobytes() for one in wanted),
                                          TensorType(bf16, found.shape)) is None
        zeros += (arguments[0].astype(np.float32) == 0).all(-1).sum()
        shared += len(expected) == 2 and len(arguments) == 3
    assert largest or zeros and shared


def test_programs_of_named_operations():
    manifest = SimpleNamespace(tile_mappings=(), outlined_dispatches=True, isa_operations=("exp", "matmul"))
    drawn = [probe.draw(2, 5, kinds=("dispatch_operation",), unit="atlas", manifest=manifest, design=DESIGNS / "atlas/spec", only=names)
             for names in (("matmul",), ())]
    assert [["matmul" in program.name for program in programs] for programs in drawn] == [[True, True], [False, True]]
    with pytest.raises(ValueError, match="nosuch"):
        probe.draw(1, 5, kinds=("dispatch_operation",), unit="atlas", manifest=manifest, design=DESIGNS / "atlas/spec", only=("nosuch",))


def test_integer_operations_come_alone_and_then_in_chains_through_whole_operands():
    names = "scale", "add", "scaled_add", "matmul_bias", "convolution_relu", "max_pool", "average_pool", "matmul_per_channel"
    chained, ended = 0, set()
    design = load_design(DESIGNS / "nvdla/spec")
    for number in range(48):
        label, text, _, _, expected, tolerance = operation_programs.draw(design, names, number, 5)
        module = ir.parse(text)
        outlined.verify(module, [design])
        steps, calls = [row.step() for row in dispatches(module)], [op for op in module.walk() if isinstance(op, func.CallOp)]
        assert number >= len(names) or [step.operation for step in steps] == [names[number]]
        for step, call in zip(steps, calls, strict=True):
            read = [place for place, value in enumerate(call.operands) if value.owner in calls]
            tensors = [form for form in step.operands if not isinstance(form, float)]
            assert {tensors[place] for place in read} <= {"whole", WHOLE} and (read in ([], [0]) or isinstance(step, Step))
            chained += bool(read)
        assert sum(step.operation in names[-2:] for step in steps) == (tolerance is not None)
        assert tolerance is None or steps[-1].operation in names[-2:] and len(expected) == 1 and tolerance["absolute"] == 1
        ended |= {steps[-1].operation} if tolerance and len(steps) > 1 else set()
    assert chained and ended == {*names[-2:]}


def test_a_sum_and_its_bias_fit_into_32_bits():
    design, biases = load_design(DESIGNS / "nvdla/spec"), []
    for seed in range(24):
        a, b, bias = operation_programs.draw(design, ("matmul_bias",), 0, seed)[3]
        assert np.abs(a.astype(np.int64) @ b + bias).max() < 1 << 31
        biases += bias.tolist()
    assert max(map(abs, biases)) > 1 << 17 and {32768, -32769} <= {*biases}


def test_products_and_convolutions_of_integers_are_large_on_request():
    design = load_design(DESIGNS / "nvdla/spec")
    for number, name in enumerate(("matmul", "convolution")):
        label, _, shape, *_ = operation_programs.draw(design, ("matmul", "convolution"), number, 5, 2048)
        assert label == f"large_{name}" and 1 << 20 < shape["elements"] <= integer_programs.MULTIPLICATIONS


@pytest.mark.parametrize(("tolerance", "wanted", "change", "accepted"), [
    ({"relative": 0.02, "absolute": 0.0}, [100.0, np.nan, 3.0], 1.01, True),
    ({"relative": 0.02, "absolute": 0.0}, [100.0, np.nan, 3.0], 1.04, False),
    ({"l2": 0.0625}, None, 1.04, True), ({"l2": 0.0625}, None, 1.1, False), (None, None, 1.01, False)])
@pytest.mark.parametrize("element", ("bf16", "f8E4M3FN"))
def test_the_harness_accepts_what_the_tolerance_allows(tmp_path, tolerance, wanted, change, accepted, element):
    compiler = shutil.which("gcc") or pytest.skip("needs a C compiler")
    if element == "f8E4M3FN":           # its neighbours are 1/8 to 1/16 apart
        change = 1 if accepted else 1.2
    dtype = reference.storage_dtype(element)
    exact = np.array([100.0, -7.0, 3.0], np.float32).astype(dtype)
    wanted = exact if wanted is None else np.where(np.isnan(wanted), np.nan, exact.astype(float))
    found = (exact.astype(float) * change).astype(dtype)
    params = signature(f"func.func @forward() -> tensor<3x{element}> {{ %e = tensor.empty() : tensor<3x{element}> return %e : tensor<3x{element}> }}")
    source = run.harness("small", params, [], [wanted], tolerance).replace('__asm__ volatile("rdcycle %0" : "=r"(value));', "value = 0;").replace(
        '__asm__ volatile("fence" ::: "memory");', "")
    name, = [p.name for p in params]
    body = run._array(params[0].ctype, "made", found) + f"{run.prototype(params)} {{ for (int i = 0; i < 3; i++) {name}[i] = made[i]; }}\n"
    (tmp_path / "check.c").write_text(source + body)
    subprocess.run([compiler, "-w", "-o", tmp_path / "check", tmp_path / "check.c"], check=True)
    assert (subprocess.run([tmp_path / "check"], capture_output=True).returncode == 0) == accepted
