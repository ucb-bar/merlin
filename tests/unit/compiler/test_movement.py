"""Movements of matrices on the device: what the ISA offers, the placed function, and the placement in a program."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.movement import Move
from merlin.compiler.interface.operation import WHOLE, Step, check
from merlin.compiler.interface.product import Product
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa.realize import Device
from merlin.oot.grading.operation_programs import program
from merlin.oot.repository import forms
from merlin.runtime.image_program import split
from merlin.verification.reference import evaluate, storage_dtype

DESIGNS = {name: load_design(Path(__file__).resolve().parents[3] / "examples/designs" / name / "spec")
           for name in ("atlas", "gemmini", "mx_gemmini")}
COPY = "move_in_then_move_out"


@pytest.mark.parametrize(("design", "expected"), [
    ("gemmini", {(COPY, "i8"), (COPY, "i32")}), ("mx_gemmini", {(COPY, "f8E4M3FN"), (COPY, "bf16")}),
    ("atlas", {("transpose", "f8E4M3FN")})])
def test_the_movements_come_from_the_operation_rows(design, expected):
    """Atlas transfers bytes in a row, without a pitch. The three load streams of Gemmini do the same, so they are one offer."""
    offers = Device(DESIGNS[design]).moves
    assert len(offers) == len(expected) and {(offer.operation, offer.element) for offer in offers} == expected


@pytest.mark.parametrize(("design", "step", "change"), [
    ("atlas", Move("transpose", "transpose", (5, 40), "f8E4M3FN"), ('computation = ["transpose"]', 'computation = ["slice"]')),
    ("gemmini", Move(COPY, "slice", (5, 40), "i32", (1, 8), (3, 16)), ("], offsets = array<i64: 1, 8>", "], offsets = array<i64: 1, 9>")),
    ("mx_gemmini", Move(COPY, "insert_slice", (5, 40), "bf16", (1, 8), (3, 16)), ("static_offsets = array<i64: 1, 8>",
                                                                                "static_offsets = array<i64: 0, 8>"))])
def test_a_placed_function_is_one_movement(design, step, change):
    text = program(DESIGNS[design], [step])
    row, = outlined.dispatches(ir.parse(text))
    assert row.step() == step and [op.name for op in row.block.ops if op.name not in ("tensor.empty", "func.return")] == [
        {"transpose": "linalg.transpose", "slice": "tensor.extract_slice", "insert_slice": "tensor.insert_slice"}[step.kind]]
    assert change[0] in text
    with pytest.raises(InterfaceError):
        outlined.verify(ir.parse(text.replace(*change)), [DESIGNS[design]])
    other = DESIGNS["gemmini" if design != "gemmini" else "atlas"]
    with pytest.raises(InterfaceError, match="no operation"):
        check(step, Device(other))


def test_the_movements_of_a_program_go_to_a_compiler_that_lists_them():
    """Neighbouring axes count as one. A window in two of four axes is in several pieces, and stays on the host. A transpose that leaves
    the numbers in their order goes away."""
    def source(kind):
        return FrontendProgram.from_prepared_ir("forward", f"""
    func.func @forward(%x: tensor<1x4x6x8x{kind}>, %y: tensor<24x3x{kind}>) -> (tensor<1x8x4x6x{kind}>, tensor<24x12x{kind}>, tensor<1x2x6x8x{kind}>,
                                                                                tensor<1x4x5x3x{kind}>) {{
      %e = tensor.empty() : tensor<1x8x4x6x{kind}>
      %turned = linalg.transpose ins(%x : tensor<1x4x6x8x{kind}>) outs(%e : tensor<1x8x4x6x{kind}>) permutation = [0, 3, 1, 2]
      %f = tensor.empty() : tensor<1x8x4x6x{kind}>
      %same = linalg.transpose ins(%turned : tensor<1x8x4x6x{kind}>) outs(%f : tensor<1x8x4x6x{kind}>) permutation = [0, 1, 2, 3]
      %m = tensor.collapse_shape %x [[0, 1, 2], [3]] : tensor<1x4x6x8x{kind}> into tensor<24x8x{kind}>
      %part = tensor.extract_slice %m[0, 7] [24, 1] [1, 1] : tensor<24x8x{kind}> to tensor<24x1x{kind}>
      %all = tensor.concat dim(1) %m, %part, %y : (tensor<24x8x{kind}>, tensor<24x1x{kind}>, tensor<24x3x{kind}>) -> tensor<24x12x{kind}>
      %rows = tensor.extract_slice %x[0, 1, 0, 0] [1, 2, 6, 8] [1, 1, 1, 1] : tensor<1x4x6x8x{kind}> to tensor<1x2x6x8x{kind}>
      %window = tensor.extract_slice %x[0, 0, 1, 2] [1, 4, 5, 3] [1, 1, 1, 1] : tensor<1x4x6x8x{kind}> to tensor<1x4x5x3x{kind}>
      return %same, %all, %rows, %window : tensor<1x8x4x6x{kind}>, tensor<24x12x{kind}>, tensor<1x2x6x8x{kind}>, tensor<1x4x5x3x{kind}>
    }}""")

    def moves(kind, design, *listed):
        manifest, program = SimpleNamespace(accepts=("dispatch_operation",), isa_operations=listed), source(kind)
        lowered = lower_prepared(program, [DESIGNS[design]], supports_region=lambda region: forms.supports_region(manifest, region))
        module = ir.parse(lowered.text)
        arguments = [np.arange(192).reshape(1, 4, 6, 8), np.arange(72).reshape(24, 3)]
        arguments = [(one % 100).astype(storage_dtype(kind)) for one in arguments]
        for want, found in zip(evaluate(program.module, arguments), evaluate(module, arguments), strict=True):
            np.testing.assert_array_equal(want, found)
        steps = [row.step() for row in outlined.dispatches(module)]
        assert sum(op.name == "linalg.transpose" for op in ir.entry_function(module).body.block.ops) == {"transpose": 0, COPY: 1}.get(listed[0], 2)
        return [(step.kind, step.shape, step.offsets, step.part) for step in steps]

    assert moves("i8", "gemmini", COPY) == [
        ("slice", (24, 8), (0, 7), (24, 1)), ("insert_slice", (24, 12), (0, 0), (24, 8)), ("insert_slice", (24, 12), (0, 8), (24, 1)),
        ("insert_slice", (24, 12), (0, 9), (24, 3)), ("slice", (24, 8), (6, 0), (12, 8))]
    assert moves("f8E4M3FN", "atlas", "transpose") == [("transpose", (24, 8), (0, 0), (0, 0))]
    assert moves("i8", "gemmini", "store_scaled") == []


@pytest.mark.parametrize(("kind", "moved"), [("input", 1), ("parameter", 0)])
def test_a_movement_of_weights_runs_before_the_model(kind, moved):
    program = FrontendProgram.from_prepared_ir("forward", f"""
    func.func @forward(%w: tensor<4x8xf8E4M3FN> {{prov.arg_kind = "{kind}"}}) -> tensor<8x4xf8E4M3FN> {{
      %e = tensor.empty() : tensor<8x4xf8E4M3FN>
      %t = linalg.transpose ins(%w : tensor<4x8xf8E4M3FN>) outs(%e : tensor<8x4xf8E4M3FN>) permutation = [1, 0]
      return %t : tensor<8x4xf8E4M3FN>
    }}""")
    lowered = lower_prepared(program, [DESIGNS["atlas"]], supports_region=lambda region: True)
    assert len(outlined.dispatches(ir.parse(lowered.text))) == moved


def test_a_movement_is_on_the_device_only_if_the_device_has_its_operand_and_reads_its_result():
    atlas = DESIGNS["atlas"]
    turn, matmul = Move("transpose", "transpose", (8, 8), "f8E4M3FN"), Product((1, 8, 8, 8), False, ("f8E4M3FN", "bf16"), "matmul")
    steps = [Step("pack", ("quantize",), (WHOLE,), 8, 8, ("bf16", "f8E4M3FN")), turn, turn, turn, matmul, matmul, matmul]
    computed, read, neither = (1, 0), (2, 0), (3, 0)
    module = ir.parse(program(atlas, steps, [[0], [(0, 0)], [1], [2], [computed, 1], [read, 1], [neither, 1]]))
    image, = split(module, atlas)
    assert [row.mapping for row in outlined.dispatches(ir.parse(image.interface))] == ["pack", *2 * ["transpose"], *3 * ["matmul"]]
    assert ir.print_generic(module).count("linalg.transpose") == 1


def test_an_empty_part_of_a_concatenation_is_left_out():
    program = FrontendProgram.from_prepared_ir("forward", """
    func.func @forward(%x: tensor<0x4xi8>, %y: tensor<3x4xi8>) -> tensor<3x4xi8> {
      %all = tensor.concat dim(0) %x, %y : (tensor<0x4xi8>, tensor<3x4xi8>) -> tensor<3x4xi8>
      return %all : tensor<3x4xi8>
    }""")
    manifest = SimpleNamespace(accepts=("dispatch_operation",), isa_operations=("move_in_then_move_out",))
    lowered = lower_prepared(program, [DESIGNS["gemmini"]], supports_region=lambda region: forms.supports_region(manifest, region))
    arguments = [np.empty((0, 4), np.int8), np.arange(12, dtype=np.int8).reshape(3, 4)]
    np.testing.assert_array_equal(arguments[1], evaluate(ir.parse(lowered.text), arguments)[0])
