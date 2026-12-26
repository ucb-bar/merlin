"""Movements of matrices on the device: what the ISA offers, the placed function, and the placement in a program."""

from pathlib import Path

import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.movement import Move
from merlin.compiler.interface.operation import check
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa.realize import Device
from merlin.oot.grading.operation_programs import program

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
