"""The check of a placed program whose design scales and rounds in its own way, and accepts the difference."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface.operation import WHOLE, Step
from merlin.compiler.interface.rounding import accepted, differences
from merlin.compiler.interface.scaled import Scaled
from merlin.compiler.normalize import normalize
from merlin.compiler.pipeline import check
from merlin.contracts import load_design
from merlin.contracts.isa.realize import Device
from merlin.oot.grading.operation_programs import program
from merlin.verification.reference import parse

DESIGN = load_design(Path(__file__).resolve().parents[4] / "examples/designs/nvdla/spec")
SHAPE = "tensor<16x64xi8>"
ROUND = """%p = arith.mulf %f, %scale : f32 %n = math.roundeven %p : f32 %low = arith.constant -128.0 : f32
        %high = arith.constant 127.0 : f32 %l = arith.maximumf %n, %low : f32 %h = arith.minimumf %l, %high : f32
        %r = arith.fptosi %h : f32 to i8 linalg.yield %r : i8"""
LOOP = 'iterator_types = ["parallel", "parallel"]'
MAP = "affine_map<(r, c) -> (r, c)>"
SOURCE = f"""func.func @forward(%x: {SHAPE}, %z: {SHAPE}) -> ({SHAPE}, {SHAPE}) {{
  %e = tensor.empty() : {SHAPE}
  %sum = linalg.generic {{indexing_maps = [{MAP}, {MAP}, {MAP}], {LOOP}}} ins(%x, %z : {SHAPE}, {SHAPE}) outs(%e : {SHAPE}) {{
  ^bb0(%a: i8, %b: i8, %y: i8):
        %wa = arith.extsi %a : i8 to i32 %wb = arith.extsi %b : i8 to i32 %s = arith.addi %wa, %wb : i32
        %f = arith.sitofp %s : i32 to f32 %scale = arith.constant 0.5 : f32 {ROUND}
  }} -> {SHAPE}
  %out = linalg.generic {{indexing_maps = [{MAP}, {MAP}], {LOOP}}} ins(%sum : {SHAPE}) outs(%e : {SHAPE}) {{
  ^bb0(%a: i8, %y: i8):
        %w = arith.extsi %a : i8 to i32 %f = arith.sitofp %w : i32 to f32 %scale = arith.constant 2.3 : f32 {ROUND}
  }} -> {SHAPE}
  return %sum, %out : {SHAPE}, {SHAPE} }}"""


def checked(directory, design=DESIGN, *, scale=2.3, uses=((0, 1), ((0, 0),))):
    """The report on the program above, placed as a sum and a scaling of what ``uses`` says."""
    values = {name: np.random.default_rng(seed).integers(-100, 100, (16, 64), np.int8) for seed, name in enumerate("xz")}
    np.savez(directory / "inputs.npz", **values)
    (directory / "bundle.json").write_text(json.dumps({"programs": [{"name": "forward", "dir": ".", "arguments": [
        {"source": "inputs.npz", "key": name} for name in values]}]}))
    offers, steps = {offer.operation: offer for offer in Device(design).chains}, []
    for name, operands, number in (("add", (WHOLE, WHOLE), 0.5), ("scale", (WHOLE,), scale)):
        found, rounding = accepted(offers[name], "even", float(np.float32(number)))
        steps.append(Step(name, offers[name].kinds, (*operands, found), 16, 64, ("i8", "i8"), **rounding))
    prepared = FrontendProgram.from_prepared_ir("forward", SOURCE)
    return check(directory, prepared, normalize(prepared), program(design, steps, uses, {(0, 0)}), designs=[design])


def test_each_operation_may_be_as_far_off_as_the_design_accepts(tmp_path):
    report = checked(tmp_path)
    assert report["ok"] and report["outputs_bit_exact"] == [True, True]
    assert report["rounding"] == {"operations": 2, "largest_difference": 1, "beyond_tolerance": [], "largest_output_difference": 3}
    strict = replace(DESIGN, numerics=DESIGN.numerics | {"tolerances": DESIGN.numerics["tolerances"] | {
        "rounding": {"relative": 0.0, "absolute": 0.0}}})
    report = checked(tmp_path, strict)
    assert not report["ok"] and report["outputs_bit_exact"] == [True, True] and report["rounding"]["beyond_tolerance"] == ["add", "scale"]


@pytest.mark.parametrize("change", [{"scale": 2.31}, {"uses": ((0, 1), (1,))}])
def test_a_program_that_differs_in_more_than_the_rounding_fails(tmp_path, change):
    report = checked(tmp_path, **change)
    assert not report["ok"] and report["outputs_bit_exact"] == [True, False] and report["rounding"]["beyond_tolerance"] == []


def test_a_scale_that_an_operation_gets_when_it_runs_has_to_be_in_the_range_of_the_design():
    offer = next(offer for offer in Device(DESIGN).scaled if offer.operation == "matmul_per_channel")
    scale, rounding = accepted(offer, "even", None)
    step = Scaled(offer.operation, offer.kinds, (2, 3), (3, 2), scale, offer.elements, offer.bias, **rounding)
    module = parse(program(DESIGN, [step]))
    ones = [np.ones(shape, np.int8) for shape in ((2, 3), (3, 2))]
    for scales, wrong in (((0.0, 0.249), []), ((0.1, 0.5), [
            "matmul_per_channel takes scales from 0 to 0.24999237060546875, and gets one of 0.5"])):
        assert differences(module, [*ones, np.array([7, -9], np.int32), np.array(scales, np.float32)], [DESIGN])[2] == wrong
