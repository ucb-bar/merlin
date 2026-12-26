"""Grading of device images: what the evaluator's checker gets, and what happens after a failure."""

import argparse
import json
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import TensorType, f32, i8
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.ir.affine import AffineMap

from merlin.agent.nodes.tools import oot
from merlin.compiler.frontend import ir
from merlin.compiler.interface.operation import WHOLE, Step, loop
from merlin.compiler.interface.product import Product
from merlin.compiler.interface.rounding import accepted
from merlin.compiler.normalize.weights import WeightLayout
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile
from merlin.contracts.isa.realize import Device
from merlin.infra.toolchains import ToolNotFound
from merlin.oot.grading import image_panel, operation_programs
from merlin.oot.repository.image_receipt import publish
from merlin.oot.repository.manifest import PLACED
from merlin.oot.repository.scaffold import create
from merlin.runtime.artifact import llvm_tool
from merlin.verification.numerical import load_program
from merlin.verification.reference import evaluate

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
MAPPING = "mxu1_matmul"
CHECKER = '''
import json
from pathlib import Path
def check(image, arguments, goldens, destination, **options):
    Path(__file__).with_name("seen.json").write_text(json.dumps([[v.hex() for v in arguments], [v.hex() for v in goldens]]))
    return {"passed": len(image.code) == 4, "summary": "one word expected", "cycles": 5}
'''


@pytest.mark.parametrize("words", (1, 2))
def test_the_author_runs_its_own_program(tmp_path, monkeypatch, capsys, words):
    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(str(error))
    design = load_design(SPEC)
    repo, evaluator = tmp_path / "repo", tmp_path / "evaluator"
    create(repo, target="atlas", flavor="xdsl", levels=None, design=SPEC, input=PLACED, output="device_image")
    evaluator.mkdir()
    (evaluator / "checker.py").write_text(CHECKER)
    (evaluator / "runner").write_bytes(b"simulator")
    program = tmp_path / "program.mlir"
    program.write_text(operation_programs.program(design, [Product((1, 32, 32, 32), True, ("f8E4M3FN", "bf16"))]))

    def compiled(repo, source, out, *, context, **options):
        assert options["sandbox"] and evaluator in options["deny"]
        out.mkdir(parents=True)
        code = b"\x73\0\0\0" * words        # ECALL
        record = publish(out, source.read_bytes(), json.loads(context.read_text())["design_digests"]["atlas"], code=code,
                         abi={"entry": "forward"}, metadata={"mapping": MAPPING, "format": "raw-le32",
                                                             "word_count": words})
        (out / "compile.json").write_text(json.dumps({"schema": "merlin.oot.compile", **record}))

    monkeypatch.setattr(image_panel.probe, "compile", compiled)
    monkeypatch.setenv("MERLIN_OOT_DESIGN", str(SPEC))
    commands = argparse.ArgumentParser().add_subparsers()
    oot.register(commands)
    args = commands.choices["images"].parse_args([
        str(repo), "--program", str(program), "--seed", "3", "--out", str(tmp_path / "out"),
        "--checker", str(evaluator / "checker.py"), "--runner", str(evaluator / "runner")])
    assert args.func(args) == (0 if words == 1 else 1)
    result, = json.loads(capsys.readouterr().out)["programs"]
    assert result["passed"] is (words == 1) and result["detail"] == "one word expected"

    arguments, goldens = json.loads((evaluator / "seen.json").read_text())
    arguments = [bytes.fromhex(value) for value in arguments]
    assert [bytes.fromhex(value) for value in goldens] == [evaluate_virtual_tile(design, MAPPING, *arguments)]


def test_a_baseline_counts_for_the_same_drawn_programs_only(tmp_path, monkeypatch):
    repo, evaluator = tmp_path / "repo", tmp_path / "evaluator"
    create(repo, target="atlas", flavor="xdsl", levels=None, design=SPEC, input=PLACED, output="device_image")
    path = repo / "merlin-oot.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {
        "accepts": ["dispatch_operation"], "isa_operations": ["add", "matmul"]}))
    evaluator.mkdir()
    (evaluator / "checker.py").write_text("")
    (evaluator / "runner").write_bytes(b"simulator")
    sources = []
    monkeypatch.setattr(image_panel.Evaluator, "run", lambda self, name, source, *rest: (
        sources.append(source), {"passed": True, "summary": "right", "cycles": 10})[1])
    monkeypatch.setattr(image_panel, "_each", lambda run, names: {name: run(name) for name in names})

    def grade(out, **options):
        return image_panel.grade_operations(repo, SPEC, evaluator / "checker.py", evaluator / "runner", tmp_path / out, count=2,
                                            sandbox=False, **options)

    assert grade("first", seed=1, only=("matmul",))["seed"] == 1
    assert len(sources) == 2 and all('mapping = "matmul"' in source for source in sources)
    baseline = tmp_path / "first" / "verification.json"
    assert grade("same", seed=1, only=("matmul",), baseline=baseline)["metrics"]["speedup"] == 1
    with pytest.raises(ValueError, match="panel_sha256"):
        grade("other", seed=2, only=("matmul",), baseline=baseline)
    with pytest.raises(ValueError, match="does not list sub"):
        grade("missing", seed=1, only=("sub",))


def test_integers_may_be_as_far_off_as_the_design_says():
    tolerance = {"relative": 0.0, "absolute": 1.0}
    assert image_panel.difference(bytes([128, 2]), np.array([-128.6, 2.9]), TensorType(i8, [2]), tolerance) is None
    assert image_panel.difference(bytes([128, 2]), bytes([129, 1]), TensorType(i8, [2]), tolerance) is None
    assert "at [1]: 2 (02) instead of 3.1" in image_panel.difference(bytes([128, 2]), np.array([-128.6, 3.1]), TensorType(i8, [2]), tolerance)


def test_random_scales_of_kernels_are_in_the_range_of_the_design():
    _, scales = image_panel.draw_arguments([TensorType(i8, [2]), TensorType(f32, [64])], 1, {1: 0.25})
    assert 0 < min(found := np.frombuffer(scales, np.float32)) and max(found) <= 0.25


@pytest.mark.parametrize("operation,tolerance", (("average_pool", {"relative": 0.0, "absolute": 1.0}), ("max_pool", None)))
def test_an_own_program_has_the_tolerance_of_its_operations(operation, tolerance):
    evaluator = image_panel.Evaluator.__new__(image_panel.Evaluator)
    evaluator.design = load_design(SPEC.parents[1] / "nvdla/spec")
    _, text, *_ = operation_programs.draw(evaluator.design, (operation,), 0, 1)
    assert evaluator.expected(ir.parse(text))[1] == tolerance


@pytest.mark.parametrize("on_host", (False, True))
def test_images_round_like_the_design_and_the_capture_like_its_program(tmp_path, monkeypatch, on_host):
    """A sum and a scaling, on request with a loop of the host in between."""
    if on_host:
        try:
            llvm_tool("mlir-opt")
        except ToolNotFound as error:
            pytest.skip(str(error))
    design = load_design(SPEC.parents[1] / "nvdla/spec")
    offers, steps = {offer.operation: offer for offer in Device(design).chains}, []
    for name, operands, scale in (("add", (WHOLE, WHOLE), 0.5), ("scale", (WHOLE,), float(np.float32(2.3)))):
        number, rounding = accepted(offers[name], "even", scale)
        steps.append(Step(name, offers[name].kinds, (*operands, number), 16, 64, ("i8", "i8"), **rounding))
    module = ir.parse(operation_programs.program(design, steps, [[0, 1], [(0, 0)]]))
    if on_host:
        block = ir.entry_function(module).body.block
        first, second, _ = block.ops
        value, made = first.results[0], []

        def negated(inside, arguments):
            inside.add_ops([zero := arith.ConstantOp.from_int_and_width(0, 8), result := arith.SubiOp(zero, arguments[0])])
            return result.result

        made.append(tensor.EmptyOp([], value.type))
        loop(lambda op: made.append(op) or op.results[0], [value], [AffineMap.identity(2)] * 2, made[0].tensor,
             [IteratorType.PARALLEL] * 2, negated)
        block.insert_ops_before(made, second)
        second.operands[0] = made[1].results[0]
    arrays = [np.random.default_rng(seed).integers(-100, 100, (16, 64), np.int8) for seed in range(2)]
    captured, on_device = ([value.tobytes() for value in evaluate(one, arrays)] for one in (outlined.as_written(module)[0], module))

    evaluator, wanted = image_panel.Evaluator.__new__(image_panel.Evaluator), []
    evaluator.design, evaluator.design_path, evaluator.out, evaluator.controls = design, "", tmp_path, None
    evaluator.manifest = SimpleNamespace(outlined_dispatches=True)
    monkeypatch.setattr(image_panel.hooks, "context", lambda *_, **options: {})
    monkeypatch.setattr(evaluator, "_image", lambda source, context, arguments, goldens, *_: (
        wanted.append(goldens), {"passed": True, "summary": "right", "cycles": 1})[1])

    def run(name, goldens):
        return evaluator.run(name, ir.print_generic(module), None, [value.tobytes() for value in arrays], goldens)

    found = run("right", captured)
    assert found["passed"] and "up to 3 away from the capture" in found["summary"] and wanted[-1] == on_device
    found = run("wrong", on_device)
    assert not found["passed"] and image_panel.DIFFERS in found["summary"]


def test_a_captured_weight_comes_in_the_layout_that_lowering_gave_it(tmp_path, monkeypatch):
    repo, seen = tmp_path / "repo", []
    create(repo, target="atlas", flavor="xdsl", levels=None, design=SPEC, input=PLACED, output="device_image")
    for name in ("checker.py", "program.mlir"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(image_panel.Evaluator, "run", lambda self, name, source, recipe, arguments, goldens: (
        seen.append(arguments), {"passed": True, "summary": "right", "cycles": 1})[1])
    monkeypatch.setattr(image_panel, "_each", lambda run, names: {name: run(name) for name in names})
    bundle = Path(__file__).resolve().parents[2] / "fixtures/frontend/int8"
    captured = load_program(bundle, "forward").arguments
    layout = WeightLayout(10, "b__frozen_param2", (1, 0), (2, 4), (4, 2))
    image_panel.create_panel(SPEC, __file__, [("layer", tmp_path / "program.mlir", bundle, "forward")], tmp_path / "panel.json",
                             weight_layouts={"layer": [layout.record()]})
    image_panel.grade(repo, tmp_path / "panel.json", SPEC, tmp_path / "checker.py", __file__, tmp_path / "out", sandbox=False)
    assert seen == [[(value.T if place == 10 else value).tobytes() for place, value in enumerate(captured)]]


def test_a_dead_process_ends_the_grading(monkeypatch):
    monkeypatch.setattr(image_panel.execution, "jobs_for", lambda count: count)
    with pytest.raises(RuntimeError, match="terminated abruptly"):
        image_panel._each(lambda name: os.kill(os.getpid(), signal.SIGKILL) if name == "b" else name, ["a", "b"])


def test_the_author_cannot_draw_the_programs_of_the_grader(tmp_path, monkeypatch):
    seeds = []
    monkeypatch.setenv("MERLIN_OOT_DESIGN", str(SPEC))
    monkeypatch.setattr(image_panel, "grade_operations", lambda *_, seed, **options: (seeds.append(seed), {"cases": {}})[1])
    parser = argparse.ArgumentParser()
    oot.register(parser.add_subparsers())
    args = parser.parse_args(["images", str(tmp_path), "--operations", "1", "--seed", "7", "--checker", "c", "--runner", "r"])
    args.func(args)
    assert seeds == [oot.agent_seed(7)]
