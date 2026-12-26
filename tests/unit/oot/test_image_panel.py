"""Grading of device images: what the evaluator's checker gets, and what happens after a failure."""

import argparse
import json
import os
import signal
from pathlib import Path

import pytest

from merlin.agent.nodes.tools import oot
from merlin.compiler.interface.product import Product
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile
from merlin.infra.toolchains import ToolNotFound
from merlin.oot import cli
from merlin.oot.grading import image_panel, operation_programs
from merlin.oot.repository.image_receipt import publish
from merlin.oot.repository.manifest import PLACED
from merlin.oot.repository.scaffold import create
from merlin.runtime.artifact import llvm_tool

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
MAPPING = "mxu1_matmul"
CHECKER = '''
import json
from pathlib import Path
def check(image, arguments, goldens, destination, **options):
    Path(__file__).with_name("seen.json").write_text(json.dumps([[v.hex() for v in arguments], [v.hex() for v in goldens]]))
    return {"passed": len(image.code) == 4, "summary": "one word expected", "cycles": 5}
'''


def _write_image(out, source, context, *, words, mapping, abi):
    """What a compiler leaves in ``out``: an image of that many ECALLs and its ``abi.json``."""
    out.mkdir(parents=True)
    record = publish(out, source.read_bytes(), json.loads(context.read_text())["design_digests"]["atlas"],
                     code=b"\x73\0\0\0" * words, abi={"entry": "forward"} | abi,
                     metadata={"mapping": mapping, "format": "raw-le32", "word_count": words})
    (out / "compile.json").write_text(json.dumps({"schema": "merlin.oot.compile", **record}))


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
        assert options["sandbox"] and evaluator in options["deny"] and options["program"] == "program"
        _write_image(out, source, context, words=words, mapping=MAPPING, abi={})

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


TILE = {"index": 0, "address": 1 << 31, "bytes": 2048, "dtype": "bf16", "layout": "row_major"}


@pytest.mark.parametrize("abi, reason", (
    ({"inputs": 2}, "declares no list of inputs"),
    ({"inputs": [1 << 31]}, "inputs[0]: expected an object"),
    ({"inputs": [TILE | {"layout": ["row_major"]}]}, "no layout for bf16"),
    ({"inputs": [TILE | {"fill": None}]}, "fill None is not a number"),
    ({"scratch": None}, "scratch is a list"),
))
def test_a_malformed_abi_fails_its_program(tmp_path, monkeypatch, abi, reason):
    repo, evaluator = tmp_path / "repo", tmp_path / "evaluator"
    create(repo, target="atlas", flavor="xdsl", levels=None, design=SPEC, input=PLACED, output="device_image")
    evaluator.mkdir()
    (evaluator / "runner").write_bytes(b"simulator")
    whole = {"schema": "atlas.oot.tile-abi.v1", "inputs": [TILE], "outputs": [TILE | {"address": (1 << 31) + 2048}]}
    monkeypatch.setattr(image_panel.probe, "compile", lambda repo, source, out, *, context, **options: _write_image(
        out, source, context, words=1, mapping="relu", abi=whole | abi))
    grader = image_panel.Evaluator(repo, SPEC, SPEC.parent / "experiments/compiler-from-spec/evaluator/image_checker.py",
                                   evaluator / "runner", tmp_path / "out", sandbox=False)
    _, text, _, (argument,), _, _ = operation_programs.draw(load_design(SPEC), ("relu",), 0, 1)
    result = grader.run("relu", text, None, [argument.tobytes()])
    assert not result["passed"] and reason in result["summary"]


def _compiler_of_operations(tmp_path, monkeypatch):
    """A repository and a folder with a checker and a runner. The programs are drawn, and all of them count as right."""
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
    return repo, evaluator, sources


def test_a_baseline_counts_for_the_same_drawn_programs_only(tmp_path, monkeypatch):
    repo, evaluator, sources = _compiler_of_operations(tmp_path, monkeypatch)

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


def test_a_round_can_be_graded_again(tmp_path, monkeypatch):
    repo, evaluator, _ = _compiler_of_operations(tmp_path, monkeypatch)
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("MERLIN_LOOP_ROUND", "0")
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    grade = ["grade-images", str(repo), "--design", str(SPEC), "--checker", str(evaluator / "checker.py"), "--runner",
             str(evaluator / "runner"), "--operations", "1", "--no-sandbox"]
    interrupted = tmp_path / "run/oot-run/round-000-device-images-operations-seed0/programs"
    interrupted.mkdir(parents=True)
    assert [cli.main(grade), cli.main(grade)] == [0, 0]
    assert len(list((tmp_path / "run/oot-run").glob("round-000-*/*/verification.json"))) == 2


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
