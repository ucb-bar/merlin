import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("m2m.api")

from merlin.infra.toolchains import ToolNotFound, resolve  # noqa: E402
from merlin.testgen.support.programs import write_programs  # noqa: E402

SOURCE = """func.func @forward(%x: tensor<2x3xi8>) -> tensor<3x2xi8> {{
  %e = tensor.empty() : tensor<3x2xi8>
  %y = "linalg.transpose"(%x, %e) <{{permutation = array<i64: {permutation}>}}> ({{
  ^bb0(%a: i8, %b: i8):
    linalg.yield %a : i8
  }}) : (tensor<2x3xi8>, tensor<3x2xi8>) -> tensor<3x2xi8>
  func.return %y : tensor<3x2xi8>
}}"""


@pytest.fixture
def cases(tmp_path):
    rows = []
    for name, permutation in (("valid", "1, 0"), ("invalid", "-1, 0")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "program.mlir").write_text(SOURCE.format(permutation=permutation))
        x = np.arange(6, dtype=np.int8).reshape(2, 3)
        np.savez(folder / "tensors.npz", arg0=x, out0=x.T)
        rows.append({"directory": name, "arguments": 1, "outputs": 1})
    return tmp_path, rows


def packed(root):
    return [program["name"] for program in json.loads((root / "programs/bundle.json").read_text())["programs"]]


def test_a_program_that_mlir_refuses_is_not_packed(cases):
    try:
        resolve("mlir-opt")
    except ToolNotFound:
        pytest.skip("needs mlir-opt")
    root, rows = cases
    assert write_programs(root, rows)
    assert packed(root) == ["valid"] and not (root / "programs/invalid").exists()
    assert rows[0]["frontend_refusal"] is None and "invalid MLIR" in rows[1]["frontend_refusal"]


def test_the_report_says_when_nothing_verified_the_programs(cases, monkeypatch):
    monkeypatch.delenv("MERLIN_MLIR_OPT", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    root, rows = cases
    assert write_programs(root, rows) is False and packed(root) == ["valid", "invalid"]


def test_only_the_program_of_a_marked_case_carries_the_mark_into_the_bundle(cases):
    root, rows = cases
    folder = root / "marked"
    folder.mkdir()
    for file in (root / "valid").iterdir():
        (folder / file.name).write_bytes(file.read_bytes())
    write_programs(root, [rows[0], {**rows[0], "directory": "marked", "host_only": "region_refused:not_linear", "slow": True}])
    programs = json.loads((root / "programs/bundle.json").read_text())["programs"]
    assert {program["name"]: (program.get("host_only"), program.get("slow")) for program in programs} == {
        "valid": (None, None), "marked": ("region_refused:not_linear", True)}


def reported(cases, obligations=(), seed=None):
    """What `merlin design support` found: cases of ``(status, refusal)``, and an obligation for each index in ``obligations``."""
    return {"seed": seed, "matched_overloads": ["aten.x.default"],
            "cases": [{"overload": "aten.x.default", "status": status, "directory": f"tests/case-{i}",
                       "frontend_refusal": refusal} for i, (status, refusal) in enumerate(cases)],
            "mappings": [{"status": "probed", "obligations": [
                {"status": "refused" if cases[i][1] else "satisfied", "case": i} for i in obligations]}]}


@pytest.mark.parametrize("seed", [None, 7])
@pytest.mark.parametrize("kind,status,line,code", [
    ("mlir_numerical_mismatch", "checked", "model2MLIR's program differs from PyTorch in 1 call(s), first aten.x.default(data[]) in torch.int8", 0),
    ("reference_numerical_mismatch", "checked", "Merlin's region differs from PyTorch in 1 call(s), first aten.x.default(data[]) in torch.int8", 1),
    (None, "interface_numerical_mismatch", "aten.x.default: interface_numerical_mismatch", 1),
])
def test_the_command_prints_each_result_that_differs_from_pytorch(monkeypatch, capsys, tmp_path, seed, kind, status, line, code):
    from merlin.cli import main
    from merlin.testgen import support

    report = reported([(status, None)], [0], seed)
    report["different_results"] = [{"kind": kind, "call": "aten.x.default(data[])", "computed_in": "torch.int8", "form": "raw"}] if kind else []
    monkeypatch.setattr(support, "generate_support", lambda *args, **options: report)
    extra = [] if seed is None else ["--seed", str(seed)]
    assert main(["design", "support", "examples/designs/gemmini/spec", "--out", str(tmp_path / "s"), *extra]) == code
    assert capsys.readouterr().out.startswith(line)


@pytest.mark.parametrize("report,line,code", [
    (reported([("checked", None), ("checked", None)], [0, 1]), "2/2 obligations satisfied, 0 programs refused", 0),
    (reported([("checked", None), ("emitted", "C06: i16")], [0, 1]), "1/2 obligations satisfied, 1 programs refused", 1),
    (reported([("checked", None), ("checked", "C06: f16")], [0]), "1/1 obligations satisfied, 1 programs refused", 0),
    (reported([("checked", None), ("checked", None)], seed=7), "2/2 drawn calls checked, 0 programs refused", 0),
    (reported([("checked", None), ("checked", "C06: f16")], seed=7), "1/2 drawn calls checked, 1 programs refused", 1),
])
def test_the_command_does_not_count_a_program_that_the_frontend_refuses(monkeypatch, capsys, tmp_path, report, line, code):
    from merlin.cli import main
    from merlin.testgen import support

    monkeypatch.setattr(support, "generate_support", lambda *args, **options: report)
    seed = [] if report["seed"] is None else ["--seed", str(report["seed"])]
    assert main(["design", "support", "examples/designs/gemmini/spec", "--out", str(tmp_path / "s"), *seed]) == code
    assert line in capsys.readouterr().out.splitlines()[-1]
