"""The inspection directory: layout, content and determinism."""

import json

from tests.unit.compiler.frontend.conftest import FIXTURES

from merlin.cli import main
from merlin.compiler.frontend.inspect import inspect_bundle


def test_inspect_writes_stages_snippets_and_verification(tmp_path):
    root = inspect_bundle(FIXTURES / "int8", out=tmp_path / "frontend" / "w" / "int8", verify=True)
    program = root / "programs" / "forward"
    for path in ("00-received/model.mlir", "00-received/census.json", "01-validated/arguments.json",
                 "01-validated/findings.json", "02-prepared/model.mlir", "02-prepared/census.json",
                 "census-diff.json", "contractions.json", "verify/numerical.json",
                 "snippets/integer_contraction.mlir", "snippets/lowered_quantize.mlir"):
        assert (program / path).is_file(), path
    summary = json.loads((root / "inspect.json").read_text())["programs"]["forward"]
    assert summary["verify"]["ok"] and summary["verify"]["anchored"]["ok"]
    report = (root / "REPORT.md").read_text()
    assert "### Source checks" in report and "### Numerical execution" in report and "### Performance" in report
    assert (tmp_path / "frontend" / "INDEX.md").read_text().count("| forward |") == 1


def _without_performance(report: str) -> str:
    out, skipping = [], False
    for line in report.splitlines():
        if line.startswith("### "):
            skipping = line == "### Performance"
        if not skipping:
            out.append(line)
    return "\n".join(out)


def test_inspection_is_deterministic_apart_from_timing(tmp_path):
    first = inspect_bundle(FIXTURES / "fp32", out=tmp_path / "a")
    second = inspect_bundle(FIXTURES / "fp32", out=tmp_path / "b")
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(second) for p in second.rglob("*") if p.is_file())
    for path in files:
        if path.name == "performance.json":
            continue
        a, b = ((root / path).read_text() for root in (first, second))
        if path.name == "REPORT.md":
            a, b = _without_performance(a), _without_performance(b)
        assert a == b, path


def test_performance_is_measured(tmp_path):
    root = inspect_bundle(FIXTURES / "int8", out=tmp_path / "p", verify=True)
    perf = json.loads((root / "programs" / "forward" / "performance.json").read_text())
    assert set(perf["frontend_s"]) == {"read_and_parse_s", "received_checks_s", "quantize_lowering_s",
                                       "prepared_checks_s"}
    assert perf["verification_s"] > 0
    assert set(perf["capture_s"]) == {"reference_and_quantize_s", "convert_s", "write_s"}
    assert "| frontend: read_and_parse_s |" in (root / "REPORT.md").read_text()


def test_baseline_diff_against_itself_is_empty(tmp_path):
    received = FIXTURES / "fp32" / "programs" / "forward" / "model.mlir"
    root = inspect_bundle(FIXTURES / "fp32", out=tmp_path / "x", baselines={"forward": received})
    baseline = json.loads((root / "programs" / "forward" / "baseline" / "diff.json").read_text())
    assert baseline["diff"] == {}


def test_refused_program_is_still_reported(bundle_copy, tmp_path):
    root, rewrite = bundle_copy("int8")
    rewrite("model.mlir", lambda t: t.replace("quant_min = -128 : i64", "quant_min = -129 : i64", 1))
    out = inspect_bundle(root, out=tmp_path / "refused")
    assert "**Refused:**" in (out / "REPORT.md").read_text()
    findings = json.loads((out / "programs" / "forward" / "01-validated" / "findings.json").read_text())
    assert any(f["rule"] == "C12" and f["severity"] == "E" for f in findings)


def test_cli_prepare_and_verify(tmp_path, capsys):
    assert main(["frontend", "prepare", str(FIXTURES / "int8"), "-o", str(tmp_path)]) == 0
    assert (tmp_path / "forward.mlir").is_file()
    assert main(["frontend", "verify", str(FIXTURES / "int8")]) == 0
    assert main(["frontend", "verify", str(FIXTURES / "int8"), "--require-unanchored"]) == 0
    assert '"ok": true' in capsys.readouterr().out
