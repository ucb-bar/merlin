"""Unary source matching depends on every output word, independently of operation names."""

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.contracts.numerics.arithmetic import floating
from merlin.contracts.numerics.declarations import unary_reference
from merlin.testgen.support.lanes import qualify_lanes

torch = pytest.importorskip("torch")
pytest.importorskip("m2m.coverage")


def test_lane_function_and_table_counterexamples():
    design = load_design(repo_root() / "examples/designs/atlas/spec")
    report = qualify_lanes(design)
    assert json.loads(json.dumps(report)) == report
    assert report["device_status"] == "requires_separate_admission"
    rows = {row["lane"]: row for row in report["rows"]}
    relu = rows["relu"]
    assert relu["status"] == "exact" and report["domain_words"] == 65536
    matches = {item["source"]: item for item in relu["matches"]}
    exact = matches["aten.where.ScalarSelf(aten.signbit.default(x), 0.0, x)"]
    assert exact["guard"] == "all" and exact["source_sha256"] == relu["reference_sha256"]
    conventional = matches["aten.relu.default(x)"]
    assert conventional["guard"] == "finite_except_negative_zero"
    assert conventional["mismatches"] and conventional["counterexample"]
    for op in ("square", "sqrt"):
        row = rows[op]
        assert row["reference_sha256"] == design.numerics["elementwise"][op]["sha256"]
        failure = next(r for r in row["refusals"] if r["source"] == f"aten.{op}.default(x)")
        assert failure["counterexample"]["source"] != failure["counterexample"]["reference"]
    assert rows["pack_scaled"]["reason"] and not rows["pack_scaled"]["matches"]


def test_unfamiliar_table_and_one_word_negative_control(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(tmp_path))
    # Use the installed CPU semantics. Vector and scalar kernels can differ on NaN payloads.
    raw = torch.from_numpy(np.arange(65536, dtype="<u2")).view(torch.bfloat16)
    words = torch.abs(raw).view(torch.uint16).numpy().copy()
    tables = {}
    for name in ("fold", "almost"):
        digest = sha256(words.tobytes()).hexdigest()
        (tmp_path / digest).write_bytes(words.tobytes())
        tables[name] = unary_reference(name, digest)
        words[10001] ^= 1
    design = SimpleNamespace(sha256="a" * 64, numerics={
        "formats": {"result": floating("bf16.raw", 16)}, "elementwise": tables,
    })
    monkeypatch.setattr("m2m.coverage.registry", lambda: {"aten.abs.default": "", "aten.neg.default": ""})
    report = qualify_lanes(design, max_candidates=1)
    assert report["truncated"] and report["candidates_tested"] == 1
    almost, fold = report["rows"]
    assert fold["status"] == "exact" and fold["matches"][0]["source"] == "aten.abs.default(x)"
    assert almost["status"] == "refused" and not almost["matches"]
    assert almost["refusals"][0]["mismatches"] == 1
    assert almost["refusals"][0]["counterexample"]["input"] == 10001
    (tmp_path / digest).write_bytes(b"corrupt")
    assert "digest" in qualify_lanes(design, max_candidates=1)["rows"][0]["reason"]
    with pytest.raises(ValueError, match="positive integer"):
        qualify_lanes(design, max_candidates=0)


def test_bounded_binary_and_row_comparisons_are_never_matches():
    design = load_design(repo_root() / "examples/designs/atlas/spec")
    report = qualify_lanes(design)
    rows = {row["lane"]: row for row in report["rows"] if row.get("complete") is False}
    assert set(rows) == {"bias", "subtract", "scale", "minimum", "maximum", "sum", "peak"}
    for name, row in rows.items():
        probe = row["probe"]
        width = design.software["elementwise_mappings"][name]["columns"] if row["kind"] == "reduction" else 2
        assert probe["domain_bits"] == 16 * width and 0 < probe["checked"] < 65536
        assert not row["matches"] and row["status"] in ("counterexample", "sample_agreement")
        if probe["mismatches"]:
            case = probe["counterexample"]
            assert case["source"] != case["reference"] and len(case["inputs"]) == width
            assert probe["source_sha256"] != probe["reference_sha256"]
    for op in ("bias", "subtract"):
        assert rows[op]["probe"]["finite_counterexample"]


def test_unfamiliar_rounding_and_missing_reduction_width(monkeypatch):
    from merlin.contracts.numerics.declarations import lane

    design = SimpleNamespace(sha256="b" * 64, software={}, numerics={
        "formats": {"result": floating("bf16.raw", 16)},
        "elementwise": {"blend": lane("add", rounding="nearest_even"),
                        "highest": lane("row_max_total_broadcast")},
    })
    rounded, missing = qualify_lanes(design)["rows"]
    assert rounded["probe"]["excluded_unspecified_nan"] > 0 and not rounded["matches"]
    assert missing["status"] == "refused" and "width" in missing["reason"]
    monkeypatch.setitem(design.software, "elementwise_mappings", {"unit": {"semantics": "highest", "columns": 8}})
    rebound = qualify_lanes(design)["rows"][1]
    assert rebound["probe"]["width"] == 8 and rebound["complete"] is False
