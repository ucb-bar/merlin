"""Unfamiliar numerical declarations can match composed ATen graphs without naming a rewrite."""

from types import SimpleNamespace

import pytest

from merlin.contracts.numerics.arithmetic import floating, unsigned, word_equation
from merlin.contracts.numerics.declarations import lane_function
from merlin.testgen.support.lanes import qualify_lanes

torch = pytest.importorskip("torch")
pytest.importorskip("m2m.coverage")


def _design():
    @word_equation
    def project(x: unsigned(16)) -> unsigned(16):
        return x | 0x8000

    return SimpleNamespace(
        sha256="c" * 64,
        numerics={"formats": {"result": floating("bf16.raw", 16)}, "functions": {"project": project},
                  "elementwise": {"fold": lane_function("projected", "project", "result")}},
        software={"elementwise_mappings": {
            "unit": {"instruction": {"id": "fold_words"}, "semantics": "fold", "columns": 8, "max_rows": 2},
        }},
    )


def _nan_changes():
    # CPU kernels can canonicalize BF16 NaNs. Measure that behavior independently.
    words = torch.arange(65536, dtype=torch.int32)
    x = words.to(torch.uint16).view(torch.bfloat16)
    actual = torch.neg(torch.abs(x)).view(torch.uint16).int()
    changed = words[actual != (words | 0x8000)]
    assert ((changed & 0x7fff) > 0x7f80).all()
    return len(changed)


def test_synthesized_expression_binds_exported_source():
    from merlin.testgen.support.expressions import normalize
    from merlin.testgen.support.matching import _lanes

    class Fold(torch.nn.Module):
        def forward(self, x):
            return torch.neg(torch.abs(x))

    exported = torch.export.export(Fold(), (torch.ones((2, 8), dtype=torch.bfloat16),))
    report = _lanes(normalize(exported), _design(), set())
    search = report["screen"]["search"]
    assert 0 < search["screen_words"] < report["screen"]["domain_words"]
    assert search["screened"] <= search["attempted"] <= search["max_compositions"]
    assert report["screen"]["candidates_tested"] <= search["max_candidates"]
    candidate, = [c for c in report["candidates"] if c["evidence"]["source"] == "aten.neg.default(aten.abs.default(x))"]
    observed = candidate["evidence"]
    assert observed["source"] == "aten.neg.default(aten.abs.default(x))"
    changes = _nan_changes()
    assert observed["mismatches"] == changes
    assert observed["guard"] == ("finite" if changes else "all")
    assert (observed["source_sha256"] == candidate["reference_sha256"]) == (changes == 0)
    assert candidate["requires"] == (["input_domain"] if changes else []) + ["compiler_admission"]


def test_composition_limits_and_unseen_counterexample(monkeypatch):
    monkeypatch.setattr("m2m.coverage.registry", lambda: {"aten.abs.default": "", "aten.neg.default": ""})
    design = _design()
    limited = qualify_lanes(design, max_compositions=0)
    assert limited["truncated"] and limited["search"]["attempted"] == 0
    assert limited["rows"][0]["status"] != "exact"
    with pytest.raises(ValueError, match="max_compositions"):
        qualify_lanes(design, max_compositions=-1)

    # Perturb one finite word away from the ranking sample. Full validation must still refuse it.
    equation = design.numerics["functions"]["project"]
    equation["expression"] = ["xori", equation["expression"], ["compare", "eq", ["arg", "x"], ["const", 10001]]]
    row, = qualify_lanes(design)["rows"]
    assert row["status"] == "refused" and not row["matches"]
    closest = row["refusals"][0]
    assert closest["mismatches"] == 1 + _nan_changes() and closest["counterexample"]["input"] == 10001
