"""How the admission report groups an operation and what it calls unjudged."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import admission_report  # noqa: E402


@pytest.mark.parametrize(
    "listed, statuses, group",
    [
        (True, ["admitted"], "agree"),
        (True, ["admitted", "refused", "unknown"], "conflict"),
        (True, ["admitted", "unknown"], "unknown"),
        (True, [], "unknown"),
        (False, ["admitted"], "conflict"),
        (False, ["admitted", "refused"], "agree"),
        (False, ["unknown"], "unknown"),
    ],
)
def test_unjudged_work_is_unknown_and_never_a_refusal(listed, statuses, group):
    assert admission_report.compare(listed, statuses) == group


def test_work_no_screen_covers_is_named(monkeypatch):
    from merlin.targetgen import core_aten_spec_int8

    program = """func.func @f(%x: tensor<2xi8>, %c: i1) -> tensor<2xi8> {
      %y = "arith.select"(%c, %x, %x) : (i1, tensor<2xi8>, tensor<2xi8>) -> tensor<2xi8>
      func.return %y : tensor<2xi8>
    }"""
    monkeypatch.setattr(core_aten_spec_int8, "admission_plan", lambda *_, **__: {"sites": []})
    monkeypatch.setattr(core_aten_spec_int8, "non_contraction_sites", lambda *_, **__: [])
    status, reasons = admission_report.screen(program, {"capability_contract": {}})
    assert status == "unknown" and "not judged by the screens: arith.select" in reasons
