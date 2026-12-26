"""Refuse selection bias and unmatched inputs before scoring command changes."""

import json
from types import SimpleNamespace

import pytest

from merlin.tools.cca import panel


def test_screen_needs_exact_rewrite_and_matching_domains(tmp_path, monkeypatch):
    before, after = tmp_path / "before", tmp_path / "after"
    programs = [dict(name="wins"), dict(name="loses")]
    grades = dict(programs=programs, metrics=dict(profile_by_program={"wins": {}, "loses": {}}))
    before.write_text(json.dumps(grades | {"id": 0}))
    after.write_text(json.dumps(grades | {"id": 1}))
    monkeypatch.setattr(panel, "load_design", lambda _: SimpleNamespace(sha256="renamed"))
    monkeypatch.setattr(panel.library, "catalog", lambda: {
        "change": dict(interface="mlir", level="commands", call="test")})
    monkeypatch.setattr(panel.library, "resolve", lambda _: lambda old, _: old + "!")
    monkeypatch.setattr(panel.library, "judge", lambda *args: None)
    index = {p["name"]: {"before": "before", "after": "after"} for p in programs}
    monkeypatch.setattr(panel.feedback, "_rtl", lambda path, arm: dict(
        emulator="build", call_cycles=200 if path.name == "before" else 202))

    def arm(grade, program, design):
        new = grade["id"]
        cycles = {"wins": 90, "loses": 110}[program["name"]] if new else 100
        return ("ir!" if new else "ir"), dict(domain="other" if new and mismatch else "same", modeled_cycles=cycles)

    monkeypatch.setattr(panel, "_arm", arm)
    mismatch = False
    with pytest.raises(ValueError, match="complete matching"):
        panel.compare(before, after, "renamed", "change", rtl={"wins": index["wins"]})
    result = panel.compare(before, after, "renamed", "change", rtl=index)
    assert result["rtl_regressions_selected"] == 1 and result["trials"] == 1
    assert result["cases"]["wins"]["decision"] == "reject_regression"
    index["loses"] = {"before": "second", "after": "second"}
    monkeypatch.setattr(panel.feedback, "_rtl", lambda path, arm: dict(
        emulator="other" if path.name == "second" else "build", call_cycles=200))
    with pytest.raises(ValueError, match="different RTL build"):
        panel.compare(before, after, "renamed", "change", rtl=index)
    mismatch = True
    with pytest.raises(ValueError, match="domain"):
        panel.compare(before, after, "renamed", "change")
    mismatch = False
    monkeypatch.setattr(panel.library, "resolve", lambda _: lambda old, _: old)
    with pytest.raises(ValueError, match="exact proposed"):
        panel.compare(before, after, "renamed", "change")


def test_transport_does_not_imply_compatible_readout():
    from merlin.oot.repository.rolling import require_rolling_readout

    def check(n, scale):
        dispatch = SimpleNamespace(call=SimpleNamespace(operands=[None] * n),
                                   window_readout=lambda: SimpleNamespace(scale=scale, relu=False))
        require_rolling_readout(dispatch)

    check(2, None)
    check(3, 1.0)
    with pytest.raises(ValueError, match="unit scale"):
        check(2, 1.0)
    with pytest.raises(ValueError, match="unit scale"):
        check(3, 0.5)
