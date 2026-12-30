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


def test_request_screen_requires_checked_savings_and_preservation():
    from merlin.tools.cca.profitability import request_screen

    costs = dict(dynamic_issues=100, configuration_issues=1, waits=2)
    old = dict(loads=16, ranges={"input": "digest"}, bytes=256, fresh=2, resident=1, costs=costs)
    proposal = dict(status="checked", eligible=True, effect="observed", after=dict(old, loads=14))
    assert request_screen(old, proposal)["decision"] == "trial"
    for change in (dict(eligible=False), dict(effect="unmodeled"), dict(status="refused"),
                   dict(profitability=dict(decision="reject"))):
        assert request_screen(old, proposal | change)["decision"] == "abstain"
    for change in (dict(loads=15), dict(fresh=1), dict(ranges={"input": "other"}), dict(bytes=257),
                   *(dict(costs=costs | {key: costs[key] + 1}) for key in costs)):
        assert request_screen(old, proposal | {"after": proposal["after"] | change})["decision"] == "abstain"


def test_trial_scores_count_missed_wins_ties_and_losses_in_the_full_population():
    def row(decision, cycles):
        return {"before": {"modeled_cycles": 100}, "after": {"modeled_cycles": cycles},
                "static": {"request_screen": {"decision": decision}}}

    cases = [row("trial", 50), row("trial", 200), row("abstain", 50), row("abstain", 100)]
    score = panel._score(cases, screen="request_screen", rtl=False)
    assert score == dict(trials=2, wins=1, losses=1, missed_wins=1, selected=1, unfiltered=pytest.approx(2**0.25))


def test_startup_priority_checks_growth_traversal_and_total_work():
    from merlin.tools.cca.startup import screen

    costs = dict(dynamic_issues=80, configuration_issues=3, waits=2, operand_rows=30,
                 accumulator_rows=8, static_issue_sites=11)
    old = dict(loads=20, ranges={"input": "digest"}, product_order="order", bytes=256, fresh=8,
               resident=2, costs=costs, first_compute=dict(ordinal=12, loads=10, known_bytes=160))
    new = dict(old, first_compute=dict(ordinal=8, loads=6, known_bytes=96))
    proposal = dict(status="checked", eligible=True, effect="observed", after=new)
    assert screen(old, proposal)["decision"] == "trial"
    for change in (dict(product_order="changed"), dict(loads=21), dict(bytes=300),
                   dict(costs=costs | {"static_issue_sites": 15}), dict(costs=costs | {"waits": 3}),
                   dict(first_compute=None), dict(first_compute=dict(ordinal=8, loads=6, known_bytes=160))):
        assert screen(old, dict(proposal, after=new | change))["decision"] == "abstain"
    assert screen(old, dict(proposal, effect="prefix_traffic_tradeoff"))["decision"] == "abstain"
