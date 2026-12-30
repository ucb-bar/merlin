"""Separate admission, observed changes, workload scope and validated feedback."""

from types import SimpleNamespace

import pytest

from merlin.agent.nodes.steps import cca
from merlin.common.digest import canonical_sha256
from merlin.compiler.target.common.library_sources import admission_point, capture_admissions
from merlin.tools.cca import advice, api


def test_admission_capture_is_local_even_for_repeated_decisions():
    @admission_point("test.proposal", fallback_route="original", none_refuses="missing dependence")
    def propose(ok):
        return 1 if ok else None

    with capture_admissions() as outer:
        assert propose(False) is None
        with capture_admissions() as inner:
            assert propose(True) == 1
        assert propose(False) is None
    assert [row["admitted"] for row in inner] == [True]
    assert [row["failed_premise"] for row in outer] == ["missing dependence"] * 2


def test_probe_changed_coverage_never_earns_a_reduction():
    before = dict(ranges={"a": "digest"}, fresh=8, resident=0, loads=8, bytes=80,
                  first_compute={"known_bytes": 80})
    after = dict(before, first_compute={"known_bytes": 20})
    prefix = "smaller_first_compute_prefix"
    assert advice._effect(prefix, before, after) == "observed"
    assert advice._effect(prefix, before, before) == "not_observed"
    assert advice._effect(prefix, before, dict(after, loads=10)) == "prefix_traffic_tradeoff"
    assert advice._effect(prefix, before, dict(after, bytes=100)) == "prefix_traffic_tradeoff"
    assert advice._effect(prefix, before, dict(after, fresh=7)) == "coverage_changed"
    assert advice._effect("unrecognized", before, after) == "unmodeled"
    assert advice._effect("fewer_requested_input_bytes", before, dict(after, bytes=40, ranges={})) == "coverage_changed"
    assert advice._effect("more_products_per_weight_load", before, dict(after, fresh=4, resident=4)) == "observed"
    assert advice._effect("fewer_requests_same_bytes", before, dict(after, loads=4)) == "observed"


def test_expert_rejects_ambiguous_execution_and_distinguishes_scopes():
    contract = dict(operation="matmul", readout="full")
    checked = dict(target="gemmini", contract=contract)
    row = dict(id="reference", analysis_sha256="a", program_sha256="b")
    ref = dict(path=dict(complete=True, basis="scalar_interpretation"), target="gemmini",
               schedule=dict(first_compute={"loads": 1}, coverage=dict(unknown_operands=0)))

    def scope(**overrides):
        return advice._expert(checked, ref | overrides, row, "digest")["scope"]

    assert scope() == "unmatched_operation"
    assert scope(target="other") == "different_target"
    assert scope(catalog_contract=contract) == "matched_workload"
    assert scope(catalog_contract=dict(contract, readout="scaled")) == "different_workload_hypothesis"
    assert scope(path=dict(ref["path"], assumptions=["unknown"])) == "insufficient_evidence"
    ref["schedule"]["coverage"]["unknown_operands"] = 1
    assert scope(catalog_contract=contract) == "insufficient_evidence"


def test_brief_limits_compiler_messages_and_detects_tampering():
    record = dict(schema=advice.SCHEMA, elf="elf", contract={"tensors": []}, admission=True, probes=[],
                  plan=dict(loads=4, bytes=100, first_compute=dict(loads=2, known_bytes=50), fresh=2, resident=0),
                  expert={"scope": "different_target"},
                  passes=[{"pass": "one\ntwo", "changed_selected_commands": False,
                           "compiler_reported": [{"decision": "message\n## heading"}]}])
    record["citation"] = canonical_sha256(record)
    text = advice.render(record)
    assert "one" not in text and "message" not in text and "decision recorded" in text
    record["plan"]["bytes"] = 75
    with pytest.raises(ValueError, match="citation mismatch"):
        advice.render(record)


def test_automatic_brief_uses_public_audited_measurement_and_seed_focus(tmp_path, monkeypatch):
    def verdict(i):
        return dict(passed=True, measured={"speed": dict(passed=True, index=i, metrics={"profile_by_program": {"x": i}})})

    catalog = tmp_path / "catalog"
    catalog.write_text("bound")
    tier = SimpleNamespace(name="speed", measure=True, final=False)
    cfg = SimpleNamespace(objective=SimpleNamespace(tier="speed"), tiers=[tier],
                          experiment=SimpleNamespace(feedback=["cca-brief"]),
                          bound=lambda _: dict(target="target", facts="facts", expert_catalog=catalog))
    rounds = [SimpleNamespace(verdict=verdict(i), index=i, audit=dict(clean=i != 2), pending=i == 3)
              for i in range(1, 4)]
    state = SimpleNamespace(seed={"verdict": verdict(0)}, rounds=rounds)
    ctx = SimpleNamespace(config=cfg, state=state, run_dir=tmp_path)
    calls = []
    monkeypatch.setattr(api, "expert_ids", lambda _: ["reference"])
    monkeypatch.setattr(advice, "focus", lambda seed, *_: f"case-{seed['index']}")
    monkeypatch.setattr(advice, "diagnose", lambda **kw: calls.append(kw) or {})
    monkeypatch.setattr(advice, "render", lambda _: "brief")
    assert "round 1" in cca.automatic(ctx)
    assert calls[0]["grade"]["index"] == 1 and calls[0]["case"] == "case-0" and not calls[0]["admission"]
    cfg.experiment.feedback.append("cca-admission")
    rounds[0].verdict["passed"] = False
    assert "for seed" in cca.automatic(ctx) and calls[1]["admission"]
    tier.final = True
    assert cca.automatic(ctx) is None and len(calls) == 2


@pytest.mark.parametrize("issue", ["different_contract", "barrier", "missing_operands", "incomplete", "assumed"])
def test_evidence_index_scopes_and_reference_timing(issue):
    from merlin.tools.cca import citations, opportunities

    coverage = dict(unknown_operands=0, commands_kept=8, commands_issued=8, effect_barriers=0)
    side = dict(path=dict(complete=True, basis="scalar_interpretation"), schedule={"coverage": coverage})
    hint = dict(family="atlas_schedule", relation="reordered_dma_requests", candidate_loads=[1, 2],
                checker="atlas-emit --map-json", paired_timing=dict(matched=True, expert_minus_candidate_cycles=-199))
    report = dict(inputs={}, candidate=side, expert=side, same_target=True,
                  contract_comparison="matching_checked_schedules", compiler_hints=[hint])

    def project():
        return opportunities.index(report, citations.issue(report, "digest"), "digest")

    item, = project()["observations"]
    assert item["scope"] == "paired_observation" and item["reference_timing"]["expert_minus_candidate_cycles"] == -199
    assert item["target_checker"] == hint["checker"] and item["routes"] == []
    assert item["candidate_rewrite"]["timing"] == "unmeasured"
    if issue == "different_contract":
        report["contract_comparison"] = "different_workload_contracts"
    elif issue == "missing_operands":
        coverage["unknown_operands"] = 1
    elif issue == "incomplete":
        coverage["commands_kept"] = 7
    elif issue == "barrier":
        coverage["effect_barriers"] = 4
        # A barrier limits lifetime inference. It does not erase an observed issue order.
        assert project()["paths"]["candidate"]["effect_barriers"] == 4
        return
    else:
        side["path"]["assumptions"] = ["branch"]
    item, = project()["observations"]
    assert item["scope"] == "hypothesis" and item["reference_timing"] is None


def test_bounded_automatic_reviews_and_same_binary_cache(tmp_path, monkeypatch):
    def measurement(n):
        proof = {"elf_sha256": str(n), "commands_sha256": str(n)}
        metrics = {"profile_by_program": {"m": {"report": str(len(rounds)), "executed_command_schedule": proof}}}
        return dict(passed=True, measured={"speed": dict(passed=True, metrics=metrics)})

    catalog = tmp_path / "catalog"
    catalog.write_text("bound")
    rounds = []
    tier = SimpleNamespace(name="speed", measure=True, final=False)
    config = SimpleNamespace(objective=SimpleNamespace(tier="speed"), tiers=[tier],
                             experiment=SimpleNamespace(feedback=["cca-brief"]),
                             bound=lambda _: dict(target="target", facts="facts", expert_catalog=catalog))
    ctx = SimpleNamespace(config=config, state=SimpleNamespace(seed={"verdict": measurement(0)}, rounds=rounds),
                          run_dir=tmp_path)
    calls = []
    monkeypatch.setattr(api, "expert_ids", lambda _: ["one"])
    monkeypatch.setattr(advice, "focus", lambda *_: "m")
    monkeypatch.setattr(advice, "diagnose", lambda **kw: calls.append(kw) or {})
    monkeypatch.setattr(advice, "render", lambda _: "brief")
    assert cca.automatic(ctx) == cca.automatic(ctx) and len(calls) == 1
    for n, delivered in [(0, False), (1, True), (0, False), (2, True), (3, False)]:
        rounds.append(SimpleNamespace(pending=False, verdict=measurement(n), audit={"clean": True}, index=len(rounds)))
        assert bool(cca.automatic(ctx)) is delivered
    assert len(calls) == 3
    ctx.run_dir = tmp_path / "slow"
    tick = iter([0, 46, 47])
    monkeypatch.setattr(cca, "monotonic", lambda: next(tick))
    assert cca.automatic(ctx)
    rounds.append(SimpleNamespace(pending=False, verdict=measurement(9), audit={"clean": True}, index=len(rounds)))
    assert cca.automatic(ctx) is None and len(calls) == 4


def test_qualified_default_needs_retained_public_grade_and_unique_reference(tmp_path):
    catalog = tmp_path / "catalog"
    catalog.write_text('{"experts":{"one":{}}}')
    tier = SimpleNamespace(name="speed", measure=True, final=False, advisory=False,
                           argv=("grade-panel", "--kind", "dense", "--verify-command-schedule", "--keep-artifacts"))
    config = SimpleNamespace(objective=SimpleNamespace(tier="speed"), tiers=[tier],
                             experiment=SimpleNamespace(feedback_level="checks"),
                             bound=lambda _: dict(target="target", facts="facts", expert_catalog=catalog))
    assert cca.qualified_feedback(config, {"cca", "transformations"}) == ("cca-brief", "cca-admission")
    assert not cca.qualified_feedback(config, {"transformations"})
    assert cca.qualified_feedback(config, {"cca"}) == ("cca-brief",)
    tier.final = True
    assert not cca.qualified_feedback(config, {"cca", "transformations"})
    tier.final = False
    catalog.write_text('{"experts":{"one":{},"two":{}}}')
    assert not cca.qualified_feedback(config, {"cca", "transformations"})


def test_every_installed_transformation_has_a_review_contract():
    from merlin import library
    from merlin.tools.cca import contracts, phase

    items = contracts.catalog()
    assert items.keys() == library.catalog().keys()
    for key, review in items.items():
        assert all(review[q] for q in ("precondition", "expected_effect", "possible_cost", "storage", "checker", "test"))
        assert review["checker"] == library.catalog()[key]["checker"] and review["admission"] == "unchecked"
    assert phase.difference({"peak_live_rows": {"sp": 3}, "steps": 10},
                            {"peak_live_rows": {"sp": 6}, "steps": 3}) == {"peak_live_rows": {"sp": 3}, "steps": -7}


def test_first_complete_negative_review_stops_future_automatic_probes(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog"
    catalog.write_text("bound")
    cfg = SimpleNamespace(objective=SimpleNamespace(tier="speed"),
                          tiers=[SimpleNamespace(name="speed", measure=True, final=False)],
                          experiment=SimpleNamespace(feedback=["cca-brief", "cca-admission"]),
                          bound=lambda _: dict(target="target", facts="facts", expert_catalog=catalog))

    def grade(n):
        profile = {"m": {"executed_command_schedule": {"elf_sha256": str(n)}}}
        return dict(passed=True, measured={"speed": dict(passed=True, metrics={"profile_by_program": profile})})

    ctx = SimpleNamespace(config=cfg, run_dir=tmp_path, index=0,
                          state=SimpleNamespace(seed={"verdict": grade(1)}, rounds=[]))
    probe = {"status": "checked", "effect": "not_observed"}
    report = dict(admission=True, contract={"operation": "matmul"}, probes=[probe])
    calls = []
    monkeypatch.setattr(api, "expert_ids", lambda _: ["one"])
    monkeypatch.setattr(advice, "focus", lambda *_: "m")
    monkeypatch.setattr(advice, "diagnose", lambda **kw: calls.append(kw) or report)
    monkeypatch.setattr(advice, "render", lambda _: "evidence")
    first = cca.automatic(ctx)
    assert "reviews have stopped" in first and cca.automatic(ctx) == first
    ctx.index += 1
    ctx.state.rounds.append(SimpleNamespace(index=0, pending=False, audit={"clean": True}, verdict=grade(2)))
    assert cca.automatic(ctx) is None and len(calls) == 1
    for row in ({"status": "refused"}, probe | {"effect": "observed"},
                probe | {"effect": "prefix_traffic_tradeoff"}, probe | {"effect": "coverage_changed"}):
        assert not cca._no_checked_gain(report | {"probes": [probe, row]})
    assert not cca._no_checked_gain(report | {"probes": []})
    assert not cca._no_checked_gain(report | {"contract": {"operation": "conv2d"}})


def test_brief_binds_only_fully_accounted_staging_evidence():
    window = {"requests": 4, "rows_per_band": 8, "band_sequence": {"changes": 1, "longest_run": 2},
              "first_use_gap_commands": {"median": 2.5}}
    record = dict(schema=advice.SCHEMA, elf="elf", admission=False, expert={"scope": "different_target"},
                  contract={"tensors": [{"name": k, "shape": [1, 4]} for k in ("lhs", "rhs")]},
                  traffic={"rhs": {"requests": 4}}, load_windows={"rhs": {"scratchpad": window}},
                  plan=dict(loads=5, bytes=100, first_compute=dict(loads=2, known_bytes=50), fresh=2, resident=0))

    def render():
        return advice.render(record | {"citation": canonical_sha256(record)})

    assert "longest run 2 loads" in render() and "2.5 commands" in render()
    window["requests"] = 3
    assert "longest run" not in render()


def test_admission_seeks_evidence_once_and_accounts_for_each_case(tmp_path, monkeypatch):
    import json

    catalog = tmp_path / "catalog"
    catalog.write_text("bound")
    config = SimpleNamespace(objective=SimpleNamespace(tier="speed"),
                             tiers=[SimpleNamespace(name="speed", measure=True, final=False)],
                             experiment=SimpleNamespace(feedback=["cca-brief", "cca-admission"]),
                             bound=lambda _: dict(target="target", facts="facts", expert_catalog=catalog))

    def verdict(n):
        profiles = {case: {"executed_command_schedule": {"elf_sha256": f"{case}-{n}"}}
                    for case in ("slow", "next", "last")}
        grade = dict(passed=True, metrics={"profile_by_program": profiles})
        return dict(passed=True, measured={"speed": grade})

    state = SimpleNamespace(seed={"verdict": verdict(0)}, rounds=[])
    ctx = SimpleNamespace(config=config, state=state, run_dir=tmp_path)
    calls = []

    def diagnose(case, **_):
        calls.append(case)
        effect = "not_observed" if case == "slow" else "observed"
        return dict(case=case, admission=True, contract={"operation": "matmul"}, citation=case,
                    probes=[dict(id="test", status="checked", effect=effect)])

    monkeypatch.setattr(api, "expert_ids", lambda _: ["one"])
    monkeypatch.setattr(advice, "review_cases", lambda *_, exclude=(), **kw:
                        (c for c in ("slow", "next", "last") if c not in exclude))
    monkeypatch.setattr(advice, "diagnose", diagnose)
    monkeypatch.setattr(advice, "render", lambda record: "selected " + record["case"])
    assert "selected next" in cca.automatic(ctx)
    assert "selected next" in cca.automatic(ctx)
    path, = (tmp_path / "broker/cca-advice").glob("*.json")
    entry, = json.loads(path.read_bytes())["reviews"]
    assert [r["case"] for r in entry["attempts"]] == ["slow", "next"]
    assert entry["probes"][0]["effect"] == "observed"
    assert (path.parent / entry["directory"] / "brief.md").read_text() == entry["text"]
    for n in (1, 2):
        state.rounds.append(SimpleNamespace(pending=False, verdict=verdict(n), audit={"clean": True}, index=n))
        assert bool(cca.automatic(ctx)) == (n == 1)
    assert calls == ["slow", "next", "next"]


def test_qualification_requires_a_delivered_checked_and_implemented_proposal(tmp_path, monkeypatch):
    import json

    from merlin.tools.cca import followup

    session = tmp_path / "session.json"
    folder = tmp_path / ("a" * 64)
    folder.mkdir()
    (folder / "brief.md").write_text("brief")
    probe = dict(id="change", status="checked", effect="observed")
    record = dict(case="a", admission=True, expert={"scope": "matched_workload"}, probes=[probe],
                  citation="citation", elf="before")
    review = dict(round=2, text="brief", status="delivered", **advice.review_evidence(record, folder))
    session.write_text(json.dumps({"reviews": [review]}))
    args = dict(session=session, round_index=2, proposal="change", out=tmp_path)
    with pytest.raises(ValueError, match="one successful"):
        followup.qualify_review(**(args | {"round_index": 3}))
    monkeypatch.setattr(followup, "_verify", lambda *_: record)
    with pytest.raises(ValueError, match="no checked command"):
        followup.qualify_review(**(args | {"proposal": "another"}))
    change = dict(id="change", same_command_ir_as_proposal=False, emitted_effect="observed",
                  profitability="reject_regression",
                  proposal_effect="observed")
    result = dict(probes=[change], before={"elf_sha256": "before"}, after={"elf_sha256": "after"},
                  citation="citation", case="a", modeled_cycle_delta=12)
    monkeypatch.setattr(followup, "reconcile", lambda **_: result)
    with pytest.raises(ValueError, match="new binary"):
        followup.qualify_review(**args)
    assert not (tmp_path / "qualification.json").exists()
    change["same_command_ir_as_proposal"] = True
    (tmp_path / "reconciliation.json").write_text(json.dumps(result))
    receipt = followup.qualify_review(**args)
    assert receipt["profitability"] == "reject_regression"
    assert receipt["modeled_cycle_delta"] == 12 and receipt["rtl_cycle_delta"] is None
    with pytest.raises(ValueError, match="fresh qualification"):
        followup.qualify_review(**args)


def test_convolution_prioritizes_attributed_excess_bytes_over_an_unrelated_proposal():
    from merlin.tools.cca.convolution import compare_reads, render

    def traffic(image, weights):
        return {"read": {"unresolved_requests": 0, "unattributed_bytes": 0, "by_buffer": {
            name: dict(requests=n, footprint_bytes=n * 16, unique_bytes=16, unique_ranges_sha256=name)
            for name, n in (("image", image), ("weights", weights))}}}

    current, reference = traffic(3, 13), traffic(1, 1)
    report = dict(citation="verified", elf="abc", contract={"tensors": []}, traffic=current,
                  plan=dict(loads=16, computes=1, stores=1, fences=1),
                  expert=dict(scope="matched_workload", reads=compare_reads(current, reference)))
    text = render(report)
    assert text.index("on weights") < text.index("on image")
    assert "candidate 13.00×, reference 1.00×" in text and "Test weight reuse" in text
    reference["read"]["by_buffer"]["weights"]["unique_ranges_sha256"] = "other"
    report["expert"]["reads"] = compare_reads(current, reference)
    assert "Test weight reuse" not in render(report)
    current["read"]["unresolved_requests"] = 1
    assert compare_reads(current, reference) == {}


def test_automatic_convolution_requires_verified_direct_route_and_public_tier(tmp_path):
    catalog = tmp_path / "catalog"
    catalog.write_text('{"experts":{"reference":{}}}')
    tier = SimpleNamespace(name="speed", measure=True, final=False, advisory=False,
                           argv=("grade-panel", "--kind", "performance", "--family", "convolution",
                                 "--keep-artifacts", "--require-dispatch", "direct_convolution"))
    cfg = SimpleNamespace(objective=SimpleNamespace(tier="speed"), tiers=[tier],
                          experiment=SimpleNamespace(feedback_level="checks"),
                          bound=lambda _: dict(target="target", facts="facts", expert_catalog=catalog))
    assert cca.qualified_feedback(cfg, {"cca", "transformations"}) == ("cca-brief", "cca-admission")
    tier.advisory = True
    assert not cca.qualified_feedback(cfg, {"cca", "transformations"})
    tier.advisory = False
    tier.argv = tier.argv[:-2]
    assert not cca.qualified_feedback(cfg, {"cca", "transformations"})


@pytest.mark.parametrize("same_domain,cycles,expected", [(True, 102, 2), (True, 95, 3), (False, 102, 3)])
def test_automatic_pause_follows_schedule_and_matched_measurements(tmp_path, monkeypatch, same_domain, cycles, expected):
    catalog = tmp_path / "catalog"
    catalog.write_text("bound")
    cfg = SimpleNamespace(objective=SimpleNamespace(tier="speed"),
                          tiers=[SimpleNamespace(name="speed", measure=True, final=False)],
                          experiment=SimpleNamespace(feedback=["cca-brief", "cca-admission"]),
                          bound=lambda _: dict(target="target", facts="facts", expert_catalog=catalog))

    def grade(elf, commands):
        proof = {"elf_sha256": elf, "commands_sha256": commands}
        metrics = {"profile_by_program": {"p": {"executed_command_schedule": proof}}}
        return dict(passed=True, measured={"speed": dict(passed=True, metrics=metrics)})

    ctx = SimpleNamespace(config=cfg, run_dir=tmp_path, index=0,
                          state=SimpleNamespace(seed={"verdict": grade("first", "a")}, rounds=[]))
    record = dict(admission=True, contract={"operation": "matmul"},
                  probes=[{"status": "checked", "effect": "not_observed"}])
    calls = []
    monkeypatch.setattr(api, "expert_ids", lambda _: ["one"])
    monkeypatch.setattr(advice, "focus", lambda *_: "p")
    monkeypatch.setattr(advice, "diagnose", lambda **kw: calls.append(kw) or record)
    monkeypatch.setattr(advice, "render", lambda _: "evidence")
    monkeypatch.setattr(cca, "_timing", lambda *_: {"domain": "a" if same_domain or len(calls) == 1 else "b",
                                                     "cycles": 100 if len(calls) == 1 else cycles})
    assert cca.automatic(ctx)
    for i, commands in enumerate(("a", "b", "c"), 1):
        ctx.index = i
        ctx.state.rounds.append(SimpleNamespace(index=i, pending=False, audit={"clean": True},
                                                verdict=grade(str(i), commands)))
        text = cca.automatic(ctx)
        if i == 1:
            assert text is None
    assert len(calls) == expected
