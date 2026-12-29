"""Reconcile an automatic CCA brief with a separately graded compiler candidate."""

import json
from pathlib import Path

from merlin.common.digest import canonical_sha256, is_sha256, sha256_bytes, sha256_file
from merlin.tools.cca import advice, feedback, profitability


def _measurement(path, case, report):
    """Verify the selected member of an evaluator-owned panel and retain its exact domain."""
    raw = Path(path).read_bytes()
    grade = json.loads(raw)
    rows = [(p, a) for p, a in zip(grade["programs"], grade["artifacts"], strict=True) if p["name"] == case]
    program, artifact = feedback._one(rows)
    check = feedback._one([row for row in grade["checks"] if row["name"] == case])
    folder = Path(grade["metrics"]["profile_by_program"][case]["report"]).parent
    proof = advice._executed(folder, grade, case)
    if report["contract"].get("operation") == "conv2d":
        bound = program["family"] in {"performance", "convolution"} and "calls" in proof
    else:
        bound = program["family"] == "dense" and report["command_ir"] == proof["commands_sha256"]
    advice._require(check["passed"] is True and bound
                    and artifact["sha256"] == report["elf"] == proof["elf_sha256"]
                    and canonical_sha256(proof) == report["execution_sha256"], "grade does not bind the advice")
    timing = feedback._timing(folder, grade["metrics"], program, grade["panel_sha256"], report["elf"])
    return {"grade_sha256": sha256_bytes(raw), "elf_sha256": report["elf"], **timing}


def _verify(brief, citation, directory):
    report = json.loads((directory / "advice.json").read_bytes())
    advice._require(citation == report["citation"] and advice.render(report) in Path(brief).read_text()
                    and sha256_file(directory / "lifted.json") == report["lift_sha256"],
                    "expected the cited advice, matching lift and evaluator brief")
    return report


def qualify_review(*, session, round_index, proposal, out, **inputs):
    """Check one recorded automatic brief against an independently graded implementation."""
    session, out = Path(session), Path(out)
    advice._require(not (out / "qualification.json").exists(), "use a fresh qualification output")
    raw = session.read_bytes()
    reviews = json.loads(raw)["reviews"]
    matches = [r for r in reviews if r["round"] == round_index]
    advice._require(len(matches) == 1 and matches[0].get("status") == "delivered",
                    "expected one successful automatic review for the selected round")
    review, = matches
    name = review["directory"]
    advice._require(is_sha256(name) and not (session.parent / name).is_symlink(), "invalid review directory")
    directory = session.parent / name
    brief = directory / "brief.md"
    report = _verify(brief, review["citation"], directory)
    expected = advice.review_evidence(report, directory)
    advice._require(brief.read_text() == review["text"] and report["admission"]
                    and all(review.get(k) == v for k, v in expected.items())
                    and report["expert"]["scope"] in {"matched_workload", "different_workload_hypothesis"},
                    "review does not bind a checked public case and compatible expert")
    checked = [p for p in report["probes"] if p["id"] == proposal and p["status"] == "checked"
               and p.get("effect") in {"observed", "prefix_traffic_tradeoff"}]
    advice._require(len(checked) == 1, "no checked command proposal for the requested transformation")
    result = reconcile(directory=directory, brief=brief, citation=review["citation"], out=out, **inputs)
    change, = [p for p in result["probes"] if p["id"] == proposal]
    advice._require(change["same_command_ir_as_proposal"] and change["emitted_effect"] == change["proposal_effect"]
                    and result["before"]["elf_sha256"] != result["after"]["elf_sha256"],
                    "new binary does not implement the checked proposal")
    receipt = {"schema": "merlin.cca_review_qualification.v1", "session_sha256": sha256_bytes(raw),
               "round": round_index, "case": result["case"], "citation": result["citation"],
               "expert_scope": report["expert"]["scope"], "proposal": proposal,
               "reconciliation_sha256": sha256_file(out / "reconciliation.json"),
               "profitability": change["profitability"],
               "modeled_cycle_delta": result["modeled_cycle_delta"],
               "rtl_cycle_delta": result.get("rtl", {}).get("cycle_delta")}
    (out / "qualification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def reconcile(*, directory, brief, citation, before_grade, after_grade, target, facts, expert_catalog, out,
              before_rtl=None, after_rtl=None):
    """Require evaluator-owned briefs and verdicts. Do not infer causality from observing a change."""
    original = _verify(brief, citation, Path(directory))
    case = original["case"]
    out = Path(out)
    args = dict(case=case, target=target, facts=facts, expert_catalog=expert_catalog, expert_id=original["expert"]["id"])
    before = advice.diagnose(grade=json.loads(Path(before_grade).read_bytes()), admission=original["admission"],
                             out=out / "before", **args)
    advice._require(canonical_sha256(before) == canonical_sha256(original), "cannot reproduce the cited compiler analysis and library checks")
    after = advice.diagnose(grade=json.loads(Path(after_grade).read_bytes()), admission=False, out=out / "after", **args)
    a, b = (_measurement(path, case, report) for path, report in [(before_grade, before), (after_grade, after)])
    advice._require(before["contract"] == after["contract"] and before["target"] == after["target"]
                    and a["domain"] == b["domain"], "workload, input, harness or timing domain mismatch")
    conv = before["contract"].get("operation") == "conv2d"
    changes = []
    for row in original.get("probes", []):
        if conv:
            changes.append({"id": row["id"], "status": row["status"], "emitted_effect": "unestablished",
                            "reason": "command counts alone cannot establish a rolling schedule",
                            "delta": {k: after["plan"][k] - before["plan"][k]
                                      for k in ("loads", "computes", "stores", "fences")}})
            continue
        change = {"id": row["id"], "status": row["status"], "proposal_effect": row.get("effect"),
                  "emitted_effect": advice._effect(row["probe"], before["plan"], after["plan"]),
                  "same_command_ir_as_proposal": row.get("output_sha256") == after["command_ir"]}
        if row["probe"] == "interleaved_weight_banks" and change["emitted_effect"] == "observed":
            change["emitted_effect"] = "unestablished"
            name = before["contract"]["tensors"][1]["name"]
            left, right = [r.get("load_windows", {}).get(name, {}) for r in (before, after)]
            if len(left) == 1 and left.keys() == right.keys():
                memory, = left
                windows = left[memory], right[memory]
                if all(all(window[k] == report["plan"]["weight_staging"][k]
                           for k in ("band_sequence", "rows_per_band", "requests"))
                       for window, report in zip(windows, (before, after))):
                    change["decoded_bands"] = feedback.staging_delta(*windows)
                    if change["decoded_bands"]["direction_observed"]:
                        change["emitted_effect"] = "observed"
        changes.append(change)
    result = {"schema": "merlin.cca_reconciliation.v1", "case": case, "citation": citation,
              "brief_sha256": sha256_file(Path(brief)), "before": a, "after": b,
              "before_plan": before["plan"], "after_plan": after["plan"], "probes": changes,
              "same_product_order": None if conv else before["plan"]["product_order"] == after["plan"]["product_order"],
              "modeled_cycle_delta": b["modeled_cycles"] - a["modeled_cycles"],
              "scope": "matched whole invocation, no attribution to a particular pass or the author's use of advice"}
    if conv:
        from .convolution import compare_reads

        result["reads_after_minus_before"] = compare_reads(before["traffic"], after["traffic"])
    advice._require((before_rtl is None) == (after_rtl is None), "supply both RTL receipts")
    if before_rtl is not None:
        x, y = feedback._rtl(before_rtl, a), feedback._rtl(after_rtl, b)
        advice._require(x["emulator"] == y["emulator"], "RTL emulator mismatch")
        result["rtl"] = {"before": x, "after": y, "cycle_delta": y["call_cycles"] - x["call_cycles"]}
    for change in changes:
        change["profitability"] = profitability.measured(
            change, result["modeled_cycle_delta"], result.get("rtl", {}).get("cycle_delta"))
    from .phase import difference

    costs = [json.loads((out / k / "phase.json").read_bytes())["costs"] for k in ("before", "after")]
    result["issue_costs"] = {"before": costs[0], "after": costs[1], "delta": difference(*costs)}
    (out / "reconciliation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
