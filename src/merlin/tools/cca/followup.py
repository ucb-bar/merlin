"""Reconcile an automatic CCA brief with a separately graded compiler candidate."""

import json
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_bytes, sha256_file
from merlin.tools.cca import advice, feedback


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
    from .phase import difference

    costs = [json.loads((out / k / "phase.json").read_bytes())["costs"] for k in ("before", "after")]
    result["issue_costs"] = {"before": costs[0], "after": costs[1], "delta": difference(*costs)}
    (out / "reconciliation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
