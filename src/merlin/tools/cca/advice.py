"""Bounded compiler feedback from the graded binary, expert evidence and checked counterfactuals.

No pass, checker or path supplied by the generated compiler is executed. Only the
installed catalog can select a transformation. Its output remains a proposal.
"""

import json
import re
from pathlib import Path

from merlin import library
from merlin.common.digest import canonical_sha256, sha256_file, sha256_text
from merlin.compiler.target.common.loops.scf_commands import read_schedules
from merlin.compiler.target.common.library_sources import capture_admissions
from merlin.tools.cca.ranking import Candidate, rank
from merlin.contracts import load_design
from merlin.tools.cca import analysis, api, compiler, counted, profitability, startup
from merlin.tools.cca.read_traffic import cost_change

SCHEMA = "merlin.cca_advice.v1"


def _require(value, message):
    if not value:
        raise ValueError(message)


def _summary(plan):
    reads = {k: v for k, v in plan["by_tensor"].items() if v["access"] == "read"}
    names = plan["commands"]
    return {
        **({"rows_touched": plan["rows_touched"]} if "rows_touched" in plan else {}),
        **({"weight_staging": plan["weight_staging"]} if "weight_staging" in plan else {}),
        **({"read_traffic": plan["read_traffic"]} if "read_traffic" in plan else {}),
        "loads": sum(r["requests"] for r in reads.values()),
        "bytes": sum(r["footprint_bytes"] for r in reads.values()),
        "first_compute": plan["first_compute"],
        "fresh": names.get("preload", 0),
        "resident": names.get("compute_resident", 0),
        "ranges": {name: r["unique_ranges_sha256"] for name, r in reads.items()},
        "product_order": plan["product_order"]["order_sha256"],
    }


def _effect(probe, before, after):
    if (before["ranges"] != after["ranges"]
            or before["fresh"] + before["resident"] != after["fresh"] + after["resident"]):
        return "coverage_changed"
    from .contracts import observation

    rule = observation(probe)
    return rule.compare(before, after) if rule else "unmodeled"


def _summary_for(text, entry, design, limit, *, bank_rows=None):
    return _summary(counted._project(read_schedules(text)[entry], design, limit, bank_rows=bank_rows))


SCREENS = {"request_screen": profitability.request_screen, "startup_screen": startup.screen}


def screen_proposal(before, proposal):
    return {key: assess(before, proposal) for key, assess in SCREENS.items()}


def checked_effect(probe, before, after):
    """Use the same observations in schedule proposals and paired execution audits."""
    result = dict(status="checked", effect=_effect(probe, before, after), after=after)
    result.update(cost_change(before, after))
    if probe == "interleaved_weight_banks" and result["effect"] == "observed":
        result["profitability"] = profitability.screen(before, after)
    return result


def _probes(text, entry, design, before, limit, *, binding=None):
    menu = library.transformations(design)["catalog"]
    eligible = {row["id"] for row in menu["applicable"]}
    for key, item in library.catalog().items():
        if not (item.get("cca") and item.get("interface") == "mlir" and item.get("level") == "commands"):
            continue
        probe = item["cca"]["probe"]
        row = {"id": key, "probe": probe, "checker": item["checker"], "test": item["test"],
               "eligible": key in eligible, "benefit": "unmeasured"}
        if key not in eligible:
            row["status"] = "ineligible"
        else:
            try:
                with capture_admissions() as decisions:
                    row["decisions"] = decisions
                    proposed = library.resolve(item["call"])(text, design)
                library.judge(key, text, proposed, design)
                depth = before.get("weight_staging", {}).get("rows_per_band")
                after = _summary_for(proposed, entry, design, limit, bank_rows=depth)
                if binding is not None:
                    costs = profitability.issue_costs(read_schedules(proposed)[entry], design, binding)
                    after["costs"] = costs | after["rows_touched"]
                row.update(checked_effect(probe, before, after), output_sha256=sha256_text(proposed),
                           checker_source=library.entry_sources(item)[1])
            except (ValueError, KeyError, NotImplementedError) as exc:
                row.update(status="refused", reason=type(exc).__name__)
        if binding is not None:
            row.update(screen_proposal(before, row))
        yield row


def _decisions(before, after):
    """Only changed scalar decision records. These are assertions by the compiler."""
    from xdsl.dialects.builtin import DictionaryAttr, IntegerAttr, StringAttr

    from merlin.compiler.frontend import ir

    old, new = (ir.parse(text).attributes for text in (before, after))
    for name, attr in new.items():
        if not isinstance(attr, DictionaryAttr) or old.get(name) == attr:
            continue
        decision = attr.data.get("decision")
        if isinstance(decision, StringAttr):
            yield {"attribute": name, "decision": decision.data[:160],
                   "counts": {k: v.value.data for k, v in attr.data.items() if isinstance(v, IntegerAttr)}}


def _history(directory, bound, design, limit):
    meta = compiler._read(directory, "compile.json")
    _require(sha256_text(meta) == bound["compile_record_sha256"], "compile record changed")
    files = json.loads(meta)["pass_ir"] if bound["passes"] else {}
    for step in bound["passes"]:
        name = step["pass"]
        before, after = (compiler._read(directory, files[name][k]) for k in ("before", "after"))
        _require(sha256_text(before) == step["before_sha256"] and sha256_text(after) == step["after_sha256"],
                 "command pass changed")
        row = {k: v for k, v in step.items() if k not in ("before", "after")}
        row["compiler_reported"] = list(_decisions(before, after))[:4]
        if row["compiler_reported"] or row["changed_selected_commands"]:
            row["before"] = _summary_for(before, bound["routine"], design, limit)
            row["after"] = _summary_for(after, bound["routine"], design, limit)
        yield row


def _expert(checked, expert, row, digest):
    info = {"id": row["id"], "catalog_sha256": digest, "analysis_sha256": row["analysis_sha256"],
            "program_sha256": row["program_sha256"]}
    path = expert["path"]
    schedule = expert.get("schedule", {})
    coverage = schedule.get("coverage", {})
    if (not path["complete"] or path.get("assumptions") or path.get("basis") != "scalar_interpretation"
            or coverage.get("unknown_operands") != 0 or coverage.get("unsupported_commands", 0)
            or not schedule.get("first_compute")):
        return info | {"scope": "insufficient_evidence"}
    if expert["target"] != checked["target"]:
        return info | {"scope": "different_target"}
    contract = expert.get("compiler", {}).get("contract") or expert.get("catalog_contract")
    if not contract or contract.get("operation") != checked["contract"]["operation"]:
        return info | {"scope": "unmatched_operation"}
    info.update(first_compute=schedule["first_compute"], contract=contract, barriers=coverage.get("effect_barriers"))
    if contract != checked["contract"]:
        return info | {"scope": "different_workload_hypothesis"}
    return info | {"scope": "matched_workload"}


def _executed(folder, grade, case):
    metrics = grade["metrics"]
    profile = metrics["profile_by_program"][case]
    elf = folder / "forward.elf"
    sha = sha256_file(elf)
    checks = [c["passed"] for c in grade["checks"] if c["name"] == case]
    artifacts = [a for a in grade["artifacts"] if a["sha256"] == sha and Path(a["path"]).resolve() == elf.resolve()]
    # A measured tier omits the panel's programs. Its evaluator-owned replay command retains the case.
    _require(grade["passed"] is True and checks == [True] and len(artifacts) == 1
             and artifacts[0]["run"].endswith(f" {case}")
             and Path(profile["report"]).resolve() == (folder / "spike-timing.json").resolve(),
             "expected a passing grade for the selected binary")
    if "executed_command_schedule" in profile:
        proof = profile["executed_command_schedule"]
        _require(proof["elf_sha256"] == sha and proof["exact_match"] is True and len(proof["invocations"]) == 1
                 and proof == json.loads((folder / "compile/executed-command-schedule.json").read_bytes()),
                 "missing or inconsistent executed schedule")
    else:
        proof = profile["dispatch_commands"]
        _require(proof["schema"] == "merlin.oot.dispatch_commands.v1" and proof["elf_sha256"] == sha
                 and proof["timing_sha256"] == sha256_file(folder / "spike-timing.json")
                 and len(proof["calls"]) == 1
                 and proof == json.loads((folder / "compile/dispatch-commands.json").read_bytes()),
                 "missing or inconsistent dispatch commands")
    timing = json.loads((folder / "spike-timing.json").read_bytes())
    _require(timing["elf_sha256"] == sha and timing["functional_status"] == "PASS" and timing["timing_complete"]
             and timing["execution_completed"] and timing["estimated_cycles"] == metrics["cycles_by_program"][case]
             and timing["model_sha256"] == profile["model_sha256"] == metrics["engine_build"]["sha256"]["model"]
             and profile["estimated_cycles"] == timing["estimated_cycles"] and profile["timing_complete"] is True
             and metrics["engine_build"]["pinned"] is True and metrics["engine_build"]["state"] == "match"
             and metrics["engine"] == "spike-timing" and metrics["fidelity"] == "cycle-approx",
             "expected a pinned timing record for this ELF")
    return proof


def _confirm_emission(lift, plan):
    """Independently count decoded loads and logical ranges on the bound, complete path."""
    evidence = analysis.analyze(lift, schedule_only=True)
    _require(evidence["path"]["complete"], "incomplete emitted path")
    decoded = evidence["schedule"]
    first = decoded["first_compute"]
    _require(decoded["coverage"]["unknown_operands"] == 0 and first
             and all(first.get(k, 0) == plan["first_compute"][k] for k in ("known_bytes", "loads")),
             "unresolved operands or inconsistent emitted issue prefix")
    traffic = evidence["effect_profile"]["host_footprints"]
    for name, row in plan["by_tensor"].items():
        direction = traffic[row["access"]]
        actual = direction["by_buffer"].get(name, {})
        _require(not direction["unresolved_requests"] and not direction["unattributed_bytes"]
                 and all(actual.get(k) == row[k] for k in ("requests", "footprint_bytes", "unique_ranges_sha256")),
                 f"unresolved or inconsistent emitted traffic for {name}")
    return decoded


def diagnose(*, grade, case, target, facts, expert_catalog, expert_id, out, admission=True, limit=100_000):
    """Inspect one trusted development measurement. Never load a compiler module from the measurement."""
    # The lift includes the binding paths. A CLI replay may use relative spellings.
    target, facts = Path(target).resolve(), Path(facts).resolve()
    profile = grade["metrics"]["profile_by_program"][case]
    folder = Path(profile["report"]).parent
    proof = _executed(folder, grade, case)
    directory = folder / "compile"
    if "executed_command_schedule" not in profile:
        from .direct import diagnose as diagnose_window

        return diagnose_window(case=case, folder=folder, proof=proof, target=target, facts=facts,
                                    out=Path(out), expert_catalog=Path(expert_catalog), expert_id=expert_id,
                                    admission=admission, limit=limit)
    issued, = proof["invocations"]
    entry = issued["symbol"]
    receipt = json.loads(compiler._read(directory, "command-schedules.json"))
    text = compiler._read(directory, receipt["commands"])
    _require(sha256_text(text) == receipt["commands_sha256"] == proof["commands_sha256"],
             "command IR differs from the executed schedule")
    args = read_schedules(text)[entry].args
    buffers = {f"a{i}": (arg.name, arg.nbytes, None) for i, arg in enumerate(args)}
    out = Path(out)
    lift = api.lift(elf=folder / "forward.elf", target=target, facts=facts, out=out, compile_dir=directory,
                    entry=entry, buffers=buffers, max_events=limit, html=False)
    bound = lift["compiler"]
    _require(lift["program"]["sha256"] == proof["elf_sha256"]
             and sum(issued["commands"].values()) == len(lift["events"])
             and bound["commands_sha256"] == proof["commands_sha256"], "lift differs from the graded command sequence")
    expert, row, digest = api._catalog_expert(expert_catalog, expert_id)
    scope = _expert({"contract": bound["contract"], "target": {
        "spec_sha256": lift["target"]["spec"]["sha256"], **lift["target"]["effect_identity"]}}, expert, row, digest)
    compare = scope["scope"] == "matched_workload"
    checked = counted.inspect(commands=directory / receipt["commands"], target=target, facts=facts, entry=entry,
                              max_events=limit, emitted=out, expert_catalog=expert_catalog if compare else None,
                              expert_id=expert_id if compare else None)
    if compare:
        scope.update(checked["expert"])
    decoded = _confirm_emission(lift, checked["schedule"])
    plan = _summary(checked["schedule"])
    report = {"schema": SCHEMA, "case": case, "expert": scope, "target": checked["target"],
              "contract": checked["contract"], "command_ir": proof["commands_sha256"], "elf": proof["elf_sha256"],
              "execution_sha256": canonical_sha256(proof), "lift_sha256": sha256_file(out / "lifted.json"),
              "plan": plan, "traffic": checked["schedule"]["by_tensor"], "emitted": checked["emitted"],
              "admission": admission, "invocation": entry}
    if decoded["load_windows"]:
        report["load_windows"] = decoded["load_windows"]
    if admission:
        design = load_design(Path(lift["target"]["spec"]["path"]))
        report["passes"] = list(_history(directory, bound, design, limit))
        from .lifting import load_target

        binding = load_target(target, facts, shared_only=True)
        _require({"spec_sha256": design.sha256, **binding.effect_identity} == checked["target"],
                 "hardware binding changed during review")
        plan["costs"] = profitability.issue_costs(read_schedules(text)[entry], design, binding) | plan["rows_touched"]
        report["probes"] = list(_probes(text, entry, design, plan, limit, binding=binding))
    report["citation"] = canonical_sha256(report)
    (out / "advice.json").write_text(json.dumps(report, indent=2) + "\n")
    from . import phase

    phase.write(out, lift, decoded, "advice.json", advice=report)
    return report


def focus(grade, target, facts, *, limit=100_000):
    """Return the highest exposure public case that fits a bounded review."""
    case = next(review_cases(grade, target, facts, limit=limit), None)
    if case is None:
        raise ValueError("no executed matrix schedules or direct convolutions within the review budget")
    return case


def review_cases(grade, target, facts, *, limit=100_000, exclude=()):
    """Validate candidates lazily so a useful first result costs a single review."""
    from merlin.compiler.schedule.commands.ir import Loop

    def issues(body):
        return sum(op.extent * issues(op.body) if isinstance(op, Loop) else 1 for op in body)

    binding = api.load_target(target, facts)
    profiles = grade["metrics"]["profile_by_program"]
    candidates = []
    for case, profile in profiles.items():
        if case in exclude:
            continue
        cycles = profile.get("estimated_cycles")
        matrix = "executed_command_schedule" in profile
        direct = len(profile.get("dispatch_commands", {}).get("calls", [])) == 1
        if not matrix and not (direct and binding.machine.xlen == 64 and binding.spec):
            continue
        candidates.append(Candidate(case, cycles, applicable=True, witnessed=type(cycles) is int and cycles > 0))
    for candidate in rank(candidates):
        case = candidate.key
        profile = profiles[case]
        folder = Path(profile["report"]).parent
        proof = _executed(folder, grade, case)
        directory = folder / "compile"
        if "executed_command_schedule" not in profile:
            rows = json.loads(compiler._read(directory, "dispatch-lowering.json"))
            if len(rows) == 1 and rows[0]["schedule"] == "direct_convolution":
                yield case
            continue
        receipt = json.loads(compiler._read(directory, "command-schedules.json"))
        text = compiler._read(directory, receipt["commands"])
        _require(sha256_text(text) == proof["commands_sha256"], "unbound command stage")
        schedule = read_schedules(text)[proof["invocations"][0]["symbol"]]
        if issues(schedule.body) <= limit:
            yield case


def review_evidence(record, folder):
    """Record what the checker found independently of the wording of the brief."""
    return {"case": record.get("case"), "directory": folder.name,
            "citation": record.get("citation"), "elf": record.get("elf"),
            "expert_scope": record.get("expert", {}).get("scope"),
            "probes": [{k: p[k] for k in ("id", "status", "effect", "output_sha256") if k in p}
                       for p in record.get("probes", ())]}


def render(report):
    """Bound the prompt. Include no paths, raw operand values or arbitrary grader messages."""
    _require(report["schema"] == SCHEMA and report["citation"] == canonical_sha256(
        {k: v for k, v in report.items() if k != "citation"}), "advice citation mismatch")
    if report.get("contract", {}).get("operation") == "conv2d":
        from . import convolution

        return convolution.render(report)
    plan, expert = report["plan"], report["expert"]
    first = plan["first_compute"]
    shape = [a["shape"] for a in report["contract"]["tensors"]]
    lines = [
        f"CCA citation {report['citation']}",
        f"Graded ELF {report['elf'][:16]}, tensor shapes {shape}. Numerical check and exact command replay passed.",
        f"Before first compute the schedule issues {first['loads']} of {plan['loads']} input loads "
        f"({first['known_bytes']} of {plan['bytes']} requested bytes). The emitted product order matches.",
        f"Products with fresh weights {plan['fresh']}, resident weights {plan['resident']}.",
    ]
    for i, tensor in enumerate(report["contract"]["tensors"][:2]):
        name = tensor["name"]
        window = report.get("load_windows", {}).get(name, {}).get("scratchpad")
        if window and window["requests"] == report["traffic"][name]["requests"]:
            seq = window["band_sequence"]
            lines.append(f"Input {i}, {window['requests']} loads, scratchpad bands of {window['rows_per_band']} rows. "
                         f"Band set changed {seq['changes']} times, longest run {seq['longest_run']} loads. "
                         f"Median distance to first read {window['first_use_gap_commands']['median']} commands.")
            if not report["admission"] and i == 1 and seq["longest_run"] > 1:
                lines.append("Test lookahead with and without changing row placement. Check producer and reader "
                             "addresses, live capacity and completion. Issue order alone cannot prove overlap.")
    if "first_compute" in expert:
        ref = expert["first_compute"]
        lines.append(f"Expert {expert['program_sha256'][:16]} issues {ref.get('loads', 0)} loads "
                     f"({ref.get('known_bytes', 0)} known bytes) before first compute.")
        if expert["scope"] == "matched_workload":
            for i, row in enumerate(expert["plan_minus_expert"].values()):
                lines.append(f"Tensor {i} plan minus expert, {row['requests']:+} requests, "
                             f"{row['footprint_bytes']:+} bytes.")
        else:
            lines.append("Different workload. Use the expert's issue pattern only as a hypothesis. "
                         "No traffic or timing delta is established across shapes.")
    else:
        lines.append(f"Expert comparison unavailable ({expert['scope']}).")
    if report["admission"]:
        for i, step in enumerate(report["passes"][:24]):
            name = step["pass"] if re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", step["pass"]) else f"pass {i}"
            if step["changed_selected_commands"]:
                a, b = step["before"], step["after"]
                lines.append(f"{name} changed checked commands. Loads {a['loads']} to {b['loads']}, "
                             f"bytes before compute {a['first_compute']['known_bytes']} to "
                             f"{b['first_compute']['known_bytes']}.")
            for record in step["compiler_reported"][:1]:
                reason = record["decision"]
                # Never render arbitrary text from compiler output as an instruction.
                if not re.fullmatch(r"[A-Za-z0-9 _-]{1,96}", reason):
                    reason = "decision recorded"
                change = "changed" if step["changed_selected_commands"] else "unchanged"
                lines.append(f"{name} compiler-reported decision {json.dumps(reason)}, selected commands {change}.")
        for row in report["probes"]:
            if row.get("effect") in ("observed", "prefix_traffic_tradeoff"):
                if row.get("request_screen", {}).get("decision") == "trial":
                    lines.append(f"Prioritize measuring {row['id']}. The checked rewrite removes "
                                 f"{row['request_screen']['loads_removed']} load requests without increasing "
                                 "input bytes, dynamic issues, configurations or waits.")
                if row.get("startup_screen", {}).get("decision") == "trial":
                    lines.append(f"Measure {row['id']}. The rewrite moves "
                                 f"{row['startup_screen']['prefix_loads_removed']} requests out of the prefix "
                                 "while preserving total requests, input bytes and product order.")
                if risk := row.get("profitability"):
                    lines.append(f"{row['id']} {risk['decision']}. {risk['reason']}. "
                                 f"Static command growth {risk['static_command_growth']}, possible same-bank "
                                 f"issues removed {risk['same_band_preloads_removed']}. No measured speedup.")
                    continue
                a = row["after"]
                lines.append(f"Checked proposal {row['id']} via {row['checker']}. "
                             f"Loads {a['loads']}, input bytes {a['bytes']}, "
                             f"before compute {a['first_compute']['loads']} loads and "
                             f"{a['first_compute']['known_bytes']} bytes. "
                             "Inspect admission rules and check the emitted binary on changed shapes.")
            elif row["status"] != "checked":
                lines.append(f"{row['id']} {row['status']}.")
            else:
                lines.append(f"{row['id']} did not demonstrate {row['probe']} on the final schedule.")
            for decision in row.get("decisions", ())[:2]:
                premise = decision["failed_premise"]
                if premise and re.fullmatch(r"[a-zA-Z0-9 _-]{1,140}", premise):
                    lines.append(f"Library refusal for {row['id']} {json.dumps(premise)}.")
    lines.append("Issue order does not prove physical overlap. A checked proposal still needs emission, "
                 "numerical verification and matched whole-call timing.")
    return "\n".join(lines)
