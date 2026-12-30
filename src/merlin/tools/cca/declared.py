"""Publish CCA from a checked schedule before conversion to target instructions."""

import json
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_text
from merlin.contracts import load_design
from merlin.tools.cca import advice, counted, profitability
from merlin.tools.cca.lifting import load_target
from merlin.tools.cca.stages import _attrs, product_ops


def render(record):
    schedule = record["schedule"]
    attrs = _attrs(scope="checked_command_ir", routine=record["routine"], commands_sha256=record["commands_sha256"],
                   contract_sha256=canonical_sha256(record["contract"]), **record["target"])
    lines = ["module {", f'  "cca.coverage"() {attrs} : () -> ()']
    for tensor, view in schedule["by_tensor"].items():
        attrs = _attrs(buffer=tensor, **view)
        lines.append(f'  "cca.layout"() {attrs} : () -> ()')
    for role, count in schedule["commands"].items():
        lines.append(f'  "cca.issue"() {_attrs(role=role, count=count)} : () -> ()')
    for edge in schedule["dependencies"]["examples"]:
        attrs = _attrs(storage=edge["storage"], consumer=edge["consumer"], producers=edge["producers"],
                       rows=edge.get("rows"))
        lines.append(f'  "cca.schedule_dependency"() {attrs} : () -> ()')
    lines.extend(product_ops(schedule["products"]))
    return "\n".join([*lines, "}", ""])


def publish(out, *, commands, target, facts, entry, max_events=100_000, expert_catalog=None, expert_id=None,
            emitted=None, probes=True, calibration=None):
    """Read only declared compiler IR and optional pinned expert evidence unless explicitly auditing emission."""
    record = counted.inspect(commands=commands, target=target, facts=facts, entry=entry, max_events=max_events,
                             expert_catalog=expert_catalog, expert_id=expert_id, emitted=emitted)
    binding = load_target(Path(target), Path(facts))
    design = load_design(Path(binding.spec["path"]))
    text = Path(commands).read_bytes().decode()
    if (sha256_text(text) != record["commands_sha256"]
            or {"spec_sha256": design.sha256, **binding.effect_identity} != record["target"]):
        raise ValueError("command IR or design changed during schedule inspection")
    plan = advice._summary(record["schedule"])
    if probes:
        from merlin.compiler.target.common.loops.scf_commands import read_schedules

        routine = read_schedules(text)[entry]
        plan["costs"] = profitability.issue_costs(routine, design, binding) | plan["rows_touched"]
    proposals = list(advice._probes(text, entry, design, plan, max_events, binding=binding)) if probes else []
    if probes and calibration:
        from .calibration import forecast, shape_id

        model = json.loads(Path(calibration).read_bytes())
        for proposal in proposals:
            if (proposal["status"] == "checked" and proposal["eligible"] and proposal["effect"] == "observed"
                    and proposal.get("profitability", {}).get("decision") != "reject"):
                proposal["static_forecast"] = forecast(
                    model, record["target"], proposal["id"], plan, proposal["after"], shape=shape_id(routine))
    mlir = render(record)
    index = {"schema": "merlin.cca_schedule_opportunities.v1", "scope": record["scope"],
             "commands_sha256": record["commands_sha256"], "cca_sha256": sha256_text(mlir),
             "target": record["target"], "contract": record["contract"], "routine": entry,
             "expert": record.get("expert"), "emission": record.get("emitted", {}).get("agreement"),
             "plan": plan, "probes_enabled": probes, "probes": proposals}
    if probes:
        index["measurement_priority"] = profitability.trial_order(plan, proposals)
    index["schedule_sha256"] = canonical_sha256(record)
    index["citation"] = canonical_sha256(index)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "schedule.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / "cca.mlir").write_text(mlir)
    (out / "opportunities.json").write_text(json.dumps(index, indent=2) + "\n")
    return record
