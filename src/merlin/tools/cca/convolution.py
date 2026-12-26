"""Check one direct OOT convolution against its placed program and actual invocation."""

import json
from math import prod
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file, sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.schedule import program
from merlin.contracts import load_design
from merlin.oot.grading import dispatch_commands, dispatch_trace
from merlin.oot.repository import dispatch_checks, rolling
from merlin.runtime.rolling import checked_outcome
from merlin.runtime.toolchain import Tools
from merlin.tools.cca import analysis, api, compiler, gemmini, phase


def _require(ok, reason):
    if not ok:
        raise ValueError(f"CCA convolution requires {reason}")


def _plans(dispatch, design, symbol, out):
    """Run the operator-installed lowering and independent SCF transport checker."""
    try:
        from conversion.input_to_matrix import rolling_conv
    except ImportError:
        return {"status": "unavailable", "reason": "install the trusted Gemmini rolling backend"}
    result = {"status": "checked", "backend_sha256": sha256_file(Path(rolling_conv.__file__))}
    for key in ("rolling", "grouped"):
        try:
            _, text, receipt = rolling_conv.emit(
                dispatch.window(), design, dispatch.mapping, symbol, sha256_text(ir.print_custom(dispatch.function)),
                fused=len(dispatch.call.operands) == 3, group_rows=key == "grouped")
            plan, proof = rolling.check_schedule(dispatch, {"rolling_window": receipt}, text)
        except ValueError as exc:
            return result | {"status": "refused", "stage": key, "reason": str(exc)[:180]}
        (out / f"{key}.mlir").write_text(text)
        result[key] = {"cache_bytes": plan.required_bytes, "rows_per_group": proof.get("output_rows_per_group", 1),
                       "schedule_sha256": proof["actual_ir_sha256"], "physical": receipt["physical"],
                       "source_rows": proof["dynamic_stage_rows"], "conditional_on": proof["conditional_on"]}
    a, b = result["rolling"], result["grouped"]
    result["additional_cache_bytes"] = b["cache_bytes"] - a["cache_bytes"]
    result["transport_fences_removed"] = a["physical"]["fences"]["transport"] - b["physical"]["fences"]["transport"]
    return result


def _checked_dispatch(directory, proof, design):
    def text(name):
        return compiler._read(directory, name)

    source = text("input.interface.mlir")
    lowering = text("dispatch-lowering.json")
    _require(sha256_text(source) == proof["interface_sha256"] and sha256_text(lowering) == proof["lowering_sha256"],
             "the graded interface and lowering")
    contracts = {}
    needed = dispatch_checks.requirements(source, contracts=contracts)
    record = json.loads(text("compile.json"))
    rows = dispatch_checks.verify(needed, text("host.graph.mlir"), record, text("device.mlir"))
    _require(len(rows) == 1 and rows == json.loads(lowering) and rows[0]["schedule"] == "direct_convolution",
             "one direct convolution with verified ABI")
    module = ir.parse(source)
    schedule = program.read(text("input." + program.FILENAME), module).record()
    steps = list(program.dispatch_steps(schedule))
    _require(len(steps) == 1 and "path" not in steps[0] and schedule["sha256"] == proof["program_schedule_sha256"]
             and proof["observed_steps"] == [steps[0]["operation"]], "the unconditional placed schedule")
    dispatch, = outlined.dispatches(module)
    contract = gemmini.window_contract(dispatch, None, design)
    row = rows[0]
    ports = row["inputs"] + row["outputs"]
    tensors = contract["tensors"]
    _require(len(ports) == len(tensors) and all(
        port["element"] == tensor["dtype"] and prod(port["shape"]) == prod(tensor["shape"])
        for port, tensor in zip(ports, tensors, strict=True)), "conformant storage and element sizes")
    return row, dispatch, contract, contracts[row["index"]]


def diagnose(*, case, folder, proof, target, facts, out, expert_catalog, expert_id, admission, limit):
    from merlin.tools.cca.advice import SCHEMA, _expert

    binding = api.load_target(target, facts)
    spec = Path(binding.spec["path"])
    design = load_design(spec)
    _require(design.name == "gemmini" and design.sha256 == binding.spec["sha256"], "a pinned Gemmini design")
    row, dispatch, contract, command_contract = _checked_dispatch(folder / "compile", proof, design)
    buffers = {f"a{i}": (t["name"], prod(t["shape"]) * {"i8": 1, "i32": 4}[t["dtype"]], None)
               for i, t in enumerate(contract["tensors"])}
    elf = folder / "forward.elf"
    timing = folder / "spike-timing.json"
    lift = api.lift(elf=elf, entry=row["symbol"], target=target, facts=facts, buffers=buffers,
                    out=out, max_events=limit, html=False)
    view = analysis.analyze(lift)
    _require(view["path"]["complete"] and not view["path"].get("assumptions")
             and lift["program"]["sha256"] == proof["elf_sha256"], "complete device execution")
    tools = Tools.find()
    outcome, runner = checked_outcome(elf, timing, design.name, spec.parent, tools, role="CCA convolution")
    (symbol, arguments, events), = dispatch_trace.capture(
        outcome, [row], tools, design.name, spec.parent, timeout=90, ordered=True, choice=runner)
    counts = dispatch_commands.verify(design, row, command_contract, arguments, events)
    recorded, = proof["calls"]
    _require(recorded == {"index": row["index"], "symbol": symbol, **counts,
                          **({"occurrence": 0} if "occurrence" in recorded else {})}, "the recorded dispatch effects")
    execution = gemmini._match_call(lift, contract, arguments, events)
    expert, row_ref, digest = api._catalog_expert(expert_catalog, expert_id)
    scope = _expert({"contract": contract, "target": view["target"]}, expert, row_ref, digest)
    if scope["scope"] == "matched_workload":
        scope["reads"] = compare_reads(view["effect_profile"]["host_footprints"],
                                       expert.get("effect_profile", {}).get("host_footprints", {}))
    report = {"schema": SCHEMA, "case": case, "contract": contract, "target": view["target"], "expert": scope,
              "elf": proof["elf_sha256"], "execution_sha256": canonical_sha256(proof),
              "lift_sha256": sha256_file(out / "lifted.json"), "invocation": symbol, "replay": execution,
              "plan": {**counts, "first_compute": view["schedule"]["first_compute"]},
              "traffic": view["effect_profile"]["host_footprints"], "admission": admission}
    if admission:
        proposal = _plans(dispatch, design, symbol, out)
        report["probes"] = [{"id": "spatial.grouped_rolling_window", "benefit": "unmeasured",
                             "scope": "checked source row transport only", **proposal}]
    report["citation"] = canonical_sha256(report)
    (out / "advice.json").write_text(json.dumps(report, indent=2) + "\n")
    phase.write(out, lift, view["schedule"], "advice.json", advice=report)
    return report


def compare_reads(before, after):
    """Only compare fully attributed logical intervals, in separate tensor coordinates."""
    a, b = before.get("read", {}), after.get("read", {})
    if any(x.get("unresolved_requests") != 0 or x.get("unattributed_bytes") != 0 for x in (a, b)):
        return {}
    result = {}
    for name in ("image", "weights", "bias"):
        left, right = (x["by_buffer"].get(name) for x in (a, b))
        if (left and right and left.get("unique_ranges_sha256")
                and left["unique_ranges_sha256"] == right.get("unique_ranges_sha256")
                and left["unique_bytes"] == right["unique_bytes"]):
            result[name] = {"unique_bytes": left["unique_bytes"],
                            "intervals_sha256": left["unique_ranges_sha256"],
                            "delta": {k: right[k] - left[k] for k in ("requests", "footprint_bytes")}}
    return result


def render(report):
    plan = report["plan"]
    lines = [f"CCA citation {report['citation']}",
             f"Convolution {report['elf'][:16]} passed numerical checks and ordered PC, word and operand replay.",
             f"Input, filter and result shapes {[t['shape'] for t in report['contract']['tensors']]}.",
             f"Issued {plan['loads']} loads, {plan['computes']} computes, {plan['stores']} stores, "
             f"{plan['fences']} fences. Reference scope {report['expert']['scope']}."]
    for name, pair in report["expert"].get("reads", {}).items():
        delta = pair["delta"]
        lines.append(f"Reference minus candidate on {name}, {delta['requests']:+d} requests and "
                     f"{delta['footprint_bytes']:+d} requested bytes over the same {pair['unique_bytes']} bytes.")
    for probe in report.get("probes", []):
        if probe["status"] == "checked":
            lines.append(f"Checked proposal spatial.grouped_rolling_window. Grouping "
                         f"{probe['grouped']['rows_per_group']} rows removes {probe['transport_fences_removed']} "
                         f"transport fences relative to ungrouped rolling and costs {probe['additional_cache_bytes']} "
                         "additional ring bytes. Check weight and accumulator placement and all consumer fences.")
        else:
            lines.append(f"Rolling proposal {probe['status']}.")
    lines.append("The transport check does not establish emitted grouping or timing. Verify a new complete call.")
    return "\n".join(lines)
