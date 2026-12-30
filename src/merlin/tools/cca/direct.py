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
from merlin.tools.cca import analysis, api, compiler, phase
from merlin.tools.cca.convolution import compare_reads
from . import mixed


def _require(ok, reason):
    if not ok:
        raise ValueError(f"CCA convolution requires {reason}")


def _checked_stream(proof, row, lift, contract):
    """Bind a separately decoded device path to the evaluator's ordered trace."""
    stream, = proof["streams"]
    arguments = stream["arguments"]
    names = [t["name"] for t in contract["tensors"]]
    _require(stream["symbol"] == row["symbol"] and len(arguments) == len(names)
             and all(type(x) is int and x >= 0 for x in arguments), "the recorded dispatch ABI")
    events, _ = mixed._physical(lift, names, arguments)
    digest = canonical_sha256(events)
    _require(digest == stream["ordered_pc_word_operands_sha256"], "the executed PC, word and operand sequence")
    execution = {"abi_addresses": dict(zip(names, arguments, strict=True)), "commands": len(events),
                 "ordered_pc_word_operands_sha256": digest}
    return row["symbol"], arguments, events, execution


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
    stages = record["stages"]
    _require(stages and stages[-1]["level"] == "llvm", "a terminal LLVM device stage")
    device = text(stages[-1]["ir"])
    rows = dispatch_checks.verify(needed, text("host.graph.mlir"), record, ir.parse_stage(device),
                                  device_sha256=sha256_text(device))
    _require(len(rows) == 1 and rows == json.loads(lowering) and rows[0]["schedule"] == "direct_convolution",
             "one direct convolution with verified ABI")
    module = ir.parse(source)
    schedule = program.read(text("input." + program.FILENAME), module).record()
    steps = list(program.dispatch_steps(schedule))
    _require(len(steps) == 1 and "path" not in steps[0] and schedule["sha256"] == proof["program_schedule_sha256"]
             and proof["observed_steps"] == [steps[0]["operation"]], "the unconditional placed schedule")
    dispatch, = outlined.dispatches(module)
    contract = mixed.window_contract(dispatch, None, design)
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
    _require(design.name == binding.design and design.sha256 == binding.spec["sha256"], "a pinned design")
    row, dispatch, contract, command_contract = _checked_dispatch(folder / "compile", proof, design)
    buffers = {f"a{i}": (t["name"], prod(t["shape"]) * {"i8": 1, "i32": 4}[t["dtype"]], None)
               for i, t in enumerate(contract["tensors"])}
    elf = folder / "forward.elf"
    timing = folder / "spike-timing.json"
    lift = api.lift(elf=elf, entry=row["symbol"], target=target, facts=facts, buffers=buffers,
                    out=out, max_events=limit, html=False)
    view = analysis.analyze(lift, schedule_only=True)
    _require(view["path"]["complete"] and not view["path"].get("assumptions")
             and lift["program"]["sha256"] == proof["elf_sha256"], "complete device execution")
    tools = Tools.find()
    outcome, runner = checked_outcome(elf, timing, design.name, spec.parent, tools, role="CCA convolution")
    if "streams" in proof:
        symbol, arguments, events, execution = _checked_stream(proof, row, lift, contract)
    else:
        # Older receipts carry counts only. Recover the missing order by replay.
        (symbol, arguments, events), = dispatch_trace.capture(
            outcome, [row], tools, design.name, spec.parent, timeout=90, ordered=True, choice=runner)
        execution = mixed._match_call(lift, contract, arguments, events)
    counts = dispatch_commands.verify(design, row, command_contract, arguments, events)
    recorded, = proof["calls"]
    _require(recorded == {"index": row["index"], "symbol": symbol, **counts,
                          **({"occurrence": 0} if "occurrence" in recorded else {})}, "the recorded dispatch effects")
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
        proposal = rolling.compare_transport(dispatch, design, out)
        report["probes"] = [{"id": "spatial.grouped_rolling_window", "benefit": "unmeasured",
                             "scope": "checked source row transport only", **proposal}]
    report["citation"] = canonical_sha256(report)
    (out / "advice.json").write_text(json.dumps(report, indent=2) + "\n")
    phase.write(out, lift, view["schedule"], "advice.json", advice=report)
    return report
