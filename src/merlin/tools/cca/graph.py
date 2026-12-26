"""Lexical dispatch coverage and fusion candidates for a placed host/device program."""

from collections import Counter
from dataclasses import asdict
from math import prod
from pathlib import Path

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.schedule import program
from merlin.contracts import load_design
from merlin.oot.grading.input import design_path
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.rolling import check_schedule, stage_file
from merlin.tools.cca.gemmini import _checked_products, _host_binding, window_contract
from merlin.tools.cca.lifting import lift, load_elf, load_target


def _lifetimes(graph):
    """Compute block-relative SSA lifetimes. Return values survive block exit."""
    end = len(graph["steps"])
    for value in graph["values"]:
        first = value["producer"][0] if value["producer"] is not None else -1
        last = max((index for index, _ in value["consumers"]), default=first)
        value["live_steps_inclusive"] = [first, end if value["return_ports"] else last]
    for step in graph["steps"]:
        for branch in step.get("branches", ()):
            _lifetimes(branch)
        if "loop" in step:
            _lifetimes(step["loop"])


def _connections(graph):
    """Keep lexical inventories independent of backend checks and dynamic trip counts."""
    shared, edges = [], []

    def block(g, path):
        steps = g["steps"]
        for value in g["values"]:
            origin = value["producer"]
            sites = [(i, port) for i, port in value["consumers"] if "callee" in steps[i]]
            base = {"block": path, "value": value["value"], "type": value["type"]}
            if len({i for i, _ in sites}) > 1:
                shared.append(
                    {
                        **base,
                        "device_consumers": sites,
                        "intervening_host_steps": [
                            j
                            for j in range(min(i for i, _ in sites) + 1, max(i for i, _ in sites))
                            if "callee" not in steps[j]
                        ],
                    }
                )
            if origin and "callee" in steps[origin[0]]:
                for i, port in sites:
                    edges.append(
                        {
                            **base,
                            "from": origin,
                            "to": [i, port],
                            "same_unit": steps[i]["unit"] == steps[origin[0]]["unit"],
                            "completion": steps[origin[0]]["completion"],
                            "returned": bool(value["return_ports"]),
                        }
                    )
        for i, step in enumerate(steps):
            for b, branch in enumerate(step.get("branches", ())):
                block(branch, [*path, i, b])
            if "loop" in step:
                block(step["loop"], [*path, i, "loop"])

    block(graph, [])
    return {
        "shared_inputs": shared,
        "device_edges": edges,
        "units": dict(Counter(s["unit"] for s in program.dispatch_steps(graph))),
    }


def _inventory(schedule, graph, module):
    _lifetimes(graph)
    groups = program.group_candidates(schedule)
    groups["groups"] = [asdict(group) for group in groups["groups"]]
    host_ops = Counter(
        ir.op_name(op)
        for op in ir.entry_function(module).walk()
        if ir.op_name(op) not in ("func.func", "func.call", "func.return", "scf.yield")
    )
    return {
        "schema": "merlin.cca_graph_coverage.v1",
        "scope": "lexical_program",
        "graph": graph,
        "connections": _connections(graph),
        "host_ir_operations": dict(host_ops),
        "group_candidates_requiring_backend_admission": groups,
        "executed_calls": None,
    }


def _probe(device, target, symbol, workload, budget):
    """Follow the real entry, including any jumps into a shared body. Use synthetic ABI bases."""
    buffers = {
        f"a{i}": (t["name"], prod(t["shape"]) * (4 if t["dtype"] == "i32" else 1), None)
        for i, t in enumerate(workload["tensors"])
    }
    observed = lift(device, target, entry=symbol, buffers=buffers, budget=budget, max_events=128)
    sites = observed["sites"]
    counts = Counter()
    for site in sites:
        counts[site["name"]] += site["count"]
    return {
        "scope": "RV64 interpretation with synthetic ABI addresses",
        "budget": budget,
        "status": observed["status"],
        "commands": dict(counts),
        "unknown_operands": sum(op["unknown"] for s in sites for op in s["operands"].values()),
        "findings": observed["findings"],
        "sites": [{k: s[k] for k in ("pc", "word", "name", "count")} for s in sites],
    }


def graph_coverage(source, compile_dir=None, *, facts=None, probe_steps=48_000):
    """Verify the entire mixed lowering, including target-specific schedules when available."""
    text = Path(source).read_bytes().decode("utf-8")
    if facts is not None and (compile_dir is None or probe_steps <= 0):
        raise ValueError("device probes require a compiled mixed program and a positive step budget")
    if compile_dir is None:
        module = ir.parse(text)
        schedule = program.build(module)
        graph = schedule.record()
        calls = [
            {"symbol": step["callee"], "unit": step["unit"], "coverage": "placed_only"}
            for step in program.dispatch_steps(graph)
        ]
        return _inventory(schedule, graph, module) | {
            "input_sha256": sha256_text(text),
            "calls": calls,
            "coverage": {"placed_only": len(calls)},
            "uncovered_symbols": [c["symbol"] for c in calls],
        }
    root = Path(compile_dir).resolve(strict=True)
    design = load_design(design_path("gemmini"))
    recipe, record, bindings, host, proof = _host_binding(root, text, design)
    probe = {}
    if facts is not None:
        target = load_target(design_path("gemmini").parent / "cca.json", Path(facts))
        obj = "all-dispatches.o" if "command_pipeline" in record else "dispatches.o"
        device = load_elf(stage_file(root, obj))
        if device.sha256 != proof["device_object_sha256"] or target.spec["sha256"] != design.sha256:
            raise ValueError("probe object or target differs from the verified program")
        probe = {"probe_target": target.effect_identity}
    if "command_pipeline" in record:
        _, directory, before, passes, _, _, checked, placed = _checked_products(
            root, record, design, text, host, bindings
        )
        for step in passes:
            after = stage_file(directory, step["ir"]).read_text()
            if (step["before_sha256"], step["after_sha256"]) != (sha256_text(before), sha256_text(after)):
                raise ValueError("command pipeline stage digest mismatch")
            before = after
    else:
        placed, checked = PlacedProgram(text, design), {}
    graph = placed.schedule.record()
    if graph["sha256"] != proof["program_schedule_sha256"]:
        raise ValueError("inconsistent program schedule identity")
    census = outlined.verify(placed.module, [design])
    if record["census"] != census:
        raise ValueError("dispatch census differs from the placed graph")
    calls = []
    for dispatch, contract, step, row in zip(
        placed.dispatches, placed.contracts(), program.dispatch_steps(graph), record["dispatches"], strict=True
    ):
        if contract["function"] != step["callee"] or list(contract["sites"]) != row["sites"]:
            raise ValueError("physical dispatch order or source sites disagree")
        symbol, route = row["symbol"], row["path"]
        coverage, evidence = "host_binding_only", {}
        if symbol in checked:
            coverage, evidence = "matrix_schedule", checked[symbol]
        elif route == "matmul_commands":
            raise ValueError("matrix dispatch lacks a schedule")
        elif route in ("rolling", "rolling_grouped"):
            workload = window_contract(dispatch, row, design)
            schedule = stage_file(root, row["rolling_window"]["artifact"]).read_text()
            _, evidence = check_schedule(dispatch, row, schedule)
            evidence = {**evidence, "workload": workload}
            if (route == "rolling_grouped") != ("output_rows_per_group" in evidence):
                raise ValueError("rolling route conflicts with the verified grouping")
            coverage = "rolling_schedule"
        elif route in ("direct", "direct_overlap"):
            if (route == "direct_overlap") != (record["convolution"] == "direct_overlap"):
                raise ValueError("convolution issue policy differs from the mixed route")
            workload = window_contract(dispatch, row, design)
            coverage = "direct_contract"
            evidence = {"workload": workload, "shape_mkn": row["shape_mkn"]}
            if "pointwise_dense_view" in row:
                evidence["pointwise_dense_view"] = row["pointwise_dense_view"]
            if facts is not None:
                evidence["probe"] = _probe(device, target, symbol, workload, probe_steps)
        elif dispatch.schedule == "direct_convolution":
            raise ValueError("unrecognized convolution route")
        step["dispatch_index"] = contract["index"]
        calls.append(
            {
                "contract": contract,
                "symbol": symbol,
                "declared_route": route,
                "coverage": coverage,
                "evidence": evidence,
            }
        )
    return _inventory(placed.schedule, graph, placed.module) | {
        **probe,
        "compile_record_sha256": sha256_text(recipe),
        "input_sha256": record["input_sha256"],
        "design_sha256": design.sha256,
        "artifact_sha256": record["artifact_sha256"],
        "proof": proof,
        "graph": graph,
        "calls": calls,
        "census": census,
        "coverage": dict(Counter(c["coverage"] for c in calls)),
        "uncovered_symbols": [
            c["symbol"] for c in calls if c["coverage"] in ("host_binding_only", "direct_contract")
        ],
    }


def attach_replay(report, directory):
    """Join one evaluator-provided mixed replay, keeping other occurrences unclaimed."""
    import json

    from merlin.common.digest import canonical_sha256, sha256_bytes
    from merlin.tools.cca.gemmini import _physical

    data = (Path(directory) / "lifted.json").read_bytes()
    lift = json.loads(data)
    c = lift.get("compiler", {})
    replay = c.get("replay", {})
    if (
        not replay.get("matched_calls")
        or c.get("compile_record_sha256") != report.get("compile_record_sha256")
        or c.get("program_schedule_sha256") != report["graph"]["sha256"]
        or c.get("placed_sha256") != report["input_sha256"]
        or replay.get("design_sha256") != report.get("design_sha256")
        or replay.get("elf_sha256") != c.get("binary_sha256")
        or replay.get("elf_sha256") != lift["program"]["sha256"]
    ):
        raise ValueError("replay does not belong to this mixed program and binary")
    (call,) = [r for r in report["calls"] if r["symbol"] == c["routine"]]
    if call["contract"]["index"] != c["dispatch"]["index"] or call["declared_route"] != c["route"]:
        raise ValueError("dispatch does not match replay")
    names = [t["name"] for t in c["contract"]["tensors"]]
    matches = replay["matched_calls"]
    for row in matches:
        stream, _ = _physical(lift, names, [row["abi_addresses"][k] for k in names])
        if canonical_sha256(stream) != row["ordered_pc_word_operands_sha256"] or len(stream) != row["commands"]:
            raise ValueError("physical commands do not match saved invocation")
    if c["route"] == "matmul_commands":
        invocations = [r for r in replay["invocations"] if r["symbol"] == c["routine"]]
        if replay["exact_match"] is not True or [sum(r["commands"].values()) for r in invocations] != [
            row["commands"] for row in matches
        ]:
            raise ValueError("incomplete matrix replay")
    elif len(matches) != 1 or replay["schedule_sha256"] != c["schedule_sha256"]:
        raise ValueError("incomplete rolling replay")
    call["observed_invocations"] = len(matches)
    report["selected_replay"] = {
        "scope": "selected device symbol in retained replay",
        "lift_sha256": sha256_bytes(data),
        "elf_sha256": replay["elf_sha256"],
        "symbol": c["routine"],
        "timing_sha256": replay["timing_sha256"],
        "reference_inputs_sha256": replay.get("reference_inputs_sha256"),
        "invocations": len(matches),
        "commands": sum(row["commands"] for row in matches),
    }
