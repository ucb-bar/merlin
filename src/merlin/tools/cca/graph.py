"""Lexical dispatch coverage and fusion candidates for a placed host/device program."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.schedule import program
from merlin.contracts import load_design
from merlin.oot.grading.input import design_path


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


def graph_coverage(source, compile_dir=None, *, design=None, facts=None, probe_steps=48_000):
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
    from .mixed_graph import coverage
    spec = design_path(design)
    declared = load_design(spec)
    if declared.name != design:
        raise ValueError("graph design differs from the selected provider")
    return coverage(root, text, declared, spec, facts, probe_steps)


def attach_replay(report, directory):
    """Join one evaluator-provided mixed replay, keeping other occurrences unclaimed."""
    import json

    from .mixed_graph import replay

    data = (Path(directory) / "lifted.json").read_bytes()
    lift = json.loads(data)
    return replay(report, lift, data)
