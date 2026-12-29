"""Join the operand equations, numerical candidates, controllers and bound storage by ISA form."""

from collections import defaultdict

from merlin.common.digest import canonical_sha256

from ..numerics.identity import contracts
from .operands import commands, references, results


def _numerics(design):
    """A stage is a candidate, never evidence that the entire mapping was executed."""
    by_instruction = defaultdict(list)
    receipts = contracts(design)
    for name, mapping in design.software.get("mappings", {}).items():
        key = mapping["reduction"]
        for stage in mapping["stages"]:
            by_instruction[stage["instruction"]].append({
                **receipts[name], "mapping": name, "stage": stage["role"], "reduction": key,
                "sha256": canonical_sha256(design.numerics["reductions"][key]),
            })
    for name, mapping in design.software.get("elementwise_mappings", {}).items():
        if "instruction" in mapping:
            key = mapping["semantics"]
            rule = design.numerics["elementwise"][key]
            by_instruction[mapping["instruction"]["id"]].append({
                **receipts[name], "mapping": name, "rule": key, "operations": rule["operations"],
                "sha256": canonical_sha256(rule),
            })
    return by_instruction


def describe(design):
    """One entry per form. Indexes refer to the original cases, preserving predicates and operand layout."""
    numerical = _numerics(design)
    indexed = defaultdict(list)
    if design.software.get("indexed"):
        from ..kernels import identity, kernels

        for kernel in kernels(design):
            indexed[kernel.instruction].append({
                "mapping": kernel.name, "equation_sha256": identity(kernel.equation),
                "operation": kernel.equation.op,
                "input_shapes": [list(t.shape) for t in kernel.equation.inputs],
                "output_shape": list(kernel.equation.output.tensor.shape),
                "input_policies": list(kernel.equation.input_policies),
                "numerical_policy": kernel.equation.numerical_policy,
            })
    modes = {row["id"]: row for row in design.isa["instructions"]}
    controllers = {}
    for name, rule in design.isa.get("controllers", {}).items():
        if rule["kind"] == "machine":
            for edge in rule["rules"]:
                controllers[edge["command"]] = {"owner": name, "action": "transition"}
            continue
        controllers[name] = {"owner": name, "action": rule["kind"]}
        for source in rule.get("configured_by", rule.get("issues", ())):
            controllers[source] = {"owner": name, "action": "configure" if rule["kind"] == "launch" else "issue"}
    table = {}
    for key, _, _, form in commands(design.isa):
        name = key.partition(".")[0]
        mode, cases = modes[name], form.get("cases", ())
        equations = []
        for index, case in enumerate(cases):
            outputs = []
            for op, reads, dest in results(case):
                outputs.append({"operation": op, "identity": case.get("identity", op),
                                "reads": [r["memory"] for r in reads if isinstance(r, dict)],
                                "writes": dest["memory"] if dest else None})
            equation = {"case": index, "outputs": outputs}
            for detail in ("numerical", "block"):
                if detail in case:
                    equation[detail] = case[detail]
            if "scaler_driver" in case:
                equation["simulator"] = {"driver": case["scaler_driver"], "operation": case["op"]}
            equations.append(equation)
        table[key] = {
            **{key: form[key] for key in ("issue_effect", "unavailable_drivers", "enables") if key in form},
            "equations": equations,
            "persistent_reads": [ref[1:] for ref in references(cases) if ref[0] == "last"] if cases else None,
            "numerical_candidates": numerical.get(name, []) + indexed[key],
            "availability": form.get("availability", "available"),
            "compiler_use": mode.get("compiler_use", {}).get("policy", "allowed"),
            "scalar": mode.get("scalar"),
            "transition": controllers.get(name),
        }
    return table


def check_loop(command, loop, rule):
    """Check the software expansion against the command-boundary protocol."""
    if rule and (rule["kind"] != "launch" or rule["slots"] != loop.slots
                 or rule["configured_by"] != list(loop.configured_by)
                 or rule["resets"] != dict(loop.resets)):
        raise ValueError(f"{command}: physical loop and ISA controller disagree")


def bind_storage(table, target):
    """Join only decoded layouts. Unknown effects and unbounded footprints stay explicit."""
    by_spec = {layout.spec: name for name, layout in target.layouts.items() if layout.spec}
    for key, entry in table.items():
        command = by_spec.get(key.partition(".")[0])
        if not command:
            continue
        effect = target.effects.get(command)
        loop = target.hardware_loops.get(command)
        if loop:
            rule = target.spec["semantics"]["controllers"].get(key.partition(".")[0])
            check_loop(command, loop, rule)
        footprints = (target.memory_reads.get(command), target.memory_writes.get(command))
        entry["storage"] = {
            "command": command, "role": target.roles.get(command),
            "scope": effect.scope if effect else None,
            "local_reads": len(effect.reads) if effect else None,
            "local_writes": len(effect.writes) if effect else None,
            "host_read_equation": command in target.memory_reads,
            "host_write_equation": command in target.memory_writes,
            "unbounded": [f.unbounded for f in footprints if f and f.unbounded],
            "unmodeled_registers": list(effect.unmodeled_register_files) if effect else [],
            "loop_equations": list(loop.shape) if loop else [],
        }
