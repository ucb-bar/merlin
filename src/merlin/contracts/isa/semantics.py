"""Join the operand equations, numerical candidates, controllers and bound storage by ISA form."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256

from ..numerics.identity import contracts
from ..views import Record
from .operands import commands, partial_update, references, results

if TYPE_CHECKING:
    from ..model import Design
    from .command_binding import Layout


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
    by_form = defaultdict(list)
    for name, kernel in design.software.get("indexed", {}).items():
        entry = receipts[name]
        selector = kernel.get("program", {}).get("select")
        by_form[entry["instruction_form"]].append({
            **entry, "mapping": name, "equation_sha256": entry["semantics_sha256"],
            **({"select": selector} if selector else {}),
        })
    return by_instruction, by_form, receipts


def describe(design: Design) -> Record:
    """One entry per form. Indexes refer to the original cases, preserving predicates and operand layout."""
    numerical, indexed, receipts = _numerics(design)
    modes = {row["id"]: row for row in design.isa["instructions"]}
    controllers = {}
    for name, rule in design.isa.get("controllers", {}).items():
        if rule["kind"] == "machine":
            for edge in rule["rules"]:
                controllers[edge["command"]] = {"owner": name, "action": "transition"}
            continue
        controllers[name] = {"owner": name, "action": rule["kind"]}
        for key in ("progress", "rotation", "requires", "ring_slots", "hold_until_fence"):
            if key in rule:
                controllers[name][key] = rule[key]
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
            for detail in ("when", "numerical", "block"):
                if detail in case:
                    equation[detail] = case[detail]
            if "scaler_driver" in case:
                equation["simulator"] = {"driver": case["scaler_driver"], "operation": case["op"]}
            equations.append(equation)
        facts = ("issue_effect", "load_port", "unavailable_drivers", "enables", "emits", "lane_operation", "mask_control", "warp_operation",
                 "vector_operation", "vector_transfer", "lane_transfer", "lane_exchange", "lane_fence", "local_barrier",
                 "register_equation", "isolate_when")
        table[key] = {
            **{key: form[key] for key in facts if key in form},
            "equations": equations,
            "persistent_reads": [ref[1:] for ref in references(cases) if ref[0] == "last"] if cases else None,
            "numerical_candidates": numerical.get(name, []) + indexed[key],
            "availability": form.get("availability", "available"),
            "compiler_use": mode.get("compiler_use", {}).get("policy", "allowed"),
            "scalar": mode.get("scalar"),
            "transition": controllers.get(name),
        }
        if choices := form.get("reductions"):
            variants = []
            for case in choices["cases"]:
                references_by_mapping = {
                    label: receipts[label]["semantics_sha256"]
                    for label, mapping in design.software["mappings"].items()
                    if mapping["reduction"] == case["reduction"]
                }
                contract = {"products": references_by_mapping,
                            "reduction": design.numerics["reductions"][case["reduction"]],
                            "readout": design.numerics.get("readouts", {}).get(case["readout"]),
                            "post": design.numerics.get("elementwise", {}).get(case["post"])}
                variants.append({**case, "products": references_by_mapping, "sha256": canonical_sha256(contract)})
            scope = "product_and_readout" if all(c["readout"] for c in variants) else "product_only"
            table[key]["reduction_modes"] = {"select": choices["select"], "scope": scope, "cases": variants}
        if update := partial_update(form):
            flag, fields = update
            table[key]["partial_update"] = {"flag": flag, "fields": list(fields)}
    return table


def check_loop(command, loop, rule):
    """Check the software expansion against the command-boundary protocol."""
    if rule and (rule["kind"] != "launch" or rule["slots"] != loop.slots
                 or rule["configured_by"] != list(loop.configured_by)
                 or rule["resets"] != dict(loop.resets)
                 or rule.get("rotation") != (loop.rotation.record() if loop.rotation else None)
                 or rule.get("requires") != (loop.requires.text if loop.requires else None)
                 or rule.get("progress") != (loop.progress.text if loop.progress else None)):
        raise ValueError(f"{command}: physical loop and ISA controller disagree")


def _expansion(table, target, loop, emitted):
    """Link conditional issue counts to the same operand equations as a decoded command."""
    stages = {}
    pending = set(emitted)
    for command, expression in loop.unrolls_to:
        layout = target.layouts.get(command)
        forms = [key for key in table if layout and layout.spec == key.partition(".")[0]]
        available = [key for key in forms if table[key]["availability"] == "available"]
        if chosen := pending.intersection(available):
            available = sorted(chosen)
            pending -= chosen
        operations = set()
        if len(available) == 1:
            entry = table[available[0]]
            operations = {o["identity"] for eq in entry["equations"] for o in eq["outputs"] if o["identity"]}
            if issue := entry.get("issue_effect"):
                operations.add(issue["kind"])
            status = "linked" if operations else "missing_equation"
        elif available:
            status = "ambiguous_form"
        else:
            status = "unavailable" if forms else "unmapped"
        stages[command] = {"count": expression.text, "forms": available, "status": status,
                           "operations": sorted(operations)}
    if pending:
        raise ValueError(f"{loop.name}: missing counted child forms {sorted(pending)}")
    return {"when": loop.unrolls_when.text if loop.unrolls_when else None,
            **({"rotation": loop.rotation.record()} if loop.rotation else {}),
            **({"progress": loop.progress.text} if loop.progress else {}),
            **({"product_when": loop.product_when.text} if loop.product_when else {}),
            "product_order": list(loop.product_order), "stages": stages}


def partial_settings(
    table: Record, layouts: dict[str, Layout]
) -> dict[str, dict[str, tuple[str, frozenset[str]]]]:
    """Compile the retained fields once for either physical or declared layouts."""
    by_spec = {layout.spec: name for name, layout in layouts.items() if layout.spec}
    updates: dict[str, dict[str, tuple[str, frozenset[str]]]] = {}
    for key, entry in table.items():
        command = by_spec.get(key.partition(".")[0])
        if command and (update := entry.get("partial_update")):
            prefix = key.partition(".")[2] + "." if len(layouts[command].forms) > 1 else ""
            updates.setdefault(command, {})[prefix + update["flag"]] = (
                prefix, frozenset(prefix + name for name in update["fields"])
            )
    return updates


def bind_storage(table, target):
    """Join only decoded layouts. Unknown effects and unbounded footprints stay explicit."""
    target.partial_updates.update(partial_settings(table, target.layouts))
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
            if loop.unrolls_to:
                entry["expansion"] = _expansion(table, target, loop, entry.get("emits", []))
                if modes := entry.get("reduction_modes"):
                    fields = []
                    for origin, *path in modes["select"]:
                        if origin == "this":
                            fields.append(path[0])
                            continue
                        setting, field = path
                        owners = [name for name, layout in target.layouts.items()
                                  if any(form == setting for form, _ in layout.forms)]
                        if len(owners) != 1:
                            raise ValueError(f"{command}: ambiguous setting {setting}")
                        name, = owners
                        prefix = setting + "." if len(target.layouts[name].forms) > 1 else ""
                        fields.append(f"{name}.{prefix}{field}")
                    target.reductions[command] = {**modes, "fields": fields}
                    entry["expansion"]["reduction_modes"] = target.reductions[command]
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
            **({"missing_storage_facts": list(effect.missing_storage_facts)}
               if effect and effect.missing_storage_facts else {}),
            "loop_equations": list(loop.shape) if loop else [],
        }
