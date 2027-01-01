"""Inspect state dependencies from validated operands, sequencers and transfer equations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..views import Record
from .effect_memory import Footprint
from .operands import references, results

if TYPE_CHECKING:
    from ..model import Design
    from .command_binding import HardwareLoop


@dataclass(frozen=True)
class State:
    """A use of a setting, optionally qualified by bank and field."""

    writer: str
    field: str
    consumer: str


def _symbols(value: HardwareLoop | Footprint) -> set[str]:
    if isinstance(value, Footprint):
        return value.names
    expressions = [expr for _, expr in (*value.values, *value.unrolls_to, *value.overwrites)]
    guards = value.progress, value.requires, value.unrolls_when, value.product_when
    expressions.extend(x for x in guards if x is not None)
    return {name for expr in expressions for name in expr.names}


def _operands(instructions: list[Record]) -> Iterator[State]:
    writers: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for op in instructions:
        forms = op.get("payloads") or [op]
        for form in forms:
            if any(case.get("op") == "config" for case in form.get("cases", ())):
                name = form.get("name", op["id"])
                prefix = name + "." if len(forms) > 1 else ""
                writers[name].add((op["id"], prefix, form.get("bank") or ""))
    for op in instructions:
        for form in op.get("payloads") or [op]:
            if form.get("availability") in ("disabled", "reserved"):
                continue
            for ref in references(form.get("cases", [])):
                if ref[0] != "last":
                    continue
                _, name, *path = ref
                candidates = writers[name]
                if len(candidates) > 1:
                    raise ValueError(f"ambiguous persistent state writer for {name}")
                writer, prefix, bank = next(iter(candidates), (name, "", ""))
                if len(path) == 2 and type(path[0]) is int:
                    path[0] = f"{bank}{path[0]}"
                yield State(writer, prefix + ".".join(map(str, path)), op["id"])


def _instruction_effects(instructions: list[Record], programming: Record, roles: dict[str, str],
                         effects: dict[str, Record]) -> None:
    """Show instruction-level effects without granting the scheduler an inferred footprint."""
    from .vector_memory import TransferBinding

    for route in programming.get("packet_pipeline", {}).get("routes", ()):
        name = route["instruction"]
        roles.setdefault(name, "packet")
        effects.setdefault(name, {}).setdefault("routes", []).append(route)

    for op in instructions:
        name = op["id"]
        effect = effects.setdefault(name, {})
        for key in ("lane_operation", "lane_exchange", "lane_transfer", "mask_control", "warp_operation", "local_barrier",
                    "lane_fence", "vector_operation", "vector_transfer", "scalar"):
            if key in op:
                roles.setdefault(name, key)
                effect[key] = op[key]
        if "vector_transfer" in op:
            effect["direction"] = "store" if TransferBinding.read(op).store else "load"
        forms = op.get("payloads") or [op]
        if len(forms) == 1 and "isolate_when" in forms[0]:
            effect["isolate_when"] = forms[0]["isolate_when"]
        restricted = {
            form.get("name", name): form["availability"] for form in forms
            if form.get("availability", "available") != "available"
        }
        if restricted:
            effect["availability"] = restricted
        roles.setdefault(name, "unavailable" if len(restricted) == len(forms) else "unresolved")
        effect.setdefault("local", "unresolved")
        effect.setdefault("read_footprint", False)
        effect.setdefault("write_footprint", False)


def describe_architecture(design: Design, binding: Record, aliases: dict[str, str]) -> Record:
    """Each edge is a possible state read. Guards and resets still govern any individual execution."""
    from .command_binding import checked_binding

    doc, layouts, loops, reads, writes = checked_binding(design, binding, aliases)
    names = {command: layout.spec for command, layout in layouts.items() if layout.spec}
    instructions = design.isa["instructions"]
    states = set(_operands(instructions))
    banks = {}
    for path, selector in doc.get("config_banks", {}).items():
        command, dot, field = path.partition(".")
        banks[names[command] + dot + field] = selector
    # Keep each output paired with its own operands, including multi-output conversions.
    paths: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for op in instructions:
        for form in op.get("payloads") or [op]:
            if form.get("availability") in ("disabled", "reserved"):
                continue
            for case in form.get("cases", ()):
                for kind, inputs, output in results(case):
                    if output is None:
                        continue
                    for source in inputs:
                        if isinstance(source, dict) and "memory" in source:
                            paths[
                                (source["memory"], output["memory"], kind or case.get("identity") or "unknown")
                            ].add(op["id"])
    for view in (loops, reads, writes):
        for command, terms in view.items():
            for symbol in _symbols(terms):
                prefix, dot, field = symbol.partition(".")
                if dot and prefix in layouts and prefix != command:
                    states.add(State(names[prefix], field, names[command]))
    consumers: dict[str, set[str]] = defaultdict(set)
    for state in states:
        consumers[f"{state.writer}.{state.field}"].add(state.consumer)
    software = design.software
    programming = software.get("programming", {})
    roles = {names[name]: role for role, group in doc["roles"].items() for name in group}
    from ..kernels import kernels

    indexed: dict[str, Record] = {}
    for kernel in kernels(design):
        key = kernel.instruction
        roles.setdefault(key, "indexed")
        for src in kernel.inputs:
            paths[src, kernel.output, kernel.equation.op].add(key)
        effect = indexed.setdefault(key, {"local": "indexed_ports", "read_footprint": False, "write_footprint": False})
        if kernel.program and kernel.program.select:
            effect = effect.setdefault("variants", {}).setdefault(kernel.name, {})
        if kernel.writeback:
            for src in kernel.inputs:
                paths[src, kernel.writeback.readout, kernel.equation.op].add(key)
            effect["writeback"] = kernel.record()["writeback"]
            if kernel.program:
                effect["program"] = kernel.program.record()
    effects = indexed | {
        names[name]: {
            "local": _scope(doc, name),
            "read_footprint": name in reads,
            "write_footprint": name in writes,
        }
        for group in doc["roles"].values()
        for name in group
    }
    _instruction_effects(instructions, programming, roles, effects)
    limits = []
    if any("mask_control" in op or "vector_operation" in op for op in instructions):
        limits.append(
            "Active lanes and synchronization rules describe observed instructions. "
            "Issue timing and physical memory visibility require separate evidence."
        )
    if doc.get("register_storage"):
        limits.append(
            "The row allocator does not allocate register groups or verify scalar, vector and DMA timing."
        )
    if software.get("storage_resources"):
        limits.append("The minimum matrix tile check excludes managed storage windows and arbitration.")
    if loops:
        limits.append(
            "Hardware expansion describes command counts and transfers. It does not establish physical overlap."
        )
    if not software.get("dataflow", {}).get("parallel"):
        limits.append("No independent engine issue groups are declared.")
    return {
        "commands": roles,
        "execution_families": software.get("dataflow", {}).get("families", {}),
        "paths": [
            {"source": src, "destination": dst, "operation": kind, "instructions": sorted(ops)}
            for (src, dst, kind), ops in sorted(paths.items())
        ],
        "state_consumers": {key: sorted(consumers[key]) for key in sorted(consumers)},
        **{k: programming[k] for k in (
            "issue_order", "issue_selectors", "store_updates", "hazard_policy", "wait_instructions",
            "retirement", "completion", "row_writers",
        ) if k in programming},
        "banks": banks,
        "controllers": {
            name: {
                "slots": loop.slots,
                "setup": list(loop.configured_by),
                "order": list(loop.product_order),
                "resets": dict(loop.resets),
                **{key: expr.text for key, expr in (
                    ("progress", loop.progress), ("requires", loop.requires),
                    ("unrolls_when", loop.unrolls_when), ("product_when", loop.product_when),
                ) if expr is not None},
                "invalidates_when": {key: expr.text for key, expr in loop.overwrites},
            }
            for name, loop in loops.items()
        },
        "effects": effects,
        "analysis_limits": limits,
    }


def _scope(doc: Record, name: str) -> str:
    effects = doc.get("command_effects", {})
    if name not in effects:
        return "unresolved"
    if not effects[name]:
        return "no_local_access"
    return str(effects[name].get("scope", "declared"))
