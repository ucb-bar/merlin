"""Instructions a design forbids its compilers to emit: ``SOFTWARE["forbidden_instructions"]``.

The software view may name rules, each a set of instruction ids of the design's ISA and the reason
they must not be emitted::

    'forbidden_instructions': {'hardware_loop': {'instructions': ['LOOP_WS', ...],
                                                 'reason': 'why a compiler for this design must not emit them'}}

A forbidden instruction stays in the ISA: it is still decoded, generated as a machine op and
recognized in programs (``merlin cca check``). The rule binds what a compiler emits. Merlin's
schedule derivation, kernel checks, kernel emission and placement refuse it, and the agent
compiler experiments grade it. A design without the key forbids nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

KEY = "forbidden_instructions"
SOURCE = f"software.{KEY}"


class ForbiddenInstruction(ValueError):
    """A compiler input or output uses an instruction its design forbids."""


@dataclass(frozen=True)
class Rule:
    name: str
    instructions: tuple[str, ...]
    reason: str

    @property
    def source(self) -> str:
        return f"{SOURCE}.{self.name}"

    def why(self) -> str:
        """``<source>: <reason>``, the text every refusal carries."""
        return f"{self.source}: {self.reason}"


def validate(software: dict, instructions: Iterable[str]) -> None:
    """Check the rules of a software view against the ISA's instruction ids."""
    if KEY not in software:
        return
    known = set(instructions)
    rules = software[KEY]
    if not isinstance(rules, dict) or not rules:
        raise ValueError(f"{SOURCE}: expected a non-empty dictionary of named rules")
    seen: dict[str, str] = {}
    for name, rule in rules.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"{SOURCE}: rule names are identifiers, not {name!r}")
        if not isinstance(rule, dict) or set(rule) != {"instructions", "reason"}:
            raise ValueError(f"{SOURCE}.{name}: a rule has exactly instructions and reason")
        if not isinstance(rule["reason"], str) or not rule["reason"].strip():
            raise ValueError(f"{SOURCE}.{name}: a rule states its reason")
        ids = rule["instructions"]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{SOURCE}.{name}: a rule names at least one instruction")
        for instruction in ids:
            if instruction not in known:
                raise ValueError(f"{SOURCE}.{name}: {instruction!r} is not an instruction of the ISA")
            if instruction in seen:
                raise ValueError(f"{SOURCE}: {instruction} is in both {seen[instruction]} and {name}")
            seen[instruction] = name


def rules(design) -> tuple[Rule, ...]:
    return tuple(Rule(name, tuple(rule["instructions"]), rule["reason"])
                 for name, rule in design.software.get(KEY, {}).items())


def forbidden(design) -> dict[str, Rule]:
    """Instruction id -> the rule that forbids it; empty for a design without rules."""
    return {instruction: rule for rule in rules(design) for instruction in rule.instructions}


def instruction_uses(design, mapping: str | None = None, exit: str | None = None) -> dict[str, list[str]]:
    """Instruction id -> where the software view names it: mapping stages, readout bindings and waits.

    With ``mapping``, only that mapping's stages and readout bindings (only ``exit``'s, when given):
    what a dispatch of that mapping issues.
    """
    sw = design.software
    ids = {row["id"] for row in design.isa["instructions"]}
    uses: dict[str, list[str]] = {}
    for name, row in (sw.get("mappings") or {}).items():
        if mapping is not None and name != mapping:
            continue
        for index, stage in enumerate(row.get("stages") or ()):
            uses.setdefault(stage["instruction"], []).append(
                f"software.mappings.{name}.stages[{index}] ({stage.get('role', '?')})")
    for name, forms in (sw.get("readout_bindings") or {}).items():
        if mapping is not None and name != mapping:
            continue
        for form, binding in forms.items():
            if exit is not None and form != exit:
                continue
            for key, row in binding.items():
                if isinstance(row, list) and row and row[0] in ids:
                    uses.setdefault(row[0], []).append(f"software.readout_bindings.{name}.{form}.{key}")
    if mapping is None:
        for instruction in (sw.get("programming") or {}).get("wait_instructions") or ():
            uses.setdefault(instruction, []).append("software.programming.wait_instructions")
    return uses


def violations(policy: Mapping[str, Rule], uses: Mapping[str, Iterable[str]] | Iterable[str]) -> list[str]:
    """One sentence per used instruction the policy forbids, naming where it is used and the rule."""
    if not isinstance(uses, Mapping):
        uses = {instruction: () for instruction in uses}
    found = []
    for instruction in sorted(set(uses) & set(policy)):
        where = list(uses[instruction])
        at = f" at {', '.join(where)}" if where else ""
        found.append(f"{instruction}{at} is forbidden by {policy[instruction].why()}")
    return found


def refuse(policy: Mapping[str, Rule], uses: Mapping[str, Iterable[str]] | Iterable[str], what: str) -> None:
    """Raise :class:`ForbiddenInstruction` when ``uses`` names an instruction ``policy`` forbids."""
    found = violations(policy, uses)
    if found:
        raise ForbiddenInstruction(f"{what} uses a forbidden instruction: " + "; ".join(found))


__all__ = ["KEY", "SOURCE", "ForbiddenInstruction", "Rule", "forbidden", "instruction_uses", "refuse", "rules",
           "validate", "violations"]
