"""Compiler admission under a study's hardware-control policy.

The ISA describes which commands belong to a sequencer. The experiment selects
compiler.hardware_control. Its broker and grading tiers receive MERLIN_EXCLUDE_HW_CTRL.
Decoding and hardware effects are independent of this choice.

Older serialized designs can carry per-instruction compiler_use rules. Keep
enforcing their explicit prohibitions, even in studies that permit hardware
control. Reserved and disabled forms always retain their availability limits.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..views import Record

if TYPE_CHECKING:
    from ..model import Design

KEY = "compiler_use"
EXCLUDE_HW_CTRL = "MERLIN_EXCLUDE_HW_CTRL"
POLICIES = ("allowed", "forbidden")


def allow(reason: str) -> Record:
    """Explicitly permit a family, subject to the study and instruction constraints."""
    if not reason.strip():
        raise ValueError("allowed hardware control needs a reason")
    return {"policy": "allowed", "reason": reason}


def forbid(reason: str) -> Record:
    """Retain the instruction for decoding while prohibiting compiler emission."""
    if not reason.strip():
        raise ValueError("forbidden hardware control needs a reason")
    return {"policy": "forbidden", "reason": reason}


class ForbiddenInstruction(ValueError):
    """A compiler input or output uses an instruction its design forbids."""


@dataclass(frozen=True)
class Rule:
    """The field and reason that prevent one instruction from being emitted."""

    instruction: str
    reason: str
    field: str = KEY

    @property
    def source(self) -> str:
        return f"isa.{self.instruction}.{self.field}"

    def why(self) -> str:
        """``<source>: <reason>``, the text every refusal carries."""
        return f"{self.source}: {self.reason}"


def validate(instructions: Iterable[Record]) -> None:
    """Check the ``compiler_use`` of every instruction row that declares one."""
    for row in instructions:
        if type(row.get("hw_ctrl", False)) is not bool:
            raise ValueError(f"isa.{row['id']}.hw_ctrl must be a boolean")
        for form in row.get("payloads") or [row]:
            if form.get("availability", "available") not in ("available", "disabled", "reserved"):
                raise ValueError(f"{row['id']}: unknown availability")
        if KEY not in row:
            continue
        where = f"isa.{row['id']}.{KEY}"
        use = row[KEY]
        if not isinstance(use, dict) or set(use) != {"policy", "reason"}:
            raise ValueError(f"{where}: expected exactly policy and reason")
        if use["policy"] not in POLICIES:
            raise ValueError(f"{where}: the policy is one of {', '.join(POLICIES)}, not {use['policy']!r}")
        if not isinstance(use["reason"], str) or not use["reason"].strip():
            raise ValueError(f"{where}: states its reason")


def rules(design: Design) -> tuple[Rule, ...]:
    """The forbidden instructions of ``design``'s ISA, in decode priority."""
    return tuple(restrictions(design, exclude_hw_ctrl=os.environ.get(EXCLUDE_HW_CTRL) == "1"))


def restrictions(design: Design, *, exclude_hw_ctrl: bool) -> Iterable[Rule]:
    """A study may tighten the ISA policy. It can never restore a prohibited opcode."""
    for row in design.isa["instructions"]:
        if row.get(KEY, {}).get("policy") == "forbidden":
            yield Rule(row["id"], row[KEY]["reason"])
        elif exclude_hw_ctrl and row.get("hw_ctrl"):
            yield Rule(row["id"], "experiment excludes hardware-controlled instructions", "hw_ctrl")


def forbidden(design: Design) -> dict[str, Rule]:
    """Instruction id -> the rule that forbids it; empty for a design that forbids nothing."""
    return {rule.instruction: rule for rule in rules(design)}


def instruction_uses(design: Design, mapping: str | None = None, exit: str | None = None) -> dict[str, list[str]]:
    """Instruction id -> where the software view names it: mapping stages, readout bindings and waits.

    With ``mapping``, only that mapping's stages and readout bindings (only ``exit``'s, when given):
    what a dispatch of that mapping issues.
    """
    sw = design.software
    ids = {row["id"] for row in design.isa["instructions"]}
    uses: dict[str, list[str]] = {}
    for name, row in sw.get("indexed", {}).items():
        if mapping is None or name == mapping:
            uses.setdefault(row["instruction"].partition(".")[0], []).append(f"software.indexed.{name}")
    for table in ("mappings", "region_mappings"):
        for name, row in (sw.get(table) or {}).items():
            if mapping is not None and name != mapping:
                continue
            for index, stage in enumerate(row.get("stages") or ()):
                uses.setdefault(stage["instruction"], []).append(
                    f"software.{table}.{name}.stages[{index}] ({stage.get('role', '?')})")
    for name, row in (sw.get("elementwise_mappings") or {}).items():
        if "instruction" in row and (mapping is None or name == mapping):
            uses.setdefault(row["instruction"]["id"], []).append(f"software.elementwise_mappings.{name}")
    for name, row in sw.get("move_mappings", {}).items():
        if mapping is None or name == mapping:
            for instruction in row["instructions"]:
                uses.setdefault(instruction, []).append(f"software.move_mappings.{name}")
    for name, program in sw.get("row_programs", {}).items():
        if mapping is None or name == mapping:
            for index, stage in enumerate(program["stages"]):
                uses.setdefault(stage[1], []).append(f"software.row_programs.{name}.stages[{index}]")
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


def form_restrictions(design: Design, *, exclude_hw_ctrl: bool | None = None) -> Iterable[tuple[str, Rule]]:
    """Compiler admission at payload granularity. The decoder still recognizes unavailable forms."""
    if exclude_hw_ctrl is None:
        exclude_hw_ctrl = os.environ.get(EXCLUDE_HW_CTRL) == "1"
    rules = {r.instruction: r for r in restrictions(design, exclude_hw_ctrl=exclude_hw_ctrl)}
    for mode in design.isa["instructions"]:
        name = mode["id"]
        for form in mode.get("payloads") or [mode]:
            key = name if form is mode else f"{name}.{form['name']}"
            status = form.get("availability")
            if status in {"disabled", "reserved"}:
                yield key, Rule(key, form.get("requirement") or status, "availability")
            elif name in rules:
                yield key, rules[name]


def require_form(per_form: Mapping[str, Rule], key: str) -> None:
    if key in per_form:
        raise ForbiddenInstruction(per_form[key].why())


__all__ = [
    "KEY",
    "POLICIES",
    "ForbiddenInstruction",
    "Rule",
    "control_summary",
    "forbidden",
    "form_restrictions",
    "instruction_uses",
    "refuse",
    "require_form",
    "rules",
    "validate",
    "violations",
]


def control_summary(design: Design) -> Record:
    """Show command-boundary behavior and the effective emission policy separately."""
    instructions = design.isa["instructions"]
    blocked = forbidden(design)
    tagged = [row["id"] for row in instructions if row.get("hw_ctrl")]
    policies: dict[tuple[str, str], list[str]] = {}
    effects = {}
    ports = {}
    unavailable = {}
    for row in instructions:
        if use := row.get(KEY):
            policies.setdefault((use["policy"], use["reason"]), []).append(row["id"])
        forms = row.get("payloads") or [row]
        for form in forms:
            key = row["id"] if len(forms) == 1 else f"{row['id']}.{form['name']}"
            if port := form.get("load_port"):
                ports[key] = port
            if effect := form.get("issue_effect"):
                effects[key] = effect
            if form.get("availability") in ("disabled", "reserved") or form.get("unavailable_drivers"):
                unavailable[key] = {k: form[k] for k in ("availability", "unavailable_drivers") if k in form}
    return {
        "controllers": design.isa.get("controllers", {}),
        "issue_effects": effects,
        "load_ports": ports,
        "hw_ctrl": tagged,
        "compiler_use": [{"policy": policy, "reason": reason, "commands": keys}
                         for (policy, reason), keys in policies.items()],
        "study_excludes_hw_ctrl": os.environ.get(EXCLUDE_HW_CTRL) == "1",
        "excluded_by_policy": {key: rule.field for key, rule in blocked.items()},
        "availability_limits": unavailable,
    }
