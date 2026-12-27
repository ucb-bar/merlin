"""Instructions a design forbids its compilers to emit: ``compiler_use`` on the ISA's instruction rows.

An instruction row of ``isa.py`` may say whether compilers for the design may emit it, and why::

    {"id": 'RUN_LOOP', ..., "compiler_use": {'policy': 'forbidden',
                                            'reason': 'why a compiler for this design must not emit it'}}

The policy is ``forbidden`` or ``allowed``. A row without ``compiler_use`` is allowed, so a design
that marks nothing forbids nothing; ``allowed`` records a decision where a design differs from a
related one (one design's compilers may emit hardware loops that another design forbids).

The boolean hw_ctrl marks an instruction that configures or launches a hardware sequencer.
A study can exclude the entire class, including setup commands, independently of the mnemonic.
The broker and graders receive this additional constraint in MERLIN_EXCLUDE_HW_CTRL.

A forbidden instruction stays in the ISA: it is still decoded, generated as a machine op and
recognized in programs (``merlin cca check``). The policy binds what a compiler emits. Merlin's
schedule derivation, kernel checks, kernel emission and placement refuse it, and the agent
compiler experiments grade it. A refusal cites the ISA field that triggered it.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

KEY = "compiler_use"
EXCLUDE_HW_CTRL = "MERLIN_EXCLUDE_HW_CTRL"
POLICIES = ("allowed", "forbidden")


def allow(reason: str) -> dict:
    """Explicitly permit a family, subject to the study and instruction constraints."""
    if not reason.strip():
        raise ValueError("allowed hardware control needs a reason")
    return dict(policy="allowed", reason=reason)


def forbid(reason: str) -> dict:
    """Retain the instruction for decoding while prohibiting compiler emission."""
    if not reason.strip():
        raise ValueError("forbidden hardware control needs a reason")
    return dict(policy="forbidden", reason=reason)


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


def validate(instructions: Iterable[dict]) -> None:
    """Check the ``compiler_use`` of every instruction row that declares one."""
    for row in instructions:
        if type(row.get("hw_ctrl", False)) is not bool:
            raise ValueError(f"isa.{row['id']}.hw_ctrl must be a boolean")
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


def rules(design) -> tuple[Rule, ...]:
    """The forbidden instructions of ``design``'s ISA, in decode priority."""
    return tuple(restrictions(design, exclude_hw_ctrl=os.environ.get(EXCLUDE_HW_CTRL) == "1"))


def restrictions(design, *, exclude_hw_ctrl: bool) -> Iterable[Rule]:
    """A study may tighten the ISA policy. It can never restore a prohibited opcode."""
    for row in design.isa["instructions"]:
        if row.get(KEY, {}).get("policy") == "forbidden":
            yield Rule(row["id"], row[KEY]["reason"])
        elif exclude_hw_ctrl and row.get("hw_ctrl"):
            yield Rule(row["id"], "experiment excludes hardware-controlled instructions", "hw_ctrl")


def forbidden(design) -> dict[str, Rule]:
    """Instruction id -> the rule that forbids it; empty for a design that forbids nothing."""
    return {rule.instruction: rule for rule in rules(design)}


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


__all__ = ["KEY", "POLICIES", "ForbiddenInstruction", "Rule", "forbidden", "instruction_uses", "refuse", "rules",
           "validate", "violations"]
