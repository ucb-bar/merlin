"""Resolve numerical rules and row equations from a selected group of instruction cases."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..isa import rocc
from ..isa.projections import cases
from ..isa.rv32 import InstructionCatalog
from ..programming import RowPrograms
from ..views import Record


def _selection(when: Iterable) -> dict[str, int]:
    """The value that a case needs in each field of its command. Refuse a condition that no single value expresses."""
    fields: dict[str, int] = {}
    others = []
    for test, holds in when:
        match test:
            case ["this", name] if not holds:
                fields[name] = 0
            case ["==", ["this", name], int(value)] if holds:
                fields[name] = value
            case ["==", ["this", name], int(value)]:
                others.append((name, value))
            case _:
                raise ValueError(f"a field value cannot select a lane operation under {test}")
    if any(fields.get(name, value) == value for name, value in others):
        raise ValueError("a lane operation needs one value in every field that its case tests")
    return fields


@dataclass(frozen=True)
class LaneOps:
    isa: InstructionCatalog | rocc.InstructionCatalog
    operations: dict[str, str]
    rules: dict[str, str]
    bindings: dict[str, Record] = field(default_factory=dict)

    @classmethod
    def ports(cls, isa: rocc.InstructionCatalog, command: str, *, rows: str) -> "LaneOps":
        """The operations that one command computes for different values of its fields. ``rows`` names the field that counts
        rows. A binding has the value of every field that its case tests."""
        instructions = isa.build()
        form, = next(row for row in instructions if row["id"] == command)["payloads"]
        operations: dict[str, str] = {}
        rules: dict[str, str] = {}
        bindings: dict[str, Record] = {}
        for case in cases(instructions, command):
            rule = (case.get("numerical") or {}).get("rule")
            if rule is None:
                continue
            op = case.get("identity") or case["op"]
            if op in operations or rule in rules:
                raise ValueError(f"ambiguous lane operation {op} or rule {rule}")
            operations[op] = rules[rule] = command
            bindings[rule] = {"id": command, "payload": form["name"], "fields": _selection(case["when"]), "rows": rows}
        return cls(isa, operations, rules, bindings)

    @classmethod
    def select(cls, isa: InstructionCatalog, commands: Iterable[str]) -> "LaneOps":
        """Require one unconditional meaning per selected opcode. Never pick a winner on conflict."""
        forms = {form["id"]: form for form in isa.build()}
        operations: dict[str, str] = {}
        rules: dict[str, str] = {}
        for command in commands:
            cases = forms[command]["cases"]
            if len(cases) != 1 or cases[0]["when"]:
                raise ValueError(f"{command} needs a single unconditional lane equation")
            case = cases[0]
            op = case.get("identity") or case["op"]
            rule = (case.get("numerical") or {}).get("rule")
            if not op or op in operations:
                raise ValueError(f"missing or ambiguous lane operation {op}")
            operations[op] = command
            if rule:
                if rule in rules:
                    raise ValueError(f"ambiguous lane rule {rule}")
                rules[rule] = command
        return cls(isa, operations, rules)

    def mappings(self, *rules: str, width: int, rows: int, **anchors: str) -> dict[str, Record]:
        """Expose direct operations by rule name and explicit instruction anchors for composites."""
        if len(set(rules)) != len(rules) or set(rules).intersection(anchors):
            raise ValueError("duplicate lane mapping")
        if not all(type(n) is int and n > 0 for n in (width, rows)):
            raise ValueError("expected positive lane dimensions")
        selected = {name: self.rules[name] for name in rules}
        return {
            name: {"semantics": name, "columns": width, "max_rows": rows,
                   "instruction": self.bindings.get(name) or {"id": self.isa[op].name}}
            for name, op in (selected | anchors).items()
        }

    def references(self, equations: Iterable[Callable[..., None]]) -> dict[str, Record]:
        """Bind the arithmetic vocabulary of numerics.rows to operation identities."""
        rows = RowPrograms(
            self.isa, **{slot: self.operations[op] for slot, op in ROW_OPERATIONS.items() if op in self.operations}
        )
        for equation in equations:
            rows.add_equation(equation)
        return rows.records


# Row equation temporaries can have names such as 'exp' or 'square'.
ROW_OPERATIONS = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "maximum": "maximum",
    "reduce_sum": "row_sum",
    "reduce_max": "row_max",
    "recip": "reciprocal",
    "exponential": "exp",
    "tanh_op": "tanh",
    "square_op": "square",
    "sqrt": "sqrt",
}
