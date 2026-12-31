"""Resolve numerical rules and row equations from a selected group of instruction cases."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..isa import rocc
from ..isa.operands import satisfy
from ..isa.projections import cases
from ..isa.rv32 import InstructionCatalog
from ..programming import RowPrograms
from ..views import Record


def _selection(case: Record) -> dict[str, int]:
    """The value that a case needs in each field of its command."""
    values: dict[tuple[str, ...], dict[str, int]] = {}
    if not satisfy(case, values) or values.keys() - {()}:
        raise ValueError(f"field values cannot select a lane operation under {case['when']}")
    return values.get((), {})


def _index(found: Iterable[tuple[str, Record]]) -> tuple[dict[str, str], dict[str, str]]:
    """The command of each lane operation and of each numerical rule. Never pick a winner on conflict."""
    operations: dict[str, str] = {}
    rules: dict[str, str] = {}
    for command, case in found:
        op, rule = case.get("identity") or case["op"], (case.get("numerical") or {}).get("rule")
        if not op or op in operations or rule in rules:
            raise ValueError(f"missing or ambiguous lane operation {op} or rule {rule}")
        operations[op] = command
        if rule:
            rules[rule] = command
    return operations, rules


@dataclass(frozen=True)
class LaneOps:
    isa: InstructionCatalog | rocc.InstructionCatalog
    operations: dict[str, str]
    rules: dict[str, str]
    bindings: dict[str, Record] = field(default_factory=dict)

    @classmethod
    def ports(cls, isa: rocc.InstructionCatalog, command: str) -> "LaneOps":
        """The operations that one command computes for different values of its fields. A binding has the value of every
        field that its case tests, and the field that counts rows."""
        instructions = isa.build()
        form, = next(row for row in instructions if row["id"] == command)["payloads"]
        found = [case for case in cases(instructions, command) if "rule" in (case.get("numerical") or {})]
        bindings = {case["numerical"]["rule"]: {
            "id": command, "payload": form["name"], "fields": _selection(case), "rows": case["writes"][0]["rows"][1],
        } for case in found}
        return cls(isa, *_index((command, case) for case in found), bindings)

    @classmethod
    def select(cls, isa: InstructionCatalog, commands: Iterable[str]) -> "LaneOps":
        """Require one unconditional meaning per selected opcode."""
        forms = {form["id"]: form for form in isa.build()}
        found = [(command, forms[command]["cases"]) for command in commands]
        if unclear := [command for command, rows in found if len(rows) != 1 or rows[0]["when"]]:
            raise ValueError(f"{', '.join(unclear)} needs a single unconditional lane equation")
        return cls(isa, *_index((command, case) for command, (case,) in found))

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
