"""Resolve numerical rules and row equations from a selected group of instruction cases."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..isa import rocc
from ..isa.projections import cases
from ..isa.rv32 import InstructionCatalog
from ..programming import RowPrograms
from ..views import Record


@dataclass(frozen=True)
class LaneOps:
    isa: InstructionCatalog | rocc.InstructionCatalog
    operations: dict[str, str]
    rules: dict[str, str]
    bindings: dict[str, Record] = field(default_factory=dict)

    @classmethod
    def ports(cls, isa: rocc.InstructionCatalog, command: str, *, selector: str, rows: str) -> "LaneOps":
        """The operations of one command. ``selector`` chooses among them and ``rows`` counts the rows. A binding has the value
        of every field that its case tests."""
        instructions = isa.build()
        form, = next(row for row in instructions if row["id"] == command)["payloads"]
        operations: dict[str, str] = {}
        rules: dict[str, str] = {}
        bindings: dict[str, Record] = {}
        for case in cases(instructions, command):
            rule = (case.get("numerical") or {}).get("rule")
            if rule is None:
                continue
            fields = {test[1][1]: test[2] for test, holds in case["when"] if holds and test[0] == "=="}
            fields |= {test[1]: 0 for test, holds in case["when"] if not holds and test[0] == "this"}
            op = case.get("identity") or case["op"]
            if selector not in fields or not op or rule in rules or op in operations:
                raise ValueError(f"{command}: ambiguous selection of {rule}")
            operations[op] = rules[rule] = command
            bindings[rule] = {"id": command, "payload": form["name"], "fields": fields, "rows": rows}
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
