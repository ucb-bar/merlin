"""Resolve numerical rules and row equations from a selected group of instruction cases."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..isa.rv32 import InstructionCatalog
from ..programming import RowPrograms
from ..views import Record


@dataclass(frozen=True)
class LaneOps:
    isa: InstructionCatalog
    operations: dict[str, str]
    rules: dict[str, str]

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

    def mappings(self, *rules: str, width: int, rows: int, composites: tuple[str, ...] = ()) -> dict[str, Record]:
        """Only single-instruction equations can supply an opcode or a register handoff."""
        names = (*rules, *composites)
        if len(set(names)) != len(names) or self.rules.keys() & set(composites):
            raise ValueError("duplicate lane mapping")
        if not all(type(n) is int and n > 0 for n in (width, rows)):
            raise ValueError("expected positive lane dimensions")
        mappings: dict[str, Record] = {name: {"semantics": name, "columns": width, "max_rows": rows} for name in names}
        for name in rules:
            mappings[name]["instruction"] = {"id": self.isa[self.rules[name]].name}
        for name in composites:
            mappings[name]["implementation"] = "composite"
        return mappings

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
