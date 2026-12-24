#!/usr/bin/env python3
"""Print what the stored cases prove about each operation, as the table in README.md.

coverage_table.py
"""

import json
from pathlib import Path

from reduce_forms import input_types, result_types

HERE = Path(__file__).resolve().parent
ORDINARY = {"canonical", "rectangular", "broadcast_pair"}


def load(name):
    return [json.loads(line) for line in (HERE / name).read_text().splitlines()]


def converts(case, exact):
    """Whether a generated case has another result type than its operands, or one that no exact case has."""
    results = set(result_types(case["expected"]))
    operands = {name.replace("i", "int", 1) for name in input_types(case["program"])}
    return not results <= exact or bool(operands) and operands != results


def coverage(spec, forms):
    """``{operation: (exact dtypes, whether each of them has a shape past the hardware bounds, form types)}``."""
    proven = {}
    for operation in sorted({case["overload"] for case in spec + forms}):
        shapes = {}
        for case in spec:
            if case["overload"] == operation:
                _name, dtype, shape = case["name"].split("/")[:3]
                shapes.setdefault(dtype, set()).add(shape)
        past = bool(shapes) and all(any("past_" in s or "_pass" in s for s in found) for found in shapes.values())
        other = [case for case in spec if converts(case, set(shapes))]
        kinds = {
            f"{'+'.join(sorted(input_types(case['program']))) or 'none'} to {'+'.join(result_types(case['expected']))}"
            for case in forms + other
            if case["overload"] == operation
        }
        name = operation.removeprefix("aten.").removesuffix(".default")
        proven[name] = tuple(sorted(shapes)), past, tuple(sorted(kinds))
    return proven


def table(spec, forms):
    grouped = {}
    for operation, facts in coverage(spec, forms).items():
        grouped.setdefault(facts, []).append(operation)
    lines = ["| Operations | Exact integers | Shape past the array | Other forms |", "|---|---|---|---|"]
    for (dtypes, past, kinds), operations in sorted(grouped.items(), key=lambda item: -len(item[1])):
        names = ", ".join(f"`{operation}`" for operation in operations)
        cells = [names, ", ".join(dtypes) or "no", "yes" if past else "no", ", ".join(kinds) or "none"]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(load("spec-cases.jsonl"), load("form-cases.jsonl")))
