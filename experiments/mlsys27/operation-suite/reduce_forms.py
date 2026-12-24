#!/usr/bin/env python3
"""Drop the form cases that the generated cases already cover.

    reduce_forms.py --forms form-cases.jsonl --spec-cases spec-cases.jsonl --out form-cases.jsonl

An operation the generator does not reach keeps all its forms. Any other operation keeps the forms whose element types
none of its generated cases has: a widening from int8 to int32, for example, which no exact PyTorch integer call
contains. Of those, the smallest stays for each combination of types and ranks, and one of equal programs that several
operations share. A second run changes nothing.
"""

import argparse
import json
import re
from pathlib import Path

from capture_cases import canonical


def result_types(expected):
    if isinstance(expected, list):
        return {name for item in expected for name in result_types(item)}
    if not isinstance(expected, dict):
        return {type(expected).__name__}
    return result_types(expected["items"]) if expected["kind"] == "tuple" else {expected["dtype"]}


def input_tensors(program):
    """The ``(rank, element type)`` of each program input, in either of the two program dialects of the suite."""
    declared = re.findall(r"merlin_iface\.tensor .*: (tensor<.*>)", program)
    if "merlin_iface.version" not in program:
        declared = re.search(r"(?:function_type = |func\.func @\w+)\((.*?)\) ->", program).groups()
    found = re.findall(r"tensor<((?:\d+x)*)(\w+)>", " ".join(declared))
    return [(extents.count("x"), element) for extents, element in found]


def input_types(program):
    return {element for _rank, element in input_tensors(program)}


def elements(value):
    return sum(map(elements, value)) if isinstance(value, list) else 1


def reduce_forms(forms, spec_cases):
    covered = {}
    for case in spec_cases:
        covered.setdefault(case["overload"], []).append((input_types(case["program"]), result_types(case["expected"])))
    kept, seen = [], set()
    inputs = [case["inputs"].values() if isinstance(case["inputs"], dict) else case["inputs"] for case in forms]
    sizes = {case["name"]: sum(map(elements, tensors)) for case, tensors in zip(forms, inputs, strict=True)}
    for case in sorted(forms, key=lambda case: (sizes[case["name"]], case["name"])):
        taken, given = input_types(case["program"]), result_types(case["expected"])
        signature = case["overload"], tuple(input_tensors(case["program"])), frozenset(given)
        program = canonical(case["program"])
        if case["overload"] in covered:
            if any(taken <= has and given == gives for has, gives in covered[case["overload"]]):
                continue
            if signature in seen or program in seen:
                continue
        seen |= {signature, program}
        kept.append(case["name"])
    return [case for case in forms if case["name"] in kept]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forms", type=Path, required=True)
    parser.add_argument("--spec-cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = args.forms.read_text().splitlines(keepends=True)
    forms = [json.loads(line) for line in lines]
    kept = reduce_forms(forms, [json.loads(line) for line in args.spec_cases.read_text().splitlines()])
    names = {case["name"] for case in kept}
    args.out.write_text("".join(line for line, case in zip(lines, forms, strict=True) if case["name"] in names))
    print(f"{len(forms)} forms, {len(kept)} kept")


if __name__ == "__main__":
    main()
