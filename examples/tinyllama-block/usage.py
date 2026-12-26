"""What a compiler lets the device do of a captured program: usage.py DESIGN BUNDLE COMPILER

Merlin places the program for the operations that the compiler lists. Everything that is then no call of the device runs on
the host. Printed as one line of JSON:

``products``     multiplications inside of matrix products
``vector``       numbers that all other arithmetic computes, one for each step (a softmax is five steps)
``conversions``  numbers that change between FP32 or BF16 and FP8 or int8. A search for the scale is part of ``vector``.
``moves``        numbers that are only copied: transposes, slices, repeated keys and values. Reshapes cost nothing.

``steps`` lists the steps on each side with their number, and the copies of weights that can be made before the model runs.
"""
import json
import sys
from collections import Counter
from math import prod
from pathlib import Path

from xdsl.dialects.builtin import IndexType
from xdsl.ir import BlockArgument

from merlin.compiler import pipeline
from merlin.compiler.frontend import ir
from merlin.compiler.placement.outlined import dispatches
from merlin.contracts import load_design
from merlin.contracts.isa.realize import float_elements
from merlin.oot.repository import forms, manifest

NO_WORK = {"extf", "truncf", "constant", "yield", "index", "index_cast", "extsi", "sitofp", "fptosi", "extract", "cmpf", "select", "for", "if", "empty"}
MOVES = {"linalg.transpose", "tensor.extract_slice", "tensor.insert_slice", "linalg.broadcast"}
SHORT = ("i8", "f8E4M3FN")


def element(value):
    return str(value.type.element_type)


def main():
    design, bundle, compiler = load_design(sys.argv[1]), Path(sys.argv[2]), manifest.load(Path(sys.argv[3]))
    lowered, = pipeline.lower(bundle, [design], {"schema": "merlin.plan", "placement": {"operations": True}}, elements=float_elements(design),
                              supports_region=lambda region: forms.supports_region(compiler, region))
    module, work, listed = (
        ir.parse(lowered.text), {"device": Counter(), "host": Counter()}, {"device": Counter(), "host": Counter(), "before the model": Counter()})
    placed = {row.call: row.step() for row in dispatches(module) if row.is_operation}
    for op in ir.entry_function(module).body.block.ops:
        if not op.results or not hasattr(op.results[0].type, "get_shape"):
            continue
        size = prod(op.results[0].type.get_shape())
        if op in placed:
            row = placed[op].record()
            steps = list(row["computation"])
            listed["device"]["+".join(steps)] += 1
            if "k" in row:
                work["device"]["products"] += row["products"] * row["m"] * row["n"] * row["k"]
            elif steps == ["quantize"] or steps == ["dequantize"]:
                work["device"]["conversions"] += size
            elif {"slice", "insert_slice", "transpose", "copy", "broadcast"} >= set(steps):
                work["device"]["moves"] += size
            else:
                work["device"]["vector"] += len(steps) * max(prod(value.type.get_shape()) for value in (*op.operands, *op.results))
        elif op.name == "func.call":
            (*many, m, k), n = op.operands[0].type.get_shape(), op.operands[1].type.get_shape()[-1]
            work["device"]["products"] += prod(many) * m * k * n
            listed["device"]["matmul"] += 1
        elif op.name in MOVES and isinstance(op.operands[0], BlockArgument) and element(op.operands[0]) in SHORT:
            listed["before the model"][f"{op.name} of a weight"] += 1
        elif op.name in MOVES:
            work["host"]["moves"] += prod(op.operands[0].type.get_shape())
            listed["host"][op.name] += 1
        elif op.name in ("linalg.matmul", "linalg.batch_matmul"):
            work["host"]["products"] += size * op.operands[0].type.get_shape()[-1]
            listed["host"][op.name] += 1
        elif op.name in ("linalg.generic", "linalg.reduce"):
            loops = max(prod(value.type.get_shape()) for value in op.operands)
            does = [inner.name.split(".")[1] for inner in op.walk() if inner is not op and not any(isinstance(one.type, IndexType) for one in inner.results)]
            does = [name for name in does if name not in NO_WORK]
            source, result = element(op.operands[0]), element(op.results[0])
            if result in SHORT and source != result or source in ("i32", *SHORT) and result in ("f32", "bf16"):
                work["host"]["conversions"] += loops
                listed["host"][f"convert {source} to {result}"] += 1
            elif does:
                work["host"]["vector"] += loops * len(does)
                listed["host"]["+".join(does)] += 1
            elif source == result:
                work["host"]["moves"] += loops
                listed["host"]["copy"] += 1
    print(json.dumps({"bundle": bundle.name, "device": work["device"], "host": work["host"], **{f"steps, {side}": rows for side, rows in listed.items()}}))


if __name__ == "__main__":
    main()
