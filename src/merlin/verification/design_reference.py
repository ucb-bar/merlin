"""Independent integer references driven by the public design equations."""

from __future__ import annotations

from merlin.contracts import Design
from merlin.contracts.numerics.arithmetic import ScalarEvaluator, wrap
from merlin.contracts.numerics.readout import evaluate


def matmul(design: Design, mapping: str, lhs: list[list[int]], rhs: list[list[int]]) -> list[list[int]]:
    design.validate()
    binding = design.software["mappings"][mapping]
    rule = design.numerics["reductions"][binding["reduction"]]
    if rule["unsupported"] is not None:
        raise NotImplementedError(rule["unsupported"])
    functions = design.numerics["functions"]
    mac, add, readout = (ScalarEvaluator(functions[rule[role]]) for role in ("mac", "add", "readout"))
    k = len(lhs[0]) if lhs else 0
    n = len(rhs[0]) if rhs else 0
    if not lhs or not rhs or not k or not n or len(rhs) != k or any(len(r) != k for r in lhs) or any(len(r) != n for r in rhs):
        raise ValueError("matrix inputs must be rectangular with matching reduction dimensions")
    tile_k = binding["tile"][2]
    result = []
    for row in lhs:
        output = []
        for column in range(n):
            accumulator = 0
            for first in range(0, k, tile_k):
                partial = 0
                for index in range(first, min(first + tile_k, k)):
                    partial = mac(row[index], rhs[index][column], partial)
                accumulator = add(accumulator, partial)
            output.append(readout(accumulator))
        result.append(output)
    return result


def region(design, regions, inputs):
    """Evaluate decoded regions one term at a time, then read each sum through its declared exit."""
    import numpy as np

    from merlin.verification.reference import storage_dtype

    columns = [value.ravel().tolist() for value in inputs]

    def read(operand, column):
        if operand < len(columns):
            return columns[operand][column]
        first, second = divmod(operand - len(columns), len(columns))
        at, other = divmod(column, len(columns[second]))
        return columns[first][at] * columns[second][other]

    results = []
    for item in regions:
        linear, shape = item.linear, item.result.get_shape()
        values = linear.constant.tolist()
        terms = zip(linear.row.tolist(), linear.operand.tolist(), linear.column.tolist(), linear.weight.tolist(), strict=True)
        if item.exit == "copy":
            for row, operand, column, _ in terms:
                values[row] = columns[operand][column]
            source = inputs[linear.operand[0]] if linear.operand.size else linear.constant
            results.append(np.array(values, dtype=source.dtype).reshape(shape))
            continue
        for row, operand, column, weight in terms:
            values[row] += weight * read(operand, column)
        readout = design.numerics["readouts"][item.exit]
        bits = design.numerics["formats"][readout["input"]]["bits"]
        scales = [None] * linear.rows if item.scale is None else item.scale.tolist()
        values = [wrap(value, bits, True) for value in values]
        values = [evaluate(design, item.exit, max(value, 0) if item.relu else value, scale=scale)
                  for value, scale in zip(values, scales, strict=True)]
        results.append(np.array(values, dtype=storage_dtype(str(item.result.element_type))).reshape(shape))
    return results
