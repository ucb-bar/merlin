"""Independent integer matrix reference driven by the public design equations."""

from __future__ import annotations

from merlin.contracts.numerics.arithmetic import ScalarEvaluator


def matmul(design, mapping, lhs, rhs):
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
