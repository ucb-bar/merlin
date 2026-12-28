"""Compute the placed float dispatches of a program in the arithmetic of the device, next to the program's own.

The numbers come from the executable tile contracts of the design, not from a simulator. Every result is compared with
the body of its call on the same operands, and goes on into the rest of the program.
"""

import numpy as np

from merlin.compiler.interface.device_float import FloatLanes, device_lanes, reads
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.compiler.placement.outlined import dispatches
from merlin.contracts.applications import ERROR_METRIC, accepted_device_error
from merlin.contracts.dialects.virtual import evaluate_float_product
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, compare, tile_error


def _lanes(design, call, lanes, operands):
    """The BF16 words of a vector operation."""
    words = [operands[value].view(np.uint16) if kind == "operand" else value
             for kind, value in reads(design, call.mapping, call.block)]
    return device_lanes(design, call.mapping, words, lanes.shape).astype("<u2").tobytes()


def _products(design, mapping, product, left, right):
    """The BF16 words of every product along the first axis."""
    left, right = (value.reshape(product.batch or 1, -1).view(np.uint8) for value in map(np.ascontiguousarray, (left, right)))
    if design.software["mappings"][mapping]["transpose_weights"] and not product.transposed:
        right = right.reshape(-1, product.k, product.n).swapaxes(1, 2).reshape(right.shape)
    return b"".join(evaluate_float_product(design, mapping, a.tobytes(), b.tobytes(), m=product.m, k=product.k, n=product.n)
                    for a, b in zip(left, right, strict=True))


def measure(design, text, layouts, data, *, dialects=()):
    """The error of every placed float dispatch, and of the program's outputs when the device computes them."""
    module = reference.parse(text, dialects=dialects)
    placed = {row.call: row for row in dispatches(module) if row.is_device_float}
    rows = []

    def substitute(op, _index, results, env):
        if op not in placed:
            return None
        call, wanted = placed[op], results[0]
        payload, operands = call.device_float(), [env[id(value)] for value in op.operands]
        lanes = isinstance(payload, FloatLanes)
        row = {"mapping": call.mapping, "sites": list(call.sites), "metric": ERROR_METRIC,
               "maximum": accepted_device_error(design, call.mapping),
               "shape": list(payload.shape) if lanes else
               [size for size in (payload.batch, payload.m, payload.k, payload.n) if size is not None]}
        rows.append(row)
        try:
            words = (_lanes(design, call, payload, operands) if lanes
                     else _products(design, call.mapping, payload, *operands))
        except ValueError as error:
            row["unmeasured"] = str(error)
            return None
        found = np.frombuffer(words, dtype=np.dtype("<u2")).view(wanted.dtype).reshape(wanted.shape)
        tile = payload.shape if lanes else design.software["mappings"][call.mapping]["tile"][:2]
        ours, golden = found.astype(np.float32), wanted.astype(np.float32)
        row["error"] = tile_error(ours, golden, tile)
        row["different_words"] = int(np.count_nonzero(found.view(np.uint16) != wanted.view(np.uint16)))
        row["not_finite"] = int(np.count_nonzero(np.isfinite(golden) & ~np.isfinite(ours)))
        return [found]

    arguments = bind_layouts([WeightLayout.from_record(row) for row in layouts], data.arguments)
    outputs = reference.evaluate(module, arguments, substitute=substitute)
    report = {"dispatches": rows}
    if rows and not any("unmeasured" in row for row in rows):
        report["outputs"] = [compare(value.astype(np.float32), golden.astype(np.float32), FloatPolicy()).get("rel_l2")
                             for value, golden in zip(outputs, data.goldens, strict=True)]
    return report


def problems(report):
    """Why the device arithmetic of a program is not accepted."""
    found = []
    for row in report["dispatches"]:
        name = f"{', '.join(row['sites'])}: {row['mapping']}"
        if "unmeasured" in row:
            found.append(f"{name} is unmeasured: {row['unmeasured']}")
        elif row["not_finite"]:
            found.append(f"{name} gives {row['not_finite']} numbers that are not finite and should be")
        elif not row["error"] <= row["maximum"]:
            found.append(f"{name} has an error of {row['error']:.4g}, more than {row['maximum']:.4g}")
    return found
