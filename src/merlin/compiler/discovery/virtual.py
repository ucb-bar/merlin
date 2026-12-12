"""Regions executable by the ordered virtual tiles for a concrete set of capsule inputs."""

import numpy as np
from xdsl.traits import is_side_effect_free

from merlin.compiler.frontend import ir

from .finite_dot import ordered_matrices


def _inputs(matrix, inputs):
    m, n, k = matrix["logical_mnk"]
    shapes = [(m, k), (k, n)]
    if "bias_argument" in matrix:
        shapes.append((n,))
    if len(inputs) != len(shapes) or any(x.shape != s for x, s in zip(inputs, shapes, strict=True)):
        return "operand shapes differ from the matched matrix"
    for x in inputs[:2]:
        if x.dtype != np.uint8:
            return "expected raw E4M3 bytes"
        mag = x & 0x7f
        if np.any((mag >= 0x78) | ((mag != 0) & (mag < 8))):
            return "E4M3 operands must be finite normals or signed zero"
    if len(inputs) == 3 and (inputs[2].dtype != np.uint16 or np.any((inputs[2] & 0x7f80) == 0x7f80)):
        return "expected finite BF16 column bias words"
    return None


def _members(ops, root, previous, arguments):
    """Follow the matched output to its declared inputs. Refuse effects and escaping temporaries."""
    members = set()
    pending = [ops[root]]
    while pending:
        op = pending.pop()
        if op in members:
            continue
        if op.name not in {"tensor.empty", "tensor.splat", "arith.constant", "tensor.extract_slice",
                           "linalg.generic", "linalg.transpose"}:
            return []
        if op.regions and any(child.name != "linalg.yield" and not is_side_effect_free(child)
                              for child in op.walk() if child is not op):
            return []
        members.add(op)
        pending.extend(v.owner for v in op.operands if v not in arguments and v is not previous)
    if any(use.operation not in members for op in members if op is not ops[root]
           for result in op.results for use in result.uses):
        return []
    return [i for i, op in enumerate(ops) if op in members]


def _intervals(stages, dispatches):
    """Translate the admitted materialization cuts into intervals of dependent stages."""
    intervals = set()
    for dispatch in dispatches:
        start = 0
        for end, (stage, _) in enumerate(stages, 1):
            if end == len(stages) or dispatch in ("separate", f"materialize_{stage}"):
                intervals.add((start, end))
                start = end
    return sorted(intervals)


def virtual_regions(design, module, inputs):
    """Build placement alternatives for complete ordered products and their matched BF16 exits."""
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    regions, refusals = [], []
    matrices = ordered_matrices(design, module)
    if not matrices:
        matrices = ordered_matrices(design, module, product_only=True)
        if matrices:
            refusals.append({"reason": "the full epilogue lacks a compatible vector path or staging storage"})
    for matrix in matrices:
        mapping = matrix["mapping"]
        m, n, _ = matrix["logical_mnk"]
        tm, tn, _ = matrix["tile_mnk"]
        stages = [("product", matrix["source_steps"][-1])]
        stages.extend((name, matrix[key]) for name, key in (("bias", "bias_op"), ("relu", "activation_op"))
                      if key in matrix)
        reason = _inputs(matrix, inputs if "bias_argument" in matrix else inputs[:2])
        if len(stages) > 1 and (m, n) != (tm, tn):
            reason = "vector dispatch replay requires one full output tile"
        if reason:
            refusals.append({"mapping": mapping, "reason": reason})
            continue
        segments = []
        previous = None
        for _, root in stages:
            segments.append(_members(ops, root, previous, block.args))
            previous = ops[root].results[0]
        if not all(segments):
            refusals.append({"mapping": mapping, "reason": "stage has effects or an escaping intermediate"})
            continue
        for start, stop in _intervals(stages, matrix.get("dispatches", [None])):
            names, roots = zip(*stages[start:stop], strict=True)
            members = sorted(i for group in segments[start:stop] for i in group)
            for block_shape in matrix["blocks"] if start == 0 else [None]:
                regions.append({
                    "execution": "virtual", "mapping": mapping, "exit": names[-1],
                    "requirements": matrix["requirements"], "roots": list(roots), "ops": members,
                    "parameters": {"stages": list(names), "block": block_shape},
                    "matrix": matrix, "input_root": stages[start-1][1] if start else None,
                })
    return {"regions": regions, "refusals": refusals}
