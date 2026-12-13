"""Regions executable by the ordered virtual tiles for a concrete set of capsule inputs."""

import numpy as np
from xdsl.traits import is_side_effect_free

from merlin.compiler.frontend import ir
from merlin.contracts.numerics.recipes import column_stage

from .finite_dot import ordered_matrices


def _input_domain(matrix, inputs):
    for x in inputs[:2]:
        mag = x & 0x7f
        if np.any((mag >= 0x78) | ((mag != 0) & (mag < 8))):
            return "E4M3 operands must be finite normals or signed zero"
    column = column_stage(matrix.get("epilogue", "").split("_"))
    if column:
        magnitude = inputs[matrix[f"{column}_argument"]] & 0x7fff
        if np.any(magnitude >= 0x7f80):
            return f"expected finite BF16 column {column} words"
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
    storage = {"bf16": np.dtype(np.uint16), "f8E4M3FN": np.dtype(np.uint8)}
    if len(inputs) != len(block.args) or any(
        x.dtype != storage.get(ir.element_type(arg.type)) or x.shape != arg.type.get_shape()
        for x, arg in zip(inputs, block.args, strict=True)
    ):
        raise ValueError("virtual capsule storage differs from the captured FP8/BF16 signature")
    ops = list(block.ops)
    regions, refusals = [], []
    matrices = ordered_matrices(design, module, describe_transfers=True)
    if not matrices:
        matrices = ordered_matrices(design, module, product_only=True, describe_transfers=True)
        if matrices:
            refusals.append({"reason": "the full epilogue lacks a compatible vector path or staging storage"})
    for matrix in matrices:
        mapping = matrix["mapping"]
        m, n, _ = matrix["logical_mnk"]
        tm, tn, _ = matrix["tile_mnk"]
        stages = [("product", matrix["source_steps"][-1])]
        for stage in matrix.get("epilogue", "").split("_"):
            if stage:
                stages.append((stage, matrix["activation_op" if stage == "relu" else f"{stage}_op"]))
        reason = _input_domain(matrix, inputs)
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
            for requests in matrix["operand_requests"] if start == 0 else [None]:
                regions.append({
                    "execution": "virtual", "mapping": mapping, "exit": names[-1],
                    "requirements": matrix["requirements"], "roots": list(roots), "ops": members,
                    "parameters": {"stages": list(names), "block": requests["block"] if requests else None},
                    **({"operand_requests": requests} if requests else {}),
                    "matrix": matrix, "input_root": stages[start-1][1] if start else None,
                })
    return {"regions": regions, "refusals": refusals}
