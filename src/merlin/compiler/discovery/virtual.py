"""Regions executable by the ordered virtual tiles for a concrete set of capsule inputs."""

from collections import defaultdict

import numpy as np
from xdsl.traits import is_side_effect_free

from merlin.compiler.frontend import ir
from merlin.contracts.numerics.recipes import (
    bf16_vector_recipes,
    column_stage,
    ordered_matrix_recipe,
)

from .finite_dot import bf16_vectors, ordered_matrices, ordered_tile_resources, tile_scales
from .residency import product_groups


def matrix_operands(matrix, inputs):
    """Read exactly the argument or static batch plane identified on each side of this dot."""
    return tuple(inputs[arg][plane[0]] if plane else inputs[arg]
                 for arg, *plane in matrix.get("operand_bindings", ((0,), (1,))))


def _finite_column(values, operand, stage):
    """Check the FP32 operation and the readout required by bf16_vector_recipes."""
    a, b = ((x.astype(np.uint32) << 16).view(np.float32) for x in (values, operand))
    with np.errstate(over="ignore"):
        if stage == "scale":
            # A BF16 product is exact in FP32 near the overflow midpoint.
            # At the midpoint, round-to-nearest-even already gives infinity.
            return np.all(np.abs(a * b).view(np.uint32) < 0x7f7f8000)
        return np.isfinite(a - b if stage == "subtract" else a + b).all()


def _column_domain(matrix, inputs):
    column = column_stage(matrix.get("epilogue", "").split("_"))
    if column:
        operand = inputs[matrix[f"{column}_argument"]]
        magnitude = operand & 0x7fff
        if np.any(magnitude >= 0x7f80):
            return f"expected finite BF16 column {column} words"
        # Each E4M3 product is at most 240², below half a BF16 ulp at 2²⁴.
        # A zero-seeded ordered sum cannot pass that bound. Only exceptionally
        # large scales need the actual accumulator values for the range check.
        large = (magnitude >> 7) > 254 - 24
        if column == "scale" and large.any():
            from merlin.contracts.dialects.virtual import tile_product

            a, b = matrix_operands(matrix, inputs)
            m, k = a.shape
            raw = tile_product(a.tobytes(), b[:, large].tobytes(), m, int(large.sum()), k, False)
            words = np.frombuffer(raw, "<u2").reshape(m, -1)
            if not _finite_column(words, operand[large], column):
                return "BF16 column scale overflow"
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
                           "tensor.collapse_shape", "tensor.expand_shape", "linalg.generic", "linalg.transpose"}:
            return []
        if op.regions and any(child.name != "linalg.yield" and not is_side_effect_free(child)
                              for child in op.walk() if child is not op):
            return []
        members.add(op)
        pending.extend(v.owner for v in op.operands if v not in arguments and v is not previous)
    # CSE can share input slices, casts and initializers across multiple products.
    # Leave those producers in the host graph. A live partial sum still forbids fusion.
    views = set(arguments)
    for op in ops:
        if op in members and all(v in views for v in op.operands) and (
            op.name != "linalg.generic"
            or [s.name for s in op.body.block.ops] == ["arith.extf", "linalg.yield"]
        ):
            views.update(op.results)
    for op in reversed(ops):
        if op in members and op is not ops[root] and any(
            use.operation not in members for result in op.results for use in result.uses
        ):
            if not all(r in views for r in op.results):
                return []
            members.remove(op)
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


def _product_groups(regions):
    """Group independent results by shape for batching or by a shared operand for packing."""
    # A one-tile block has the same live footprint when traversing the grouped outputs.
    # Grouping specifies neither simultaneous execution nor persistent physical storage.
    groups = defaultdict(list)
    for region in regions:
        if region["parameters"] != {"stages": ["product"], "block": [1, 1]} or region["matrix"].get("epilogue"):
            continue
        matrix = region["matrix"]
        lhs, rhs = matrix.get("operand_bindings", [[0], [1]])
        for mode, key in (("batch", matrix["logical_mnk"]), ("lhs", lhs), ("rhs", rhs)):
            groups[region["mapping"], mode, tuple(key)].append(region)
    for (mapping, mode, _), run in groups.items():
        for group in product_groups(run):
            matrices = [r["matrix"] for r in group]
            roots = [r["roots"][0] for r in group]
            if len(set(roots)) != len(roots):
                continue
            if mode == "batch":
                parameters, condition = {"batch_products": len(group)}, "identical product shapes with independent outputs"
            else:
                parameters, condition = {"pack": mode}, f"identical SSA {mode} operand"
            yield {"execution": "virtual", "mapping": mapping, "exit": "product",
                   "requirements": [*matrices[0]["requirements"], condition],
                   "roots": roots, "ops": sorted({i for r in group for i in r["ops"]}),
                   "parameters": {"stages": ["product"], "block": [1, 1], **parameters},
                   "product_group": matrices, "input_root": None}


def virtual_regions(design, module, inputs):
    """Build placement alternatives for complete ordered products and their matched BF16 exits."""
    block = ir.entry_function(module).body.block
    storage = {"bf16": np.dtype(np.uint16), "f8E4M3FN": np.dtype(np.uint8)}
    if len(inputs) != len(block.args) or any(
        x.dtype != storage.get(ir.element_type(arg.type), x.dtype) or x.shape != arg.type.get_shape()
        for x, arg in zip(inputs, block.args, strict=True)
    ):
        raise ValueError("virtual capsule storage differs from the captured FP8/BF16 signature")
    ops = list(block.ops)
    regions, refusals = [], []
    matrices = ordered_matrices(design, module, describe_transfers=True, fallback=True)
    for matrix in matrices:
        mapping = matrix["mapping"]
        magnitudes = (x & 0x7f for x in matrix_operands(matrix, inputs))
        if any(np.any((x >= 0x78) | ((x != 0) & (x < 8))) for x in magnitudes):
            refusals.append({"mapping": mapping, "reason": "E4M3 operands must be finite normals or signed zero"})
            continue
        if matrix.get("product_only"):
            refusals.append({"mapping": mapping,
                             "reason": "the full epilogue lacks a compatible vector path or staging storage"})
        elif reason := _column_domain(matrix, inputs):
            refusals.append({"mapping": mapping, "reason": reason})
            products = ordered_matrices(design, module, product_only=True, describe_transfers=True)
            steps = matrix["source_steps"]
            matrix = next(p for p in products if p["mapping"] == mapping and p["source_steps"] == steps)
        stages = [("product", matrix["source_steps"][-1])]
        for stage in matrix.get("epilogue", "").split("_"):
            if stage:
                stages.append((stage, matrix["activation_op" if stage == "relu" else f"{stage}_op"]))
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
    groups = list(_product_groups(regions))
    if len(matrices) > 1 and not any("pack" in r["parameters"] for r in groups):
        refusals.append({"reason": "row or column packing requires independent products with an identical SSA operand"})
    return {"regions": [*regions, *groups], "refusals": refusals}


def ordered_regions(design, module, inputs, mappings):
    """Expose checked rank-two stages to an ordered backend, leaving blocking to that backend."""
    from merlin.compiler.interface.tiles import contract_digest
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    found = virtual_regions(design, module, inputs)
    eligible = virtual_tile_signatures(design).keys() & set(mappings)
    regions = {}
    for row in found["regions"]:
        matrix = row.get("matrix")
        if not matrix or row["mapping"] not in eligible:
            continue
        stages = row["parameters"]["stages"]
        column = column_stage(stages)
        regions[row["mapping"], tuple(row["roots"])] = {
            "execution": "ordered", "mapping": row["mapping"], "exit": row["exit"],
            "contract_sha256": contract_digest(design, row["mapping"]),
            "requirements": row["requirements"], "roots": row["roots"], "ops": row["ops"],
            "parameters": {"stages": stages}, "input_root": row["input_root"],
            **({"operand_bindings": matrix["operand_bindings"]} if "operand_bindings" in matrix else {}),
            **({"column_argument": matrix[f"{column}_argument"]} if column else {}),
        }
    # Keep the bound reduction (including its rounding cadence) intact. Only
    # move the explicitly authored multiply after the last BF16 readout.
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    for mapping, root, previous, column, requirements in tile_scales(design, module, eligible):
        # Scaling by at most one cannot overflow any finite tile result.
        if np.any((inputs[column] & 0x7fff) > 0x3f80):
            found["refusals"].append({"mapping": mapping, "reason": "unbounded BF16 tile scale"})
            continue
        members = _members(ops, root, ops[previous].results[0], block.args)
        if members:
            regions[mapping, (root,)] = {
                "execution": "ordered", "mapping": mapping, "exit": "scale",
                "contract_sha256": contract_digest(design, mapping),
                "requirements": requirements, "roots": [root], "ops": members,
                "parameters": {"stages": ["scale"]}, "input_root": previous, "column_argument": column,
            }
    # A standalone vector uses the same BF16 commit as a materialized product exit.
    for lane in bf16_vectors(design, module):
        if any(np.any((x & 0x7fff) >= 0x7f80) for x in inputs):
            found["refusals"].append({"reason": "expected finite BF16 vector operands"})
            continue
        root, stage = lane["root"], lane["stage"]
        column = column_stage([stage])
        if column and not _finite_column(*inputs, stage):
            found["refusals"].append({"reason": f"BF16 column {stage} overflow"})
            continue
        members = _members(ops, root, None, block.args)
        for mapping in sorted(eligible):
            recipe = bf16_vector_recipes(design, mapping).get(stage)
            if (not members or not ordered_matrix_recipe(design, mapping) or not recipe
                    or recipe["instruction"] != lane["instruction"] or "separate" not in recipe["dispatches"]
                    or not ordered_tile_resources(design, mapping, 1, column=column is not None)):
                continue
            regions[mapping, (root,)] = {
                "execution": "ordered", "mapping": mapping, "exit": stage,
                "contract_sha256": contract_digest(design, mapping),
                "requirements": lane["requirements"], "roots": [root], "ops": members,
                "parameters": {"stages": [stage]}, "input_root": None, "input_argument": 0,
                **({"column_argument": 1} if column else {}),
            }
    return {"regions": list(regions.values()), "refusals": found["refusals"]}
