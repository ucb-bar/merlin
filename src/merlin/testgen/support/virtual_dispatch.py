"""Select and execute input-bound virtual regions of a generated support capsule."""

from merlin.compiler.discovery.virtual import matrix_operands
from merlin.compiler.frontend import ir
from merlin.compiler.pipeline import load_plan, selected_plan
from merlin.compiler.placement import place
from merlin.contracts.numerics.recipes import column_stage
from merlin.verification import reference


def _execute(region, inputs, previous):
    import ml_dtypes
    import numpy as np

    from merlin.testgen.quantization.floating import column_planes, tiled_product

    parameters = region["parameters"]
    stages = parameters["stages"]
    if "batch_products" in parameters:
        return [tiled_product(matrix, parameters["block"], *matrix_operands(matrix, inputs)).astype(ml_dtypes.bfloat16)
                for matrix in region["product_group"]]
    if "pack" in parameters:
        matrices = region["product_group"]
        lhs, rhs = zip(*(matrix_operands(m, inputs) for m in matrices), strict=True)
        axis = 1 if parameters["pack"] == "lhs" else 0
        a = lhs[0] if axis == 1 else np.concatenate(lhs, axis=0)
        b = np.concatenate(rhs, axis=1) if axis == 1 else rhs[0]
        combined = dict(matrices[0], logical_mnk=[len(a), b.shape[1], len(b)])
        result = tiled_product(combined, parameters["block"], a, b).astype(ml_dtypes.bfloat16)
        cuts = np.cumsum([m["logical_mnk"][axis] for m in matrices[:-1]])
        return np.split(result, cuts, axis=axis)
    matrix = region["matrix"]
    column = column_stage(matrix.get("epilogue", "").split("_"))
    if "product" in stages:
        # The tile executor consumes just the prefix absorbed by this region.
        product = dict(matrix)
        if column and column not in stages:
            product.pop(f"{column}_argument", None)
        if "relu" not in stages:
            product.pop("activation_op", None)
        bias = inputs[matrix[f"{column}_argument"]] if column in stages else None
        fused = "fused" if "dispatches" in product else None
        operands = matrix_operands(matrix, inputs)
        return tiled_product(product, parameters["block"], *operands, bias, dispatch=fused).astype(ml_dtypes.bfloat16)
    # A materialization cut carries logical BF16 values. Reload complete register
    # tiles and use the global column offset for the broadcast operand.
    tm, tn, _ = matrix["tile_mnk"]
    m, n = previous.shape
    words = np.pad(previous.view(np.uint16), ((0, -m % tm), (0, -n % tn)))
    operand = np.pad(inputs[matrix[f"{column}_argument"]], (0, -n % tn)) if column in stages else None
    for i in range(0, m, tm):
        for j in range(0, n, tn):
            tile = words[i:i+tm, j:j+tn]
            if operand is not None:
                tile[:] = column_planes(tile, operand[j:j+tn], matrix["columns_per_register"], column)
            if "relu" in stages:
                tile[tile >= 0x8000] = 0
    return words[:m, :n].view(ml_dtypes.bfloat16)


def replay(design, text, inputs, plan=None):
    """Rediscover the cover and evaluate its host operations and virtual regions on their SSA boundaries."""
    plan = load_plan(plan if plan is not None else
                     {"schema": "merlin.plan", "placement": {"execution": "virtual", "automatic": {}}})
    if plan["transforms"] or "automatic" not in plan["placement"]:
        raise ValueError("capsule replay requires automatic placement on the captured SSA")
    placed = place(text, [design], plan["placement"], virtual_inputs=inputs)
    module = ir.parse(text)
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    # A packed result can have a user between two products. Its inputs are
    # argument views, so all its outputs can be produced at the first root.
    ends = {(min(r["roots"]) if "product_group" in r else r["roots"][-1]): r for _, r, _ in placed.regions}
    covered = {i for region in ends.values() for i in region["ops"]}
    env = {}
    for arg, x in zip(block.args, inputs, strict=True):
        dtype = reference.storage_dtype(str(arg.type.element_type))
        env[id(arg)] = x.view(dtype)
    # A selected region reads its boundary at its last operation. Preserve
    # that value through any earlier source operations absorbed by the region.
    last = reference.last_uses(block)
    for end, region in ends.items():
        if (root := region["input_root"]) is not None:
            last[id(ops[root].results[0])] = end
    for i, op in enumerate(ops):
        if op.name == "func.return":
            outputs = tuple(env[id(output)] for output in op.operands)
            placed.search["virtual_regions_executed"] = len(ends)
            return placed.search, selected_plan(plan, [placed.search]), outputs[0] if len(outputs) == 1 else outputs
        if i in ends:
            region = ends[i]
            root = region["input_root"]
            previous = env[id(ops[root].results[0])] if root is not None else None
            result = _execute(region, inputs, previous)
            if "product_group" in region:
                for index, value in zip(region["roots"], result, strict=True):
                    env[id(ops[index].results[0])] = value
            else:
                env[id(op.results[0])] = result
        elif i not in covered:
            for result, value in zip(op.results, reference.evaluate_op(op, env), strict=True):
                env[id(result)] = value
        for operand in op.operands:
            if last.get(id(operand)) == i:
                env.pop(id(operand), None)
    raise ValueError("capsule has no return")


def ordered_covers(design, bundle, mappings, *, limit=64):
    """Replay complete all-device covers, refusing to silently sample a large sweep."""
    from itertools import product
    from math import prod

    from merlin.compiler.pipeline import lower

    plan = {"schema": "merlin.plan", "placement": {"execution": "ordered", "automatic": {"limit": limit}}}
    options = {design.name: mappings}
    baseline, = lower(bundle, [design], plan, ordered_mappings=options)
    search = baseline.dispatch_search
    alternatives = {a["id"]: a for a in search["alternatives"]}
    components = []
    for component in search["components"]:
        if not component["complete_for_candidates"]:
            raise ValueError("incomplete enumeration of ordered component")
        components.append([ids for ids in component["options"].values()
                           if all(alternatives[key]["unit"] == design.name for key in ids)])
    if not components or not all(components):
        raise ValueError("no complete ordered device cover")
    if prod(map(len, components)) > limit:
        raise ValueError("ordered device covers exceed the enumeration limit")
    for selection in product(*components):
        ids = [key for group in selection for key in group]
        pin = selected_plan(plan, [dict(search, selected=ids)])
        placed, = lower(bundle, [design], pin, ordered_mappings=options)
        if placed.placement["dispatches"] != len(ids):
            raise ValueError("selected cover differs from its outlined dispatches")
        yield placed.dispatch_search, pin, ir.parse(placed.text)
