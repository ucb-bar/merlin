"""Select and execute input-bound virtual regions of a generated support capsule."""

from merlin.compiler.frontend import ir
from merlin.compiler.pipeline import load_plan, selected_plan
from merlin.compiler.placement import place
from merlin.verification import reference


def _execute(region, inputs, previous):
    import ml_dtypes
    import numpy as np

    from merlin.testgen.quantization.floating import add_planes, tiled_product

    parameters = region["parameters"]
    stages = parameters["stages"]
    matrix = region["matrix"]
    if "product" in stages:
        # The tile executor consumes just the prefix absorbed by this region.
        product = dict(matrix)
        if "bias" not in stages:
            product.pop("bias_argument", None)
        if "relu" not in stages:
            product.pop("activation_op", None)
        bias = inputs[2] if "bias" in stages else None
        fused = "fused" if "dispatches" in product else None
        return tiled_product(product, parameters["block"], *inputs[:2], bias, dispatch=fused).astype(ml_dtypes.bfloat16)
    words = previous.view(np.uint16)
    if "bias" in stages:
        words = add_planes(words, inputs[2], matrix["columns_per_register"])
    if "relu" in stages:
        words = np.where(words >= 0x8000, np.uint16(0), words)
    return words.view(ml_dtypes.bfloat16)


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
    ends = {r["roots"][-1]: r for _, r, _ in placed.regions}
    covered = {i for region in ends.values() for i in region["ops"]}
    env = {}
    for arg, x in zip(block.args, inputs, strict=True):
        dtype = reference.storage_dtype(str(arg.type.element_type))
        storage = {"bf16": "uint16", "f8E4M3FN": "uint8"}.get(str(arg.type.element_type))
        if x.shape != arg.type.get_shape() or x.dtype.name != storage:
            raise ValueError("capsule storage differs from the function signature")
        env[id(arg)] = x.view(dtype)
    # A selected region reads its boundary at its last operation. Preserve
    # that value through any earlier source operations absorbed by the region.
    last = reference.last_uses(block)
    for end, region in ends.items():
        if (root := region["input_root"]) is not None:
            last[id(ops[root].results[0])] = end
    for i, op in enumerate(ops):
        if op.name == "func.return":
            output, = op.operands
            placed.search["virtual_regions_executed"] = len(ends)
            return placed.search, selected_plan(plan, [placed.search]), env[id(output)]
        if i in ends:
            region = ends[i]
            root = region["input_root"]
            previous = env[id(ops[root].results[0])] if root is not None else None
            env[id(op.results[0])] = _execute(region, inputs, previous)
        elif i not in covered:
            for result, value in zip(op.results, reference.evaluate_op(op, env), strict=True):
                env[id(result)] = value
        for operand in op.operands:
            if last.get(id(operand)) == i:
                env.pop(id(operand), None)
    raise ValueError("capsule has no return")
