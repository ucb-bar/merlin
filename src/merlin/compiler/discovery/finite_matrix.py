"""Discover complete, ordered matrix reductions over finite FP8 input tensors."""

from dataclasses import asdict

from xdsl.dialects import func

from merlin.compiler.frontend import ir
from merlin.compiler.target.systolic.planning import (
    DenseProblem,
    DenseResources,
    dense_blocks,
)
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.numerics.recipes import widened_product_recipe

from .finite_dot import widened_matrix_witness
from .finite_projection import pure_tensor_op


def _blocks(design, mapping, problem, stages):
    """Intersect private accumulator addressability with the available operand store."""
    instructions = {row["id"]: row for row in design.isa["instructions"]}
    counts = []
    for role in ("first_product", "next_product", "readout"):
        if role not in stages:
            continue
        stage = stages[role]
        fields = {
            operand["name"]: operand
            for operand in instructions[stage["instruction"]]["operands"]
        }
        for control in stage["controls"]:
            if control.get("selector") == "accumulator":
                counts.append(1 << fields[control["field"]]["width"])
    banks = min(counts, default=1)
    constants = (design.configuration or {}).get("constants", {})
    banks = min(banks, constants.get("ACCUMULATORS", banks))
    tile_bytes = problem.tile_m * problem.tile_n * problem.accumulator_bytes
    available = design.memory(mapping["operand_storage"])["bytes"]
    if mapping["result_storage"] == mapping["operand_storage"]:
        available -= tile_bytes
    if available <= 0 or banks < 1:
        return []
    resources = DenseResources(
        available,
        banks * tile_bytes,
        max_m_blocks=banks,
        max_n_blocks=banks,
        partial_output_tiles=True,
        partial_output_blocks=True,
    )
    return [asdict(block) for block in dense_blocks(problem, resources)]


def finite_matrix_plans(design, module):
    """Match the returned SSA and keep the reduction live through the last panel."""
    function = ir.entry_function(module)
    if (
        len(list(module.ops)) != 1
        or len(function.body.blocks) != 1
        or not isinstance(function.body.block.last_op, func.ReturnOp)
        or len(function.args) != 2
        or len(function.function_type.outputs) != 1
    ):
        return []
    ops = list(function.body.block.ops)
    positions = {op: i for i, op in enumerate(ops)}
    plans = []
    for name in design.software["mappings"]:
        recipe = widened_product_recipe(design, name)
        if not recipe:
            continue
        source = widened_matrix_witness(function, recipe, positions)
        if not source or not all(pure_tensor_op(op) for op in ops[:-1]):
            continue
        if dispatch := matrix_dispatch(design, name, source["logical_mnk"]):
            plans.append({**source, **dispatch})
    return plans


def matrix_dispatch(design, name, logical_mnk):
    """Return hardware choices for an ordered product, conditional on an exact SSA match."""
    recipe = widened_product_recipe(design, name)
    if not recipe:
        return None
    banned = forbidden(design)
    mapping = design.software["mappings"][name]
    m, n, k = logical_mnk
    tm, tn, tk = recipe["tile_mnk"]
    stages = {s["role"]: s for s in mapping["stages"] if s["instruction"] not in banned}
    required = {"load_weights", "first_product", "readout"}
    if k > tk:
        required.add("next_product")
    if not required <= stages.keys() or not mapping.get("weight_slots"):
        return None
    # widened_product_recipe checks the E4M3 and BF16 element widths.
    problem = DenseProblem(m, k, n, tm, tk, tn, 1, 1, 2)
    choices = _blocks(design, mapping, problem, stages)
    if not choices:
        return None
    mt, kt, nt = problem.tiles
    return {
        "rule": "ordered-matrix",
        "status": "conditional",
        "mapping": name,
        "tile_mnk": [tm, tn, tk],
        "grid_mnk": [mt, nt, kt],
        "stages": {role: stages[role]["instruction"] for role in sorted(required)},
        "blocks": choices,
        "requirements": [
            "raw E4M3 normals or signed zeros, weights stored in N by K order",
            "zero-pad incomplete panels and crop the logical M by N result",
            "start at positive zero and retain each BF16 accumulator in increasing K order",
            "round each step to nearest even, widen only the final BF16 word to FP32",
        ],
    }
