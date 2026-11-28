"""Bounded two-product dispatches with one immutable operand tile kept in storage."""

from itertools import groupby, pairwise, product

from merlin.compiler.frontend.ir import integer_contraction


def shared_operand_regions(design, ops, regions, *, limit):
    results = []
    singles = [region for region in regions if len(region["ops"]) == 1]
    groups = [list(group) for _, group in groupby(singles, key=lambda r: r["ops"][0])]
    # An intervening contraction precludes this straight-line two-tile rule.
    candidates = (pair for a, b in pairwise(groups) for pair in product(a, b))
    for first, second in candidates:
        if (
            first["mapping"] != second["mapping"]
            or len(first["ops"]) != 1
            or len(second["ops"]) != 1
        ):
            continue
        left, right = (ops[r["ops"][0]] for r in (first, second))
        if left is right or not all(integer_contraction(op) for op in (left, right)):
            continue
        if any(len(op.inputs[0].type.get_shape()) != 2 for op in (left, right)):
            continue
        block = left.parent_block()
        # A single dispatch may be moved to the first product when every input
        # already exists and the intervening operations have no visible effect.
        if any(v not in block.args for op in (left, right) for v in op.inputs):
            continue
        interval = ops[first["ops"][0] + 1 : second["ops"][0]]
        if any(
            op.name
            not in {"arith.constant", "tensor.empty", "tensor.splat", "linalg.fill"}
            or (op.name == "linalg.fill" and not op.results)
            for op in interval
        ):
            continue
        mapping = design.software["mappings"][first["mapping"]]
        storage = design.tile_storage(first["mapping"])["bytes"].copy()
        result_storage = mapping["result_storage"]
        m, n, _ = mapping["tile"]
        storage[result_storage] += (
            m
            * n
            * design.memory(result_storage)["row_bytes"]
            // design.memory(result_storage)["row_elements"]
        )
        if any(count > design.memory(name)["bytes"] for name, count in storage.items()):
            continue
        for index, role in enumerate(("lhs", "rhs")):
            if (
                role not in mapping.get("retained_inputs", ())
                or left.inputs[index] is not right.inputs[index]
            ):
                continue
            if len(results) == limit:
                return results, False
            results.append(
                {
                    "ops": first["ops"] + second["ops"],
                    "mapping": first["mapping"],
                    "exit": first["exit"],
                    "parameters": {"retain": role},
                    "tile_storage": {"bytes": storage, "fits": True},
                    "original_sites": first["original_sites"]
                    + second["original_sites"],
                }
            )
    return results, True
