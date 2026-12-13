"""Bounded two-product dispatches with one immutable operand tile kept in storage."""

from itertools import groupby, pairwise, product

from merlin.compiler.frontend.ir import integer_contraction


def product_groups(run):
    """Offer the whole compatible run and its adjacent pairs as bounded alternatives."""
    if len(run) >= 2:
        yield run
    if len(run) > 2:
        yield from pairwise(run)


def shared_operand_regions(design, ops, regions, *, limit):
    position = {op: i for i, op in enumerate(ops)}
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
        if any(v not in block.args and position.get(v.owner, len(ops)) >= first["ops"][0]
               for op in (left, right) for v in op.inputs):
            continue
        if any(position.get(use.operation, -1) < second["ops"][0] for use in left.results[0].uses):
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
                    "derivation": {"identity": "reuse_identical_ssa_operand", "operand": role,
                                   "constituent_roots": first["ops"] + second["ops"]},
                    "tile_storage": {"bytes": storage, "fits": True},
                    "original_sites": first["original_sites"]
                    + second["original_sites"],
                }
            )
    return results, True


def grouped_product_regions(ops, singles):
    """Group independent raw products by identical RHS (rows) or identical operand shapes (batch).

    Packing and output views are materialized in the surrounding host IR. This identity
    needs no persistent target storage; the mapping must already admit each raw dot.
    """
    from collections import defaultdict

    position = {op: i for i, op in enumerate(ops)}
    by_mapping = defaultdict(list)
    for row in singles:
        if len(row["ops"]) == 1 and not row["parameters"] and row["exit"] is not None:
            by_mapping[row["mapping"], row["exit"]].append(row)

    def merged(rows, mode):
        roots = [r["ops"][0] for r in rows]
        identity = "concatenate_rows_with_shared_rhs" if mode == "row_stack" else "independent_batch_products"
        return {
            **rows[0],
            "derivation": {"identity": identity, "constituent_roots": roots},
            "ops": roots,
            "parameters": {mode: "rhs" if mode == "row_stack" else len(rows)},
            "original_sites": sorted({s for r in rows for s in r["original_sites"]}),
        }

    def emit(run, mode):
        for group in product_groups(run):
            yield merged(group, mode)

    plumbing = {"arith.constant", "tensor.empty", "tensor.splat", "tensor.cast", "tensor.extract_slice",
                "tensor.collapse_shape", "tensor.expand_shape", "linalg.fill"}
    def scan(rows, mode):
        run = []
        last, first_user = -1, len(ops)
        signature = None
        for row in rows:
            root = row["ops"][0]
            op = ops[root]
            if len(op.inputs[0].type.get_shape()) != 2:
                yield from emit(run, mode)
                run = []
                continue
            key = op.inputs[1] if mode == "row_stack" else tuple(v.type for v in op.inputs)
            if run and (key != signature or first_user <= root
                        or any(x.name not in plumbing or (x.name == "linalg.fill" and not x.results)
                               for x in ops[last+1:root])):
                yield from emit(run, mode)
                run = []
            if not run:
                first_user = len(ops)
            run.append(row)
            first_user = min(first_user, min((position.get(u.operation, -1) for u in op.results[0].uses),
                                             default=len(ops)))
            last, signature = root, key
        yield from emit(run, mode)

    for rows in by_mapping.values():
        yield from scan(rows, "row_stack")
        yield from scan(rows, "batch_products")
