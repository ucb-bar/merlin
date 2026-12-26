"""Discover legal ways to group independent products and reuse operands."""

from itertools import groupby, pairwise, product

from merlin.compiler.discovery.matrix_views import matrix_key
from merlin.compiler.frontend.ir import integer_contraction


def scaled_shared_regions(design, ops, singles):
    """Keep each exact epilogue and group independent, equal-shape scaled products."""
    from collections import defaultdict
    from xdsl.traits import is_side_effect_free

    position = {op: i for i, op in enumerate(ops)}
    groups = defaultdict(list)
    for row in singles:
        params = row["parameters"]
        if not isinstance(params.get("scale"), float) or params.keys() - {"scale", "relu"}:
            continue
        root = row["ops"][0]
        lhs, rhs = ops[root].inputs
        mapping = design.software["mappings"][row["mapping"]]
        if len(lhs.type.get_shape()) != 2 or "rhs" not in mapping.get("retained_inputs", ()):
            continue
        signature = (row["mapping"], row["exit"], rhs, lhs.type,
                     float(params["scale"]).hex(), params.get("relu", False))
        groups[signature].append(row)

    def candidates(rows):
        rows.sort(key=lambda row: row["ops"][0])
        # A finite accumulator bounds useful cover length before enumeration.
        mapping = rows[0]["mapping"]
        acc = design.software["mappings"][mapping]["result_storage"]
        storage = design.tile_storage(mapping)["bytes"].copy()
        capacity = design.memory(acc)["bytes"] // storage[acc]
        if any(size > design.memory(memory)["bytes"] for memory, size in storage.items()):
            return
        for length in range(2, min(len(rows), capacity) + 1):
            for start in range(len(rows) - length + 1):
                members = rows[start:start + length]
                roots = [row["ops"][0] for row in members]
                # A root can have several equivalent discovery paths.
                if len(set(roots)) != length:
                    continue
                indices = sorted({i for row in members for i in row["ops"]})
                if sum(len(row["ops"]) for row in members) != len(indices):
                    continue
                inside = {ops[i] for i in indices}
                end = indices[-1]
                outputs = {ops[row["ops"][-1]].results[0] for row in members}
                if any(v.owner in inside for root in roots for v in ops[root].inputs):
                    continue
                if any(result not in outputs or position.get(use.operation, -1) < end
                       for op in inside for result in op.results for use in result.uses
                       if use.operation not in inside):
                    continue
                if any(not is_side_effect_free(op) for op in ops[indices[0]:end] if op not in inside):
                    continue
                live = storage | {acc: storage[acc] * length}
                yield {
                    **members[0], "ops": indices, "products": members,
                    "parameters": {**members[0]["parameters"], "retain": "rhs"},
                    "derivation": {"identity": "reuse_identical_ssa_operand", "operand": "rhs",
                                   "constituent_roots": roots},
                    "tile_storage": {"bytes": live, "fits": True},
                    "original_sites": sorted({site for row in members for site in row["original_sites"]}),
                }

    for rows in groups.values():
        yield from candidates(rows)


def shared_operand_regions(design, ops, regions):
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
    return results


def grouped_product_regions(ops, singles):
    """Group independent raw products by a shared RHS, shared LHS, or equal operand shapes.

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
        identities = {
            "row_stack": ("concatenate_rows_with_shared_rhs", "rhs"),
            "column_stack": ("concatenate_columns_with_shared_lhs", "lhs"),
            "batch_products": ("independent_batch_products", len(rows)),
        }
        identity, parameter = identities[mode]
        return {
            **rows[0],
            "derivation": {"identity": identity, "constituent_roots": roots},
            "ops": roots,
            "parameters": {mode: parameter},
            "original_sites": sorted({s for r in rows for s in r["original_sites"]}),
        }

    def emit(run, mode):
        if len(run) >= 2:
            yield merged(run, mode)
        for length in range(2, len(run)):
            for start in range(len(run) - length + 1):
                yield merged(run[start:start + length], mode)

    def row_batches(run):
        if len(run) < 4:
            return
        keys = (matrix_key(ops[row["ops"][0]].inputs[1]) for row in run)
        groups = [sum(1 for _ in group) for _, group in groupby(keys)]
        if len(groups) < 2 or len(set(groups)) != 1 or groups[0] < 2:
            return
        candidate = merged(run, "batch_products")
        candidate["parameters"] = {"row_batches": groups}
        candidate["derivation"]["identity"] = "batch_row_stacks_with_shared_rhs"
        yield candidate

    plumbing = {"arith.constant", "tensor.empty", "tensor.splat", "tensor.cast", "tensor.extract_slice",
                "tensor.collapse_shape", "tensor.expand_shape", "linalg.fill"}

    def options(run, mode):
        yield from emit(run, mode)
        if mode == "batch_products":
            yield from row_batches(run)

    def scan(rows, mode):
        run = []
        last, first_user = -1, len(ops)
        signature = None
        for row in rows:
            root = row["ops"][0]
            op = ops[root]
            if len(op.inputs[0].type.get_shape()) != 2:
                yield from options(run, mode)
                run = []
                continue
            key = {"row_stack": op.inputs[1], "column_stack": op.inputs[0],
                   "batch_products": tuple(v.type for v in op.inputs)}[mode]
            if run and (key != signature or first_user <= root
                        or any(x.name not in plumbing or (x.name == "linalg.fill" and not x.results)
                               for x in ops[last+1:root])):
                yield from options(run, mode)
                run = []
            if not run:
                first_user = len(ops)
            run.append(row)
            first_user = min(first_user, min((position.get(u.operation, -1) for u in op.results[0].uses),
                                             default=len(ops)))
            last, signature = root, key
        yield from options(run, mode)

    for rows in by_mapping.values():
        yield from scan(rows, "row_stack")
        yield from scan(rows, "column_stack")
        yield from scan(rows, "batch_products")
