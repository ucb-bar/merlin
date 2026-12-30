"""Discover legal ways to group independent products and reuse operands."""

from collections import defaultdict
from itertools import groupby

from xdsl.traits import is_side_effect_free

from merlin.compiler.discovery.matrix_views import matrix_key
from merlin.compiler.frontend.ir import integer_contraction


def scaled_shared_regions(design, ops, singles):
    """Keep each exact epilogue and group independent, equal-shape scaled products."""

    position = {op: i for i, op in enumerate(ops)}
    groups = defaultdict(list)
    for row in singles:
        params = row["parameters"]
        if not isinstance(params.get("scale"), float) or params.keys() - {"scale", "relu"}:
            continue
        root = row["ops"][0]
        lhs, rhs = ops[root].inputs
        if len(lhs.type.get_shape()) != 2:
            continue
        signature = (row["mapping"], row["exit"], rhs, lhs.type,
                     float(params["scale"]).hex(), params.get("relu", False))
        groups[signature].append(row)

    def candidates(rows):
        rows.sort(key=lambda row: row["ops"][0])
        mapping = rows[0]["mapping"]
        spec = design.software["mappings"][mapping]
        acc = spec["result_storage"]
        storage = design.tile_storage(mapping)["bytes"].copy()
        capacity = design.memory(acc)["bytes"] // storage[acc] if "rhs" in spec.get("retained_inputs", ()) else 0
        if any(size > design.memory(memory)["bytes"] for memory, size in storage.items()):
            return
        for length in range(2, len(rows) + 1):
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
                group = {**members[0], "ops": indices, "products": members,
                         "original_sites": sorted({site for row in members for site in row["original_sites"]})}
                if length <= capacity:
                    yield {
                        **group, "parameters": {**group["parameters"], "retain": "rhs"},
                        "derivation": {"identity": "reuse_identical_ssa_operand", "operand": "rhs",
                                       "constituent_roots": roots},
                        "tile_storage": {"bytes": storage | {acc: storage[acc] * length}, "fits": True},
                    }
                # A single tiled projection can stream the stacked rows. Its
                # pointwise readout commutes with splitting along M. Keep
                # independently recorded conversion sites on the original path.
                if not any("prov.int8_conversion" in op.attributes for op in inside):
                    yield {
                        **group, "parameters": {**group["parameters"], "row_stack": "rhs"},
                        "derivation": {"identity": "concatenate_rows_with_shared_rhs",
                                       "constituent_roots": roots},
                    }

    for rows in groups.values():
        yield from candidates(rows)


def _runs(ops, singles, role):
    """Enumerate contiguous independent windows with a legal insertion point.

    Delay products to the last root when all users allow it. If a host
    consumer needs a result earlier, bring the products forward only when
    their actual inputs dominate the first root. Zero seeds are rebuilt.
    """
    position = {op: i for i, op in enumerate(ops)}
    buckets = defaultdict(list)
    for row in singles:
        if len(row["ops"]) != 1 or row["parameters"] or row["exit"] is None:
            continue
        root = row["ops"][0]
        op = ops[root]
        if integer_contraction(op) and len(op.inputs[0].type.get_shape()) == 2:
            key = op.inputs[role] if role is not None else tuple(v.type for v in op.inputs)
            buckets[row["mapping"], row["exit"], key].append(row)

    for rows in buckets.values():
        for start, first in enumerate(rows[:-1]):
            anchor = last = first["ops"][0]
            earliest_use = len(ops)
            latest_input = -1
            for stop in range(start, len(rows)):
                root = rows[stop]["ops"][0]
                op = ops[root]
                if stop > start and (root <= last or any(
                    not is_side_effect_free(other) for other in ops[last + 1:root]
                )):
                    break
                last = root
                for value in op.inputs:
                    if value.owner is not op.parent_block():
                        latest_input = max(latest_input, position.get(value.owner, len(ops)))
                for use in op.results[0].uses:
                    earliest_use = min(earliest_use, position.get(use.operation, -1))
                if stop == start:
                    continue
                early = earliest_use <= root
                if earliest_use <= anchor or (early and latest_input >= anchor):
                    break
                yield rows[start:stop + 1], early


def _insertion(early):
    return {"insert_before_first": True} if early else {}


def shared_operand_regions(design, ops, regions):
    """Retain a declared input over as many live accumulator tiles as fit."""
    results = []
    for index, role in enumerate(("lhs", "rhs")):
        allowed = [r for r in regions if role in design.software["mappings"][r["mapping"]].get("retained_inputs", ())]
        for rows, early in _runs(ops, allowed, index):
            first = rows[0]
            mapping = design.software["mappings"][first["mapping"]]
            acc = mapping["result_storage"]
            storage = first["tile_storage"]["bytes"].copy()
            m, n, _ = mapping["tile"]
            reduction = design.numerics["reductions"][mapping["reduction"]]
            bits = design.numerics["formats"][reduction["accumulator"]]["bits"]
            storage[acc] += ((m * n * bits + 7) // 8) * (len(rows) - 1)
            if any(size > design.memory(name)["bytes"] for name, size in storage.items()):
                continue
            roots = [r["ops"][0] for r in rows]
            results.append({
                **first, "ops": roots, "parameters": {"retain": role},
                "derivation": {"identity": "reuse_identical_ssa_operand", "operand": role,
                               "constituent_roots": roots, **_insertion(early)},
                "tile_storage": {"bytes": storage, "fits": True},
                "original_sites": [site for row in rows for site in row["original_sites"]],
            })
    return results


def grouped_product_regions(ops, singles):
    """Packing needs no persistent target storage. Each raw dot must be legal."""
    keys = {}

    def weight_key(root):
        if root not in keys:
            keys[root] = matrix_key(ops[root].inputs[1])
        return keys[root]

    modes = (
        ("row_stack", 1, "concatenate_rows_with_shared_rhs"),
        ("column_stack", 0, "concatenate_columns_with_shared_lhs"),
        ("batch_products", None, "independent_batch_products"),
    )
    for mode, role, identity in modes:
        for rows, early in _runs(ops, singles, role):
            roots = [r["ops"][0] for r in rows]
            parameter = len(rows) if role is None else ("lhs", "rhs")[role]
            candidate = {
                **rows[0], "ops": roots, "parameters": {mode: parameter},
                "derivation": {"identity": identity, "constituent_roots": roots, **_insertion(early)},
                "original_sites": sorted({s for r in rows for s in r["original_sites"]}),
            }
            yield candidate
            if mode == "batch_products" and len(rows) >= 4:
                sizes = [sum(1 for _ in group) for _, group in groupby(roots, key=weight_key)]
                if len(sizes) >= 2 and sizes[0] >= 2 and len(set(sizes)) == 1:
                    yield {
                        **candidate, "parameters": {"row_batches": sizes},
                        "derivation": {**candidate["derivation"], "identity": "batch_row_stacks_with_shared_rhs"},
                    }
