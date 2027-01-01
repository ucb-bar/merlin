"""Describe SSA region boundaries and host/device choices for one prepared program."""

from collections import defaultdict

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from . import discover


def analyze_dispatch(design, text, deployed_sites=(), *, limit=256):
    """Discover candidates and classify their boundaries on the same parsed SSA graph."""
    module = ir.parse(text)
    found = discover(design, module, limit=limit)
    return _describe(text, module, found, deployed_sites)


def placement_space(text, found, deployed_sites=()):
    """Describe a previously discovered report for the same prepared source text."""
    return _describe(text, ir.parse(text), found, deployed_sites)


def _describe(text, module, found, deployed_sites):
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    names = {arg: f"arg:{i}" for i, arg in enumerate(block.args)}
    for i, op in enumerate(ops):
        names.update({v: f"op:{i}:{j}" for j, v in enumerate(op.results)})
    regions = found["regions"]
    membership = [[] for _ in ops]
    # Partition indices address the contraction list only. Preserve alternatives
    # from the other searches without changing the meaning of those indices.
    candidates = [defaultdict(list) for _ in ops]
    for section in ("regions", "direct_convolutions", "grouped_products", "float_products", "elementwise", "moves"):
        for index, region in enumerate(found.get(section, ())):
            for i in region["ops"]:
                candidates[i][section].append(index)
    boundaries = []
    for rid, region in enumerate(regions):
        members = {ops[i] for i in region["ops"]}
        inputs, outputs = set(), set()
        for i in region["ops"]:
            membership[i].append(rid)
            for v in ops[i].operands:
                if v.owner not in members:
                    inputs.add(names[v])
            for v in ops[i].results:
                if any(u.operation not in members for u in v.uses):
                    outputs.add(names[v])
        boundaries.append({"inputs": sorted(inputs), "outputs": sorted(outputs)})

    # Use an enumerated legal partition. The comparison is descriptive and has no cost model.
    def coverage(plan):
        return len({i for r in plan for i in regions[r]["ops"]}), -len(plan)

    chosen = max(found["partitions"], key=coverage)
    operations = []
    site_ops = defaultdict(list)
    selected_ids = set(chosen)
    for i, op in enumerate(ops):
        selected = [r for r in membership[i] if r in selected_ids]
        if selected:
            status = "device_candidate"
        elif candidates[i]:
            status = "host_by_choice"
        elif op.name in {"arith.constant", "tensor.empty", "func.return"}:
            status = "ir_plumbing"
        else:
            status = "host_under_current_rules"
        sites = [a.data for a in op.attributes.get("prov.original_sites", ())]
        for site in sites:
            site_ops[site].append(i)
        operations.append(
            {
                "index": i,
                "op": op.name,
                "regions": membership[i],
                "candidate_sections": dict(candidates[i]),
                "selected_regions": selected,
                "placement": status,
                "inputs": [names[v] for v in op.operands],
                "results": [{"value": names[v], "type": str(v.type)} for v in op.results],
                "body_ops": sorted({x.name for x in op.walk() if x is not op}),
                "sites": sites,
            }
        )
    sites = [
        {
            "site": row["site"],
            "overload": row["overload"],
            "operations": site_ops[row["site"]],
        }
        for row in deployed_sites
    ]
    return {
        "schema": "merlin.dispatch_space",
        "prepared_sha256": sha256_text(text),
        "arguments": [{"value": names[v], "type": str(v.type)} for v in block.args],
        "candidates": found,
        "region_boundaries": boundaries,
        "illustrative_partition": chosen,
        "operations": operations,
        "deployed_sites": sites,
    }
