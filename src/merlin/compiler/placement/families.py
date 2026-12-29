"""Describe legal alternatives by their scalar computation, boundary tensors and neighboring work."""

from math import prod

from merlin.common.digest import canonical_sha256 as digest


def _bytes(value):
    tensor = value.type
    return (prod(tensor.get_shape()) * tensor.element_type.width.data + 7) // 8


def _packing(ops, roots, parameters):
    """Logical concat payload before bufferization, independent of realized copies."""
    lhs = rhs = 0
    if parameters.keys() & {"row_stack", "batch_products", "row_batches"}:
        lhs = sum(_bytes(ops[i].inputs[0]) for i in roots)
    if parameters.keys() & {"column_stack", "batch_products", "row_batches"}:
        stride = parameters["row_batches"][0] if "row_batches" in parameters else 1
        rhs = sum(_bytes(ops[i].inputs[1]) for i in roots[::stride])
    return {"lhs": lhs, "rhs": rhs}


def _shape(op, inputs):
    def node(inst, env):
        nested = []
        for region in inst.regions:
            for block in region.blocks:
                local = env.copy()
                local.update((v, ("arg", len(env), j)) for j, v in enumerate(block.args))
                children = []
                for i, child in enumerate(block.ops):
                    children.append(node(child, local))
                    local.update((v, ("res", len(env), i, j)) for j, v in enumerate(child.results))
                nested.append(([str(v.type) for v in block.args], children))
        attrs = {k: str(v) for k, v in inst.attributes.items() if not k.startswith("prov.")}
        return (
            inst.name,
            {k: str(v) for k, v in inst.properties.items()},
            attrs,
            [(env.get(v), str(v.type)) for v in inst.operands],
            [str(v.type) for v in inst.results],
            nested,
        )

    return digest(node(op, {v: i for i, v in enumerate(dict.fromkeys(inputs))}))


def build_alternatives(ops, sites, menus, pairs, units):
    if not sites:
        return []
    block = ops[0].parent_block()
    names = {v: f"arg:{i}" for i, v in enumerate(block.args)}
    for i, op in enumerate(ops):
        names.update((v, f"op:{i}:{j}") for j, v in enumerate(op.results))
    operands, users, op_hash = {}, {v: [] for v in names}, {}
    for op in ops:
        explicit = list(op.operands)
        seen = set(explicit)
        captured = dict.fromkeys(
            v
            for child in op.walk()
            if child is not op
            for v in child.operands
            if v in names and v not in seen
        )
        operands[op] = [*explicit, *captured]
        for port, value in enumerate(operands[op]):
            users[value].append((port, op))
        op_hash[op] = _shape(op, operands[op])
    before = {v: digest(("arg", str(v.type))) for v in block.args}
    for i, op in enumerate(ops):
        producer = digest((op_hash[op], [] if i in sites else [before[v] for v in operands[op]]))
        for j, v in enumerate(op.results):
            before[v] = digest((producer, j))
    after = {}

    def uses(value):
        return digest(sorted((port, after[op]) for port, op in users[value]))

    for i in reversed(range(len(ops))):
        op = ops[i]
        after[op] = digest((op_hash[op], [] if i in sites else [uses(v) for v in op.results]))
    suffix = {v: uses(v) for v in names}

    def boundary(indices):
        members = {ops[i] for i in indices}
        inputs = dict.fromkeys(v for i in indices for v in operands[ops[i]] if v.owner not in members)
        outputs = [
            v for i in indices for v in ops[i].results if any(user not in members for _, user in users[v])
        ]
        return list(inputs), outputs

    def context(indices):
        inputs, outputs = boundary(indices)
        slots = {v: ("input", j) for j, v in enumerate(inputs)}
        body = []
        for row, i in enumerate(indices):
            op = ops[i]
            body.append((op_hash[op], [slots[v] for v in operands[op]]))
            slots.update((v, ("result", row, j)) for j, v in enumerate(op.results))
        return digest(
            {
                "inputs": [(str(v.type), before[v], suffix[v]) for v in inputs],
                "body": body,
                "outputs": [(slots[v], str(v.type), suffix[v]) for v in outputs],
            }
        )

    envelopes = {
        i: {i} | {j for rs in menus[i].values() for r in rs for j in r["ops"]} for i in sites
    }
    # A backend may support a fused form without supporting its isolated epilogues.
    # Compare all legal covers for the same roots over their common source span.
    groups = []
    group_envelopes = {}
    for unit, region in pairs:
        roots = tuple(region.get("derivation", {}).get("constituent_roots", region["ops"]))
        groups.append((roots, unit, region))
        group_envelopes.setdefault(roots, set()).update(region["ops"])
    comparisons = {}
    rows = []

    def add(roots, unit, variant, region):
        covered = region["ops"] if region is not None else list(roots)
        if roots not in comparisons:
            span = sorted({j for i in roots for j in envelopes[i]} | group_envelopes.get(roots, set()))
            comparisons[roots] = ({op: index for index, op in enumerate(span)}, context(span))
        envelope, comparison = comparisons[roots]
        ins, outs = boundary(covered)
        signature = {
            "comparison": comparison,
            "unit": unit,
            "design": units.get(unit),
            "input_types": [str(v.type) for v in ins],
            "output_types": [str(v.type) for v in outs],
        }
        if region is not None:
            signature.update(
                {k: region[k] for k in ("mapping", "exit", "tile_storage", "fields", "contract_sha256")
                 if k in region}
            )
            signature["parameters"] = {
                k: True if k == "bias_argument" else v for k, v in region["parameters"].items()
            }
            signature["members"] = [envelope[i] for i in covered]
            if len(roots) > 1:
                signature["concat_bytes"] = _packing(ops, roots, region["parameters"])
                if region.get("derivation", {}).get("insert_before_first"):
                    signature["insert_before_first"] = True
            if region["parameters"].get("retain") == "rhs":
                signature["reused_weight_bytes"] = (len(roots) - 1) * _bytes(ops[roots[0]].inputs[1])
        family = digest(signature)
        inputs = set(ins)
        rows.append(
            {
                "id": digest((roots, unit, variant, family)),
                "family": family,
                "comparison": comparison,
                "sites": [sites[i].site for i in roots],
                "ops": list(covered),
                "unit": unit,
                "variant": variant,
                "region": region,
                "inputs": [names[v] for v in ins],
                "outputs": [names[v] for v in outs],
                "input_edges": [
                    {"operation": op, "operand": port, "value": names[value]}
                    for op in covered for port, value in enumerate(ops[op].operands)
                    if value in inputs
                ],
                "signature": signature,
            }
        )

    for i in sites:
        host = next((row for row in sites[i].alternatives if row["unit"] == "host"), None)
        if host is not None:
            proof = (None if sites[i].kind != "bound_tile" else
                     {"ops": [i], "mapping": host["mapping"], "contract_sha256": host["contract_sha256"],
                      "parameters": {}})
            add((i,), "host", None, proof)
        for unit, options in menus[i].items():
            for variant, region in enumerate(options):
                add((i,), unit, variant, region)
    for roots, unit, region in groups:
        add(roots, unit, None, region)
    return rows
