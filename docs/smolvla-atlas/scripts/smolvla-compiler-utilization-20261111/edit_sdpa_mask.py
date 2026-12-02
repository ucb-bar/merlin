p = "m2m/capture/atlas_native_e8m0.py"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    """_SDPA_ARGUMENTS = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")
""",
    '''_SDPA_ARGUMENTS = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")


def _constant_all_true(mask, shape) -> bool:
    """Evaluate an input-independent Boolean mask subgraph; True iff it keeps every score.

    The closure may contain only deterministic ATen calls and literals: no
    placeholders (inputs, parameters, buffers), attributes or seeded random
    ops. The mask must broadcast to the score shape without enlarging it.
    """
    order, pending, seen = [], [mask], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if (node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload)
                or torch.Tag.nondeterministic_seeded in node.target.tags
                or node.target._schema.is_mutable):
            return False
        order.append(node)
        for value in (*node.args, *node.kwargs.values()):
            for item in (value if isinstance(value, (list, tuple)) else (value,)):
                if isinstance(item, torch.fx.Node):
                    pending.append(item)
    graph_order = {node: index for index, node in enumerate(mask.graph.nodes)}
    values = {}

    def load(value):
        if isinstance(value, torch.fx.Node):
            return values[value]
        if isinstance(value, (list, tuple)):
            return type(value)(load(item) for item in value)
        return value

    with torch.no_grad():
        for node in sorted(order, key=graph_order.__getitem__):
            values[node] = node.target(*load(node.args), **load(node.kwargs))
    result = values[mask]
    if not isinstance(result, torch.Tensor) or result.dtype != torch.bool:
        return False
    try:
        if torch.broadcast_shapes(result.shape, shape) != tuple(shape):
            return False
    except RuntimeError:
        return False
    return bool(result.all())
''',
)
rep(
    """    q, k, v = (bound.get(name) for name in ("query", "key", "value"))
    site, codes = row.get("site"), row.get("codes")
    values = tuple(getattr(value, "meta", {}).get("val") for value in (q, k, v, node))
    if (row.get("kind") != "sdpa" or not isinstance(site, str) or not site
            or bound.get("attn_mask") is not None or bound.get("dropout_p", 0.0) != 0.0""",
    """    q, k, v = (bound.get(name) for name in ("query", "key", "value"))
    site, codes = row.get("site"), row.get("codes")
    values = tuple(getattr(value, "meta", {}).get("val") for value in (q, k, v, node))
    mask = bound.get("attn_mask")
    # A constant all-true Boolean mask keeps every score: masked_fill and the
    # empty-row guard of the SDPA math reference are both identities.
    mask_policy = "none" if mask is None else "constant_all_true"
    if (mask is not None and (not isinstance(mask, torch.fx.Node) or any(
            not isinstance(value, torch.Tensor) for value in values[:2])
            or not _constant_all_true(mask, (*values[0].shape[:-1], values[1].shape[-2])))):
        raise ValueError(f"attention SDPA mask is not a provably all-true constant: {node.name}")
    if (row.get("kind") != "sdpa" or not isinstance(site, str) or not site
            or row.get("attn_mask", "none") != mask_policy or bound.get("dropout_p", 0.0) != 0.0""",
)
rep(
    """        node.replace_all_uses_with(output)
        graph.erase_node(node)
        output.name = node.name  # Keep ExportedProgram output signature targets stable.""",
    """        node.replace_all_uses_with(output)
        graph.erase_node(node)
        output.name = node.name  # Keep ExportedProgram output signature targets stable.
    graph.eliminate_dead_code()""",
)
open(p, "w").write(s)
