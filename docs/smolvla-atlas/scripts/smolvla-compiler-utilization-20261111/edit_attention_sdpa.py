p = "m2m/capture/atlas_native_e8m0.py"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    '''    """Replace exactly policy-listed source attention matmuls with native ops.

    The selected policy supplies source node IDs, site names, operand shapes,
    and fixed E8M0 codes. The returned program has new target arithmetic; its
    eager F32 result is a quality diagnostic, not an Atlas accumulator oracle.
    """''',
    '''    """Replace exactly policy-listed source attention matmuls with native ops.

    The selected policy supplies source node IDs, site names, operand shapes,
    and fixed E8M0 codes. The returned program has new target arithmetic; its
    eager F32 result is a quality diagnostic, not an Atlas accumulator oracle.

    Explicit QK/PV ``aten.matmul`` pairs use ``kind`` ``qk``/``pv``. A fused
    ``aten.scaled_dot_product_attention`` uses one ``kind: sdpa`` row with
    ``codes`` for q/k/p/v; only F32, unmasked, non-causal, dropout-free,
    non-GQA SDPA is admitted, and it becomes the math reference
    ``softmax(QK^T * scale) V`` with native QK and PV contractions.
    """''',
)
rep(
    """    nodes = [node for node in program.graph.nodes
             if node.op == "call_function" and node.target == torch.ops.aten.matmul.default]
    actual = {node.meta.get("_m2m_node_id") for node in nodes}
    if actual != set(selected):
        raise ValueError("attention policy does not cover the exact source matmul census")
    roles = {}
    graph = program.graph
    for node in nodes:
        row = selected[node.meta["_m2m_node_id"]]
        site, kind = row.get("site"), row.get("kind")""",
    """    nodes = [node for node in program.graph.nodes
             if node.op == "call_function" and node.target in (
                 torch.ops.aten.matmul.default, torch.ops.aten.scaled_dot_product_attention.default)]
    actual = {node.meta.get("_m2m_node_id") for node in nodes}
    if actual != set(selected):
        raise ValueError("attention policy does not cover the exact source matmul census")
    roles = {}
    graph = program.graph
    for node in nodes:
        row = selected[node.meta["_m2m_node_id"]]
        if node.target == torch.ops.aten.scaled_dot_product_attention.default:
            output = _native_sdpa(graph, node, row)
            roles.setdefault(row["site"], []).extend(("qk", "pv"))
            node.replace_all_uses_with(output)
            graph.erase_node(node)
            output.name = node.name
            continue
        site, kind = row.get("site"), row.get("kind")""",
)
rep(
    """def native_attention_view(""",
    '''def _quantize_operand(graph, anchor, source, code, site, role):
    """BF16 copy plus static E8M0 quantizer; returns the (codes, exponent) nodes."""
    stack = anchor.meta.get("nn_module_stack", {})
    bf16 = graph.call_function(torch.ops.aten._to_copy.default, (source,), {"dtype": torch.bfloat16})
    bf16.meta = {"val": source.meta["val"].to(torch.bfloat16), "nn_module_stack": stack}
    quant = graph.call_function(torch.ops.atlas.quantize_act.default,
                                (bf16, "static", "tensor", "ref", code - 127, "uint8", f"{site}:{role}", 1))
    quant.meta = {"val": (torch.empty_like(source.meta["val"], dtype=torch.uint8),
                          torch.empty((), dtype=torch.int32, device=source.meta["val"].device)),
                  "nn_module_stack": stack}
    parts = []
    for index in (0, 1):
        part = graph.call_function(operator.getitem, (quant, index))
        part.meta = {"val": quant.meta["val"][index], "nn_module_stack": stack}
        parts.append(part)
    return parts


_SDPA_ARGUMENTS = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")


def _native_sdpa(graph, node, row):
    """Rewrite one admitted SDPA as native QK, F32 scale and softmax, native PV."""
    import math

    bound = dict(zip(_SDPA_ARGUMENTS, node.args))
    if len(node.args) > len(_SDPA_ARGUMENTS) or set(bound) & set(node.kwargs):
        raise ValueError(f"attention SDPA has unexpected arguments: {node.name}")
    bound.update(node.kwargs)
    if set(bound) - {*_SDPA_ARGUMENTS, "scale", "enable_gqa"}:
        raise ValueError(f"attention SDPA has unexpected arguments: {node.name}")
    q, k, v = (bound.get(name) for name in ("query", "key", "value"))
    site, codes = row.get("site"), row.get("codes")
    values = tuple(getattr(value, "meta", {}).get("val") for value in (q, k, v, node))
    if (row.get("kind") != "sdpa" or not isinstance(site, str) or not site
            or bound.get("attn_mask") is not None or bound.get("dropout_p", 0.0) != 0.0
            or bound.get("is_causal", False) is not False or bound.get("enable_gqa", False) is not False
            or not isinstance(codes, dict) or set(codes) != {"q", "k", "p", "v"}
            or any(type(code) is not int or not 95 <= code <= 159 for code in codes.values())
            or any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32 for value in values)
            or [list(value.shape) for value in values] != [
                row.get("q_shape"), row.get("k_shape"), row.get("v_shape"), row.get("output_shape")]
            or values[0].ndim < 3 or values[0].shape[:-2] != values[1].shape[:-2]
            or values[1].shape[:-1] != values[2].shape[:-1] or values[0].shape[-1] != values[1].shape[-1]
            or values[3].shape != (*values[0].shape[:-1], values[2].shape[-1])):
        raise ValueError(f"attention SDPA source shape, role, options, or scale differs: {node.name}")
    scale = bound.get("scale")
    scale = 1.0 / math.sqrt(values[0].shape[-1]) if scale is None else scale
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or row.get("scale") != scale:
        raise ValueError(f"attention SDPA scale differs from selected policy: {node.name}")
    stack = node.meta.get("nn_module_stack", {})
    scores_val = torch.empty((*values[0].shape[:-1], values[1].shape[-2]), dtype=torch.float32)
    with graph.inserting_before(node):
        q_codes, q_exp = _quantize_operand(graph, node, q, codes["q"], site, "q")
        k_codes, k_exp = _quantize_operand(graph, node, k, codes["k"], site, "k")
        scores = graph.call_function(torch.ops.atlas.qk_matmul.default, (q_codes, q_exp, k_codes, k_exp))
        scores.meta = {"val": scores_val, "nn_module_stack": stack}
        scaled = graph.call_function(torch.ops.aten.mul.Tensor, (scores, scale))
        scaled.meta = {"val": scores_val.clone(), "nn_module_stack": stack}
        probs = graph.call_function(torch.ops.aten.softmax.int, (scaled, -1))
        probs.meta = {"val": scores_val.clone(), "nn_module_stack": stack}
        v_t = graph.call_function(torch.ops.aten.transpose.int, (v, -1, -2))
        v_t.meta = {"val": values[2].transpose(-1, -2), "nn_module_stack": stack}
        p_codes, p_exp = _quantize_operand(graph, node, probs, codes["p"], site, "p")
        v_codes, v_exp = _quantize_operand(graph, node, v_t, codes["v"], site, "v")
        output = graph.call_function(torch.ops.atlas.pv_matmul.default, (p_codes, p_exp, v_codes, v_exp, 0))
        output.meta = {"val": values[3], "nn_module_stack": stack}
    return output


def native_attention_view(''',
)
open(p, "w").write(s)
