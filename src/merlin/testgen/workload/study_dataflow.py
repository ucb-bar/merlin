"""Find decomposed attention and live tensor dependencies in saved PyTorch FX."""

from merlin.testgen.workload.study_geometry import matmul_geometry


def _tensor_names(value):
    if isinstance(value, dict):
        if isinstance(value.get("as_tensor"), dict):
            yield value["as_tensor"]["name"]
        else:
            for child in value.values():
                yield from _tensor_names(child)
    elif isinstance(value, list):
        for child in value:
            yield from _tensor_names(child)


def attention_chains(nodes, sites):
    """Join two products only when the score flows through softmax to the left input of the second."""
    source = {row["site"]: row for row in sites}
    paths, chains = {}, []
    intermediates = {"alias", "clone", "expand", "reshape", "view", "to", "_to_copy", "contiguous",
                     "mul", "div", "add", "masked_fill", "where", "softmax", "_softmax", "transpose", "permute",
                     "unsqueeze", "squeeze", "dequantize_per_tensor", "dequantize_per_channel"}
    matmul = {"matmul", "linalg_matmul", "mm", "bmm", "_int_mm"}
    for node in nodes:
        target = node["target"].removeprefix("torch.ops.").split(".")
        if len(target) != 3 or target[0] not in {"aten", "quantized_decomposed"}:
            continue
        operator = target[1]
        operands = list(_tensor_names(node.get("inputs", [])))
        outputs = list(_tensor_names(node.get("outputs", [])))
        if len(outputs) != 1 or not operands:
            continue
        result, = outputs
        if operator in intermediates:
            dependencies = {paths[v] for v in operands if v in paths}
            roots = {root for root, _ in dependencies}
            if len(roots) == 1:
                root, = roots
                paths[result] = (root, operator in {"softmax", "_softmax"} or any(soft for _, soft in dependencies))
            continue
        if operator not in matmul or result not in source:
            continue
        prior = paths.get(operands[0])
        if prior is not None and prior[1]:
            root = prior[0]
            try:
                qk, pv = (matmul_geometry(*(t["shape"] for t in source[name]["args"][:2])) for name in (root, result))
            except (IndexError, TypeError, ValueError, KeyError):
                qk = pv = None
            if qk is not None and pv["mkn"][:2] == [qk["mkn"][0], qk["mkn"][2]]:
                batches = [tensor["shape"][:-2] for tensor in (*source[root]["args"][:2], source[result]["args"][1])]
                chains.append({"kind": "qk", "mkn": qk["mkn"], "value_width": pv["mkn"][2],
                               **dict(zip(("batch_q", "batch_k", "batch_v"), (list(map(int, axes)) for axes in batches), strict=True)),
                               "sites": [root, result], "origin": "exported_fx_softmax_dependency"})
        paths[result] = (result, False)
    return chains
