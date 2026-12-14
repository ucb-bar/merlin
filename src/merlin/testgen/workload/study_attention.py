"""Export compact attention graphs at derived Q/K/V and mask boundaries."""

from pathlib import Path

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.testgen.workload.study_geometry import attention_batch_cases, attention_candidates


def _bounded_cases(report):
    tiles = {row["mapping"]: row["logical_tile_mkn"] for row in report["functional_mapping_contracts"]
             if "logical_tile_mkn" in row}
    for row in report["application_precision_candidates"]:
        if row["family"] != "qk":
            continue
        tm, tk, tn = tiles[row["mapping"]]
        for origin in row["origins"]:
            product = origin["products"]
            m, k, n = product["mkn"]
            product = {**product, "mkn": [min(m, tm), min(k, tk), min(n, tn)],
                       "value_width": min(product["value_width"], tn)}
            widths = {"query": tm, "context": tn, "qk_feature": tk, "value_feature": tn}
            for case in attention_candidates(product, (tm, tk, tn)):
                if case["extent"] in {1, widths[case["axis"]] + 1}:
                    yield case, origin, row["mapping"]
            if product.get("mask") is None:
                for batch in attention_batch_cases(product):
                    changed = product | {name: batch[name] for name in ("batch_q", "batch_k", "batch_v")}
                    example = next(case for case in attention_candidates(changed, (tm, tk, tn)) if case["qk_mkn"] == changed["mkn"])
                    yield example | {"axis": "kv_heads", "extent": batch["kv_heads"]}, origin, row["mapping"]


def _inputs(case, seed):
    import torch

    generator = torch.Generator().manual_seed(seed)
    # Retain observed head grouping. Cap the independent batch extent so this
    # witness represents a shape regime instead of materializing a model phase.
    shapes = [list(map(int, case[key])) for key in ("q", "k", "v")]
    if any(len(shape) != len(shapes[0]) for shape in shapes):
        raise ValueError("mixed-rank attention needs an explicit broadcast witness")
    if len(shapes[0]) > 3:
        for shape in shapes:
            shape[:-3] = [1] * (len(shape) - 3)
    args = tuple(torch.randn(shape, generator=generator) for shape in shapes)
    mask = case.get("mask")
    if mask is not None:
        mask_shape = list(map(int, mask))
        if len(mask_shape) > 3:
            mask_shape[:-3] = [1] * (len(mask_shape) - 3)
        if case["mask_dtype"] == "torch.bool":
            mask = torch.rand(mask_shape, generator=generator) < 0.8
            mask[..., 0] = True
        else:
            mask = -torch.rand(mask_shape, generator=generator)
        args += (mask,)
    return args


def emit_attention(design, report, destination):
    """Run the actual ATen attention graph and check its lowering with the CPU oracle."""
    import torch

    from merlin.testgen.support.generate import capture_operator
    from merlin.verification.numerical import FloatPolicy

    class Attention(torch.nn.Module):
        def __init__(self, causal, grouped):
            super().__init__()
            self.causal, self.grouped = causal, grouped

        def forward(self, q, k, v, mask=None):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=self.causal, enable_gqa=self.grouped,
            )

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cases = {}
    for case, origin, mapping in _bounded_cases(report):
        identity = {key: val for key, val in case.items() if key not in {"axis", "extent", "source_layout"}}
        key = canonical_sha256(identity)
        row = cases.setdefault(key, {"case": case, "origins": [], "obligations": set(), "mappings": set()})
        source = {k: v for k, v in origin.items() if k != "products"}
        if source not in row["origins"]:
            row["origins"].append(source)
        row["mappings"].add(mapping)
        row["obligations"].add(f"{case['axis']}:{case['extent']}")
    rows = []
    for index, (key, row) in enumerate(sorted(cases.items())):
        case = row["case"]
        row["obligations"] = sorted(row["obligations"])
        row["mappings"] = sorted(row["mappings"])
        try:
            args = _inputs(case, int(key[:16], 16))
            q, k, _ = args[:3]
            grouped = q.ndim >= 3 and q.shape[-3] != k.shape[-3]
            row["input_shapes"] = [list(x.shape) for x in args]
            arrays = tuple(x.numpy() for x in args)
            observed = capture_operator(destination, design, {
                "mapping": row["mappings"][0], "source": "operator_family", "form": "attention",
                "overload": "aten.scaled_dot_product_attention.default", "device_execution": "unverified",
            }, Attention(case["causal"], grouped), args, arrays, index, float_policy=FloatPolicy())
            row.update(observed)
            if row.get("interface_comparison") is not None:
                row["placement"] = "device_candidate" if row.get("regions") or row.get("groups") else "host"
        except (TypeError, ValueError, RuntimeError) as error:
            row.update(status="refused", reason=str(error))
        rows.append(row)
    receipt = {"schema": "merlin.study.attention.v1", "study_panel_sha256": canonical_sha256(report), "cases": rows}
    write_pretty_json(destination / "attention.json", receipt)
    return receipt
