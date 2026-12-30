"""Derive shape and layout obligations from tensor signatures and mapping geometry."""

from itertools import combinations
from math import prod

AXES = ("m", "k", "n")
MAX_PROBE_MACS = 16_777_216
MAX_TILE_CALLS = 512  # Each step becomes a separate call in an unrolled PyTorch export.


def stripe_probes(tile, capacity, width):
    """Probe repeated activation loads when the RHS spills past one local stripe.

    Units are INT8 elements. Keep two full transfers' worth of columns in B
    and choose K so that B alone fills the operand store. A complete tile
    of A then forces a second stripe. The row transition changes whether
    one bank of A rows suffices. These are input geometries, not a schedule.
    """
    m, k, n = tile
    if width < n or width % n:
        return ()
    columns = 2 * width
    depth = capacity // (columns * k) * k
    if depth <= width or depth * (columns + m) <= capacity:
        return ()
    if depth * (width + 2 * m) > capacity:
        return ()
    return tuple((rows, depth, columns) for rows in sorted({1, m, m + 1}))


def dense_probes(design, mapping):
    """Cross one output tile with row-sized inputs, then stream a long, narrow reduction."""
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot

    spec = design.software["mappings"][mapping]
    movers = design.software["transfers"]
    if spec["operation"] != "matmul" or len(movers) != 1:
        return {}
    mover, = movers.values()
    m, n, k = spec["tile"]
    # The signed-dot contract below requires byte operands. Size the long K
    # for a pair of full-width operand strips in the declared operand store.
    width = mover["load"]["max_row_bytes"]
    capacity = design.memory(spec["operand_storage"])["bytes"]
    depth = capacity // (2 * width * k) * k
    shapes = [(rows, width, width) for rows in (m - 1, m, m + 1) if rows > 0]
    if depth > width:
        shapes.append((1, depth, n + 1))
    shapes.extend(stripe_probes((m, k, n), capacity, width))
    legal = {length for length in {s[1] for s in shapes} if bounded_signed_dot(design, mapping, length)}
    return {f"{mapping}:{'x'.join(map(str, shape))}": shape for shape in shapes if shape[1] in legal}


def tile_grid(shape, tile):
    """Count physical tiles on each axis of an M, K, N problem."""
    return tuple((x + t - 1) // t for x, t in zip(shape, tile, strict=True))


def fits_probe(grid, tile):
    return prod(grid) <= MAX_TILE_CALLS and prod(grid) * prod(tile) <= MAX_PROBE_MACS


def seeded_probes(design, mapping, signature):
    """Probe reuse across an output grid and the first K step past operand capacity."""
    if not signature or not signature.seeded_fp8 or not design.tile_storage(mapping)["fits"]:
        return {}
    m, n, k = signature.mnk
    spec = design.software["mappings"][mapping]
    lhs, out = spec["operand_storage"], spec["result_storage"]
    operands = design.memory(lhs)["bytes"]
    results = design.memory(out)["bytes"]
    if lhs == out:
        # Reserve a live BF16 result when operands and results share a store.
        operands -= 2 * m * n
        results -= (m + n) * k
    pairs = operands // ((m + n) * k)
    capacity = results // (2 * m * n)
    # Cross the storage boundary first with a pair of K strips, then with
    # just the activations while the output grid exceeds the result store.
    rows = min(2, capacity) * m
    depth = (operands // (rows * k) + 1) * k
    return {
        "shared_rhs": (2 * m, k, n),
        "reduction_tail": (2 * m - 1, 2 * k + 1, max(1, n - 1)),
        "operand_pressure": (m, (pairs + 1) * k, n),
        "shared_lhs_pressure": (rows, depth, (capacity + 1) * n),
    }


def connected_lanes(design, mapping):
    """Full-tile consumers of a matrix readout on an admitted hardware path."""
    from merlin.contracts.dataflow import handoffs
    from merlin.contracts.isa.policy import forbidden, instruction_uses

    flow = design.software.get("dataflow")
    product = design.software["mappings"][mapping]
    readout = product.get("result", {}).get("readout", {}).get("dtype")
    if not flow or not readout:
        return
    banned = forbidden(design)
    if banned.keys() & instruction_uses(design, mapping).keys():
        return
    rows, columns, _ = product["tile"]
    for name, lane in sorted(design.software.get("elementwise_mappings", {}).items()):
        if (not handoffs(flow, {mapping}, {name}) or lane.get("columns") != columns
                or lane.get("max_rows") != rows or banned.keys() & instruction_uses(design, name).keys()):
            continue
        rule = design.numerics["elementwise"][lane["semantics"]]
        if design.numerics["formats"][rule["format"]].get("name") == readout:
            yield name, lane, rule


def returns_seed(design, mapping, consumer):
    """A full-tile consumer can supply a continuation on a declared return path."""
    from merlin.contracts.dataflow import handoffs

    return bool(handoffs(design.software["dataflow"], {consumer}, {mapping}))


def rectifier(design, mapping, signature):
    """Find a connected BF16 lane equivalent to clamping signed words at zero."""
    import numpy as np

    from merlin.contracts.numerics.elementwise import unary_words

    if signature.result != "bf16":
        return None
    for name, _, rule in connected_lanes(design, mapping):
        if rule["rounding"] != "function":
            continue
        try:
            words = unary_words(design.numerics, rule)
        except ValueError:
            continue
        if words == np.arange(1 << 16, dtype="<u2").view("<i2").clip(min=0).tobytes():
            return name
    return None


def readout_name(mapping, shape):
    return f"int8_{mapping}_{'x'.join(map(str, shape))}"


def readout_probes(design, mapping):
    """A native tile and a joint tail on the mapping's bound signed-byte scaled exit."""
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot
    from merlin.contracts.numerics.formats import mapping_formats

    spec = design.software["mappings"][mapping]
    m, n, k = spec["tile"]
    if spec["operation"] != "matmul" or not bounded_signed_dot(design, mapping, k):
        return {}
    if not mapping_formats(design, mapping)["static_int8_adapter"]["readout"]:
        return {}
    tile = m, k, n
    tail = tuple(max(1, extent - 1) for extent in tile)
    return {readout_name(mapping, shape): shape for shape in (tile, tail)}


def landmarks(tile):
    """Cover low lane utilization and both sides of the first two tile multiples."""
    if tile < 1:
        raise ValueError("tile extent must be positive")
    powers = {1 << bit for bit in range((tile - 1).bit_length())}
    return tuple(sorted(powers | {max(1, tile - 1), tile, tile + 1, 2 * tile - 1, 2 * tile, 2 * tile + 1}))


def shape_probes(anchor, tile):
    """Vary each logical axis and all pairs of narrow axes against one unchanged extent."""
    for index, (axis, width) in enumerate(zip(AXES, tile, strict=True)):
        for extent in landmarks(width):
            shape = list(anchor)
            shape[index] = extent
            yield tuple(shape), f"axis:{axis}:{extent}"
    for indices in (*combinations(range(len(tile)), 2), tuple(range(len(tile)))):
        if any(tile[index] == 1 for index in indices):
            continue
        for end in (False, True):
            shape = list(anchor)
            for index in indices:
                shape[index] = tile[index] - 1 if end else 1
            axes = "".join(AXES[index] for index in indices)
            yield tuple(shape), f"joint:{axes}:{'last' if end else 'first'}"


def contraction_shape_cases(shape, tile):
    """Rebuild every logical matrix port when a contraction dimension changes."""
    m, k, n = shape
    aligned = tuple(((extent + width - 1) // width) * width for extent, width in zip(shape, tile, strict=True))
    variants = [(shape, "observed"), (aligned, "tile_multiple"), *shape_probes((m, k, n), tile)]
    return [{"obligation": label, "mkn": [a, b, c], "lhs": [a, b], "rhs": [b, c], "result": [a, c]}
            for (a, b, c), label in variants]


def physical_shape_cases(variants, signature):
    """Expose padding and storage for a declared physical ABI, including packed metadata bytes."""
    tm, tn, tk = signature.mnk
    lhs, rhs, result = signature.shapes
    for row in variants:
        m, k, n = row["mkn"]
        panels = list(tile_grid((m, k, n), (tm, tk, tn)))
        yield row | {"panels_mkn": panels, "padding_mkn": [p * t - a for p, t, a in
                    zip(panels, (tm, tk, tn), (m, k, n), strict=True)],
                     "physical_lhs": lhs, "physical_rhs": rhs, "physical_result": result,
                     "operand_dtype": signature.element, "result_dtype": signature.result}


def attention_candidates(product, tile):
    """Keep Q, K, V, the score matrix and the output shape tied in every sweep."""
    q, d, context = product["mkn"]
    value = product["value_width"]
    for axis, width, extent in (("query", tile[0], q), ("context", tile[2], context),
                                ("qk_feature", tile[1], d), ("value_feature", tile[2], value)):
        for sample in sorted({extent, *landmarks(width)}):
            axes = {"query": q, "context": context, "qk_feature": d, "value_feature": value}
            axes[axis] = sample
            lq, lk, dh, dv = (axes[k] for k in ("query", "context", "qk_feature", "value_feature"))
            mask = product.get("mask")
            if mask and len(mask) >= 2:
                mask = [*mask[:-2], 1 if mask[-2] == 1 else lq, 1 if mask[-1] == 1 else lk]
            elif mask:
                mask = [1 if mask[0] == 1 else lk]
            yield {"axis": axis, "extent": sample, "q": [*product["batch_q"], lq, dh],
                   "k": [*product["batch_k"], lk, dh], "v": [*product["batch_v"], lk, dv],
                   "mask": mask, "mask_dtype": product.get("mask_dtype"), "causal": product.get("causal", False),
                   "qk_mkn": [lq, dh, lk], "pv_mkn": [lq, lk, dv],
                   "result_tail": [lq, dv], "source_layout": product.get("origin", "fused_ATen_SDPA")}


def attention_batch_cases(product):
    """Preserve observed batch tuples and exercise singleton/GQA head-group boundaries."""
    if not all(_static(product[key]) for key in ("batch_q", "batch_k", "batch_v")):
        return []
    q, k, v = [tuple(map(int, product[key])) for key in ("batch_q", "batch_k", "batch_v")]
    if len(q) != len(k) or len(k) != len(v) or len(q) < 2 or min(*q, *k, *v) < 1:
        return []
    if k != v or q[-1] % k[-1]:
        return []
    ratio = q[-1] // k[-1]
    return [{"kv_heads": groups, "query_heads": groups * ratio, "query_to_kv": ratio,
             "batch_q": [*q[:-1], groups * ratio], "batch_k": [*k[:-1], groups], "batch_v": [*v[:-1], groups]}
            for groups in sorted({1, max(1, k[-1] - 1), k[-1], k[-1] + 1})]


def convolution_output(spatial, kernel, stride, padding, dilation):
    """Return the two output extents from the normalized convolution options."""
    if padding == "same":
        return tuple(spatial)
    if padding == "valid":
        padding = (0, 0)
    return tuple((extent + 2 * pad - (width - 1) * dilate - 1) // step + 1
                 for extent, width, step, pad, dilate in zip(spatial, kernel, stride, padding, dilation, strict=True))


def convolution_candidates(conv, tile):
    """Vary each input axis, repairing the corresponding weight and bias axes."""
    batch, channels, height, width = conv["input"]
    out, group_channels, kh, kw = conv["weight"]
    groups = conv["groups"]
    if groups < 1 or channels != group_channels * groups or out % groups:
        raise ValueError("inconsistent convolution groups")
    sh, sw = conv["stride"]
    dh, dw = conv["dilation"]
    ext_h, ext_w = 1 + dh * (kh - 1), 1 + dw * (kw - 1)
    padding = conv["padding"]
    ph, pw = ((0, 0) if isinstance(padding, str) else padding)
    cin = max(1, tile[1] // (kh * kw))
    cout = max(1, tile[2] // groups)
    for axis, extents in (
        ("batch", (1, batch, batch + 1)),
        ("input_channels_per_group", landmarks(cin)),
        ("output_channels_per_group", landmarks(cout)),
        ("height", (max(1, ext_h - 2 * ph), height, height + sh)),
        ("width", (max(1, ext_w - 2 * pw), width, width + sw)),
    ):
        for extent in sorted(set(extents)):
            size = dict(batch=batch, input_channels_per_group=group_channels,
                        output_channels_per_group=out // groups, height=height, width=width)
            size[axis] = extent
            b, ci, co, h, w = (size[key] for key in
                               ("batch", "input_channels_per_group", "output_channels_per_group", "height", "width"))
            oh, ow = convolution_output((h, w), (kh, kw), (sh, sw), padding, (dh, dw))
            if min(oh, ow) < 1:
                continue
            yield {"axis": axis, "extent": extent, "input": [b, ci * groups, h, w],
                   "weight": [co * groups, ci, kh, kw], "bias": [co * groups] if conv["bias"] else None,
                   "result": [b, co * groups, oh, ow], "mkn_per_group": [b * oh * ow, ci * kh * kw, co]}


def tensors(value, path):
    """Preserve nested, optional and multi-result tensor ports in the original schema."""
    if isinstance(value, dict):
        if {"shape", "dtype", "layout"} <= value.keys():
            yield {"port": path, "rank": len(value["shape"]), **value}
            return
        for key, child in sorted(value.items()):
            yield from tensors(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from tensors(child, f"{path}[{index}]")


def tensor_signature(signature):
    ports = [tensor for field in ("args", "kwargs", "result") for tensor in tensors(signature.get(field), field)]
    for port in ports:
        port["axes"] = [
            {"index": index, "extent": extent, "kind": "symbolic" if not str(extent).isdecimal()
             else "empty" if int(extent) == 0 else "singleton" if int(extent) == 1 else "static",
             "broadcast_stride": bool(port.get("stride")) and str(port["stride"][index]) == "0"}
            for index, extent in enumerate(port["shape"])
        ]
    return ports


def _static(shape):
    return all(str(extent).isdecimal() for extent in shape)


def broadcast(lhs, rhs):
    for left, right in zip(reversed(lhs), reversed(rhs)):
        if left != right and left != 1 and right != 1:
            raise ValueError("incompatible broadcast dimensions")
    prefix = lhs if len(lhs) >= len(rhs) else rhs
    shared = tuple(b if a == 1 else a for a, b in zip(reversed(lhs), reversed(rhs)))
    return (*prefix[:len(prefix) - len(shared)], *reversed(shared))


def matmul_geometry(lhs, rhs, *, transposed=False):
    """Infer M/K/N, including vector promotion and right-aligned batch broadcast."""
    if not lhs or not rhs or not _static(lhs) or not _static(rhs):
        raise ValueError("contraction requires positive-rank static tensor operands")
    a, b = tuple(map(int, lhs)), tuple(map(int, rhs))
    if transposed:
        if len(b) < 2:
            raise ValueError("transposed weight needs two axes")
        b = (*b[:-2], b[-1], b[-2])
    m, k = (1, a[-1]) if len(a) == 1 else a[-2:]
    rk, n = (b[0], 1) if len(b) == 1 else b[-2:]
    if k != rk:
        raise ValueError("contraction reduction axes disagree")
    batch = broadcast(a[:-2], b[:-2])
    result = (*batch, *((m,) if len(a) > 1 else ()), *((n,) if len(b) > 1 else ()))
    return {"mkn": [m, k, n], "batch": batch, "result": result}


def logical_products(signature):
    """Identify shape equations by ATen semantics. Other schemas retain every tensor port."""
    from merlin.testgen.workload.study_operators import attention_products, convolution_options

    if not isinstance(signature.get("overload"), str):
        return []
    namespace, name, _variant = signature["overload"].split(".", 2)
    if namespace != "aten":
        return []
    args = signature["args"]
    kwargs = signature["kwargs"]
    if name == "scaled_dot_product_attention":
        geometry = attention_products(signature)
        mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
        return [{"kind": label, "mkn": list(map(int, geometry[f"{label}_mkn"])),
                 "value_width": int(geometry["pv_mkn"][2]),
                 "mask": list(map(int, mask["shape"])) if isinstance(mask, dict) else None,
                 "mask_dtype": mask.get("dtype") if isinstance(mask, dict) else None,
                 "causal": str(kwargs.get("is_causal", args[5] if len(args) > 5 else False)) == "True",
                 **{key: list(map(int, geometry[key])) for key in ("batch_q", "batch_k", "batch_v")}}
                for label in ("qk", "pv")]
    if name == "conv2d":
        conv = convolution_options(signature)
        result = signature["result"]
        if not isinstance(result, dict) or not _static(result["shape"]):
            raise ValueError("convolution has no static output geometry")
        groups = conv["groups"]
        batch, channels, height, width = map(int, result["shape"])
        k = prod(conv["weight"][1:])
        if (groups < 1 or channels % groups or batch != conv["input"][0]
                or channels != conv["weight"][0] or conv["input"][1] != conv["weight"][1] * groups):
            raise ValueError("invalid convolution output groups")
        return [{"kind": "convolution", "mkn": [batch * height * width, k, channels // groups],
                 "groups": groups, "options": conv}]
    offset = int(name in {"addmm", "baddbmm", "addmv", "addbmm"})
    if name not in {"_int_mm", "matmul", "linalg_matmul", "mm", "bmm", "linear", "mv", "dot",
                    "addmm", "baddbmm", "addmv", "addbmm"}:
        return []
    names = {"linear": ("input", "weight"), "addmm": ("mat1", "mat2"),
             "baddbmm": ("batch1", "batch2"), "addbmm": ("batch1", "batch2"),
             "addmv": ("mat", "vec"), "mv": ("self", "vec"), "mm": ("self", "mat2"),
             "_int_mm": ("self", "mat2"), "bmm": ("self", "mat2")}.get(name, ("self", "other"))
    a, b = (args[pos] if pos < len(args) else kwargs[key] for pos, key in enumerate(names, offset))
    geometry = matmul_geometry(a["shape"], b["shape"], transposed=name == "linear")
    if name == "addbmm":
        geometry["result"] = geometry["result"][-2:]
    result = signature["result"]
    if not isinstance(result, dict) or not _static(result["shape"]) or tuple(map(int, result["shape"])) != geometry["result"]:
        raise ValueError("observed result shape disagrees with the contraction axes")
    return [{"kind": name, **geometry}]


def _pointwise_relation(signature, ports):
    kind = signature["overload"].split(".")[1]
    pointwise = {"add", "add_", "clamp", "div", "eq", "ge", "le", "mul", "mul_", "pow", "sub", "where"}
    if kind not in pointwise or not all(_static(port["shape"]) for port in ports):
        return None
    out = next((tuple(map(int, p["shape"])) for p in ports if p["port"] == "result"), None)
    inputs = [tuple(map(int, p["shape"])) for p in ports if p["port"] != "result"]
    target = ()
    for shape in inputs:
        target = broadcast(target, shape)
    if out != target:
        raise ValueError("observed pointwise result disagrees with broadcasting")
    return {"rule": "right_aligned_broadcast", "output": target,
            "input_axes": [list(range(len(target) - len(shape), len(target))) for shape in inputs]}


def _reduction_relation(signature, ports):
    namespace, name, overload = signature["overload"].split(".", 2)
    if namespace != "aten" or name not in {"mean", "sum", "min", "max", "softmax"}:
        return None
    if overload not in {"dim", "dim_IntList", "int"} or not all(_static(p["shape"]) for p in ports):
        return None
    args, kwargs = signature["args"], signature["kwargs"]
    source = next((p for p in ports if p["port"] in ("args[0]", "kwargs.self")), None)
    if source is None or not source["rank"]:
        return None
    rank = source["rank"]
    dimensions = kwargs.get("dim", args[1] if len(args) > 1 else ())
    dimensions = dimensions if isinstance(dimensions, (tuple, list)) else (dimensions,)
    dimensions = [int(axis) for axis in dimensions]
    if any(not -rank <= axis < rank for axis in dimensions):
        raise ValueError("reduction axis lies outside the input rank")
    dims = {axis % rank for axis in dimensions} or set(range(rank))
    keep = name == "softmax" or str(kwargs.get("keepdim", args[2] if len(args) > 2 else False)) == "True"
    shape = tuple(map(int, source["shape"]))
    result = shape if name == "softmax" else tuple(
        1 if axis in dims else extent for axis, extent in enumerate(shape) if keep or axis not in dims
    )
    if any(tuple(map(int, p["shape"])) != result for p in ports if p["port"].startswith("result")):
        raise ValueError("observed result shape disagrees with the reduction axes")
    return {"rule": "axis_preserving_normalization" if name == "softmax" else "axis_reduction",
            "axes": sorted(dims), "keeps_axes": keep, "output": result}


def operand_obligation(key, signature):
    ports = tensor_signature(signature)
    if not ports:
        return None
    try:
        products = logical_products(signature)
        relation = ({"rule": "contraction"} if products else
                    _pointwise_relation(signature, ports) or _reduction_relation(signature, ports))
        reason = None if relation else "observed ports only; no semantic shape rule for this overload"
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, SyntaxError) as error:
        products, relation, reason = [], None, str(error)
    return {"signature": key, "ports": ports,
            "products": products, "shape_relation": relation, "shape_inference_blocker": reason}
