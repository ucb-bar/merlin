"""Replay captured convolution option sets with compact PyTorch witnesses."""

from ast import literal_eval
from pathlib import Path

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds


_CONV2D = {"aten.conv2d.default", "aten.conv2d.padding"}


def _pair(value):
    return [value, value] if isinstance(value, int) else value


def _call_argument(value):
    if isinstance(value, dict) and "shape" in value:
        return list(map(int, value["shape"]))
    if isinstance(value, list):
        return list(map(int, value))
    if value in ("same", "valid"):
        return value
    return literal_eval(value)


def convolution_options(signature):
    """Read static NCHW/OIHW geometry and normalize the actual ATen arguments."""
    import torch

    overload = signature["overload"]
    if overload not in _CONV2D:
        return None
    _, name, variant = overload.split(".")
    schema = getattr(getattr(torch.ops.aten, name), variant)._schema
    args = {param.name: value for param, value in zip(schema.arguments, signature["args"])}
    args.update(signature["kwargs"])
    values = {param.name: _call_argument(args[param.name]) if param.name in args else param.default_value
              for param in schema.arguments}
    if len(values["input"]) != 4 or len(values["weight"]) != 4:
        raise ValueError("expected static NCHW input and OIHW weight")
    for key in ("padding", "stride", "dilation"):
        values[key] = _pair(values[key])
    return values


def attention_products(signature):
    """Derive per-head QK and PV shapes from a captured SDPA signature."""
    if signature["overload"] != "aten.scaled_dot_product_attention.default":
        return None
    q, k, v = (tensor["shape"] for tensor in signature["args"][:3])
    m, d = q[-2:]
    s, dk = k[-2:]
    sv, dv = v[-2:]
    if d != dk or s != sv:
        raise ValueError("Q/K feature or K/V sequence dimensions disagree")
    return {"qk_mkn": [m, d, s], "pv_mkn": [m, s, dv],
            "batch_q": q[:-2], "batch_k": k[:-2], "batch_v": v[:-2]}


def compact_geometry(values, tile):
    """Keep the kernel, groups, and argument flags; reduce dimensions for a correctness probe."""
    batch, channels, height, width = values["input"]
    out, per_group, kh, kw = values["weight"]
    groups = values["groups"]
    if groups < 1 or groups * per_group != channels or out % groups:
        raise ValueError("inconsistent group channels")
    _, tk, tn = tile
    sh, sw = values["stride"]
    dh, dw = values["dilation"]
    # Retain up to two output windows on each spatial axis for ordinary dense layers.
    window_h, window_w = 1 + (kh - 1) * dh, 1 + (kw - 1) * dw
    h, w = min(height, window_h + sh), min(width, window_w + sw)
    ci = min(per_group, max(1, tk // (kh * kw)))
    co = min(out // groups, max(1, tn // groups))
    x = [min(batch, 2), groups * ci, h, w]
    kernel = [groups * co, ci, kh, kw]
    return [x, kernel] + ([[kernel[0]]] if values["bias"] is not None else [])


def emit_operators(design, report, destination):
    """Generate one checked probe per captured option set and eligible arithmetic mapping."""
    import numpy as np
    import torch

    from merlin.testgen.support.generate import capture_operator
    from merlin.testgen.support.registry import WidenedCall
    from merlin.testgen.workload.study_geometry import convolution_candidates

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cases = {}
    refusals = []
    for app in report["captures"]:
        for phase in app["phases"]:
            for signature_id, signature in phase["aten_signatures"].items():
                if signature["overload"] not in _CONV2D:
                    continue
                origin = {"application": app["application"], "phase": phase["phase"], "signature": signature_id,
                          "sites": signature["sites"]}
                try:
                    options = convolution_options(signature)
                except (KeyError, ValueError, TypeError, SyntaxError) as error:
                    refusals.append(origin | {"reason": str(error)})
                    continue
                input_shape, weight_shape = options["input"], options["weight"]
                for mapping in report["functional_mapping_contracts"]:
                    tile = mapping.get("tile_mkn")
                    if tile is None or "raw" not in mapping["readouts"]:
                        continue
                    try:
                        shapes = compact_geometry(options, tile)
                    except ValueError as error:
                        refusals.append(origin | {"mapping": mapping["mapping"], "reason": str(error)})
                        continue
                    flags = {key: options[key] for key in ("stride", "padding", "dilation", "groups")}
                    compact = options | {"input": shapes[0], "weight": shapes[1],
                                         "bias": shapes[2] if len(shapes) == 3 else None}
                    variants = [(shapes, "captured_options")]
                    # Keep the largest and smallest hardware-derived representatives per axis.
                    axis_cases = {}
                    for case in convolution_candidates(compact, tile):
                        axis_cases.setdefault(case["axis"], []).append(case)
                    for axis, samples in axis_cases.items():
                        for case in (samples[0], samples[-1]):
                            operands = [case["input"], case["weight"]] + ([case["bias"]] if case["bias"] else [])
                            variants.append((operands, axis))
                    for operands, obligation in variants:
                        row = {"source": "operator_family", "overload": signature["overload"],
                               "form": "raw", "mapping": mapping["mapping"], "exit": "raw", "batched": False,
                               "widened": True, "input_shapes": operands, "options": flags,
                               "device_execution": "unverified"}
                        key = canonical_sha256(row)
                        case = cases.setdefault(key, row | {"origins": []})
                        entry = origin | {"input": input_shape, "weight": weight_shape, "obligation": obligation}
                        if entry not in case["origins"]:
                            case["origins"].append(entry)
    for index, (key, row) in enumerate(sorted(cases.items())):
        _, name, variant = row["overload"].split(".")
        op = getattr(getattr(torch.ops.aten, name), variant)
        shapes, flags = row["input_shapes"], row["options"]

        def call(x, weight, bias=None):
            return op(x, weight, bias, **flags)

        depth = int(np.prod(shapes[1][1:]))
        if not bounded_signed_dot(design, row["mapping"], depth):
            row.update(status="arithmetic_refused", reason=f"unproven reduction depth {depth}")
            continue
        rng = np.random.default_rng(int(key[:16], 16))
        reduction = design.software["mappings"][row["mapping"]]["reduction"]
        operand = design.numerics["reductions"][reduction]["operand"]
        low, high = signed_bounds(design.numerics["formats"][operand]["bits"])
        arrays = tuple(rng.integers(low, high + 1, size=shape, dtype=np.int8) for shape in shapes)
        args = tuple(torch.from_numpy(a.copy()) for a in arrays)
        row.update(capture_operator(destination, design, row, WidenedCall(call), args, arrays, index))

    receipt = {"schema": "merlin.study_operators.v1", "study_panel_sha256": canonical_sha256(report),
               "probe_seed": "first 64 bits of the SHA-256 of the canonical probe signature",
               "families": ["conv2d"], "cases": [cases[key] for key in sorted(cases)], "unresolved": refusals}
    write_pretty_json(destination / "operators.json", receipt)
    return receipt
