"""Invert observed schedules in logical coordinates, without fitting source loop names."""

import itertools
from math import prod

from merlin.common.digest import canonical_sha256


def traversal(points, axes):
    """Factor a finite sequence into nested constant strides, checking every block.

    Adjacent equal-stride loops collapse. Different factorizations of an affine
    sequence are observationally equivalent. Counts never extrapolate a tail.
    """
    summary = {
        "instances": len(points),
        "axes": list(axes),
        "order_sha256": canonical_sha256(points),
        "prefix": points[:6],
        "status": "irregular",
    }
    if not points:
        return summary | {"status": "empty"}
    inner = []

    def delta(a, b):
        return tuple(x - y for x, y in zip(a, b, strict=True))

    while len(points) > 1:
        step = delta(points[1], points[0])
        count = 2
        while count < len(points) and delta(points[count], points[count - 1]) == step:
            count += 1
        if len(points) % count or any(
            delta(points[i], points[i - 1]) != step for i in range(1, len(points)) if i % count
        ):
            return summary
        inner.append({"extent": count, "step": dict(zip(axes, step, strict=True))})
        points = points[::count]
    return summary | {"status": "exact_on_observed_sequence", "origin": points[0], "outer_to_inner": inner[::-1]}


def logical_index(tensor, offset):
    """Decode a byte offset using the validated outer/inner packing permutation."""
    unit = {"i32": 4, "bf16": 2}.get(tensor["dtype"], 1)
    linear, rem = divmod(offset, unit)
    shape = tensor["shape"]
    if rem or not 0 <= linear < prod(shape):
        raise ValueError("unaligned or out-of-range tensor offset")
    packing = tensor.get("packing", {})
    tile = packing.get("tile", [1] * len(shape))
    order = packing.get("order", range(len(shape)))
    result = [0] * len(shape)
    for extents, factors in ((tile, [1] * len(tile)), ([n // t for n, t in zip(shape, tile)], tile)):
        for i in reversed(order):
            linear, digit = divmod(linear, extents[i])
            result[i] += digit * factors[i]
    return result


def layouts(lifted, contract):
    """One stream per named tensor and transfer shape, independent of issue PC."""
    buffers = lifted["program"].get("buffers", {})
    tensors = {t["name"]: t for t in (contract or {}).get("tensors", ())}
    streams = {}
    for e in lifted["events"]:
        for key, access in (("reads", "read"), ("memory", "write")):
            for v in e.get(key, {}).get("regions", ()):
                address = v.get("address")
                if type(address) != int or v.get("relative_to") or v.get("repeat"):
                    continue
                rows, width, stride = (v.get(k) for k in ("rows", "row_bytes", "row_stride"))
                if not all(type(t) is int and t > 0 for t in (rows, width)) or type(stride) is not int:
                    continue
                last = address + (rows - 1) * stride
                matches = [
                    (k, address - b["address"])
                    for k, b in buffers.items()
                    if b["address"] <= min(address, last)
                    and max(address, last) + width <= b["address"] + b["bytes"]
                ]
                if len(matches) != 1:
                    continue
                name, offset = matches[0]
                streams.setdefault((name, access, rows, width, stride), []).append((e["seq"], offset))
    for (name, access, rows, width, stride), samples in sorted(streams.items(), key=lambda s: -len(s[1]))[:32]:
        offsets = [[x] for _, x in samples]
        row = {
            "buffer": name,
            "access": access,
            "rows": rows,
            "row_bytes": width,
            "row_stride": stride,
            "events": [i for i, _ in samples[:6]],
            "bytes": traversal(offsets, ["offset"]),
        }
        if (t := tensors.get(name)) and t["access"] == access:
            try:
                origins = [logical_index(t, x) for _, x in samples]
                row["logical_origins"] = traversal(origins, [f"d{i}" for i in range(len(t["shape"]))])
            except ValueError as error:
                row["unresolved"] = str(error)
        yield row


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def products(lifted, contract, path):
    """Trace stationary weights and activations through local rows to each product.

    This recovers coordinate coverage, not numerical equivalence. Refuse
    missing producers, noncanonical strides, reductions or output partitions.
    """
    spec = lifted["target"].get("spec") or {}
    mappings = spec.get("semantics", {}).get("mappings", {})
    choices = [
        (key, m)
        for key, m in mappings.items()
        if m.get("operation") == "matmul"
        and m.get("indexing")
        == {"loops": ["m", "n", "k"], "reduce": "k", "lhs": ["m", "k"], "rhs": ["k", "n"], "out": ["m", "n"]}
        and not m.get("transpose_weights")
        and "rhs" in m.get("retained_inputs", ())
    ]
    if not contract or contract.get("operation") != "matmul" or len(choices) != 1:
        return None
    mapping, rule = choices[0]
    at = None
    try:
        _require(path["complete"] and path["basis"] == "scalar_interpretation", "incomplete or assumed path")
        _require(
            contract.get("seed", "zero") == "zero" and not any(t.get("packing") for t in contract["tensors"]),
            "requires zero seed and dense operands",
        )
        a, b, c = contract["tensors"]
        m, k = a["shape"]
        n = b["shape"][1]
        tm, tk, tn = rule["tile"]
        buf = lifted["program"]["buffers"]

        def base(t):
            return buf[t["name"]]["address"]

        spans = sorted(
            (base(t), base(t) + prod(t["shape"]) * (4 if t["dtype"] == "i32" else 1)) for t in (a, b, c)
        )
        _require(
            all(buf[t["name"]]["bytes"] == prod(t["shape"]) * (4 if t["dtype"] == "i32" else 1) for t in (a, b, c))
            and all(hi <= lo for (_, hi), (lo, _) in itertools.pairwise(spans)),
            "overlapping or incorrectly sized arguments",
        )

        def origin(view, t, unit):
            row, col = divmod(view["address"] - base(t), t["shape"][1] * unit)
            _require(
                col % unit == 0
                and view["row_stride"] == t["shape"][1] * unit
                and not view.get("repeat")
                and 0 <= row <= t["shape"][0] - view["rows"]
                and col + view["row_bytes"] <= t["shape"][1] * unit,
                "strided or out-of-domain view",
            )
            return row, col // unit

        def slot(r):
            return r["memory"], *r["rows"], r["columns"]

        def read(r, tensor):
            source, i, j, producer = tiles[slot(r)]
            _require(source == tensor, "wrong operand producer")
            return i, j, producer

        def controls(e, stage):
            _require(
                all(e["fields"].get(v["field"]) == v["constant"] for v in stage["controls"] if "constant" in v),
                "incompatible mapping controls",
            )

        stages = {s["role"]: s for s in rule["stages"]}
        sites = {s["pc"]: s["role"] for s in lifted["sites"]}
        tiles, sums, stored, seen, points, samples = {}, {}, set(), set(), [], []
        owners = {}
        preload = resident = None
        reused = 0
        for ordinal, e in enumerate(lifted["events"]):
            at = e["seq"]
            _require(at == ordinal, "non-contiguous command sequence")
            name = spec.get("names", {}).get(e["name"], e["name"])
            ef = e.get("effects", {})
            role = sites[e["pc"]]
            reads, writes = ef.get("local_reads", []), ef.get("local_writes", [])
            if not ef or ef.get("unknown") or ef.get("copy_unknown") or ef.get("scope") == "operand_only":
                _require(
                    not (tiles or sums or preload) and role not in ("compute", "load", "store", "move"),
                    "unresolved product or effect across live storage",
                )
                continue
            if ef.get("copy"):
                _require(ef.get("issues") is None and writes, "asynchronous or empty operand transfer")
                (view,) = e["reads"]["regions"]
                (tensor,) = [t for t in (a, b) if base(t) <= view["address"] < base(t) + buf[t["name"]]["bytes"]]
                i, j = origin(view, tensor, 1)
                width = 0
                for r in writes:
                    _require(
                        r["memory"] == rule["operand_storage"] and r["rows"][1] - r["rows"][0] == view["rows"],
                        "incompatible destination",
                    )
                    key = slot(r)
                    for row in range(key[1], key[2]):
                        prior = owners.get((key[0], row))
                        if prior is not None:
                            tiles.pop(prior, None)
                        owners[key[0], row] = key
                    tiles[key] = tensor, i, j + width, at
                    width += r["columns"]
                _require(width == view["row_bytes"], "incompatible transfer width")
            elif name == stages["load_weights"]["instruction"]:
                controls(e, stages["load_weights"])
                _require(preload is None, "unused preload")
                reuse = not reads
                if reuse:
                    _require(
                        resident is not None
                        and e["fields"].get("preload_garbage") == 1
                        and e["fields"].get("preload_rows") == e["fields"].get("preload_columns") == 0,
                        "no verified resident weights",
                    )
                else:
                    (weight,) = reads
                    resident = read(weight, b), weight, at
                preload = (*resident, e["fields"]["destination_accumulate"], reuse)
            elif role == "compute":
                _require(preload is not None, "missing stationary weight")
                (kr, j, w), weight, p, add, reuse = preload
                preload = None
                stage = stages["next_product" if add else "first_product"]
                if reuse:
                    _require(
                        name == "COMPUTE_ACCUMULATE" and stage["instruction"] == "COMPUTE_PRELOADED",
                        "expected a resident-state product",
                    )
                    reused += 1
                else:
                    _require(name == stage["instruction"], "expected newly loaded weights")
                _require(add in (0, 1), "incompatible accumulation control")
                controls(e, stage)
                (lhs,) = reads
                (dest,) = writes
                i, kl, l = read(lhs, a)
                h, depth, width = min(tm, m - i), min(tk, k - kl), min(tn, n - j)
                _require(
                    kl == kr
                    and i % tm == kl % tk == j % tn == 0
                    and (lhs["rows"][1] - lhs["rows"][0], lhs["columns"]) == (h, depth)
                    and (weight["rows"][1] - weight["rows"][0], weight["columns"]) == (depth, width)
                    and dest["memory"] == rule["result_storage"]
                    and dest["columns"] == width
                    and dest["rows"][1] - dest["rows"][0] == h,
                    "operand coordinates or tile extents disagree",
                )
                key = slot(dest)
                _require(
                    bool(add) == (kl != 0)
                    and (
                        sums.get(key) == (i, j, kl) if add else all(x[2] <= key[1] or x[1] >= key[2] for x in sums)
                    ),
                    "accumulator discontinuity",
                )
                sums[key] = (i, j, kl + depth)
                point = (i, kl, j)
                _require(point not in seen, "duplicate product")
                seen.add(point)
                points.append(point)
                if len(samples) < 8:
                    samples.append(
                        {
                            "mkn": point,
                            "lhs_load": l,
                            "rhs_load": w,
                            "preload": p,
                            "compute": at,
                            "accumulator": dest["rows"],
                        }
                    )
            elif role == "store":
                (source,) = reads
                (view,) = e["memory"]["regions"]
                unit = 4 if c["dtype"] == "i32" else 1
                i, j = origin(view, c, unit)
                _require(
                    sums.pop(slot(source)) == (i, j, k)
                    and (i, j) not in stored
                    and view["rows"] == min(tm, m - i)
                    and view["row_bytes"] == min(tn, n - j) * unit,
                    "readout before complete reduction or wrong output",
                )
                stored.add((i, j))
            else:
                _require(not reads and not writes and role in ("config", "sync"), "unmodeled state transition")
                f = e.get("fields", {})
                _require(
                    not any(f.get("execute." + t) for t in ("transpose_a", "transpose_b"))
                    and all(f.get("execute." + t, 1) == 1 for t in ("a_stride", "c_stride")),
                    "noncanonical execution",
                )
        total = prod((x + y - 1) // y for x, y in zip((m, k, n), (tm, tk, tn)))
        _require(len(seen) == total and not sums and preload is None, "incomplete product domain")
        return {
            "status": "complete_tile_coordinates",
            "mapping": mapping,
            "tile_mkn": [tm, tk, tn],
            "resident_weight_products": reused,
            "order": traversal(points, ["m", "k", "n"]),
            "output_tiles": len(stored),
            "examples": samples,
        }
    except (KeyError, ValueError, TypeError) as error:
        return {"status": "unresolved", "event": at, "reason": str(error)}
