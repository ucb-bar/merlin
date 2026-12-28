"""Invert observed schedules in logical coordinates, without fitting source loop names."""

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


def logical_index(tensor, offset, *, widths=None):
    """Decode a byte offset using the validated outer/inner packing permutation."""
    unit = (widths or {"i8": 1, "i32": 4, "bf16": 2}).get(tensor["dtype"])
    if unit is None:
        raise ValueError("unknown tensor element width")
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


def layouts(lifted, contract, *, widths=None):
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
                origins = [logical_index(t, x, widths=widths) for _, x in samples]
                row["logical_origins"] = traversal(origins, [f"d{i}" for i in range(len(t["shape"]))])
            except ValueError as error:
                row["unresolved"] = str(error)
        yield row


def products(lifted, contract, path):
    """An inverse interpretation is available only with a matching storage/ISA contract."""
    from .stationary import products as project

    return project(lifted, contract, path)
