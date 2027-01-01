"""Recover product coordinates from the stationary array and decoded port controls."""
import itertools
from math import prod

from merlin.contracts.isa.operands import references, satisfy
from merlin.tools.cca.inverse import traversal
from merlin.tools.cca.products import Products


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _applies(case, values):
    # satisfy() can fill missing fields when synthesizing operands. Inverse
    # interpretation requires each field to have been observed already.
    for ref in references(case["when"]):
        key = tuple(ref[1:-1]) if ref[0] == "last" else ()
        if type(values.get(key, {}).get(ref[-1])) is not int:
            return False
    return satisfy(case, values)


def _product_case(form, values):
    def control(value):
        if not isinstance(value, list):
            return value
        _require(value[0] in ("this", "last"), "unsupported port control")
        key = tuple(value[1:-1]) if value[0] == "last" else ()
        observed = values.get(key, {}).get(value[-1])
        _require(type(observed) is int, "unknown port control")
        return observed

    matches = [c for c in form["cases"] if c["op"] == "matmul" and _applies(c, values)]
    case, = matches
    for port in (*case["reads"], *case["writes"]):
        stride = control(port.get("stride"))
        transpose = control(port.get("transposed", False))
        _require(stride in (None, 1) and transpose == 0, "noncanonical execution")
    return case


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
        forms = spec["semantics"]["forms"]
        values = {}
        (accumulate,) = [c["field"] for c in stages["load_weights"]["controls"]
                         if c.get("selector") == "accumulate_destination"]
        sites = {s["pc"]: s["role"] for s in lifted["sites"]}
        tiles, sums, stored, seen, points, samples = {}, {}, set(), set(), [], []
        trace = Products()
        owners = {}
        preload = resident = None
        reused = 0
        for ordinal, e in enumerate(lifted["events"]):
            at = e["seq"]
            _require(at == ordinal, "non-contiguous command sequence")
            name = spec.get("names", {}).get(e["name"], e["name"])
            form = next((f for f in forms.get(name, ()) if f["name"] == e.get("form")), {})
            fields = {k.removeprefix(str(e.get("form")) + "."): v for k, v in e.get("fields", {}).items()}
            values[()] = fields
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
                trace.load(at)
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
                values[(form["name"],)] = fields
                if reuse:
                    _require(resident is not None, "no verified resident weights")
                else:
                    (weight,) = reads
                    resident = read(weight, b), weight, at
                preload = (*resident, fields[accumulate], reuse, form)
            elif role == "compute":
                _require(preload is not None, "missing stationary weight")
                (kr, j, w), weight, p, add, reuse, setup = preload
                preload = None
                stage = stages["next_product" if add else "first_product"]
                (fresh,) = [case for f in forms[stage["instruction"]] for case in f["cases"]
                            if case["op"] == "matmul"]
                case = _product_case(form, values)
                lhs_port, rhs_port = case["reads"]
                through = fresh["reads"][1].get("through")
                _require(through and lhs_port == fresh["reads"][0] and case["writes"] == fresh["writes"],
                         "different product ports")
                if reuse:
                    _require(name in setup["then"] and rhs_port["memory"] == through,
                             "expected a resident-state product")
                    reused += 1
                else:
                    _require(name == stage["instruction"], "expected newly loaded weights")
                _require(add in (0, 1), "incompatible accumulation control")
                controls(e, stage)
                lhs, *prior = reads
                (dest,) = writes
                _require([slot(r) for r in prior] == ([slot(dest)] if add else []), "accumulator discontinuity")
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
                trace.product(point, (h, depth, width), l, w, resident=reuse, accumulate=add,
                              storage=[lhs["memory"], lhs["rows"][0], weight["rows"][0],
                                       dest["memory"], dest["rows"][0]])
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
                if role == "config" and form.get("cases"):
                    matches = [c for c in form["cases"] if _applies(c, values)]
                    _require(len(matches) == 1, "unsupported configuration")
                    key = (form["name"],)
                    if updates := matches[0].get("updates"):
                        values.setdefault(key, {}).update({k: fields[k] for k in updates})
                    else:
                        values[key] = fields
        total = prod((x + y - 1) // y for x, y in zip((m, k, n), (tm, tk, tn)))
        _require(len(seen) == total and not sums and preload is None, "incomplete product domain")
        return {
            "status": "complete_tile_coordinates",
            "mapping": mapping,
            "tile_mkn": [tm, tk, tn],
            "resident_weight_products": reused,
            "products": trace.summary(),
            "order": traversal(points, ["m", "k", "n"]),
            "output_tiles": len(stored),
            "examples": samples,
        }
    except (KeyError, ValueError, TypeError, IndexError) as error:
        return {"status": "unresolved", "event": at, "reason": str(error)}
