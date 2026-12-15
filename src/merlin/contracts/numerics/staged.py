"""Ordered BF16 row arithmetic with digest-bound unary tables."""

from hashlib import sha256

from merlin.common.digest import canonical_sha256

UNARY = {"exp", "recip", "sqrt", "square"}
BINARY = {"add", "sub", "mul", "max"}
REDUCE = {"row_sum", "row_max"}


def digest(design, mapping):
    row = design.software["mappings"][mapping]
    return canonical_sha256({"mapping": row, "reduction": design.numerics["reductions"][row["reduction"]],
                             "formats": design.numerics["formats"], "isa": canonical_sha256(design.isa)})


def validate(design, row):
    if (set(row) != {"operation", "axis", "max_width", "reduction", "stages"}
            or type(row["axis"]) is not int or row["axis"] != -1
            or type(row["max_width"]) is not int or row["max_width"] <= 0
            or not isinstance(row["reduction"], str) or row["reduction"] not in design.numerics["reductions"]):
        raise ValueError("invalid last-axis reduction mapping")
    rule = design.numerics["reductions"][row["reduction"]]
    policy = rule.get("policy", {})
    if not isinstance(policy, dict) or not rule.get("unsupported"):
        raise ValueError("staged rows require a dedicated arithmetic policy")
    lanes = policy.get("lanes")
    if (set(policy) != {"model", "lanes", "tables", "sequence", "entry", "nonfinite"}
            or policy["model"] != {"engine": "staged_bf16"}
            or policy["nonfinite"] != "forbid" or policy["entry"] not in ("bf16", "f32_rne")
            or not isinstance(policy["tables"], dict) or not isinstance(policy["sequence"], list)
            or not isinstance(row["stages"], list) or type(lanes) is not int or lanes < 2 or lanes & (lanes - 1)):
        raise ValueError("unsupported staged reduction arithmetic")
    for role in ("operand", "partial_sum", "accumulator", "result"):
        fmt = design.numerics["formats"][rule[role]]
        port = ("fp32.raw", 32) if role == "operand" and policy["entry"] == "f32_rne" else ("bf16.raw", 16)
        if (fmt["name"], fmt["bits"]) != port or fmt["kind"] != "floating":
            raise ValueError("invalid staged reduction format")
    shapes = {"x": "vector", "inv_n": "scalar"}
    reduced = set()
    kinds = set()
    for step in policy["sequence"]:
        if not isinstance(step, list) or len(step) != 3:
            raise ValueError("invalid staged reduction sequence")
        name, kind, args = step
        if (not isinstance(name, str) or not name or name in shapes or not isinstance(kind, str)
                or kind not in UNARY | BINARY | REDUCE or not isinstance(args, list)
                or len(args) != (1 if kind in UNARY else 2)
                or any(not (type(x) is int and 0 <= x <= 65535 or isinstance(x, str) and x in shapes) for x in args)):
            raise ValueError("invalid staged reduction step")
        if kind in REDUCE:
            if type(args[1]) is not int or shapes.get(args[0]) != "vector":
                raise ValueError("a reduction takes a row and a padding word")
            reduced.add(name)
            shapes[name] = "scalar"
        else:
            if reduced.intersection(args):
                reduced.add(name)
            shapes[name] = "vector" if any(shapes.get(arg) == "vector" for arg in args) else "scalar"
        kinds.add(kind)
    tables = policy["tables"]
    instructions = {i["id"] for i in design.isa["instructions"]}
    if (not reduced or name not in reduced or shapes[name] != "vector" or set(tables) != kinds & UNARY
            or any(not isinstance(d, str) or len(d) != 64 or set(d) - set("0123456789abcdef") for d in tables.values())
            or any(not isinstance(stage, dict) or set(stage) != {"role", "controls", "instruction"}
                   or stage["controls"] != [] or not isinstance(stage["instruction"], str)
                   or stage["instruction"] not in instructions for stage in row["stages"])
            or [s["role"] for s in row["stages"]] != [kind for _, kind, _ in policy["sequence"]]):
        raise ValueError("staged reduction needs matching instructions and numerical tables")


def evaluate(policy, data, tables):
    import numpy as np

    def words(x, *, truncate=False):
        raw = np.asarray(x, dtype=np.float32).view(np.uint32)
        if not truncate:
            raw = raw + np.uint32(0x7fff) + ((raw >> 16) & 1)
        return (raw >> 16).astype(np.uint16)

    def wide(x):
        return (np.asarray(x, dtype=np.uint32) << np.uint32(16)).view(np.float32)

    def key(x):
        return np.where(x & 0x8000, ~x, x ^ 0x8000)

    def reduce(x, kind, pad):
        lanes = policy["lanes"]
        while x.shape[-1] > 1:
            width = x.shape[-1]
            groups = -(-width // lanes)
            padded = np.full((*x.shape[:-1], groups * lanes), pad, dtype=np.uint16)
            padded[..., :width] = x
            parts = padded.reshape(*x.shape[:-1], groups, lanes)
            if kind == "row_max":
                peak = key(parts).max(axis=-1)
                x = np.where(peak & 0x8000, peak ^ 0x8000, ~peak)
            else:
                total = wide(parts)
                while total.shape[-1] > 1:
                    total = total[..., ::2] + total[..., 1::2]
                x = words(total[..., 0])
        return x

    lookup = {}
    for name, digest in policy["tables"].items():
        raw = (tables or {}).get(name, b"")
        if len(raw) != 2 * 65536 or sha256(raw).hexdigest() != digest:
            raise ValueError(f"missing or incorrect numerical table for {name}")
        lookup[name] = np.frombuffer(raw, dtype="<u2")
    x = words(data) if policy["entry"] == "f32_rne" else data.view(np.uint16)
    if not np.isfinite(data).all() or not np.isfinite(wide(x)).all():
        raise ValueError("nonfinite reduction input")
    values = {"x": x, "inv_n": words(1 / data.shape[-1])}
    with np.errstate(over="ignore", invalid="ignore"):
        for name, kind, args in policy["sequence"]:
            a, *rest = [values[arg] if isinstance(arg, str) else np.uint16(arg) for arg in args]
            if kind in REDUCE:
                result = reduce(a, kind, rest[0])
            elif kind in UNARY:
                result = lookup[kind][a]
            elif kind == "max":
                result = np.where(key(a) > key(rest[0]), a, rest[0])
            else:
                arithmetic = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[kind]
                result = words(arithmetic(wide(a), wide(rest[0])), truncate=kind != "mul")
            values[name] = result
    if result.shape != data.shape or not np.isfinite(wide(result)).all():
        raise ValueError("invalid reduction output")
    return result
