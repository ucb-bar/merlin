"""`merlin_iface` v0.1 text -> Program."""
from __future__ import annotations

import re

from .program import DTYPE_BYTES, INPUT_ROLES, Op, Program
from .spelling import publish_in_order

_POSITIONAL = {
    "affine_map": ("x", "y"), "attention_pv": ("p", "v"), "attention_qk": ("q", "k"), "bias_add": ("src", "bias"),
    "concat": tuple(f"src{i}" for i in range(8)), "conv2d": ("ifm", "weight"), "fill": (), "fence": (),
    "insert_slice": ("dest", "src"), "matmul_batched": ("a", "w"), "movement": ("src",),
    "residual_add": ("lhs", "rhs"), "rmsnorm": ("src", "gamma"), "rope": ("src",), "softmax": ("src",),
    "window_sum": ("src",),
}
_KIND = {"matmul_batched": "batched_matmul"}
_MIN_OPERANDS = {"affine_map": 1, "concat": 2}
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\],=:]|[^\s\[\],=:]+')


class SyntaxErrorIface(ValueError):
    pass


def _attrs(text: str) -> dict:
    toks, pos = _TOKEN.findall(text), 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take(want=None):
        nonlocal pos
        t = peek()
        if t is None or (want is not None and t != want):
            raise SyntaxErrorIface(f"expected {want!r}, found {t!r} in attributes {{{text}}}")
        pos += 1
        return t

    def scalar(t):
        if t.startswith('"'):
            return t[1:-1]
        if t in ("true", "false"):
            return t == "true"
        if re.fullmatch(r"-?\d+", t):
            return int(t)
        if re.fullmatch(r"0x[0-9A-Fa-f]+", t):
            return int(t, 16)
        try:
            return float(t)
        except ValueError:
            raise SyntaxErrorIface(f"bad attribute value {t!r}") from None

    def value():
        if peek() == "[":
            take()
            out = []
            while peek() != "]":
                out.append(value())
                if peek() == ",":
                    take()
            take("]")
            return out
        v = scalar(take())
        if peek() == ":":
            take()
            ty = take()
            if ty.startswith("f") and isinstance(v, int) and not isinstance(v, bool):
                v = float(v)
        return v

    out = {}
    while peek() is not None:
        k = take()
        if k in out:
            raise SyntaxErrorIface(f"duplicate attribute {k}")
        if peek() == "=":
            take()
            out[k] = value()
        else:
            out[k] = True
        if peek() is not None:
            take(",")
    return out


def _type(text: str):
    m = re.fullmatch(r"tensor<((?:\d+x)*)([A-Za-z]\w*)>", text.strip())
    if not m:
        return None
    dims, dtype = tuple(int(d) for d in m.group(1).split("x") if d), m.group(2)
    if dtype not in DTYPE_BYTES:
        raise SyntaxErrorIface(f"unknown element type {dtype}")
    if 0 in dims:
        raise SyntaxErrorIface(f"empty tensor type {text.strip()}")
    return dims, dtype


_OP = re.compile(r'^\s*(?:(%[\w.$-]+)\s*=\s*)?merlin_iface\.(\w+)\s*([^{:]*)(?:\{(.*)\})?\s*:\s*(.*)$')


def _split_types(text: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "<"
        depth -= ch == ">"
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + ([cur.strip()] if cur.strip() else [])


_RESULT_KIND = {"resident_pack": "resident", "matmul": "acc", "evict": None, "fence": None}


def _check_signature(mnem, sig, args, p, resident, acc, has_result) -> None:
    """The written function type agrees with the values used: arity, handle kinds, exact tensor types."""
    m = re.fullmatch(r"\((.*)\)\s*->\s*(.+)", sig.strip())
    if not m:
        raise SyntaxErrorIface(f"{mnem}: malformed function type {sig.strip()[:120]!r}")
    written = _split_types(m[1])
    if len(written) != len(args):
        raise SyntaxErrorIface(f"{mnem}: {len(args)} operands but {len(written)} operand types")
    for a, w in zip(args, written):
        have = "!merlin_iface.resident" if a in resident else "!merlin_iface.acc<i32>" if a in acc else None
        if have is None:
            t = p.tensors[a]
            ok = _type(w) == (t.shape, t.dtype)
        else:
            ok = w == have
        if not ok:
            raise SyntaxErrorIface(f"{mnem}: operand {a} does not have type {w}")
    kind, r = _RESULT_KIND.get(mnem, "tensor"), m[2].strip()
    good = {"resident": r == "!merlin_iface.resident", "acc": r == "!merlin_iface.acc<i32>", None: r == "()",
            "tensor": r.startswith("tensor<") and _type(r) is not None}[kind]
    if not good or has_result != (kind is not None):
        raise SyntaxErrorIface(f"{mnem}: unexpected result type {r}")


def parse(text: str) -> Program:
    version = re.search(r'merlin_iface\.version\s*=\s*"([^"]*)"', text)
    if not version or version.group(1) != "0.1":
        raise SyntaxErrorIface("unsupported or missing merlin_iface.version")
    bare = re.sub(r'"(?:[^"\\]|\\.)*"', "", re.sub(r'//[^"\n]*$', "", text, flags=re.M))
    if bare.count("{") != bare.count("}") or not bare.rstrip().endswith("}"):
        raise SyntaxErrorIface("the module is not closed: unbalanced braces")
    # One logical line per operation: join continuations up to a balanced, typed statement.
    lines, cur = [], ""
    for raw in text.splitlines():
        line = re.sub(r'//[^"]*$', "", raw).rstrip()
        if not line.strip():
            continue
        starts = re.match(r"\s*(%[\w.$-]+\s*=\s*)?merlin_iface\.\w+(\s|$)", line) and "merlin_iface.version" not in line
        if starts:
            if cur:
                lines.append(cur)
            cur = line
        elif cur:
            if line.strip() == "}" and cur.count("{") == cur.count("}"):
                lines.append(cur)
                cur = ""
            else:
                cur += " " + line.strip()
    if cur:
        lines.append(cur)

    p = Program("iface", source_text=text)
    ssa: dict[str, str] = {}         # %value -> tensor name / handle name
    resident: dict[str, str] = {}    # handle -> packed source tensor
    acc: dict[str, dict] = {}        # accumulator handle -> matmul operands
    result_type = lambda sig: _type(sig.rsplit("->", 1)[-1])

    for idx, line in enumerate(lines):
        m = _OP.match(line)
        if not m:
            raise SyntaxErrorIface(f"cannot parse operation: {line.strip()[:160]}")
        res, mnem, opnds, attr_text, sig = m.groups()
        attrs = _attrs(attr_text or "")
        if res in ssa:
            raise SyntaxErrorIface(f"redefinition of value {res}")
        names = [x.strip() for x in opnds.split(",") if x.strip()]
        for n in names:
            if n not in ssa:
                raise SyntaxErrorIface(f"use of undefined value {n}")
        args = [ssa[n] for n in names]
        fixed = {"tensor": 0, "resident_pack": 1, "matmul": 2, "commit": 1, "evict": 1}.get(mnem)
        if fixed is not None and len(args) != fixed:
            raise SyntaxErrorIface(f"{mnem} takes {fixed} operands, found {len(args)}")
        if mnem not in _POSITIONAL and fixed is None:
            raise SyntaxErrorIface(f"unknown operation merlin_iface.{mnem}")
        if mnem not in ("resident_pack", "matmul", "evict", "fence") and not isinstance(attrs.get("name"), str):
            raise SyntaxErrorIface(f"{mnem} has no name")
        if mnem != "tensor":
            _check_signature(mnem, sig, args, p, resident, acc, res is not None)
        elif res is None or attrs.get("role") not in INPUT_ROLES:
            raise SyntaxErrorIface(f"tensor {attrs['name']} needs a result and a role in {INPUT_ROLES}")
        if mnem == "tensor":
            ty = _type(sig)
            if ty is None:
                raise SyntaxErrorIface(f"bad tensor type {sig}")
            p.add(attrs["name"], ty[0], ty[1], attrs["role"])
            ssa[res] = attrs["name"]
        elif mnem == "resident_pack":
            h = args[0] + "_res"
            while h in resident or h in p.tensors:
                h += "_"
            ssa[res], resident[h] = h, resident.get(args[0], args[0])
            p.ops.append(Op("res_pack", {"src": args[0], "dst": h}, attrs, (idx,)))
        elif mnem == "matmul":
            h = f"acc{len(acc)}"
            ssa[res] = h
            acc[h] = {"lhs": args[0], "rhs": args[1]}
            p.ops.append(Op("matmul_resident" if args[1] in resident else "matmul",
                            {"lhs": args[0], "rhs": args[1], "dst": h}, attrs, (idx,)))
        elif mnem == "commit":
            ty, name = result_type(sig), attrs.pop("name")
            p.add(name, ty[0], ty[1], "output")
            ssa[res] = name
            o = {"src": args[0], "dst": name}
            if "bias" in attrs:
                o["bias"] = attrs["bias"]
            p.ops.append(Op("commit", o, attrs, (idx,)))
        elif mnem == "evict":
            p.ops.append(Op("evict", {"handle": args[0]}, attrs, (idx,)))
        elif mnem in _POSITIONAL:
            keys = _POSITIONAL[mnem]
            if not _MIN_OPERANDS.get(mnem, len(keys)) <= len(args) <= len(keys):
                raise SyntaxErrorIface(f"{mnem} takes {len(keys)} operands, found {len(args)}")
            o = dict(zip(keys, args))
            if mnem != "fence":
                ty, name = result_type(sig), attrs.pop("name")
                p.add(name, ty[0], ty[1], "output")
                ssa[res] = name
                o["dst"] = name
            if "bias" in attrs:
                o["bias"] = attrs["bias"]
            p.ops.append(Op(_KIND.get(mnem, mnem), o, attrs, (idx,)))
        else:
            raise SyntaxErrorIface(f"unknown operation merlin_iface.{mnem}")
    used = {v for op in p.ops for k, v in op.operands.items() if k != "dst"}
    for h in acc:
        if h not in used:
            raise SyntaxErrorIface("a matmul result is never committed")
    if not any(t.role == "output" for t in p.tensors.values()):
        raise SyntaxErrorIface("the program produces no tensor")
    # Results are the produced tensors no later operation consumes.
    read = {resident.get(v, v) for op in p.ops for k, v in op.operands.items() if k != "dst"}
    read |= {v for op in p.ops for k, v in op.operands.items() if k != "dst"}
    for t in p.tensors.values():
        if t.role == "output":
            if t.name in read:
                t.role = "intermediate"
            else:
                p.outputs.append(t.name)
    publish_in_order(p)
    return p
