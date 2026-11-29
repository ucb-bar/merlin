"""What a command does to the scalar machine's memory, and which local rows its operands name.

A target description declares, per RTL command name, the bytes of the scalar machine's memory the
command writes (``memory_writes``). Each footprint is a set of expressions over the command's spec
fields and register operands, the latest value of another command's field (``CONFIG_CMD.store.
host_stride_bytes``), the spec's selected configuration (``sw.mesh_dim``) and ``element_bytes``,
chosen from the spec's numeric formats. A command whose footprint is unknown, or declared
``unbounded``, may have written any byte the lift does not keep.

``local_addresses`` names the spec fields that carry local (scratchpad or accumulator) rows and
joins each spec memory to the RTL storage fact that implements it; the two must agree on banks,
rows per bank and row width.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass

FUNCTIONS = {"bits": lambda v, low, width: (v >> low) & ((1 << width) - 1),
             "sext": lambda v, width: (v & ((1 << width) - 1)) - ((v >> (width - 1) & 1) << width)}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
           ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Gt: operator.gt, ast.GtE: operator.ge}
MAX_BYTES = 1 << 24  # a larger footprint is treated as unbounded


class EffectError(ValueError):
    pass


def _dotted(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return None if head is None else f"{head}.{node.attr}"
    return None


class Expr:
    """An integer expression over named values; any unknown input makes the result unknown."""

    def __init__(self, text: str, names: set[str]):
        self.text = text
        try:
            self.tree = ast.parse(text, mode="eval").body
        except SyntaxError as error:
            raise EffectError(f"{text!r}: {error.msg}") from None
        self._check(self.tree, names)

    def _check(self, node, names) -> None:
        name = _dotted(node)
        if name is not None:
            if name not in names:
                raise EffectError(f"{self.text!r}: {name} is not a field, operand or constant")
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            pass
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            self._check(node.left, names)
            self._check(node.right, names)
        elif isinstance(node, ast.BoolOp) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub))):
            for child in getattr(node, "values", None) or [node.operand]:
                self._check(child, names)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            self._check(node.left, names)
            self._check(node.comparators[0], names)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            for arg in node.args:
                self._check(arg, names)
        else:
            raise EffectError(f"{self.text!r}: unsupported {type(node).__name__}")

    def __call__(self, env: dict) -> int | None:
        return self._eval(self.tree, env)

    def _eval(self, node, env):
        name = _dotted(node)
        if name is not None:
            return env.get(name)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BoolOp):
            values = [self._eval(v, env) for v in node.values]
            if isinstance(node.op, ast.And):
                return 0 if any(v == 0 for v in values) else None if None in values else 1
            return 1 if any(v for v in values) else None if None in values else 0
        if isinstance(node, ast.Call):
            args = [self._eval(a, env) for a in node.args]
            return None if None in args else FUNCTIONS[node.func.id](*args)
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, env)
            return None if v is None else (int(not v) if isinstance(node.op, ast.Not) else -v)
        if isinstance(node, ast.Compare):
            a, b = self._eval(node.left, env), self._eval(node.comparators[0], env)
            return None if a is None or b is None else int(_COMPARE[type(node.ops[0])](a, b))
        a, b = self._eval(node.left, env), self._eval(node.right, env)
        if a is None or b is None or (type(node.op) in (ast.FloorDiv, ast.Mod) and b == 0):
            return None
        return _BINARY[type(node.op)](a, b)


@dataclass(frozen=True)
class Footprint:
    """The memory one command writes: ``rows`` rows of ``row_bytes`` bytes, ``row_stride`` apart, from ``address``."""

    command: str
    address: Expr | None = None
    row_bytes: Expr | None = None
    rows: Expr | None = None
    row_stride: Expr | None = None
    elements: tuple = ()  # (condition or None, bytes, format name), the first that holds
    requires: Expr | None = None
    unbounded: str | None = None

    def evaluate(self, env: dict, mask: int) -> dict:
        """``{"ranges": [[first, end], ...]}``, or ``{"unbounded": why}`` when the bytes cannot be bounded."""
        if self.unbounded:
            return {"unbounded": self.unbounded}
        if self.requires is not None:
            holds = self.requires(env)
            if not holds:
                return {"unbounded": f"{self.requires.text} {'is unknown' if holds is None else 'does not hold'}"}
        if self.elements:
            env = {**env, "element_bytes": self._element_bytes(env)}
            if env["element_bytes"] is None:
                return {"unbounded": "the element format is unknown"}
        terms = {}
        for key in ("address", "row_bytes", "rows", "row_stride"):
            expr = getattr(self, key)
            if expr is None:
                continue
            terms[key] = expr(env)
            if terms[key] is None:
                return {"unbounded": f"{key} {expr.text} is unknown"}
        rows, row_bytes = terms.get("rows", 1), terms["row_bytes"]
        if rows <= 0 or row_bytes <= 0:
            return {"ranges": []}
        if rows * row_bytes > MAX_BYTES:
            return {"unbounded": f"{rows} rows of {row_bytes} bytes exceed {MAX_BYTES} bytes"}
        stride = terms.get("row_stride", row_bytes)
        ranges = []
        for lo in sorted((terms["address"] + r * stride) & mask for r in range(rows)):
            if ranges and lo <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], lo + row_bytes)
            else:
                ranges.append([lo, lo + row_bytes])
        out = {"ranges": ranges, "rows": rows, "row_bytes": row_bytes, "row_stride": stride}
        if self.elements:
            out["element_bytes"] = env["element_bytes"]
        return out

    def _element_bytes(self, env: dict) -> int | None:
        for condition, size, _ in self.elements:
            holds = 1 if condition is None else condition(env)
            if holds is None:
                return None
            if holds:
                return size
        return None


def footprints(doc: dict, layouts: dict, patterns: set[str], design) -> dict[str, Footprint]:
    """Compile a target description's ``memory_writes`` against the spec's fields, formats and configuration."""
    if doc and design is None:
        raise EffectError("memory_writes needs a spec: element formats and fields come from it")
    others = {f"{name}.{f['name']}" for name, layout in layouts.items() for f in layout.fields}
    constants = {f"sw.{k}" for k in design.software["configuration"]} if design else set()
    formats = design.numerics["formats"] if design else {}
    out = {}
    for name, recipe in doc.items():
        if name not in patterns:
            raise EffectError(f"memory_writes names {name!r}, which the RTL catalog does not decode")
        if "unbounded" in recipe:
            out[name] = Footprint(name, unbounded=recipe["unbounded"])
            continue
        layout = layouts[name]
        own = {f["name"] for f in layout.fields} | set(layout.registers)
        elements = []
        for row in recipe.get("element_bytes", ()):
            fmt = formats.get(row["format"])
            if fmt is None:
                raise EffectError(f"{name}: element format {row['format']!r} is not in the spec's formats")
            when = Expr(row["when"], own | others | constants) if "when" in row else None
            elements.append((when, -(-fmt["bits"] // 8), row["format"]))
        names = own | others | constants | ({"element_bytes"} if elements else set())
        if "address" not in recipe or "row_bytes" not in recipe or ("rows" in recipe) != ("row_stride" in recipe):
            raise EffectError(f"{name}: a footprint needs address and row_bytes, and row_stride with rows")
        unknown = set(recipe) - {"address", "row_bytes", "rows", "row_stride", "element_bytes", "requires"}
        if unknown:
            raise EffectError(f"{name}: unknown footprint keys {sorted(unknown)}")
        exprs = {k: Expr(recipe[k], names) for k in ("address", "row_bytes", "rows", "row_stride", "requires") if k in recipe}
        out[name] = Footprint(name, elements=tuple(elements), **exprs)
    return out


def write_note(command: str, effect: dict, keep: list) -> str:
    """The write-log note of one memory effect."""
    if "unbounded" in effect:
        kept = ", ".join(f"[0x{lo:x}, 0x{hi:x})" for lo, hi in keep) or "nothing"
        return f"accelerator may have written any memory except {kept} ({command}: {effect['unbounded']})"
    lo, hi = effect["ranges"][0][0], effect["ranges"][-1][1]
    shape = "" if effect["rows"] == 1 else f", {effect['rows']} rows of {effect['row_bytes']} bytes every {effect['row_stride']}"
    if "relative_to" in effect:
        return f"accelerator wrote memory [sp0{lo:+#x}, sp0{hi:+#x}) where sp0 is {effect['relative_to']} ({command}{shape})"
    return f"accelerator wrote memory [0x{lo:x}, 0x{hi:x}) ({command}{shape})"


# ---- local addresses ------------------------------------------------------------------------

@dataclass(frozen=True)
class LocalMemory:
    name: str
    rows: int
    banks: int
    bank_rows: int
    row_bytes: int
    element_bits: int
    storage: str  # the RTL storage fact

    def to_json(self) -> dict:
        return {"rows": self.rows, "banks": self.banks, "bank_rows": self.bank_rows, "row_bytes": self.row_bytes,
                "element_bits": self.element_bits, "storage": self.storage}


@dataclass(frozen=True)
class LocalAddresses:
    """Fields ``<p>{row}`` name a row of memory ``memories[<p>{select}]``, unless ``<p>{garbage}`` is set."""

    row: str
    select: str
    garbage: str | None
    memories: tuple[LocalMemory, ...]

    def decode(self, fields: dict) -> tuple[dict, list]:
        """Each known local row field as memory, bank and row, and ``(field, memory)`` for rows outside their memory."""
        out, outside = {}, []
        for name, value in fields.items():
            if not name.endswith(self.row) or value is None:
                continue
            prefix = name[: -len(self.row)]
            select = fields.get(prefix + self.select)
            if select is None or select >= len(self.memories):
                continue
            if self.garbage and fields.get(prefix + self.garbage):
                out[name] = {"garbage": True}
                continue
            memory = self.memories[select]
            out[name] = {"memory": memory.name, "bank": value // memory.bank_rows, "row": value % memory.bank_rows}
            if value >= memory.rows:
                out[name]["outside"] = True
                outside.append((name, memory))
        return out, outside


def local_addresses(doc: dict, design, facts) -> LocalAddresses:
    """The declared local-row fields, with each spec memory checked against its RTL storage fact."""
    if design is None:
        raise EffectError("local_addresses needs a spec: memory geometry comes from it")
    memories = []
    for name, fact_id in doc["memories"]:
        spec = design.software["memories"].get(name)
        if spec is None:
            raise EffectError(f"local_addresses names memory {name!r}, which the spec does not describe")
        row_bytes = spec["address_unit"]["bytes"]
        rows = spec["bytes"] // row_bytes
        bits = design.numerics["formats"][spec["format"]]["bits"]
        rtl = facts.get(fact_id).value
        mine = {"banks": spec["banks"], "rows per bank": rows // spec["banks"], "row bits": row_bytes * 8,
                "element bits x row elements": bits * spec["row_elements"]}
        theirs = {"banks": rtl["instances"] * rtl["banks"], "rows per bank": rtl["depth"], "row bits": rtl["width"],
                  "element bits x row elements": rtl["width"]}
        differ = [f"{k} {mine[k]} (spec) vs {theirs[k]} (RTL)" for k in mine if mine[k] != theirs[k]]
        if differ:
            raise EffectError(f"memory {name} and {fact_id} differ: " + "; ".join(differ))
        memories.append(LocalMemory(name, rows, spec["banks"], rows // spec["banks"], row_bytes, bits, fact_id))
    return LocalAddresses(doc["row"], doc["select"], doc.get("garbage"), tuple(memories))
