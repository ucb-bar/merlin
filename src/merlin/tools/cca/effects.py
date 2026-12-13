"""What a command does to the scalar machine's memory, and which local rows its operands name.

A target description declares, per RTL command name, the bytes of the scalar machine's memory the
command writes (``memory_writes``) and, for a report only, the bytes it reads (``memory_reads``).
A footprint is a list of regions, each ``rows`` rows of ``row_bytes`` bytes ``row_stride`` apart
from ``address``, repeated over ``repeat`` (``[count, stride]`` pairs, outermost first). Each term
is an expression over the command's spec fields and register operands, the latest value of another
command's field (``CONFIG_CMD.store.host_stride_bytes``), the spec's selected configuration
(``sw.mesh_dim``) and constants (``config.DMA_MAX_BYTES``), the byte size of each spec format
(``bytes.operand``), named values of a hardware loop or of the footprint itself (``values``, in
order), and ``element_bytes``, chosen from the spec's numeric formats. ``latest(<command>.<field>,
value)`` is that latest value, or ``value`` when the command has not executed, so a register the
command sets still holds what it held before. A footprint or region applies only ``when`` its
condition holds; an unknown condition, an unknown term or a failed ``requires`` makes it unbounded,
as does a region declared ``unbounded`` (with the reason) whenever it applies. A command whose
footprint is unbounded, or declared ``unbounded``, may have written any byte the lift does not keep.
The constant ``None`` stands for a value the description cannot know, such as state no command shows.

``local_addresses`` names the spec fields that carry local (scratchpad or accumulator) rows and
joins each spec memory to the RTL storage fact that implements it; the two must agree on banks,
rows per bank and row width. An RTL word is one row, whatever number of memories side by side
(``slices``) hold it, and a spec memory that leaves its bank partition undeclared takes the RTL's.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass

FUNCTIONS = {"bits": lambda v, low, width: (v >> low) & ((1 << width) - 1),
             "sext": lambda v, width: (v & ((1 << width) - 1)) - ((v >> (width - 1) & 1) << width),
             "min": min, "max": max}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
           ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Gt: operator.gt, ast.GtE: operator.ge}
MAX_BYTES = 1 << 24  # a larger footprint is treated as unbounded
MAX_RANGES = 1 << 16  # as is one of more separate byte ranges


class EffectError(ValueError):
    pass


def check_channel_retirement(events, *, launches, waits, channel_field, ring_slots):
    """Check an issued path for a cyclic command queue with per-channel completion.

    A wait releases the slot owned by its channel. Elapsed model cycles cannot
    establish the completion of a transfer with unbounded response latency.
    """
    if ring_slots < 1:
        raise ValueError("a command ring needs at least one slot")
    owners = [None] * ring_slots
    next_slot = 0
    for event in events:
        name = event["name"]
        if name not in launches and name not in waits:
            continue
        channel = event["fields"][channel_field]
        if channel is None:
            raise EffectError(f"{name} at PC {event['pc']}: unresolved channel")
        if name in waits:
            if channel in owners:
                owners[owners.index(channel)] = None
            continue
        if channel in owners or owners[next_slot] is not None:
            raise EffectError(f"{name} at PC {event['pc']}: completion unproven before reuse of "
                              f"channel {channel} or command slot {next_slot}")
        owners[next_slot] = channel
        next_slot = (next_slot + 1) % ring_slots
    pending = [ch for ch in owners if ch is not None]
    if pending:
        raise EffectError(f"DMA completion at halt is unproven for channels {pending}")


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
        self.names: set[str] = set()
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
            self.names.add(name)
        elif isinstance(node, ast.Constant) and (type(node.value) is int or node.value is None):
            pass  # None: a value the description cannot know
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
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "latest"
              and not node.keywords and len(node.args) == 2 and _dotted(node.args[0]) is not None):
            self._check(node.args[0], names)
            self._check(node.args[1], names)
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
        if isinstance(node, ast.Call) and node.func.id == "latest":
            name = _dotted(node.args[0])
            return env[name] if name in env else self._eval(node.args[1], env)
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


def _element_bytes(elements: tuple, env: dict) -> int | None:
    for condition, size, _ in elements:
        holds = 1 if condition is None else condition(env)
        if holds is None:
            return None
        if holds:
            return size
    return None


def _spans(lo: int, hi: int, repeat: list) -> list | None:
    """``[lo, hi)`` repeated over ``(count, stride)`` pairs, merged; ``None`` past ``MAX_RANGES``."""
    spans = [(lo, hi)]
    for count, stride in reversed(repeat):
        width = max(h for _, h in spans) - min(lo_ for lo_, _ in spans)
        if len(spans) == 1 and abs(stride) <= width:  # repetitions touch: one span
            first, last = spans[0][0] + min(0, (count - 1) * stride), spans[0][1] + max(0, (count - 1) * stride)
            spans = [(first, last)]
            continue
        if count * len(spans) > MAX_RANGES:
            return None
        spans = _merge([(a + i * stride, b + i * stride) for i in range(count) for a, b in spans])
    return spans


def _merge(spans) -> list:
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


@dataclass(frozen=True)
class Region:
    """``rows`` rows of ``row_bytes`` bytes, ``row_stride`` apart from ``address``, repeated over ``repeat``."""

    name: str | None
    address: Expr | None
    row_bytes: Expr | None
    rows: Expr | None = None
    row_stride: Expr | None = None
    repeat: tuple = ()  # (count, stride) expression pairs, outermost first
    when: Expr | None = None
    requires: Expr | None = None
    elements: tuple = ()  # overrides the footprint's
    unbounded: str | None = None  # why the bytes it writes cannot be bounded, when it applies

    def exprs(self):
        yield from (e for e in (self.address, self.row_bytes, self.rows, self.row_stride, self.when, self.requires) if e)
        for count, stride in self.repeat:
            yield from (count, stride)
        yield from (c for c, _, _ in self.elements if c)

    def evaluate(self, env: dict) -> dict:
        """``{"spans": [...], ...}`` from ``address``, or ``{"unbounded": why}``; no spans when ``when`` fails."""
        at = f"{self.name}: " if self.name else ""
        if self.when is not None:
            holds = self.when(env)
            if holds is None:
                return {"unbounded": f"{at}{self.when.text} is unknown"}
            if not holds:
                return {"spans": []}
        if self.unbounded:
            return {"unbounded": f"{at}{self.unbounded}"}
        if self.elements:
            env = {**env, "element_bytes": _element_bytes(self.elements, env)}
        if "element_bytes" in env and env["element_bytes"] is None:
            return {"unbounded": f"{at}the element format is unknown"}
        if self.requires is not None:
            holds = self.requires(env)
            if not holds:
                return {"unbounded": f"{at}{self.requires.text} {'is unknown' if holds is None else 'does not hold'}"}
        terms = {}
        for key in ("address", "row_bytes", "rows", "row_stride"):
            expr = getattr(self, key)
            if expr is not None:
                terms[key] = expr(env)
                if terms[key] is None:
                    return {"unbounded": f"{at}{key} {expr.text} is unknown"}
        repeat = []
        for count, stride in self.repeat:
            c, s = count(env), stride(env)
            if c is None or s is None:
                return {"unbounded": f"{at}repeat {count.text if c is None else stride.text} is unknown"}
            repeat.append((c, s))
        rows, row_bytes = terms.get("rows", 1), terms["row_bytes"]
        stride = terms.get("row_stride", row_bytes)
        out = {"name": self.name} if self.name else {}
        out |= {"address": terms["address"], "rows": rows, "row_bytes": row_bytes, "row_stride": stride}
        if repeat:
            out["repeat"] = [list(r) for r in repeat]
        if "element_bytes" in env:
            out["element_bytes"] = env["element_bytes"]
        total = rows * row_bytes * math.prod(c for c, _ in repeat)
        if rows <= 0 or row_bytes <= 0 or any(c <= 0 for c, _ in repeat):
            return {**out, "spans": []}
        if total > MAX_BYTES:
            return {"unbounded": f"{at}{total} bytes exceed {MAX_BYTES} bytes"}
        spans = _spans(0, row_bytes, [*repeat, (rows, stride)])
        if spans is None:
            return {"unbounded": f"{at}more than {MAX_RANGES} separate byte ranges"}
        return {**out, "spans": spans}


@dataclass(frozen=True)
class Footprint:
    """The memory one command writes or reads: the union of its regions."""

    command: str
    regions: tuple[Region, ...] = ()
    when: Expr | None = None
    requires: Expr | None = None
    elements: tuple = ()  # (condition or None, bytes, format name), the first that holds
    unbounded: str | None = None
    values: tuple[tuple[str, Expr], ...] = ()  # named expressions, in order, every other term may use

    @property
    def names(self) -> set[str]:
        exprs = [e for e in (self.when, self.requires) if e] + [c for c, _, _ in self.elements if c]
        exprs += [e for r in self.regions for e in r.exprs()] + [e for _, e in self.values]
        return set().union(*(e.names for e in exprs))

    def evaluate(self, env: dict, mask: int) -> dict:
        """``{"ranges": [[first, end], ...], "regions": [...]}``, or ``{"unbounded": why}``."""
        if self.unbounded:
            return {"unbounded": self.unbounded}
        if self.values:
            env = dict(env)
            for key, expr in self.values:
                env[key] = expr(env)
        if self.when is not None:
            holds = self.when(env)
            if holds is None:
                return {"unbounded": f"{self.when.text} is unknown"}
            if not holds:
                return {"ranges": [], "regions": []}
        if self.elements:
            env = {**env, "element_bytes": _element_bytes(self.elements, env)}
            if env["element_bytes"] is None:
                return {"unbounded": "the element format is unknown"}
        if self.requires is not None:
            holds = self.requires(env)
            if not holds:
                return {"unbounded": f"{self.requires.text} {'is unknown' if holds is None else 'does not hold'}"}
        regions, ranges = [], []
        for region in self.regions:
            r = region.evaluate(env)
            if "unbounded" in r:
                return r
            if r["spans"]:
                spans = [[(r["address"] + lo) & mask, ((r["address"] + lo) & mask) + hi - lo] for lo, hi in r.pop("spans")]
                ranges += spans
                regions.append({**r, "bytes": sum(hi - lo for lo, hi in spans)})
        return {"ranges": [list(s) for s in _merge(ranges)], "regions": regions}


def constants(design) -> dict:
    """Names every expression may use: ``sw.<parameter>``, ``config.<CONSTANT>`` and ``bytes.<format>``."""
    if design is None:
        return {}
    out = {f"sw.{k}": v for k, v in design.software["configuration"].items() if type(v) is int}
    out |= {f"config.{k}": v for k, v in ((design.configuration or {}).get("constants") or {}).items() if type(v) is int}
    out |= {f"bytes.{k}": -(-f["bits"] // 8) for k, f in design.numerics["formats"].items()}
    return out


def _elements(rows, names: set, formats: dict, where: str) -> tuple:
    out = []
    for row in rows:
        fmt = formats.get(row["format"])
        if fmt is None:
            raise EffectError(f"{where}: element format {row['format']!r} is not in the spec's formats")
        out.append((Expr(row["when"], names) if "when" in row else None, -(-fmt["bits"] // 8), row["format"]))
    return tuple(out)


_FOOTPRINT_KEYS = {"when", "requires", "element_bytes", "regions", "values"}
_REGION_KEYS = {"name", "when", "requires", "element_bytes", "address", "row_bytes", "rows", "row_stride", "repeat",
                "unbounded"}


def footprints(doc: dict, layouts: dict, patterns: set[str], design, names: set[str] = frozenset(),
               local: dict[str, set[str]] | None = None) -> dict[str, Footprint]:
    """Compile ``memory_writes`` or ``memory_reads`` against the spec's fields, formats and configuration.

    ``names`` are further names every expression may use; ``local`` adds names per command.
    """
    if doc and design is None:
        raise EffectError("footprints need a spec: element formats and fields come from it")
    others = {f"{name}.{f['name']}" for name, layout in layouts.items() for f in layout.fields}
    common = others | set(constants(design)) | set(names)
    formats = design.numerics["formats"] if design else {}
    out = {}
    for name, recipe in doc.items():
        if name not in patterns:
            raise EffectError(f"footprint names {name!r}, which the RTL catalog does not decode")
        if "unbounded" in recipe:
            out[name] = Footprint(name, unbounded=recipe["unbounded"])
            continue
        layout = layouts[name]
        own = {f["name"] for f in layout.fields} | set(layout.registers) | (local or {}).get(name, set()) | common
        unknown = set(recipe) - _FOOTPRINT_KEYS
        if unknown or not recipe.get("regions"):
            raise EffectError(f"{name}: a footprint has regions, and may have {sorted(_FOOTPRINT_KEYS - {'regions'})}")
        values = []
        for key, text in recipe.get("values", {}).items():
            if key in own:
                raise EffectError(f"{name}: value {key!r} is already a field, operand or constant")
            values.append((key, Expr(text, own)))
            own = own | {key}
        elements = _elements(recipe.get("element_bytes", ()), own, formats, name)
        regions = []
        for i, r in enumerate(recipe["regions"]):
            where = f"{name} region {r.get('name', i)}"
            if "unbounded" in r:
                if set(r) - {"name", "when", "unbounded"} or not r["unbounded"]:
                    raise EffectError(f"{where}: an unbounded region has its reason, and may have a name and when")
                when = Expr(r["when"], own) if "when" in r else None
                regions.append(Region(r.get("name"), None, None, when=when, unbounded=r["unbounded"]))
                continue
            if set(r) - _REGION_KEYS or "address" not in r or "row_bytes" not in r or ("rows" in r) != ("row_stride" in r):
                raise EffectError(f"{where}: a region needs address and row_bytes, row_stride with rows, and may have "
                                  f"{sorted(_REGION_KEYS - {'address', 'row_bytes', 'rows', 'row_stride'})}")
            mine = _elements(r.get("element_bytes", ()), own, formats, where)
            scope = own | ({"element_bytes"} if elements or mine else set())
            exprs = {k: Expr(r[k], scope) for k in ("address", "row_bytes", "rows", "row_stride", "when", "requires") if k in r}
            repeat = tuple((Expr(c, scope), Expr(s, scope)) for c, s in r.get("repeat", ()))
            regions.append(Region(r.get("name"), repeat=repeat, elements=mine, **exprs))
        scope = own | ({"element_bytes"} if elements else set())
        out[name] = Footprint(name, tuple(regions), elements=elements, values=tuple(values),
                              **{k: Expr(recipe[k], scope) for k in ("when", "requires") if k in recipe})
    return out


def _shape(region: dict) -> str:
    text = f"{region['rows']} rows of {region['row_bytes']} bytes every {region['row_stride']}"
    for count, stride in region.get("repeat", ()):
        text += f", {count} times every {stride}"
    return text


def write_note(command: str, effect: dict, keep: list) -> str:
    """The write-log note of one memory effect."""
    if "unbounded" in effect:
        kept = ", ".join(f"[0x{lo:x}, 0x{hi:x})" for lo, hi in keep) or "nothing"
        return f"accelerator may have written any memory except {kept} ({command}: {effect['unbounded']})"
    lo, hi = effect["ranges"][0][0], effect["ranges"][-1][1]
    regions = effect["regions"]
    if len(regions) == 1 and "name" not in regions[0]:
        r = regions[0]
        shape = "" if r["rows"] == 1 and "repeat" not in r else f", {_shape(r)}"
    else:
        shape = ": " + "; ".join(f"{r.get('name', 'region')} {_shape(r)}" for r in regions)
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
        arrays = rtl["instances"] * rtl["banks"]
        banks = spec["banks"] or arrays  # an undeclared partition is the RTL's: its arrays, one word a row
        mine = {"banks": banks, "rows per bank": rows // banks, "row bits": row_bytes * 8,
                "element bits x row elements": bits * spec["row_elements"]}
        theirs = {"banks": arrays, "rows per bank": rtl["depth"], "row bits": rtl["width"],
                  "element bits x row elements": rtl["width"]}
        differ = [f"{k} {mine[k]} (spec) vs {theirs[k]} (RTL)" for k in mine if mine[k] != theirs[k]]
        if differ:
            raise EffectError(f"memory {name} and {fact_id} differ: " + "; ".join(differ))
        memories.append(LocalMemory(name, rows, banks, rows // banks, row_bytes, bits, fact_id))
    return LocalAddresses(doc["row"], doc["select"], doc.get("garbage"), tuple(memories))
