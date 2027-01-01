"""Target command access to host byte ranges and local storage rows.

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
A region with a ``cursor_reset`` names the bit that restarts its address generator. In a stream the
bound is valid only after observing a reset. A later transfer can start partway through the walk.

``local_addresses`` names the spec fields that carry local (scratchpad or accumulator) rows and
joins each spec memory to the RTL storage fact that implements it; the two must agree on banks,
rows per bank and row width. An RTL word is one row, whatever number of memories side by side
(``slices``) hold it, and a spec memory that leaves its bank partition undeclared takes the RTL's.
"""

from __future__ import annotations

import math
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from merlin.contracts.isa.access import StridedBytes
from merlin.contracts.isa.effect_expression import EffectError, Expr
from merlin.contracts.isa.indexed import AccessMap

MAX_BYTES = 1 << 24  # a larger footprint is treated as unbounded
MAX_RANGES = 1 << 16  # as is one of more separate byte ranges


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
        spans = merged_ranges([(a + i * stride, b + i * stride) for i in range(count) for a, b in spans])
    return spans


def merged_ranges(spans) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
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

    index: AccessMap | None = None
    cursor_reset: str | None = None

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
        if self.index is not None:
            try:
                spans = self.index.runs(env, terms["row_bytes"], max_points=MAX_RANGES, max_bytes=MAX_BYTES)
            except EffectError as error:
                return {"unbounded": f"{at}{error}"}
            return {**terms, "name": self.name, "points": len(spans), "spans": merged_ranges(spans)}
        repeat = []
        for count, stride in self.repeat:
            c, s = count(env), stride(env)
            if c is None or s is None:
                return {"unbounded": f"{at}repeat {count.text if c is None else stride.text} is unknown"}
            repeat.append((c, s))
        rows, row_bytes = terms.get("rows", 1), terms["row_bytes"]
        stride = terms.get("row_stride", row_bytes)
        out: dict = {"name": self.name} if self.name else {}
        out |= {"address": terms["address"], "rows": rows, "row_bytes": row_bytes, "row_stride": stride}
        if repeat:
            out["repeat"] = [list(r) for r in repeat]
        if "element_bytes" in env:
            out["element_bytes"] = env["element_bytes"]
        total = rows * row_bytes * math.prod(c for c, _ in repeat)
        if rows < 0 or row_bytes < 0 or any(c < 0 for c, _ in repeat):
            return {"unbounded": f"{at}negative transfer extent"}
        if total == 0:
            return {**out, "spans": []}
        if total > MAX_BYTES:
            return {"unbounded": f"{at}{total} bytes exceed {MAX_BYTES} bytes"}
        if not repeat and abs(stride) <= row_bytes:
            return {**out, "spans": [StridedBytes(0, rows, stride, row_bytes).bounds]}
        runs = _spans(0, row_bytes, [*repeat, (rows, stride)])
        if runs is None:
            return {"unbounded": f"{at}more than {MAX_RANGES} separate byte ranges"}
        return {**out, "spans": runs}


class WriteCursors:
    """A reset establishes a known start once. A partial walk can leave the next start unknown."""

    def __init__(self, writes: dict[str, Footprint], *, at_origin: bool = False) -> None:
        if type(at_origin) is not bool:
            raise TypeError("initial write cursor state must be a boolean")
        self.resets = {r.cursor_reset for p in writes.values() for r in p.regions if r.cursor_reset}
        self.ready = self.resets.copy() if at_origin else set()

    def observe(self, name: str, fields: dict, relative: set[str], *, opaque: bool = False) -> None:
        if opaque:
            self.ready.clear()
            return
        for reset in self.resets:
            command, _, field = reset.partition(".")
            if command == name and field not in relative and fields.get(field) == 1:
                self.ready.add(reset)

    def consume(self, regions: tuple[Region, ...], env: dict) -> str | None:
        # Unknown predicates can advance the cursor too, even for a zero-byte bound.
        active = {r.cursor_reset for r in regions if r.cursor_reset and (r.when is None or r.when(env) != 0)}
        missing = active - self.ready
        self.ready.difference_update(active)
        return min(missing, default=None)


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
        return set().union(*(e.names for e in exprs), *(r.index.names for r in self.regions if r.index))

    def evaluate(self, env: dict, mask: int, *, cursors: WriteCursors | None = None) -> dict:
        """Bound possible accesses. A standalone equation assumes the cursor is at its origin."""
        if self.unbounded:
            return {"unbounded": self.unbounded}
        if self.values:
            env = dict(env)
            for key, expr in self.values:
                env[key] = expr(env)
        holds = self.when(env) if self.when is not None else 1
        if holds == 0:
            return {"ranges": [], "regions": []}
        if cursors is not None and cursors.resets and (reset := cursors.consume(self.regions, env)):
            return {"unbounded": f"write cursor requires {reset}"}
        if holds is None and self.when is not None:
            return {"unbounded": f"{self.when.text} is unknown"}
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
                spans = [(r["address"] + lo, r["address"] + hi) for lo, hi in r.pop("spans")]
                if any(lo < 0 or hi > mask + 1 for lo, hi in spans):
                    kind = "indexed " if region.index else ""
                    return {"unbounded": f"{region.name or self.command}: {kind}address wraps"}
                ranges += spans
                if region.cursor_reset:
                    r["coverage"] = "upper_bound"
                regions.append({**r, "bytes": sum(hi - lo for lo, hi in spans)})
        return {"ranges": [list(s) for s in merged_ranges(ranges)], "regions": regions}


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
                "unbounded", "index", "cursor_reset"}


def footprints(doc: dict, layouts: dict, patterns: set[str], design, names: AbstractSet[str] = frozenset(),
               local: dict[str, set[str]] | None = None) -> dict[str, Footprint]:
    """Compile ``memory_writes`` or ``memory_reads`` against the spec's fields, formats and configuration.

    ``names`` are further names every expression may use; ``local`` adds names per command.
    """
    if doc and design is None:
        raise EffectError("footprints need a spec: element formats and fields come from it")
    others = ({f"{name}.{f['name']}" for name, layout in layouts.items() for f in layout.fields}
              | {f"{name}.{register}" for name, layout in layouts.items() for register in layout.registers})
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
        if command := getattr(layout, "spec", None):
            rule = design.isa.get("controllers", {}).get(command, {})
            own.update(rule.get("configured_by", ()))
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
            index = None
            if "index" in r:
                if "repeat" in r or "rows" in r:
                    raise EffectError(f"{where}: indexed and strided layouts cannot be combined")
                index = AccessMap.compile(r["index"], scope)
            reset = r.get("cursor_reset")
            if "cursor_reset" in r:
                command, _, field = reset.partition(".") if isinstance(reset, str) else ("", "", "")
                if command not in layouts or not any(
                    f["name"] == field and f["bits"][1] == 1 for f in layouts[command].fields
                ):
                    raise EffectError(f"{where}: expected a single-bit cursor reset field")
            regions.append(Region(
                r.get("name"), exprs["address"], exprs["row_bytes"], exprs.get("rows"), exprs.get("row_stride"),
                when=exprs.get("when"), requires=exprs.get("requires"), index=index, repeat=repeat,
                elements=mine, cursor_reset=reset,
            ))
        scope = own | ({"element_bytes"} if elements else set())
        out[name] = Footprint(name, tuple(regions), elements=elements, values=tuple(values),
                              when=Expr(recipe["when"], scope) if "when" in recipe else None,
                              requires=Expr(recipe["requires"], scope) if "requires" in recipe else None)
    return out


@dataclass(frozen=True)
class LocalMemory:
    name: str
    rows: int
    banks: int
    bank_rows: int
    row_bytes: int
    element_bits: int
    storage: str | tuple[str, ...]  # the RTL storage facts
    instance: str | None = None

    def to_json(self) -> dict:
        return {"rows": self.rows, "banks": self.banks, "bank_rows": self.bank_rows, "row_bytes": self.row_bytes,
                "element_bits": self.element_bits, "storage": self.storage}


@dataclass(frozen=True)
class LocalAddresses:
    """Fields ``<p>{row}`` name a row of memory ``memories[<p>{select}]``, unless ``<p>{garbage}`` is set."""

    row: str
    select: str
    garbage: str | dict[str, int] | None
    memories: tuple[LocalMemory, ...]

    @property
    def sentinel(self) -> dict[str, int]:
        if isinstance(self.garbage, str):
            return {self.garbage: 1}
        return self.garbage or {}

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
            tags = self.sentinel
            if tags and all(fields.get(prefix + suffix) == value for suffix, value in tags.items()):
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
    from ..hardware.facts import FactDisagreement, storage_fact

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
        try:
            store = storage_fact({"rtl_fact": fact_id}, facts)
        except FactDisagreement as error:
            raise EffectError(str(error)) from error
        if store is None:
            raise EffectError(f"missing local storage fact {fact_id}")
        rtl = store.value
        arrays = rtl["instances"] * rtl["banks"]
        banks = spec["banks"] or arrays  # an undeclared partition is the RTL's: its arrays, one word a row
        mine = {"banks": banks, "rows per bank": rows // banks, "row bits": row_bytes * 8,
                "element bits x row elements": bits * spec["row_elements"]}
        theirs = {"banks": arrays, "rows per bank": rtl["depth"], "row bits": rtl["width"],
                  "element bits x row elements": rtl["width"]}
        differ = [f"{k} {mine[k]} (spec) vs {theirs[k]} (RTL)" for k in mine if mine[k] != theirs[k]]
        if differ:
            raise EffectError(f"memory {name} and {fact_id} differ: " + "; ".join(differ))
        if spec.get("rtl_fact", fact_id) != fact_id:
            raise EffectError(f"memory {name} selects a different physical store")
        memories.append(LocalMemory(name, rows, banks, rows // banks, row_bytes, bits, fact_id))
    return LocalAddresses(doc["row"], doc["select"], doc.get("garbage"), tuple(memories))
