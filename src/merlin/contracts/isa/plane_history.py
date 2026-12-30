"""Reaching byte ranges for instructions that file data under a live layout.

A match establishes producer coverage and layout compatibility in issue order.
Visibility, numerical correctness and scheduling are separate obligations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..views import Record
from .effect_expression import EffectError, Expr

if TYPE_CHECKING:
    from ..model import Design
    from .command_binding import Layout


@dataclass(frozen=True)
class PlaneProgram:
    load: str
    convert: str
    consume: str
    setting: str
    rule: Record
    mirror: str
    resident: str
    formats: tuple[tuple[str, Expr], ...]
    config_keys: frozenset[str]
    tags: tuple[Expr, ...]
    sizes: tuple[Expr, ...]
    when: Expr
    preserves: Expr
    flags: dict[str, bool]
    reset: tuple[int, ...]
    writeback: tuple[Expr, ...]

    @classmethod
    def bind(cls, design: Design, doc: Record, layouts: dict[str, Layout],
             common: set[str], values: dict[str, set[str]]) -> PlaneProgram | None:
        protocol = doc.get("dataflow", {}).get("protocol", {})
        if not (data := protocol.get("planes")):
            return None
        load, convert, consumer, setting = (data[k] for k in ("load", "convert", "consumer", "setting"))
        by_id = {op["id"]: op for op in design.isa["instructions"]}
        source, = by_id[layouts[load].spec]["payloads"]
        rule = source["issue_effect"]
        config, = by_id[layouts[setting].spec]["payloads"]
        if (rule["kind"] != "load_plane" or rule["acquire"]["setting"] != config["name"]
                or data["mirror"] not in rule["planes"]
                or len(rule["planes"]) != len(data["tags"]) or len(data["sizes"]) != len(data["tags"])):
            raise EffectError("plane layout and acquisition rules disagree")
        fields = protocol["commands"][convert]["fields"]
        command, = by_id[layouts[convert].spec]["payloads"]
        flags = set()
        for case in command["cases"]:
            block = case["block"]
            if block.get("mode_flag"):
                flags.add(block["mode_flag"])
            selectors = {expr[1]: bit for expr, bit in case["when"]}
            if selectors.get(fields["resident"]) != int(block["mirror"] == data["mirror"]):
                raise EffectError("resident selector and plane write disagree")
        updates = {}
        for name, layout in layouts.items():
            for form in by_id.get(layout.spec, {}).get("payloads", ()):
                if form.get("enables") in flags:
                    updates[name] = True
                if form.get("issue_effect", {}).get("flag") in flags:
                    updates[name] = False
        formats = []
        scope = common.copy()
        for name, formula in data["formats"].items():
            formats.append((name, Expr(formula, scope)))
            scope.add(name)
        launch = common | values[consumer] | {f["name"] for f in layouts[consumer].fields}
        if (data["reset"] and len(data["reset"]) != len(rule["planes"])) or len(data["writeback"]) not in (0, 3):
            raise EffectError("invalid plane reset or writeback arity")
        config_keys = frozenset(key for _, expr in formats for key in expr.names if key.partition(".")[0] in layouts)
        return cls(load, convert, consumer, setting, rule, data["mirror"], fields["resident"],
                   tuple(formats), config_keys, tuple(Expr(t, scope) for t in data["tags"]),
                   tuple(Expr(n, launch) for n in data["sizes"]),
                   Expr(data["when"], launch), Expr(data["preserves"], launch), updates,
                   tuple(data["reset"]), tuple(Expr(text, launch) for text in data["writeback"]))

    def layouts(self, env: Record, relative: set[str]) -> tuple[int | None, ...]:
        context = {k: None if k in relative else v for k, v in env.items()}
        for name, expression in self.formats:
            context[name] = expression(context)
        return tuple(tag(context) for tag in self.tags)


@dataclass(frozen=True)
class _Version:
    lo: int
    hi: int
    layout: int | None
    producer: int
    initial: bool


class PlaneHistory:
    """Keep disjoint last-writer intervals. Unknown overwrites invalidate prior claims."""

    def __init__(self, program: PlaneProgram):
        self.program = program
        self.versions: dict[str, list[_Version]] = {}
        self.modified = False

    def _write(self, plane: str, start: int, size: int, layout: int | None, step: int,
               *, initial: bool = False) -> Record:
        end = start + size
        versions = []
        for old in self.versions.get(plane, ()):
            if old.lo < start:
                versions.append(replace(old, hi=min(start, old.hi)))
            if old.hi > end:
                versions.append(replace(old, lo=max(end, old.lo)))
        versions.append(_Version(start, end, layout, step, initial))
        self.versions[plane] = sorted(versions, key=lambda v: v.lo)
        return {"plane": plane, "bytes": [start, end], "layout": layout, "step": step, "at_entry": initial}

    def _read(self, name: str, index: int | None, size: int | None, tag: int | None) -> Record:
        rule = self.program.rule
        span = rule["capacity"] // rule["banks"]
        result: Record = {"plane": name, "bank": index, "layout": tag, "producers": []}
        if index is None or size is None or tag is None:
            return dict(result, status="unknown_layout")
        if not 0 <= index < rule["banks"] or not 0 < size <= span:
            return dict(result, status="out_of_bounds")
        pos = index * span
        end = pos + size
        result["bytes"] = [pos, end]
        conditional = False
        for item in self.versions.get(name, ()):
            if item.hi <= pos:
                continue
            if item.lo > pos:
                break
            result["producers"].append({"step": item.producer, "bytes": [pos, min(end, item.hi)], "layout": item.layout})
            if item.initial:
                conditional = True
                reset = self.program.reset[rule["planes"].index(name)]
                result["producers"][-1]["reset_layout"] = reset
                if reset != tag:
                    return dict(result, status="unknown_layout", first_byte=pos)
            elif item.layout != tag:
                reason = "unknown_layout" if item.layout is None else "layout_mismatch"
                return dict(result, status=reason, first_byte=pos)
            pos = min(end, item.hi)
            if pos == end:
                return dict(result, status="requires_reset" if conditional else "matched")
        return dict(result, status="missing_producer", first_byte=pos)

    def observe(self, name: str, step: int, env: Record, relative: set[str], reads: Record | None,
                writes: Record | None, loop: Record | None) -> Record | None:
        p, rule = self.program, self.program.rule
        planes = rule["planes"]
        if name in p.flags:
            self.modified = p.flags[name]
        elif name == p.load or name == p.convert:
            if name == p.load:
                plane = env.get(rule["selector"])
                offset = env.get(rule["start"])
                view = reads
                if env.get(rule["gated"]) != 0 or relative.intersection(
                    (rule["selector"], rule["start"], rule["gated"])
                ):
                    plane = None
            else:
                if env.get(p.resident) == 0 and p.resident not in relative:
                    return None
                plane = planes.index(p.mirror) if env.get(p.resident) == 1 and p.resident not in relative else None
                offset, view = 0, writes
            regions = (view or {}).get("regions", ())
            size = regions[0].get("bytes") if len(regions) == 1 else None
            if name == p.load and size is not None:
                # Host intervals can overlap. The packed destination receives every row.
                size = regions[0]["rows"] * regions[0]["row_bytes"]
            if (plane is None or not 0 <= plane < len(planes) or offset is None or size is None
                    or offset < 0 or size <= 0 or offset + size > rule["capacity"]):
                self.versions.clear()
                return {"status": "unresolved_write"}
            tag = None if self.modified else p.layouts(env, relative)[plane]
            initial = bool(p.reset and p.config_keys) and tag is None and not self.modified and p.config_keys.isdisjoint(env)
            return self._write(planes[plane], offset, size, tag, step, initial=initial)
        elif loop is not None:
            if name != p.consume:
                self.versions.clear()
                return None
            context = {k: None if k in relative else v for k, v in env.items()}
            acquire = rule["acquire"]
            checks: Record = {"scope": "explicit_writes_in_issue_order", "status": "outside_domain"}
            if (not self.modified and p.when(context) == 1 and loop.get("reduction", {}).get("status") == "selected"
                    and context.get(f"{p.setting}.{acquire['enabled']}") == 0):
                records = [
                    self._read(plane, context.get(f"{p.setting}.{key}"), count(context), tag)
                    for plane, key, count, tag in zip(planes, acquire["selectors"], p.sizes,
                                                     p.layouts(context, set()), strict=True)
                ]
                checks["reads"] = records
                states = [r["status"] for r in records]
                checks["status"] = next((x for x in states if x not in ("matched", "requires_reset")),
                                        "requires_reset" if "requires_reset" in states else "matched")
            loop["planes"] = checks
            if p.writeback and checks.get("reads"):
                enabled, bank, size = (expr(context) for expr in p.writeback)
                span = rule["capacity"] // rule["banks"]
                if enabled == 1 and bank is not None and size is not None and (
                    0 <= bank < rule["banks"] and 0 < size <= span
                ):
                    tag = p.layouts(context, set())[planes.index(p.mirror)]
                    write = self._write(p.mirror, bank * span, size, tag, step)
                    checks["writeback"] = write
                    return write
            if p.preserves(context) != 1:
                self.versions.clear()
        return None
