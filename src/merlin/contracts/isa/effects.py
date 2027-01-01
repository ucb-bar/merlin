"""Expand ISA effects from hardware equations without loading analysis plugins."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from typing import TYPE_CHECKING

from ..formulas import Formula, all_of
from ..views import Record

if TYPE_CHECKING:
    from .equations import ConditionalTransfer, Transfer
    from .rocc import Instruction


def _record(value: object) -> object:
    """Serialize only at the contract boundary. The same Expr validator binds every use."""
    if isinstance(value, Formula):
        return str(value)
    if isinstance(value, dict):
        return {name: _record(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_record(item) for item in value]
    return value


def serialized(recipe: Record) -> Record:
    """Compile the symbols in an effect into expressions for the command evaluator."""
    result = _record(recipe)
    assert isinstance(result, dict)
    return result


def binding(*, host_registers: str, roles: Record, command_effects: Record, memory_reads: Record, memory_writes: Record,
            **facts: object) -> Record:
    """Fail closed when an effect refers to an unclassified command."""
    names = [name for group in roles.values() for name in group]
    if len(names) != len(set(names)):
        raise ValueError("each command must have one role")
    unknown = (command_effects.keys() | memory_reads.keys() | memory_writes.keys()) - set(names)
    if unknown:
        raise ValueError(f"unclassified effect commands: {sorted(unknown)}")
    result = _record(dict(schema="merlin.command_binding", spec={"path": ".", "host_registers": host_registers},
                roles=roles, command_effects=command_effects, memory_reads=memory_reads,
                memory_writes=memory_writes, **facts))
    assert isinstance(result, dict)
    return result


def region(name: str, address: Formula | int, row_bytes: Formula | int, *, rows: Formula | int | None = None,
           row_stride: Formula | int | None = None, repeat: list[list[Formula | int]] | None = None, when: Formula | None = None,
           requires: Formula | None = None) -> Record:
    """A rectangular access, optionally repeated at outer strides (all distances in bytes)."""
    if (rows is None) != (row_stride is None):
        raise ValueError("repeated rows require both count and stride")
    return {key: value for key, value in locals().items() if value is not None}


def tiled_rows(name: str, address: Formula, *, groups: Formula, columns: Formula, tile: Formula, row_stride: Formula, group_stride: Formula,
               element_bytes: Formula | int, column_tail: Formula, burst_tiles: Formula | int, offset_limit: Formula | int, when: Formula,
               row_tail: Formula | None = None, requires: Formula | None = None,
               spacing: Formula | None = None) -> Iterator[Record]:
    """Rows transferred in square tiles with an independently configured row pitch.

    Group stride counts tiles. The offset limit bounds the start of the
    last burst. Omitting row_tail requests complete groups, including padding.
    """
    if spacing is not None:
        # A burst moves contiguous elements, but the address generator may use
        # a different unit between bursts. Only the final burst has a column tail.
        nonfinal = (columns - 1) // burst_tiles
        step = tile * spacing
        pitch = group_stride * step
        last_start = nonfinal * burst_tiles
        fits = ((groups - 1) * group_stride + last_start) * step < offset_limit
        guard = fits if requires is None else all_of(requires, fits)
        for final_row in ((False,) if row_tail is None else (False, True)):
            offset = (groups - 1) * pitch if final_row else 0
            count = groups if row_tail is None else groups - 1
            repeat: list[list[Formula | int]] = [] if final_row else [[count, pitch]]
            rows = tile - row_tail if final_row and row_tail is not None else tile
            label = name + (" last row tile" if final_row else "")
            yield region(label, address + offset, tile * burst_tiles * element_bytes, rows=rows,
                         row_stride=row_stride, repeat=[*repeat, [nonfinal, step * burst_tiles]],
                         when=when, requires=guard)
            tail = ((columns - last_start) * tile - column_tail) * element_bytes
            yield region(label + " last burst", address + offset + last_start * step, tail, rows=rows,
                         row_stride=row_stride, repeat=repeat or None, when=when, requires=guard)
        return
    pitch = group_stride * tile * element_bytes
    last = (groups - 1) * group_stride + (columns - 1) // burst_tiles * burst_tiles
    fits = last * tile * element_bytes < offset_limit
    width = (columns * tile - column_tail) * element_bytes
    complete = groups if row_tail is None else groups - 1
    yield region(name, address, width, rows=tile, when=when, row_stride=row_stride,
                 repeat=[[complete, pitch]], requires=all_of(requires, fits) if requires is not None else fits)
    if row_tail is not None:
        start = address + (groups - 1) * group_stride * tile * element_bytes
        yield region(name + " last row tile", start, width, rows=tile - row_tail,
                     when=when, row_stride=row_stride, requires=requires)


def footprint(*regions: Record | Transfer | ConditionalTransfer, values: Record | None = None, when: Formula | None = None,
              requires: Formula | None = None) -> Record:
    result: Record = {"regions": [r if isinstance(r, dict) else r.record() for r in regions]}
    if values:
        result["values"] = values
    if when is not None:
        result["when"] = when
    if requires is not None:
        result["requires"] = requires
    return result


def bind_controls(instructions: list[Instruction], loops: Record) -> list[str]:
    """Derive each loop's configuration dependencies from the names read by its equations."""
    controls = {op.name: op for op in instructions if op.hw_ctrl}
    active = {key for key, op in controls.items() if op.available}
    if not loops.keys() <= active:
        raise ValueError("launch is absent or reserved in ISA or disabled")
    configured = set()
    for loop in loops.values():
        referenced = {name.partition(".")[0] for name in loop.get("resets", {})}
        for expression in loop["values"].values():
            referenced.update(node.id for node in ast.walk(ast.parse(str(expression), mode="eval"))
                              if isinstance(node, ast.Name))
        settings = [name for name in controls if name in referenced and name not in loops]
        if "configured_by" in loop and set(loop["configured_by"]) != set(settings):
            raise ValueError("controller settings disagree with the ISA launch")
        loop.setdefault("configured_by", settings)
        configured.update(settings)
    if active != configured.union(loops):
        raise ValueError(f"hardware controls and ISA disagree: {sorted(active ^ configured.union(loops))}")
    return [name for name in controls if name not in loops]


def requires(scope: str = "", **constants: int) -> dict[str, list[int]]:
    """A conjunction of field equalities for one instruction or named form."""
    if scope and not scope.isidentifier():
        raise ValueError(f"invalid command form {scope!r}")
    if any(type(value) is not int for value in constants.values()):
        raise TypeError("field constraints require integer constants")
    prefix = scope + "." if scope else ""
    return {prefix + field: [value] for field, value in constants.items()}


def action(kind: str, *direct: str, when: dict[str, list[int]] | None = None, **ports: str) -> Record:
    """Bind logical operands to instruction fields. Direct operands keep their own name."""
    if not kind.isidentifier() or any(not key.isidentifier() for key in direct):
        raise ValueError("invalid action or port name")
    if len(set(direct)) != len(direct) or set(direct).intersection(ports):
        raise ValueError("duplicate logical port")
    if any(not all(part.isidentifier() for part in field.split(".")) for field in ports.values()):
        raise ValueError("invalid field path")
    return {"action": kind, "fields": {**{k: k for k in direct}, **ports}, "requires": when or {}}


def hardware_loop(*, source: str, slots: int, values: Record, shape: list[Formula | str], product_order: list[str],
                  unrolls_to: Record, unrolls_when: Formula, overwrites: Record, resets: Record | None = None,
                  configured_by: list[str] | None = None, addresses: list[Formula | str] | None = None,
                  strides: list[Formula | str] | None = None) -> Record:
    """Validate references before exporting equations, preserving their evaluation order."""
    if type(slots) is not int or slots <= 0 or not source:
        raise ValueError("hardware loop needs a source and a positive number of slots")
    if not isinstance(unrolls_when, Formula):
        raise TypeError("the expansion guard must be a symbolic expression")
    for name, count in unrolls_to.items():
        if not name.isidentifier() or not (isinstance(count, Formula) or type(count) is int and count >= 0):
            raise ValueError(f"invalid command count for {name}")
    if not product_order or len(set(product_order)) != len(product_order) or set(product_order) - unrolls_to.keys():
        raise ValueError("each product stage needs its own issue count")
    record: Record = {"source": source, "slots": slots, "values": values, "product_order": product_order,
                  "unrolls_to": unrolls_to, "unrolls_when": unrolls_when, "overwrites": overwrites}
    for group, axes in (("shape", shape), ("addresses", addresses), ("strides", strides)):
        if axes is None:
            continue
        if not axes or len(set(map(str, axes))) != len(axes):
            raise ValueError(f"expected distinct {group} bindings")
        for axis in axes:
            if str(axis) not in values:
                raise ValueError(f"unknown {group} binding {axis}")
        record[group] = axes
    if resets is not None:
        record["resets"] = resets
    if configured_by is not None:
        record["configured_by"] = configured_by
    return record
