"""Derive the mapping, dependency and scalar selector of a row-immediate port together."""

from __future__ import annotations

from dataclasses import dataclass

from ..numerics.declarations import IMMEDIATE, BinaryFloat, ScalarArithmetic
from ..views import Record
from .controller import ImmediateScan, immediate_rows
from .equations import Bytes, Rows
from .operands import TileWrite
from .rocc import Instruction


@dataclass(frozen=True)
class RowBuffer:
    """The same logical row view is visible to DMA and local operations."""

    name: str
    backing: str
    rows: Rows
    width: Bytes

    def __post_init__(self) -> None:
        if not self.name.isidentifier() or not self.backing.isidentifier():
            raise ValueError("expected a named buffer and backing memory")
        if not isinstance(self.rows, Rows) or not isinstance(self.width, Bytes):
            raise TypeError("expected row count and byte width")
        for extent in (self.rows.value, self.width.value):
            if isinstance(extent, int) and extent < 1:
                raise ValueError("empty row buffer")

    def bind(self, memories: dict[str, str]) -> Record:
        if self.backing not in memories:
            raise ValueError(f"{self.name} has no backing memory {self.backing}")
        return {
            self.name: {
                "rtl": memories[self.backing],
                "rows": str(self.rows.value),
                "row_bytes": str(self.width.value),
            }
        }


@dataclass(frozen=True)
class ScalarPort:
    instruction: Instruction
    scan: ImmediateScan
    opcodes: dict[str, int]
    live_buffers: int
    buffer: RowBuffer
    format: str
    arithmetic: ScalarArithmetic

    def __post_init__(self) -> None:
        layout, scan = self.instruction.active_form.registers, self.scan
        if not scan.addresses or type(self.live_buffers) is not int or self.live_buffers < 1:
            raise ValueError("a row mapping needs address fields and live storage")
        if (layout.register(scan.immediate) != layout.register(scan.selector)
                or any(layout.register(a) != layout.register(scan.count) for a in scan.addresses)):
            raise ValueError("expected one register for row addressing and one for the scalar operation")
        if layout[scan.immediate].width != self.arithmetic.format.bits:
            raise ValueError("immediate and element widths disagree")
        if (self.opcodes.keys() != set(self.arithmetic.operations) or len(set(self.opcodes.values())) != len(self.opcodes)
                or not all(layout[scan.selector].accepts(code, xlen=self.instruction.form.xlen) for code in self.opcodes.values())):
            raise ValueError("operation codes disagree with the selected arithmetic or selector")

    def mapping(self, name: str, *, semantics: str, tile_rows: int) -> ScalarMapping:
        return ScalarMapping(self, name, semantics, tile_rows)

    @classmethod
    def select(
        cls,
        instruction: Instruction,
        equations: tuple[TileWrite, ...],
        *,
        disabled: str,
        buffer: RowBuffer,
        format: str,
        arithmetic: ScalarArithmetic,
        live_buffers: int,
        element: BinaryFloat | None = None,
    ) -> ScalarPort:
        if element is not None and arithmetic.format != element:
            raise ValueError("scalar arithmetic disagrees with the row element type")
        command = instruction.name
        selector = instruction.selector
        selected = set(equations)
        rules = arithmetic.lanes
        variants = []
        opcodes: dict[str, int] = {}
        for code, case in instruction.selected_cases(selector).items():
            if case.selected is None or case.selected not in selected:
                continue
            op = case.selected.operation
            if op not in rules or case.numerical != rules[op]:
                raise ValueError(f"{command} selector {code} disagrees with its immediate arithmetic")
            opcodes[IMMEDIATE[op]] = code
            variants.append(case)
        if len(opcodes) != len(variants) or len(variants) != len(equations):
            raise ValueError(f"{command} does not match the declared row arithmetic")

        scan = immediate_rows(
            variants, selector=selector, disabled=disabled, memories={buffer.backing: buffer.name},
            row_width=str(buffer.width.value), formats={format}, operations=set(rules),
        )
        return cls(instruction, scan, opcodes, live_buffers, buffer, format, arithmetic)


@dataclass(frozen=True)
class ScalarMapping:
    """Software-visible arithmetic selected by a hardware profile."""

    port: ScalarPort
    name: str
    semantics: str
    tile_rows: int

    def bind(self, record: Record) -> None:
        port, tile = self.port, self.tile_rows
        command, scan = port.instruction, port.scan
        form = command.active_form
        layout = form.registers
        xlen = command.form.xlen
        # A profile can only add mappings to its own encoded instruction.
        payload, = (f for op in record["isa"]["instructions"] if op["id"] == command.name
                    for f in op["payloads"] if f["name"] == form.name)
        if [{k: v for k, v in reg.items() if k != "padding"} for reg in payload["registers"]] != layout.records(xlen):
            raise ValueError("scalar mapping and exported register layout disagree")
        store = record["sw"]["memories"][port.buffer.backing]
        row_bytes = store["address_unit"]["bytes"]
        if type(row_bytes) is not int or row_bytes <= 0:
            raise ValueError("expected a positive row width")
        columns, remainder = divmod(row_bytes * 8, port.arithmetic.format.bits)
        if remainder or columns < 1 or store["bytes"] % row_bytes or type(tile) is not int or tile <= 0:
            raise ValueError("vector lanes must occupy one addressable row")
        capacity = min(store["bytes"] // row_bytes, *(1 + layout[a].domain(xlen=xlen)[-1] for a in scan.addresses))
        if not store["banks"] or capacity % (store["banks"] * tile):
            raise ValueError("banks must contain whole addressable tiles")
        count = min(layout[scan.count].domain(xlen=xlen)[-1], capacity // (tile * port.live_buffers) * tile)
        if count < 1:
            raise ValueError("live buffers do not fit in local storage")
        ops = record["nums"].get("elementwise", {})
        mappings = record["sw"].get("elementwise_mappings", {})
        if self.name in mappings or self.semantics in ops:
            raise ValueError("duplicate elementwise binding")
        rule = {"format": port.format, "rounding": port.arithmetic.rounding, "operations": list(port.arithmetic.operations)}
        instruction = {"id": command.name, "payload": form.name, "register": layout.register(scan.selector),
                       "selector": scan.selector, "immediate": scan.immediate,
                       "rows": [layout.register(scan.count), scan.count], "opcodes": port.opcodes}
        bound = {"semantics": self.semantics, "columns": columns, "max_rows": count, "instruction": instruction}
        record["nums"]["elementwise"] = {**ops, self.semantics: rule}
        record["sw"]["elementwise_mappings"] = {**mappings, self.name: bound}
