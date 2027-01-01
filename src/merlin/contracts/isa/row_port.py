"""Derive the mapping, dependency and scalar selector of a row-immediate port together."""

from __future__ import annotations

from dataclasses import dataclass

from ..numerics.declarations import BinaryFloat, ScalarArithmetic
from ..programming import ImmediateRows
from ..views import Record
from .controller import immediate_rows
from .effects import action
from .equations import Bytes, Rows
from .projections import cases
from .rocc import InstructionCatalog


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
    binding: ImmediateRows
    effect: Record
    operation: Record
    buffer: RowBuffer
    format: str
    arithmetic: ScalarArithmetic

    def mapping(self, name: str, *, semantics: str, tile_rows: int) -> ScalarMapping:
        return ScalarMapping(self, name, semantics, tile_rows)

    @classmethod
    def from_catalog(
        cls,
        isa: InstructionCatalog,
        command: str,
        *,
        selector: str,
        disabled: str,
        buffer: RowBuffer,
        format: str,
        arithmetic: ScalarArithmetic,
        live_buffers: int,
        element: BinaryFloat | None = None,
    ) -> ScalarPort:
        if element is not None and arithmetic.format != element:
            raise ValueError("scalar arithmetic disagrees with the row element type")
        instructions = isa.build()
        variants = cases(instructions, command)
        (form,) = (
            p
            for item in instructions
            if item["id"] == command
            for p in item["payloads"]
        )
        meanings = []
        for variant in variants:
            numerical = variant.get("numerical", {})
            if (
                len(numerical.get("operations", ())) != 1
                or numerical.get("rounding") != arithmetic.rounding
            ):
                raise ValueError(
                    f"{command} needs one numerical operation with the declared rounding"
                )
            meanings.append(numerical["operations"][0])
        if len(set(meanings)) != len(meanings) or set(meanings) != set(
            arithmetic.operations
        ):
            raise ValueError(f"{command} does not match the declared row arithmetic")
        effects, guards, immediate = immediate_rows(
            variants,
            selector=selector,
            disabled=disabled,
            memories={buffer.backing: buffer.name},
            row_width=str(buffer.width.value),
            formats={format},
            operations={v["op"] for v in variants},
        )

        def register(name: str) -> str:
            owners = [
                reg["register"]
                for reg in form["registers"]
                for f in reg["fields"]
                if f["name"] == name
            ]
            if len(owners) != 1:
                raise ValueError(f"{command} needs one register for {name}")
            return str(owners[0])

        source, dest = effects["reads"][0], effects["writes"][0]
        rows = source["rows"]
        addresses = (source["row"], dest["row"])
        if register(selector) != register(immediate) or any(
            register(a) != register(rows) for a in addresses
        ):
            raise ValueError(
                "expected one register for row addressing and one for the scalar operation"
            )
        binding = ImmediateRows(
            command=command,
            payload=form["name"],
            register=register(selector),
            selector=selector,
            immediate=immediate,
            row_count=(register(rows), rows),
            addresses=addresses,
            opcodes=dict(zip(meanings, guards[selector], strict=True)),
            live_buffers=live_buffers,
        )
        return cls(
            binding,
            effects,
            action("pointwise", when=guards, op=selector, immediate=immediate),
            buffer,
            format,
            arithmetic,
        )


@dataclass(frozen=True)
class ScalarMapping:
    """Software-visible arithmetic selected by a hardware profile."""

    port: ScalarPort
    name: str
    semantics: str
    tile_rows: int

    def bind(self, record: Record) -> None:
        port = self.port
        row_bytes = record["sw"]["memories"][port.buffer.backing]["address_unit"][
            "bytes"
        ]
        columns, remainder = divmod(row_bytes * 8, port.arithmetic.format.bits)
        if remainder or columns < 1:
            raise ValueError("scalar format must pack a whole number of lanes per row")
        port.binding.bind(
            record,
            mapping=self.name,
            semantics=self.semantics,
            arithmetic=port.arithmetic,
            format_name=port.format,
            memory=port.buffer.backing,
            columns=columns,
            tile_rows=self.tile_rows,
        )
