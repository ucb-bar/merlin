"""A host-issued array with a row DMA port and optional hardware sequencers."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula
from ..hardware.configuration import BankedMemory
from ..programming import SoftwareTarget
from ..views import Record
from .access import WindowCopies
from .operands import Operand, Value, matches
from .ports import HostPort
from .rocc import Instruction, InstructionCatalog, SourceRegisters, TileRegisters
from .row_effects import banked_rows
from .traversal import ProductLoop, ProductStages


@dataclass(frozen=True, kw_only=True)
class LocalAddress:
    row: str
    select: str
    garbage: str | dict[str, int]

    @classmethod
    def tagged(cls, row_field: str, memory_field: str, /, **absent: int) -> LocalAddress:
        """Define the address predicate once for operand equations and physical traces."""
        if not {row_field, memory_field} <= absent.keys() or row_field == memory_field:
            raise ValueError("a tagged absent address must identify both the row and the memory")
        if any(not key.isidentifier() or type(value) is not int or value < 0 for key, value in absent.items()):
            raise ValueError("expected field names and unsigned constants for a local address")
        return cls(row="_" + row_field, select="_" + memory_field,
                   garbage={"_" + key: value for key, value in absent.items()})

    @classmethod
    def from_tiles(cls, tiles: TileRegisters, *, row: str, select: str, tags: tuple[str, ...]) -> LocalAddress:
        """Only the named address fields participate in the mesh's absent-operand comparison."""
        fields = SourceRegisters(tiles.mesh)
        values = {}
        for name in (row, *tags, select):
            field = fields[name]
            ones = (1 << field.bit_width) - 1
            if name in values or tiles.absent is None or (tiles.absent >> field.offset) & ones != ones:
                raise ValueError(f"{name}: expected a distinct field covered by the absent address")
            values[name] = ones
        return cls.tagged(row, select, **values)

    def absent(self, operand: Operand) -> Value:
        tags = {self.garbage: 1} if isinstance(self.garbage, str) else self.garbage
        return matches(operand, **{key.removeprefix("_"): value for key, value in tags.items()})


@dataclass(frozen=True, kw_only=True)
class BankedDMA:
    config: Instruction
    load: Instruction
    load_mode: str
    store_mode: str
    selector: str
    width: Formula
    address_bits: Formula
    copy_fields: tuple[str, ...]
    broadcast_zero_stride: bool
    zero_is_period: bool
    window: WindowCopies | None = None


@dataclass(frozen=True, kw_only=True)
class ProductPort:
    stages: ProductStages
    preload: str
    preload_requires: Formula
    product_requires: Formula
    transpose: Formula | None = None


@dataclass(frozen=True, kw_only=True)
class RowInterface:
    host: HostPort
    local: LocalAddress
    banks: dict[str, BankedMemory]
    dma: BankedDMA
    products: ProductPort
    controllers: dict[str, ProductLoop]
    controls: tuple[str, ...] = ()
    moves: tuple[str, ...] = ()

    def project(self, target: SoftwareTarget) -> Record:
        isa = target.isa
        if not isinstance(isa, InstructionCatalog) or isa.encoding is None:
            raise TypeError("expected a configured host instruction catalog")
        dma, product = self.dma, self.products
        if any(isa[op.name] is not op for op in (dma.load, dma.config)):
            raise ValueError("row port belongs to a different catalog")
        binding = self.host.connect(isa.encoding.rocc)
        binding.local_addresses(
            self.banks, row=self.local.row, select=self.local.select, garbage=self.local.garbage
        )
        if self.controls:
            binding.roles(control=self.controls)
        if self.moves:
            binding.roles(move=self.moves)
        preload: str | Record = product.preload
        if product.transpose is not None:
            preload = {"field": product.preload, "row_stride": 1, "transposed": str(product.transpose)}
        binding.command(product.stages.setup, reads=(preload,), requires=product.preload_requires)
        unused = target.programming["row_transfer"]["unused_operand"]
        binding.operation("matmul", extra_reads=(unused,), requires=product.product_requires)
        if len(target.dot) != 1 or target.dot[0].readout is None:
            raise ValueError("expected one array with a declared readout")
        readout = target.dot[0].readout.instruction
        if isa[readout.name] is not readout:
            raise ValueError("readout belongs to a different catalog")
        physical = {name: rtl for rtl, name in isa.aliases.items()}
        banked_rows(
            binding,
            target,
            config=dma.config.name,
            config_command=physical.get(dma.config.name, dma.config.name),
            load=dma.load.name,
            store=physical.get(readout.name, readout.name),
            load_mode=dma.load_mode,
            store_mode=dma.store_mode,
            selector=dma.selector,
            width=dma.width,
            address_bits=dma.address_bits,
            copy_fields=dma.copy_fields,
            broadcast_zero_stride=dma.broadcast_zero_stride,
            zero_is_period=dma.zero_is_period, window=dma.window,
        )
        return binding.products(isa.controllers, product.stages, **self.controllers)
