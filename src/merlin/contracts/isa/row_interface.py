"""A host-issued array with a row DMA port and optional hardware sequencers."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula
from ..hardware.configuration import BankedMemory
from ..programming import SoftwareTarget
from ..views import Record
from .ports import HostPort
from .rocc import Instruction, InstructionCatalog
from .row_effects import banked_rows
from .traversal import ProductLoop, ProductStages


@dataclass(frozen=True, kw_only=True)
class LocalAddress:
    row: str
    select: str
    garbage: str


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


@dataclass(frozen=True, kw_only=True)
class ProductPort:
    stages: ProductStages
    preload: str
    preload_requires: Formula
    product_requires: Formula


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
        binding.command(product.stages.setup, reads=(product.preload,), requires=product.preload_requires)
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
            zero_is_period=dma.zero_is_period,
        )
        return binding.products(isa.controllers, product.stages, **self.controllers)
