"""A host-issued array with a row DMA port and optional hardware sequencers."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula
from ..programming import Memory, SoftwareTarget
from ..views import Record
from .access import WindowCopies
from .ports import HostPort
from .rocc import InstructionCatalog
from .row_effects import bind_banked_load, bind_row_store
from .row_products import ScaledRows
from .traversal import Launch


@dataclass(frozen=True, kw_only=True)
class RowInterface:
    host: HostPort
    rows: ScaledRows
    preload: str
    width: Formula
    address_bits: Formula
    copy_fields: tuple[str, ...]
    broadcast_zero_stride: bool
    zero_is_period: bool
    window_partitions: int | None = None
    controllers: dict[str, Launch]
    controls: tuple[str, ...] = ()
    moves: tuple[str, ...] = ()

    def project(self, target: SoftwareTarget) -> Record:
        isa = target.isa
        if not isinstance(isa, InstructionCatalog) or isa.encoding is None:
            raise TypeError("expected a configured host instruction catalog")
        rows = self.rows
        if rows.isa is not isa:
            raise ValueError("row port belongs to a different catalog")
        binding = self.host.connect(isa.encoding.rocc, target.physical_stores)
        transfer = rows.transfer
        if target.execution.protocol.get("row_transfer") is not transfer:
            raise ValueError("row interface and execution must use the same transfer")
        binding.roles(control=isa.issued(transfer.flush, *self.controls))
        if self.moves:
            binding.roles(move=isa.issued(*self.moves))
        rows.bind_product(binding, preload=self.preload)
        unit, = target.dot
        if not isinstance(unit.operands.A, Memory):
            raise TypeError("row transfer requires a memory-backed operand")
        readout = rows.readout(unit)
        store, config = isa.issued(rows.store, rows.config)
        partitions = self.window_partitions
        bind_banked_load(
            binding, rows.form(rows.load), config=rows.load_mode,
            repeat=transfer.repeat, selector=rows.destination_flag,
            width=self.width, address_bits=self.address_bits, broadcast_zero_stride=self.broadcast_zero_stride,
            copy_fields=self.copy_fields, window=None if partitions is None else WindowCopies(partitions),
        )
        bind_row_store(
            binding, store, readout, config=rows.store_mode,
            config_command=config, memories=target.storage.memories, width=self.width,
            prefix_format=unit.operands.A.format, zero_is_period=self.zero_is_period,
        )
        return binding.products(isa.controllers, rows.stages, **self.controllers)
