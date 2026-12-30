"""Geometry shared by line stores, register files and tagged memory links."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeAlias

from ..formulas import Formula
from ..views import Configuration, Record
from .configuration import DMA, Domain, configuration_record
from .storage import SRAM, BankedMemory

Value: TypeAlias = str | int | tuple[int, ...]


def _bits(size: int) -> int:
    if type(size) is not int or size < 1:
        raise ValueError("expected a positive addressable extent")
    return (size - 1).bit_length()


class Geometry:
    """Derive the exported address limits from the declared addressing units."""

    def __init__(self, **parameters: Value) -> None:
        self._parameters = {key: list(v) if isinstance(v, tuple) else v for key, v in parameters.items()}
        self._constants: dict[str, int] = {}

    def _group(self, name: str, *, constants: dict[str, int], **parameters: int) -> None:
        keys = {f"{name}_{k}" for k in (*parameters, *constants)}
        if not name.isidentifier() or keys & (self._parameters.keys() | self._constants.keys()):
            raise ValueError(f"invalid or repeated geometry group {name}")
        self._parameters.update({f"{name}_{k}": v for k, v in parameters.items()})
        self._constants.update({f"{name}_{k}": v for k, v in constants.items()})

    def rows(self, name: str, memory: SRAM) -> None:
        """Export row capacity and physical geometry when the bank partition is known."""
        layout = (
            {"banks": memory.banks, "bank_bytes": memory.bank_bytes, "address_bits": memory.address_bits}
            if isinstance(memory, BankedMemory)
            else {"row_bytes": memory.row_bytes}
        )
        self._group(name, rows=memory.rows, constants={"bytes": memory.size, **layout})

    def lines(self, name: str, memory: BankedMemory) -> None:
        """Line and byte masks bound address fields, not necessarily the valid memory interval."""
        line, byte = memory.address_bits, _bits(memory.size)
        self._group(
            name,
            banks=memory.banks,
            bank_bytes=memory.bank_bytes,
            line_bytes=memory.row_bytes,
            constants={
                "lines_per_bank": memory.bank_rows,
                "lines": memory.rows,
                "bytes": memory.size,
                "bank_bits": max(1, _bits(memory.banks)),
                "row_bits": _bits(memory.bank_rows),
                "line_address_bits": line,
                "byte_address_bits": byte,
                "line_mask": (1 << line) - 1,
                "byte_mask": (1 << byte) - 1,
            },
        )

    def registers(self, name: str, *, count: int, banks: int, rows: int, row_bytes: int) -> None:
        """Equally sized register banks addressed with a wrapping index."""
        if count != 1 << _bits(count) or banks != 1 << _bits(banks) or banks > count:
            raise ValueError("wrapping register files need power-of-two counts and equal banks")
        if any(type(v) is not int or v < 1 for v in (rows, row_bytes)):
            raise ValueError("expected positive register dimensions")
        self._group(
            name,
            banks=banks,
            constants={
                "index_mask": count - 1,
                "bank_rows": count // banks * rows,
                "row_bytes": row_bytes,
            },
        )

    def tagged_link(self, name: str, *, channels: int, inflight: int, beat_bytes: int, max_bytes: int) -> None:
        """Each in-flight transfer consumes one source ID, with no reserved IDs."""
        bits = _bits(inflight)
        if 1 << bits != inflight:
            raise ValueError("every outstanding DMA transfer needs its own link source ID")
        if any(type(v) is not int or v < 1 for v in (channels, beat_bytes, max_bytes)) or max_bytes < beat_bytes:
            raise ValueError("expected a positive channel count and room for a whole beat")
        self._group(
            name,
            channels=channels,
            inflight=inflight,
            constants={
                "beat_bytes": beat_bytes,
                "max_bytes": max_bytes,
                "source_bits": bits,
                "source_ids": 1 << bits,
                "link_source_ids": inflight,
            },
        )

    def export(
        self,
        target: str,
        *,
        platform: Mapping[str, object],
        domains: Mapping[str, Domain | tuple[int, ...]],
        unresolved: tuple[str, ...],
        dma: DMA | None = None,
        **constants: Value,
    ) -> Configuration:
        fields = (*self._parameters, *self._constants, *platform, *constants)
        if len({key.upper() for key in fields}) != len(fields):
            raise ValueError("platform or explicit constant shadows a geometry field")
        if {"parameters", "memories", "queues", "dma", "export_parameters"} & constants.keys():
            raise ValueError("reserved configuration keyword")
        derived: Record = {**self._constants, **constants}
        return configuration_record(
            target,
            parameters={**self._parameters, **platform},
            export_parameters=self._parameters,
            domains=dict(domains),
            unresolved=unresolved,
            dma=dma,
            **derived,
        )


class PhysicalStorage:
    """Bind logical rows and CIRCT selectors to the same physical instance paths."""

    def __init__(self) -> None:
        self.files: Record = {}
        self._arrays: list[str] = []

    @property
    def selectors(self) -> tuple[str, ...]:
        return tuple(self._arrays)

    def bind(
        self,
        name: str,
        path: str,
        *,
        row_bytes: int | Formula,
        rows: Formula | None = None,
        copies: int | None = None,
        instance: str | None = None,
        optional: bool = False,
    ) -> None:
        """Register families use CIRCT PATH:STEM. A repeated stem receives consecutive indices."""
        if name in self.files or not name.isidentifier() or not path:
            raise ValueError("expected a distinct named storage binding")
        if not isinstance(row_bytes, Formula) and (type(row_bytes) is not int or row_bytes < 1):
            raise ValueError("expected a positive row width")
        if rows is not None and not isinstance(rows, Formula):
            raise TypeError("expected symbolic rows")
        if type(optional) is not bool:
            raise TypeError("expected an explicit availability flag")
        if copies is not None and (type(copies) is not int or copies < 1):
            raise ValueError("expected a positive number of physical copies")
        paths = [path] if copies is None else [f"{path}{i}" for i in range(copies)]
        if ":" in path:
            root, stem = path.split(":", 1)
            if not root or not stem or ":" in stem or instance is not None:
                raise ValueError("expected a register array specified by PATH:STEM")
            self._arrays.extend(paths)
            paths = ["register_array." + x.replace("/", ".").replace(":", ".") for x in paths]
        entry: Record = {
            "rtl": paths if copies is not None else paths[0],
            "row_bytes": str(row_bytes) if isinstance(row_bytes, int) else row_bytes,
        }
        if rows is not None:
            entry["rows"] = rows
        if instance is not None:
            entry["instance"] = instance
        if optional:
            entry["allow_missing"] = True
        self.files[name] = entry
