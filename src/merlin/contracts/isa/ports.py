"""Programming interfaces for host-issued commands and native instruction streams."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..formulas import Formula
from ..views import Record
from .effects import binding
from .rocc import InstructionForm
from .rocc_binding import RoCCBinding


@dataclass(frozen=True, kw_only=True)
class HostPort:
    """A RoCC bus, the host ABI, and the runtime boundaries used in trace replay."""

    port: str
    base: int
    extensions: str
    logging: tuple[str, ...]
    exits: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.port.isidentifier() or type(self.base) is not int or self.base < 0:
            raise ValueError("expected a named command port and a nonnegative base address")
        symbols = self.logging + self.exits
        if len(set(symbols)) != len(symbols) or not all(symbols):
            raise ValueError("expected distinct runtime symbols")

    def connect(self, word: InstructionForm) -> RoCCBinding:
        return RoCCBinding(word, self.port, self.extensions, self.base, self.logging, self.exits)

    def traffic(self, word: InstructionForm, *, memories: Mapping[str, str], row: str, select: str,
                garbage: str | dict[str, int], roles: Record, effects: Record, reads: Record, writes: Record, **facts: object) -> Record:
        port = self.connect(word)
        return binding(host_registers="host_gpr", roles=roles, command_effects=effects, memory_reads=reads,
                       memory_writes=writes, local_addresses={"row": row, "select": select, "garbage": garbage,
                       "memories": [[name, path] for name, path in memories.items()]}, **port.interface(), **facts)


@dataclass(frozen=True, kw_only=True)
class WordPort:
    """A stream of little-endian 32-bit device words, addressed by word index."""

    signal: str
    decoder: str
    registers: str
    reset_zero: bool
    csrs: tuple[str, ...] = ()

    def traffic(self, *, address_bits: int, roles: Record, effects: Record, reads: Record, writes: Record,
                **facts: object) -> Record:
        return binding(
            host_registers=self.registers, roles=roles, command_effects=effects,
            memory_reads=reads, memory_writes=writes, host_address_bits=address_bits,
            machine={"pc_unit": "word", "extensions": "", "reset_zero": self.reset_zero, "csr_storage": list(self.csrs)},
            commands={"catalog": f"command.{self.signal}", "field": [0, 32], "decoded_in": [self.decoder]},
            sources={"word": self.signal}, image_format="raw-le32", **facts,
        )


@dataclass(frozen=True)
class RegisterRows:
    """An architectural register spans these physical rows, optionally per engine."""

    storage: str
    rows: Formula | int

    def bind(self, selectors: Record) -> Record:
        if type(self.rows) is int and self.rows <= 0:
            raise ValueError("expected a positive register span")
        try:
            name = self.storage.format_map(selectors)
        except KeyError as exc:
            raise ValueError(f"register storage needs selector {exc}") from exc
        return {"memory": name, "rows": str(self.rows)}


def register_effects(instructions: Iterable[Record], commands: Iterable[str], *,
                     files: Mapping[str, RegisterRows], ignore: tuple[str, ...] = (),
                     partial: Iterable[str] = ()) -> dict[str, Record]:
    """Project whole-register effects. A partial write cannot define a full register."""
    active = set(commands) - set(partial)
    effects = {}
    for op in instructions:
        if op["id"] not in active:
            continue
        used = {operand["register_file"] for operand in op.get("register_operands", ())} - set(ignore)
        if missing := used - files.keys():
            raise ValueError(f"{op['id']}: unmapped register files {sorted(missing)}")
        if used:
            effects[op["id"]] = {"register_files": {key: files[key].bind(op.get("fixed", {})) for key in sorted(used)}}
    return effects
