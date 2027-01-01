"""Derive register effects, wait semantics and image metadata for a register-based word stream."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..formulas import Formula, sext
from ..hardware.bank_ports import BankPort, Occupancy
from ..hardware.images import WordImage
from ..hardware.storage import BankedMemory
from ..programming import SoftwareTarget, register_state
from ..views import Record
from .dma_effects import AlignedDMA
from .issue_rules import IssueGap, LoadSetting, Wait
from .operands import Tile, Value
from .ports import WordPort
from .registers import RegisterProducts, VectorTransfer
from .rv32 import (
    Commands,
    Instruction,
    InstructionCatalog,
    RegisterBankEncoding,
    SignedOperand,
)


def ordered_commands(commands: dict[str, Instruction], *families: Commands) -> tuple[Instruction, ...]:
    """Merge layouts sharing one selector, without relying on mnemonic or Python definition order."""
    codes: dict[int, Instruction] = {}
    field = None
    for family in families:
        for op in family.members(commands):
            ((key, code),) = op.selectors.items()
            if field is not None and field != key or code in codes:
                raise ValueError("expected a single unambiguous selector")
            codes[code] = op
            field = key
    return tuple(codes[n] for n in sorted(codes))


@dataclass(frozen=True)
class RegisterSpace:
    """An architectural register spans these physical rows, optionally per engine."""

    bank: RegisterBankEncoding
    storage: str
    rows: Formula | int
    writable: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.writable is not None:
            lo, hi = self.writable
            if not 0 <= lo <= hi:
                raise ValueError("invalid writable register interval")

    def bind(self, selectors: Record) -> Record:
        if type(self.rows) is int and self.rows <= 0:
            raise ValueError("expected a positive register span")
        try:
            name = self.storage.format_map(selectors)
        except KeyError as exc:
            raise ValueError(f"register storage needs selector {exc}") from exc
        return {"memory": name, "rows": str(self.rows)}


def register_effects(instructions: Iterable[Instruction], commands: Iterable[str], *,
                     registers: tuple[RegisterSpace, ...], ignore: tuple[str, ...] = (),
                     partial: Iterable[str] = ()) -> dict[str, Record]:
    """Project whole-register effects. A partial write cannot define a full register."""
    files = {reg.bank.register_file: reg for reg in registers}
    if len(files) != len(registers):
        raise ValueError("multiple storage bindings for the same register")
    active = set(commands) - set(partial)
    effects = {}
    for op in instructions:
        if op.name not in active:
            continue
        used = {operand.register_file for operand in op.registers} - set(ignore)
        if missing := used - files.keys():
            raise ValueError(f"{op.name}: unmapped register files {sorted(missing)}")
        if used:
            effects[op.name] = {"register_files": {key: files[key].bind(op.selectors) for key in sorted(used)}}
    return effects


@dataclass(frozen=True, kw_only=True)
class LinePort:
    load: Instruction
    store: Instruction
    line_slice: tuple[int, int]
    row_bytes: Formula
    capacity: Formula
    bank_rows: Formula
    byte_mask: Formula
    dma_alias: int | None = None

    def transfer(self, memory: str, rows: Formula | int) -> VectorTransfer:
        def address(command: Instruction, tile: Tile) -> tuple[str, SignedOperand]:
            match tile.at:
                case Value(node=["+", Value(node=["this", str(base)]), Value(node=["this", str(offset)])]) if tile.memory == memory:
                    (displacement,) = (
                        f for f in command.operands if isinstance(f, SignedOperand) and f.name == offset
                    )
                    return base, displacement
            raise ValueError(f"{command.name} needs a base and displacement in {memory}")

        base, offset = address(self.load, self.load.move[0])
        other, delta = address(self.store, self.store.move[1])
        if (base, offset) != (other, delta):
            raise ValueError("different addressing on a shared line port")
        return VectorTransfer(
            memory=memory,
            rows=Formula.constant(rows) if isinstance(rows, int) else rows,
            row_bytes=self.row_bytes,
            row=VectorTransfer.line(Formula.symbol(base), offset, self.line_slice),
            capacity=self.capacity,
            bank_rows=self.bank_rows,
        )

    def setting(self, command: Instruction, rule: LoadSetting) -> Record:
        (displacement,) = (
            op for op in command.operands if isinstance(op, SignedOperand) and op.name == rule.offset
        )
        (part,) = displacement.parts
        if rule.bytes != 1 or displacement.step != 1:
            raise ValueError("expected one byte addressed with an unscaled displacement")
        address = Formula.symbol(rule.base) + sext(Formula.symbol(part.name), part.bit_width)
        return {
            "memory": rule.memory,
            "row": (address & self.byte_mask) // self.row_bytes,
            "rows": Formula.constant(1),
            "columns": self.row_bytes,
        }


@dataclass(frozen=True, kw_only=True)
class WordStream:
    port: WordPort
    image: WordImage
    capacity: int
    tile: int
    dma: Wait
    beat_bytes: Formula
    address_bits: int
    lines: LinePort
    array: RegisterProducts
    vector: tuple[tuple[Commands, ...], ...]
    permutations: tuple[Instruction, ...]
    fence: Instruction
    registers: tuple[RegisterSpace, ...]
    scalar: str | None = None
    storage: Record
    sources: list[str]

    @property
    def line_register(self) -> RegisterSpace:
        """A whole-register move streams one line per register row in either direction."""
        bank = self.lines.load.move[1].memory
        if self.lines.store.move[0].memory != bank:
            raise ValueError("line transfers must use the same register file")
        (register,) = (reg for reg in self.registers if reg.bank.register_file == bank)
        return register

    def line_cycles(self, *, latency: int) -> dict[str, int]:
        """Symmetric transfers of one line per cycle after a fixed delay."""
        rows = self.line_register.bank.storage.rows
        if type(latency) is not int or latency < 0:
            raise ValueError("expected a nonnegative line latency")
        return {op.name: rows + latency for op in (self.lines.load, self.lines.store)}

    def shared_bank(
        self, memory: str, geometry: BankedMemory, *, scalar: tuple[Instruction, ...],
        after: int, write_after: int, wrap_scalar: bool = False, align_scalar_down: bool = False,
    ) -> BankPort:
        """Scalar accesses and DMA starts take one cycle. Line transfers reserve one cycle per row."""
        if not self.dma.issues:
            raise ValueError("expected the commands covered by a channel wait")
        single = tuple(op.name for op in scalar) + self.dma.issues
        lines, rows = self.lines, self.line_register.bank.storage.rows
        uses = {lines.load.name: Occupancy(after, rows), lines.store.name: Occupancy(write_after, rows)}
        if len(set(uses).union(single)) != 2 + len(single):
            raise ValueError("bank reservations must name distinct commands")
        uses.update(dict.fromkeys(single, Occupancy(after)))
        return BankPort.contiguous(memory, geometry, wrap_scalar=wrap_scalar, align_scalar_down=align_scalar_down, **uses)

    def project(self, target: SoftwareTarget) -> Record:
        isa = target.isa
        if not isinstance(isa, InstructionCatalog):
            raise TypeError("expected a word instruction catalog")
        commands = {item.name: item for item in isa.instructions}
        if len(commands) != len(isa.instructions):
            raise ValueError("duplicate instruction")
        channel, lines, matrix = self.dma, self.lines, self.array
        bank = self.line_register.bank
        if register_state(isa).get(bank.register_file) != bank.storage:
            raise ValueError("line port disagrees with the ISA register geometry")
        bound = (self.fence, lines.load, lines.store, *self.permutations, *matrix.instructions.values())
        for op in bound:
            if commands.get(op.name) is not op:
                raise ValueError(f"{op.name} belongs to a different catalog")
        (mover,) = target.transfers.movers
        if mover.load != mover.store:
            raise ValueError("a shared DMA channel requires symmetric transfer limits")
        if isa.channel_wait(channel.command) is not channel:
            raise ValueError("DMA channel belongs to a different wait protocol")
        dma = AlignedDMA.channel(
            commands,
            rule=channel,
            line_slice=lines.line_slice,
            address_bits=self.address_bits,
            row_bytes=str(lines.row_bytes),
            beat_bytes=str(self.beat_bytes),
            max_bytes=mover.load.max_row_bytes,
            capacity=str(lines.capacity),
            local_alias=lines.dma_alias,
        )
        copies: list[str] = []
        compute = list(matrix.products)
        # Keep traffic in selector order, independent of decode priority.
        for group in self.vector:
            for op in ordered_commands(commands, *group):
                (copies if op.tile.operation == "move" else compute).append(op.name)
        moves = [lines.load.name, lines.store.name, *copies, *(i.name for i in self.permutations), *matrix.moves]
        rules = {name: isa.issue.effect(name) for name in commands}
        (delay,) = (name for name, rule in rules.items() if isinstance(rule, IssueGap))
        loads = {name: rule for name, rule in rules.items() if isinstance(rule, LoadSetting)}
        settings = list(dict.fromkeys(rule.setting for rule in loads.values()))
        effects = register_effects(
            commands.values(), moves + compute + settings + list(loads), registers=self.registers,
            ignore=(self.port.registers if self.scalar is None else self.scalar,),
        )
        effects.update(dma.effects(lines.row_bytes))
        effects.update({name: {} for name in (dma.transfer.configure, delay, self.fence.name)})
        memory = dma.transfer.memory
        vector = lines.transfer(memory, self.line_register.rows)
        stores = vector.bind(effects, load=lines.load.name, store=lines.store.name)
        for name, rule in loads.items():
            if rule.memory != memory or rule.setting not in commands:
                raise ValueError(f"unbound setting load {name}")
            effects[name].update(reads=[lines.setting(isa[name], rule)])
        writable = {reg.storage: list(reg.writable) for reg in self.registers if reg.writable}
        return self.port.traffic(
            address_bits=dma.transfer.address_bits,
            effects=effects,
            reads=dma.reads(),
            writes=dma.writes() | stores,
            roles={
                "load": [dma.load],
                "store": [dma.store],
                "move": moves,
                "compute": compute,
                "config": [dma.transfer.configure, *loads, *settings],
                "sync": [dma.wait, self.fence.name],
                "control": [delay],
            },
            word_image=self.image.bind(dma, matrix, delay=delay, capacity=self.capacity, tile=self.tile),
            effect_sources=self.sources,
            effect_memories=self.storage,
            register_storage={"excluded": [memory], "scalar_writable": writable},
        )
