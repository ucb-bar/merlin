"""Derive register effects, wait semantics and image metadata for a register-based word stream."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula, sext
from ..hardware.bank_ports import BankPort, Occupancy
from ..hardware.images import WordImage
from ..hardware.storage import BankedMemory
from ..programming import SoftwareTarget
from ..views import Record
from .dma_effects import AlignedDMA
from .ports import RegisterRows, WordPort, register_effects
from .registers import RegisterProducts, VectorTransfer
from .rv32 import (
    Commands,
    Instruction,
    InstructionCatalog,
    RegisterBankEncoding,
    SignedOperand,
)


def ordered_commands(*families: Commands) -> tuple[str, ...]:
    """Merge layouts sharing one selector, without relying on mnemonic or Python definition order."""
    codes: dict[int, str] = {}
    field = None
    for family in families:
        for name, selectors in family.selectors.items():
            ((key, code),) = selectors.items()
            if field is not None and field != key or code in codes:
                raise ValueError("expected a single unambiguous selector")
            codes[code] = name
            field = key
    return tuple(codes[n] for n in sorted(codes))


@dataclass(frozen=True)
class RegisterSpace:
    bank: RegisterBankEncoding
    storage: str
    rows: Formula | int
    writable: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.writable is not None:
            lo, hi = self.writable
            if not 0 <= lo <= hi:
                raise ValueError("invalid writable register interval")


@dataclass(frozen=True, kw_only=True)
class LinePort:
    load: Instruction
    store: Instruction
    line_slice: tuple[int, int]
    row_bytes: Formula
    rows: Formula
    capacity: Formula
    bank_rows: Formula
    byte_mask: Formula
    dma_alias: int | None = None

    def cycles(self, rows: int, *, latency: int) -> dict[str, int]:
        """Symmetric transfers of one line per cycle after a fixed delay."""
        if type(rows) is not int or rows <= 0 or type(latency) is not int or latency < 0:
            raise ValueError("expected a positive line count and nonnegative latency")
        return {op.name: rows + latency for op in (self.load, self.store)}

    def transfer(self, memory: str, catalog: Record) -> VectorTransfer:
        def address(command: Instruction, role: str) -> tuple[str, SignedOperand]:
            (case,) = catalog[command.name]["cases"]
            (tile,) = case[role]
            match tile:
                case {"memory": space, "at": ["+", ["this", str(base)], ["this", str(offset)]]} if space == memory:
                    (displacement,) = (
                        f for f in command.operands if isinstance(f, SignedOperand) and f.name == offset
                    )
                    return base, displacement
            raise ValueError(f"{command.name} needs a base and displacement in {memory}")

        base, offset = address(self.load, "reads")
        other, delta = address(self.store, "writes")
        if (base, offset) != (other, delta):
            raise ValueError("different addressing on a shared line port")
        return VectorTransfer(
            memory=memory,
            rows=self.rows,
            row_bytes=self.row_bytes,
            row=VectorTransfer.line(Formula.symbol(base), offset, self.line_slice),
            capacity=self.capacity,
            bank_rows=self.bank_rows,
        )

    def setting(self, command: Instruction, rule: Record) -> Record:
        (displacement,) = (
            op for op in command.operands if isinstance(op, SignedOperand) and op.name == rule["offset"]
        )
        (part,) = displacement.parts
        if rule["bytes"] != 1 or displacement.step != 1:
            raise ValueError("expected one byte addressed with an unscaled displacement")
        address = Formula.symbol(rule["base"]) + sext(Formula.symbol(part.name), part.bit_width)
        return {
            "memory": rule["memory"],
            "row": (address & self.byte_mask) // self.row_bytes,
            "rows": Formula.constant(1),
            "columns": self.row_bytes,
        }


@dataclass(frozen=True, kw_only=True)
class TaggedChannel:
    """The wait protocol owns issue membership. Operand equations determine direction."""

    wait: Instruction
    starts: tuple[str, ...] = ()
    beat_bytes: Formula
    address_bits: int

    @classmethod
    def from_wait(
        cls, isa: InstructionCatalog, *, beat_bytes: Formula, address_bits: int, wait: str | None = None
    ) -> TaggedChannel:
        waits = [name for name, rule in isa.controllers.items() if rule["kind"] == "wait"]
        if wait is None:
            if len(waits) != 1:
                raise ValueError("select one DMA wait controller")
            wait = waits[0]
        if wait not in waits:
            raise ValueError(f"{wait} is not a wait controller")
        return cls(wait=isa[wait], starts=tuple(isa.controllers[wait]["issues"]), beat_bytes=beat_bytes, address_bits=address_bits)

    def shared_bank(
        self, memory: str, geometry: BankedMemory, *, lines: LinePort, rows: int, scalar: tuple[Instruction, ...],
        after: int, write_after: int, wrap_scalar: bool = False, align_scalar_down: bool = False,
    ) -> BankPort:
        """Scalar accesses and DMA starts take one cycle. Line transfers reserve one cycle per row."""
        if not self.starts:
            raise ValueError("expected the commands covered by a channel wait")
        single = tuple(op.name for op in scalar) + self.starts
        uses = {lines.load.name: Occupancy(after, rows), lines.store.name: Occupancy(write_after, rows)}
        if len(set(uses).union(single)) != 2 + len(single):
            raise ValueError("bank reservations must name distinct commands")
        uses.update(dict.fromkeys(single, Occupancy(after)))
        return BankPort.contiguous(memory, geometry, wrap_scalar=wrap_scalar, align_scalar_down=align_scalar_down, **uses)


@dataclass(frozen=True, kw_only=True)
class WordStream:
    port: WordPort
    image: WordImage
    capacity: int
    tile: int
    dma: TaggedChannel
    lines: LinePort
    array: RegisterProducts
    selector: str
    engines: dict[str, int]
    variants: Commands
    conversions: tuple[str, ...]
    vector: tuple[str, ...]
    permutations: tuple[Instruction, ...]
    fence: Instruction
    registers: tuple[RegisterSpace, ...]
    scalar: str | None = None
    storage: Record
    sources: list[str]

    def project(self, target: SoftwareTarget) -> Record:
        isa = target.isa
        if not isinstance(isa, InstructionCatalog):
            raise TypeError("expected a word instruction catalog")
        commands = {item["id"]: item for item in isa.build()}
        channel, lines = self.dma, self.lines
        for op in (
            channel.wait,
            self.fence,
            lines.load,
            lines.store,
            *self.permutations,
        ):
            if isa[op.name] is not op:
                raise ValueError(f"{op.name} belongs to a different catalog")
        (mover,) = target.movers
        if mover.load != mover.store:
            raise ValueError("a shared DMA channel requires symmetric transfer limits")
        dma = AlignedDMA.channel(
            commands,
            wait=channel.wait.name,
            rule=isa.controllers[channel.wait.name],
            line_slice=lines.line_slice,
            address_bits=channel.address_bits,
            row_bytes=str(lines.row_bytes),
            beat_bytes=str(channel.beat_bytes),
            max_bytes=mover.load.max_row_bytes,
            capacity=str(lines.capacity),
            local_alias=lines.dma_alias,
        )
        matrix = self.array.commands(
            commands,
            selector=self.selector,
            engines=self.engines,
            variants=self.variants.selectors,
            conversions=self.conversions,
        )
        copies: list[str] = []
        compute = list(matrix.products)
        for name in self.vector:
            (case,) = commands[name]["cases"]
            meaning = case.get("identity") or case["op"]
            if not meaning:
                raise ValueError(f"unresolved vector operation {name}")
            (copies if meaning == "move" else compute).append(name)
        moves = [lines.load.name, lines.store.name, *copies, *(i.name for i in self.permutations), *matrix.moves]
        rules = {name: row.get("issue_effect", {}) for name, row in commands.items()}
        (delay,) = (name for name, rule in rules.items() if rule.get("kind") == "issue_gap")
        loads = {name: rule for name, rule in rules.items() if rule.get("kind") == "load_setting"}
        settings = list(dict.fromkeys(rule["setting"] for rule in loads.values()))
        files = {reg.bank.register_file: RegisterRows(reg.storage, reg.rows) for reg in self.registers}
        if len(files) != len(self.registers):
            raise ValueError("multiple storage bindings for the same register")
        effects = register_effects(
            commands.values(), moves + compute + settings + list(loads), files=files, ignore=(self.port.registers if self.scalar is None else self.scalar,)
        )
        effects.update(dma.effects(lines.row_bytes))
        effects.update({name: {} for name in (dma.transfer.configure, delay, self.fence.name)})
        memory = dma.transfer.memory
        vector = lines.transfer(memory, commands)
        stores = vector.bind(effects, load=lines.load.name, store=lines.store.name)
        for name, rule in loads.items():
            if rule["memory"] != memory or rule["setting"] not in commands:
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
