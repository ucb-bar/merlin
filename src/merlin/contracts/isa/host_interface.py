"""Host-visible configuration, transfers and state derived from operand equations."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula, Symbols, all_of, any_of, negate
from ..programming import Step
from ..views import Record
from .effects import action, footprint, requires
from .equations import Address, Bytes, Equations, Rows, Transfer
from .matrix import TileDMA
from .operands import partial_update
from .packing import DualReadout, InterleavedRows, PackedTable, PitchedPlane, Sideband
from .paired import PairedTiles
from .plane_transfer import PlaneGeometry
from .projections import LoadPort, RowDMA, cases
from .rocc import Instruction, InstructionCatalog, SourceRegisters
from .rocc_binding import Fields
from .row_port import RowBuffer
from .sequence import Stage
from .traffic import Traffic
from .traversal import ProductStages


@dataclass(frozen=True)
class Retained:
    """A partial update leaves the last full register value visible to readers."""

    command: str
    form: str
    registers: SourceRegisters
    preserve_when: str

    def __post_init__(self) -> None:
        selectors = [
            f
            for layout in (self.registers.rs1, self.registers.rs2)
            for f in layout or ()
            if f.name == self.preserve_when
        ]
        if len(selectors) != 1 or selectors[0].width != 1:
            raise ValueError("a retained setting needs one Boolean update flag")

    @classmethod
    def from_catalog(cls, isa: InstructionCatalog, name: str, form: str) -> Retained:
        """The ISA determines the full-write flag and the physical name of the setting."""
        payload, = (p for p in isa[name].payloads if p.name == form)
        update = partial_update(payload.behavior)
        if update is None or payload.availability in ("disabled", "reserved"):
            raise ValueError(f"{name}.{form} needs an available partial update")
        command = next((alias for alias, key in isa.aliases.items() if key == name), name)
        return cls(command, form, payload.registers, preserve_when=update[0])

    @property
    def fields(self) -> Fields:
        return Fields(self.registers, scope=f"{self.command}.{self.form}.{self.preserve_when}0")

    def full_update(self, isa: InstructionCatalog) -> Step:
        """The retained fields change only when the partial-update flag is clear."""
        instruction = isa[isa.aliases.get(self.command, self.command)]
        if self != self.from_catalog(isa, instruction.name, self.form):
            raise ValueError("retained setting does not match the selected command and layout")
        return isa.step(instruction.name, self.form, **{self.preserve_when: 0})

    def writes(self, output: str, **conditions: int) -> Configuration:
        """The full update selects this output. The encoding supplies any fixed fields."""
        if self.preserve_when in conditions:
            raise ValueError("the retained setting owns its update predicate")
        self.registers[output]
        return Configuration(self, output, conditions)


def constrained(op: Instruction, selected: dict[str, list[int]], *, form: str = "") -> dict[str, list[int]]:
    """Restrict a direct command to its supported fields and every singleton encoding domain."""
    (payload,) = (p for p in op.payloads if not form or p.name == form)
    if payload.availability in ("disabled", "reserved"):
        raise ValueError(f"unavailable command {op.name}")
    layout = payload.registers
    result = dict(selected)
    for name, values in selected.items():
        field = layout[name]
        if not values or not all(field.accepts(value, xlen=op.form.xlen) for value in values):
            raise ValueError(f"unsupported value for {name}")
    for group in layout.rs1, layout.rs2:
        for field in group or ():
            domain = field.domain(xlen=op.form.xlen)
            if domain[0] == domain[-1]:
                result[field.name] = [domain[0]]
    return {f"{form}.{key}" if form else key: values for key, values in result.items()}


@dataclass(frozen=True)
class Configuration:
    bank: Retained
    output: str
    conditions: dict[str, int]

    def bind(self, bus: BlockPort) -> None:
        bank = self.bank
        instruction = bus.isa[bus.isa.aliases.get(bank.command, bank.command)]
        fields = requires("", **self.conditions, **{bank.preserve_when: 0})
        guard = constrained(instruction, fields, form=bank.form)
        update = action("configure", when=guard, output=f"{bank.form}.{self.output}")
        bus.setting(instruction, retained=(bank,), **{bank.form: update})


@dataclass(frozen=True, kw_only=True)
class Controls:
    reset: Instruction
    wait: Instruction | None = None
    settings: tuple[Instruction, ...] = ()
    other: tuple[Instruction, ...] = ()

    @classmethod
    def on_flush(cls, isa: InstructionCatalog, *, settings: tuple[str, ...], other: tuple[str, ...] = ()) -> Controls:
        """Use a translation flush for reset. Status reads follow issue-rule order."""
        reset, status = [], []
        for (name, form), rule in isa.issue.entries.items():
            kind = rule.get("issue_effect", {}).get("kind")
            if kind in ("translation_flush", "counter_access", "queue_vacancy"):
                op = isa[name]
                if len(op.payloads) != 1 or form not in (None, op.payloads[0].name):
                    raise ValueError("an implicit control must occupy one whole instruction")
                if kind == "translation_flush":
                    reset.append(op)
                else:
                    status.append(name)
        names = (*settings, *other, *status)
        if len(reset) != 1 or len({reset[0].name, *names}) != len(names) + 1:
            raise ValueError("expected a unique flush and distinct status commands")
        return cls(reset=reset[0], settings=tuple(isa[n] for n in settings), other=tuple(isa[n] for n in (*other, *status)))

    def bind(self, bus: BlockPort) -> None:
        bus.commands.group("config", *(bus.command(op) for op in self.settings))
        if self.wait is not None:
            bus.commands.group("sync", bus.command(self.wait))
        bus.commands.add("control", bus.command(self.reset), operation=action("reset"))
        bus.commands.group("control", *(bus.command(op) for op in self.other))


class BlockPort:
    """Bind a declaration to the selected catalog. Preserve absence of effects on unmodeled forms."""

    def __init__(
        self,
        isa: InstructionCatalog,
        stages: ProductStages,
        *,
        buffer: RowBuffer,
        address_limit: Formula,
    ) -> None:
        self.buffer = buffer
        self.address_limit = address_limit
        aliases = isa.aliases
        self.isa = isa
        self.stages = stages
        self.instructions = isa.build()
        self.commands = Traffic(self.instructions, aliases)
        self.names = {name: alias for alias, name in aliases.items()}
        if len(self.names) != len(aliases):
            raise ValueError("ambiguous instruction aliases")
        self.banks: dict[str, str] = {}
        self._settings: dict[str, str] = {}
        self.commands.group("compute", stages.first, stages.reuse)
        self.commands.group("move", stages.setup)

    def setting(
        self,
        instruction: Instruction,
        *,
        retained: tuple[Retained, ...] = (),
        **updates: Record,
    ) -> None:
        """Bank selectors come from the ISA. Declare partial updates that preserve other state."""
        command, name = self.command(instruction), instruction.name
        retain = {}
        for bank in retained:
            if bank.form in retain or bank != Retained.from_catalog(self.isa, name, bank.form):
                raise ValueError("retained setting does not match the selected command and layout")
            retain[bank.form] = bank.preserve_when
        forms = {
            form.name: form for form in instruction.payloads
            if form.availability not in ("disabled", "reserved")
        }
        if (updates.keys() | retain.keys()) - forms.keys():
            raise ValueError(f"{name} has no such available setting")
        operations = {}
        selectors: dict[str, str] = {}
        for key, form in forms.items():
            selector = form.behavior.get("bank")
            if key in retain:
                if selector:
                    raise ValueError(f"{key} already has a bank selector")
                selector = retain[key]
            if selector:
                selectors[f"{command}.{key}"] = selector
            operations[key] = updates.get(key, action("configuration"))
        self.commands.add("config", command, local={}, operation={"forms": operations})
        self.banks.update(selectors)
        self._settings.update({f"{command}.{key}": key for key in forms})

    def _setting(self, port: Formula) -> str:
        if str(port) not in self._settings:
            raise ValueError(f"{port} must be an enabled setting bound to this port")
        return self._settings[str(port)]

    def command(self, op: Instruction) -> str:
        if self.isa[op.name] is not op:
            raise ValueError("instruction belongs to another catalog")
        return self.names.get(op.name, op.name)


@dataclass(frozen=True)
class TileLoad:
    instruction: Instruction
    label: str
    width: Formula
    element: Bytes
    when: tuple[Formula, ...]
    context: dict[str, int]
    copy: tuple[str, ...]

    @classmethod
    def rows(cls, instruction: Instruction, label: str, dma: TileDMA, *, when: tuple[Formula, ...],
             context: dict[str, int], copy: tuple[str, ...]) -> TileLoad:
        return cls(instruction, label, dma.lanes, Bytes(dma.element), when, context, copy)

    def bind(self, bus: BlockPort) -> None:
        command = bus.command(self.instruction)
        variants = cases(bus.instructions, self.instruction.name)
        load = LoadPort.resolve(bus.isa, command)
        setting, bank, fields, port = load.form.name, load.bank, load.fields, load.scope
        if load.setting not in bus.banks:
            raise ValueError("load context must be bound on this interface")
        for key, value in self.context.items():
            if not load.form.registers[key].accepts(value, xlen=self.instruction.form.xlen):
                raise ValueError(f"invalid load context constraint {key}")
        width, element = self.width, self.element
        when = (
            *self.when,
            *(fields[key] == value for key, value in self.context.items()),
        )
        copy = tuple(fields[key] for key in self.copy)
        inp = RowDMA.derive(
            variants,
            direction="load",
            memory=bus.buffer.backing,
            setting=(setting, bank),
            port=port,
        )
        end = inp.address + (inp.rows - 1) * inp.pitch + inp.columns * element.value
        bus.commands.add(
            "load",
            command,
            local=inp.local(
                bus.buffer.name,
                requires=all_of(*when, inp.rows <= width),
                copy_fields=copy,
            ),
            operation=action("codes", base=str(inp.row)),
            reads=footprint(
                inp.host(self.label, element).record(),
                requires=all_of(
                    *when,
                    inp.rows > 0,
                    inp.rows <= width,
                    inp.columns > 0,
                    inp.columns <= width,
                    inp.address > 0,
                    end <= bus.address_limit,
                ),
            ),
        )

        # Classify siblings by the same pitch source. Their local effects remain unknown.
        siblings: list[tuple[int, str]] = []
        for op in bus.instructions:
            forms = op.get("payloads", [])
            if (
                op["id"] == self.instruction.name
                or len(forms) != 1
                or forms[0].get("availability") in ("disabled", "reserved")
            ):
                continue
            rules = forms[0].get("cases", [])
            if rules and all(
                any(
                    isinstance(x, dict)
                    and x["memory"] == "host"
                    and isinstance(x.get("stride"), list)
                    and x["stride"][:2] == ["last", setting]
                    for x in case["reads"]
                )
                for case in rules
            ):
                sibling = LoadPort.resolve(bus.isa, op["id"])
                siblings.append((sibling.bank, sibling.command))
        bus.commands.group("load", *(name for _, name in sorted(siblings)))


@dataclass(frozen=True)
class PlaneLoad:
    instruction: Instruction
    label: str
    direct: tuple[str, ...]

    @staticmethod
    def pitched(isa: InstructionCatalog, name: str) -> PitchedPlane:
        """A sequenced plane transfer uses the address, pitch and count of the same direct instruction."""
        form, = isa[name].payloads
        layout = form.registers
        entry = isa.issue.entries.get((name, form.name), isa.issue.entries.get((name, None), {}))
        rule = entry.get("issue_effect", {})
        if form.availability in ("disabled", "reserved") or rule.get("kind") != "load_plane":
            raise ValueError("expected a plane load")
        return PitchedPlane(layout[rule["base"]], layout[rule["pitch"]], layout[rule["rows"]], address_bits=rule["address_bits"])

    def select(self, bus: BlockPort) -> None:
        rule = self.rule(bus)
        acquire = rule["acquire"]
        (config,) = (
            op for op in bus.isa.instructions if len(op.payloads) == 1 and op.payloads[0].name == acquire["setting"]
        )
        left, right = acquire["selectors"]
        fields = config.payloads[0].registers
        for key in (*self.direct, left, right):
            fields[key]
        flags = [acquire["enabled"], *acquire["resident"]]
        guard = constrained(config, requires("", **{key: 0 for key in flags if key}))
        operation = action("select", *self.direct, when=guard, left=left, right=right)
        bus.commands.add("config", bus.command(config), local={}, operation=operation)

    def rule(self, bus: BlockPort) -> Record:
        (form,) = (p for op in bus.instructions if op["id"] == self.instruction.name for p in op["payloads"])
        rule: Record = form.get("issue_effect", {})
        if (
            form.get("availability") in ("disabled", "reserved")
            or rule.get("kind") != "load_plane"
            or rule["alignment"] < 1
            or not rule.get("acquire")
        ):
            raise ValueError("expected an active plane transfer with a positive beat and acquisition setting")
        return rule

    def bind(self, bus: BlockPort) -> None:
        command = bus.command(self.instruction)
        rule = self.rule(bus)
        window = PlaneGeometry.bind(rule)
        transfer = Transfer(self.label, Address(window.base), Bytes(window.width),
                            Rows(window.rows), Bytes(window.pitch))
        bus.commands.add(
            "load",
            command,
            local={"scope": "operand_only"},
            operation=action(
                "scales",
                gated=rule["gated"],
                destination=rule["start"],
                select=rule["selector"],
                width=rule["width"],
            ),
            reads=footprint(
                transfer.record(),
                requires=all_of(window.bounds, window.bank, window.end <= bus.address_limit),
            ),
        )


@dataclass(frozen=True)
class TableLoad:
    instruction: Instruction
    label: str
    table: PackedTable

    def bind(self, bus: BlockPort) -> None:
        command = bus.command(self.instruction)
        (form,) = self.instruction.payloads
        (case,) = cases(bus.instructions, self.instruction.name)
        if case["op"] != "config":
            raise ValueError("expected a single table configuration")
        tables = []
        for op in bus.instructions:
            for payload in op["payloads"]:
                if payload.get("availability") in ("disabled", "reserved"):
                    continue
                for variant in payload.get("cases", ()):
                    table = variant.get("block", {}).get("codebook")
                    if table and table["base"][:2] == ["last", form.name]:
                        tables.append(table)
        base, count, width, bits = table_fields(tables, form.name, self.table.entries)
        fields = Fields(form.registers)
        conditions = table_conditions(case["when"], fields, width, bits, count=count)
        transfer = self.table.read(self.label, fields[base], fields[count], fields[width])
        reads = footprint(transfer, requires=all_of(*conditions))
        bus.commands.add("load", command, reads=reads)


def table_fields(tables: list[Record], name: str, entries: int) -> tuple[str, str, str, int]:
    """All consumers must agree on the fields and packing of one table, even across banks."""
    layouts: set[tuple[str, str, str, int]] = set()
    for table in tables:
        base, count, width = (table[key] for key in ("base", "count", "bits"))
        if not (
            len(base) == 4
            and base[:2] == ["last", name]
            and base[:-1] == count[:-1] == width[:-1]
            and table["entries"] == entries
        ):
            raise ValueError("inconsistent table fields or packing")
        layouts.add((base[-1], count[-1], width[-1], table["entry_width"]))
    if len(layouts) != 1:
        raise ValueError("expected one table layout across all consumers")
    return layouts.pop()


def table_conditions(terms: list[object], fields: Fields, width: str, bits: int, *, count: str | None = None) -> list[Formula]:
    """Translate only the supported activation conditions. Never drop an unknown predicate."""
    guards = [fields[count] > 0] if count is not None else []
    matched = False
    for term in terms:
        match term:
            case [["this", str(key)], False]:
                guards.append(negate(fields[key]))
            case [["this", str(key)], True] if key == count:
                continue  # The footprint already requires a positive table count.
            case [["==", ["low", ["this", str(key)], int(low)], 0], True] if 0 < low <= 64:
                guards.append(fields[key] % (1 << low) == 0)
            case [["<=", ["+", ["this", str(base)], ["*", ["this", str(n)], int(size)]], int(end)], True] if n == count:
                guards.append(fields[base] + fields[n] * size <= end)
            case [["==", ["this", str(key)], int(value)], True] if key == width and value == bits:
                matched = True
            case _:
                raise ValueError("unsupported table configuration predicate")
    if not matched:
        raise ValueError("expected table entry width guard")
    return [fields[width] == bits, *sorted(guards, key=str)]


@dataclass(frozen=True)
class RowStore:
    instruction: Instruction
    data: DualReadout
    port: Formula
    selector: Formula
    local_when: Formula
    pitch: Bytes
    rows: InterleavedRows
    split: Formula
    second: Formula
    mode: Equations
    requires: Formula
    auxiliary: tuple[Record, ...] = ()
    mirror: tuple[Instruction, Equations] | None = None

    def bind(self, bus: BlockPort) -> None:
        """A direct store and optional local move share the conversion's auxiliary outputs."""
        command = bus.command(self.instruction)
        setting = bus._setting(self.port)
        source = RowDMA.derive(
            cases(bus.instructions, self.instruction.name),
            direction="store",
            memory=bus.buffer.backing,
            setting=(setting,),
            port=self.port,
        )
        writes = self.data.writes(
            source,
            selector=self.selector,
            pitch=self.pitch,
            port=self.rows,
            split=self.split,
            second=self.second,
            mode=self.mode,
            requires=self.requires,
            auxiliary=self.auxiliary,
        )
        bus.commands.add(
            "store",
            command,
            local=source.local(bus.buffer.name, requires=self.local_when),
            writes=writes,
            operation=action(
                "readout",
                width=str(source.columns),
                base=str(source.row),
                rows=str(source.rows),
            ),
        )
        if self.mirror is not None:
            if not self.auxiliary:
                raise ValueError("expected auxiliary writes for the local command")
            move, local = self.mirror
            values = Equations({str(self.data.select): self.selector}, local)
            bus.commands.add(
                "move",
                bus.command(move),
                writes=footprint(*self.auxiliary, values=values),
            )


@dataclass(frozen=True, kw_only=True)
class InterleavedStore:
    """One raw row or two converted beats. A side stream follows converted writes on either path."""

    dma: TileDMA
    port: Formula
    pitch: Formula
    formats: Equations
    width: Bytes
    separate: Formula
    paired: Formula
    requires: Formula
    window: Equations
    sideband: Sideband
    emit: Formula

    @property
    def host(self) -> Equations:
        return Equations(self.formats, apart=self.separate, S=self.pitch)

    @property
    def direct(self) -> Equations:
        v = Symbols()
        return Equations(self.host, self.window, paired=self.paired, P=(1 + v.paired) * v.S)

    @property
    def rows(self) -> InterleavedRows:
        return InterleavedRows(self.width, Bytes(Symbols().P))

    def readout(
        self, instruction: Instruction, *, mirror: Instruction, selector: Formula,
        raw: str, converted: str, local_when: Formula,
    ) -> RowStore:
        v = Symbols()
        path = DualReadout(
            select=v.from_acc, rows=v.n, columns=v.c, lanes=self.dma.lanes,
            max_bytes=self.dma.bus.max_bytes, raw=raw, converted=converted,
        )
        local = Equations(Equations(self.formats, S=self.pitch), self.window)
        return RowStore(
            instruction, path, self.port, selector, local_when, Bytes(v.S), self.rows, v.paired, v.apart,
            self.direct, self.requires, auxiliary=(self.sideband.write(all_of(path.select, self.emit)),),
            mirror=(mirror, local),
        )

    def tiles(
        self, grid: PairedTiles, command: str, base: Formula, *, when: Formula, valid: Formula,
        pitches: tuple[Formula, Formula], paired: Formula, split: Formula, local: tuple[str, Formula, Formula],
    ) -> Stage:
        """Loop stores use per-tile tags. A local write can emit side data even with host DMA off."""
        second = all_of(when, split, Symbols().apart)
        emit = all_of(any_of(when, local[1]), self.emit)
        return grid.store(
            command, base, self.rows.port(paired, second, when=when), pitches=pitches, requires=(self.requires,),
            local=local, auxiliary=(self.sideband.write(emit),), valid=valid,
        )


@dataclass(frozen=True, kw_only=True)
class HostInterface:
    """Reusable declarations. Each projection resolves a fresh set of commands from the catalog."""

    stages: ProductStages
    buffer: RowBuffer
    address_limit: Formula
    configuration: Configuration
    controls: Controls
    loads: tuple[TileLoad | PlaneLoad | TableLoad, ...]
    stores: tuple[RowStore, ...]

    def bind(self, isa: InstructionCatalog) -> BlockPort:
        bus = BlockPort(isa, self.stages, buffer=self.buffer, address_limit=self.address_limit)
        self.configuration.bind(bus)
        for load in self.loads:
            if isinstance(load, PlaneLoad):
                load.select(bus)
        self.controls.bind(bus)
        for transfer in (*self.loads, *self.stores):
            transfer.bind(bus)
        return bus
