"""Host-visible configuration, transfers and state derived from operand equations."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula, Symbols, all_of, any_of, negate
from ..views import Record
from .control import CounterAccess, QueueVacancy, TranslationFlush
from .effects import action, footprint, requires
from .equations import Address, Bytes, Equations, Rows, Transfer
from .issue_rules import Acquire, LoadPlane
from .matrix import MatrixTransfer, ReductionGroups, ScalePort, TileDMA
from .operands import Value, partial_update
from .packing import DualReadout, InterleavedRows, PackedTable, PitchedPlane, Sideband
from .plane_transfer import PlaneGeometry
from .projections import LoadPort, RowDMA
from .rocc import Form, Instruction, InstructionCatalog, SourceRegisters
from .rocc_binding import Fields
from .row_port import RowBuffer
from .sequence import Stage
from .traffic import Traffic
from .traversal import ProductStages


def constrained(op: Instruction, selected: dict[str, list[int]], *, form: str = "") -> dict[str, list[int]]:
    """Restrict a direct command to its supported fields and every singleton encoding domain."""
    layout = op.payload(form or None).registers
    result = dict(selected)
    for name, values in selected.items():
        field = layout[name]
        if not values or not all(field.accepts(value, xlen=op.form.xlen) for value in values):
            raise ValueError(f"unsupported value for {name}")
    for field in layout.fields:
        domain = field.domain(xlen=op.form.xlen)
        if domain[0] == domain[-1]:
            result[field.name] = [domain[0]]
    return {f"{form}.{key}" if form else key: values for key, values in result.items()}


class Retained:
    """A full write selects the output format. Partial writes leave it in place."""

    def __init__(self, isa: InstructionCatalog, name: str, form: str, *, output: str, **conditions: int) -> None:
        self.instruction = isa[name]
        self.payload = self.instruction.payload(form)
        update = partial_update(self.payload.cases)
        if update is None:
            raise ValueError(f"{name}.{form} needs an available partial update")
        self._partial = update
        flag, changed = update
        registers = self.payload.registers
        if registers[flag].width != 1 or self.payload.bank:
            raise ValueError("a retained setting needs one Boolean update flag and no bank selector")
        registers[output]
        if flag in conditions or output == flag or output in changed:
            raise ValueError("the update predicate must preserve the selected output")
        self.full_update = isa.step(name, form, **{flag: 0})
        self.fields = Fields(registers, scope=f"{isa.signals[name]}.{form}.{flag}0")
        values = requires("", **conditions, **{flag: 0})
        guard = constrained(self.instruction, values, form=form)
        self.update = action("configure", when=guard, output=f"{form}.{output}")

    def bind(self, bus: BlockPort) -> None:
        form = self.payload.name
        if self.instruction.payload(form) is not self.payload or partial_update(self.payload.cases) != self._partial:
            raise ValueError("retained setting no longer matches the selected payload")
        bus.setting(self.instruction, **{form: self.update})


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
            effect = rule.get("issue_effect")
            if isinstance(effect, TranslationFlush | CounterAccess | QueueVacancy):
                op = isa[name]
                if len(op.payloads) != 1 or form not in (None, op.payloads[0].name):
                    raise ValueError("an implicit control must occupy one whole instruction")
                if isinstance(effect, TranslationFlush):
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
        dma: TileDMA | None = None,
    ) -> None:
        self.buffer = buffer
        self._dma = dma
        self.isa = isa
        self.stages = stages
        self.commands = Traffic(isa.instructions, isa.aliases)
        self.names = isa.signals
        self.banks: dict[str, str] = {}
        self._settings: dict[str, Form] = {}
        self.commands.group("compute", stages.first, stages.reuse)
        self.commands.group("move", stages.setup)

    @property
    def dma(self) -> TileDMA:
        if not isinstance(self._dma, TileDMA):
            raise TypeError("a block transfer requires a DMA layout")
        return self._dma

    def setting(self, instruction: Instruction, **updates: Record) -> None:
        """Derive bank selectors and partial updates from each active payload."""
        command = self.command(instruction)
        forms = instruction.available
        if updates.keys() - forms.keys():
            raise ValueError(f"{instruction.name} has no such available setting")
        operations = {}
        selectors: dict[str, str] = {}
        for key, form in forms.items():
            selector = form.bank
            if partial := partial_update(form.cases):
                if selector or form.registers[partial[0]].width != 1:
                    raise ValueError(f"{key} needs a unique Boolean selector")
                selector = partial[0]
            if selector:
                selectors[f"{command}.{key}"] = selector
            operations[key] = updates.get(key, action("configuration"))
        self.commands.add("config", command, local={}, operation={"forms": operations})
        self.banks.update(selectors)
        self._settings.update({f"{command}.{key}": form for key, form in forms.items()})

    def _setting(self, port: Formula) -> Form:
        if str(port) not in self._settings:
            raise ValueError(f"{port} must be an enabled setting bound to this port")
        return self._settings[str(port)]

    def command(self, op: Instruction) -> str:
        if self.isa[op.name] is not op:
            raise ValueError("instruction belongs to another catalog")
        return self.names[op.name]


@dataclass(frozen=True)
class TileLoad:
    instruction: Instruction
    when: tuple[Formula, ...]
    context: dict[str, int]
    copy: tuple[str, ...]

    def bind(self, bus: BlockPort) -> None:
        command = bus.command(self.instruction)
        ports = LoadPort.banks(bus.isa, command)
        load, = (port for port in ports if port.command == command)
        fields = load.fields
        if load.setting not in bus.banks:
            raise ValueError("load context must be bound on this interface")
        for key, value in self.context.items():
            origin = fields[key].origin
            if origin is None or not origin.encoding.accepts(value, xlen=self.instruction.form.xlen):
                raise ValueError(f"invalid load context constraint {key}")
        width, element = bus.dma.lanes, Bytes(bus.dma.element)
        when = (
            *self.when,
            *(fields[key] == value for key, value in self.context.items()),
        )
        copy = tuple(fields[key] for key in self.copy)
        inp = RowDMA.derive(
            self.instruction, direction="load", memory=bus.buffer.backing, setting=(load.form.name, load.bank), port=fields,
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
                inp.host(f"{bus.buffer.backing} tile", element).record(),
                requires=all_of(
                    *when,
                    inp.rows > 0,
                    inp.rows <= width,
                    inp.columns > 0,
                    inp.columns <= width,
                    inp.address > 0,
                    end <= bus.dma.address_limit,
                ),
            ),
        )

        # The other banks share the load role. Only the declared port has a direct row footprint.
        bus.commands.group("load", *(p.command for p in ports if p is not load))


@dataclass(frozen=True)
class PlaneLoad:
    """One transfer instruction shared by direct issue and controller requests."""
    command: str
    label: str
    direct: tuple[str, ...]

    def resolve(self, isa: InstructionCatalog) -> tuple[SourceRegisters, LoadPlane]:
        form = isa[self.command].payload()
        rule = isa.issue.effect(self.command, form.name)
        if not isinstance(rule, LoadPlane) or not isinstance(rule.acquire, Acquire) or rule.alignment < 1:
            raise ValueError("expected a plane load with a positive beat and acquisition setting")
        return form.registers, rule

    def port(self, isa: InstructionCatalog, groups: ReductionGroups, *, rows: Formula) -> ScalePort:
        """A controller uses the same transfer fields to fetch whole scale groups."""
        layout, rule = self.resolve(isa)
        transfer = PitchedPlane(layout[rule.base], layout[rule.pitch], layout[rule.rows],
                                address_bits=rule.address_bits, beat_bytes=rule.alignment)
        return ScalePort(self.command, groups, transfer, rows)

    def setting(self, isa: InstructionCatalog) -> tuple[Instruction, LoadPlane]:
        _, rule = self.resolve(isa)
        config, = (op for op in isa.instructions if len(op.payloads) == 1 and op.payloads[0].name == rule.acquire.setting)
        return config, rule

    def select(self, bus: BlockPort) -> None:
        config, rule = self.setting(bus.isa)
        acquire = rule.acquire
        left, right = acquire.selectors
        fields = config.payloads[0].registers
        for key in (*self.direct, left, right):
            fields[key]
        flags = [acquire.enabled, *acquire.resident]
        guard = constrained(config, requires("", **{key: 0 for key in flags if key}))
        operation = action("select", *self.direct, when=guard, left=left, right=right)
        bus.commands.add("config", bus.command(config), local={}, operation=operation)

    def bind(self, bus: BlockPort) -> None:
        command = bus.command(bus.isa[self.command])
        _, rule = self.resolve(bus.isa)
        window = PlaneGeometry.bind(rule)
        transfer = Transfer(self.label, Address(window.base), Bytes(window.width),
                            Rows(window.rows), Bytes(window.pitch))
        bus.commands.add(
            "load",
            command,
            local={"scope": "operand_only"},
            operation=action(
                "scales",
                gated=rule.gated,
                destination=rule.start,
                select=rule.selector,
                width=rule.width,
            ),
            reads=footprint(
                transfer.record(),
                requires=all_of(window.bounds, window.bank, window.end <= bus.dma.address_limit),
            ),
        )


@dataclass(frozen=True)
class TableLoad:
    instruction: Instruction
    label: str
    table: PackedTable

    def bind(self, bus: BlockPort) -> None:
        command = bus.command(self.instruction)
        form = self.instruction.active_form
        case, = form.cases
        if case.writes:
            raise ValueError("expected a single table configuration")
        tables = []
        active = (payload for op in bus.isa.instructions for payload in op.available.values())
        for payload in active:
            for variant in payload.cases:
                table = (variant.block or {}).get("codebook")
                if table and table["base"].node[:2] == ["last", form.name]:
                    tables.append(table)
        base, count, width, bits = table_fields(tables, form.name, self.table.entries)
        fields = Fields(form.registers)
        conditions = table_conditions(list(case.tests), fields, width, bits, count=count)
        transfer = self.table.read(self.label, fields[base], fields[count], fields[width])
        reads = footprint(transfer, requires=all_of(*conditions))
        bus.commands.add("load", command, reads=reads)


def table_fields(tables: list[Record], name: str, entries: int) -> tuple[str, str, str, int]:
    """All consumers must agree on the fields and packing of one table, even across banks."""
    layouts: set[tuple[str, str, str, int]] = set()
    for table in tables:
        refs = (table[key] for key in ("base", "count", "bits"))
        base, count, width = (ref.node if isinstance(ref, Value) else ref for ref in refs)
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
    layout: InterleavedStore
    instruction: Instruction
    mirror: Instruction
    local_when: Formula

    def bind(self, bus: BlockPort) -> None:
        """Both paths use the same output layout. Only the host path writes data off chip."""
        layout, dma, v = self.layout, bus.dma, Symbols()
        command = bus.command(self.instruction)
        setting = bus._setting(layout.port)
        source = RowDMA.derive(
            self.instruction, direction="store", memory=bus.buffer.backing,
            setting=(setting.name,), port=Fields(setting.registers, scope=str(layout.port)),
        )
        # The same address word that holds the row selects the accumulator, whose rows are converted.
        address = self.instruction.form.local
        operand = str(source.row).removesuffix(address.row)
        selector = Fields(self.instruction.active_form.registers)[operand + address.select]
        path = DualReadout(
            select=v.from_acc, rows=v.n, columns=v.c, lanes=dma.lanes,
            max_bytes=dma.bus.max_bytes, raw=f"{bus.buffer.backing} rows", converted="accumulator rows",
        )
        auxiliary = layout.sideband.write(all_of(path.select, layout.emit))
        writes = path.writes(
            source, selector=selector, pitch=Bytes(v.S), port=layout.rows, split=v.paired, second=v.apart,
            mode=layout.direct, requires=layout.requires, auxiliary=(auxiliary,),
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
        local = Equations(Equations(layout.formats, S=layout.pitch), layout.window)
        values = Equations({str(path.select): selector}, local)
        bus.commands.add("move", bus.command(self.mirror), writes=footprint(auxiliary, values=values))


@dataclass(frozen=True, kw_only=True)
class InterleavedStore:
    """One raw row or two converted beats. A side stream follows converted writes on either path."""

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

    def readout(self, instruction: Instruction, *, mirror: Instruction, local_when: Formula) -> RowStore:
        return RowStore(self, instruction, mirror, local_when)

    def tiles(
        self, product: MatrixTransfer, command: str, *, when: Formula, valid: Formula,
        pitches: tuple[Formula, Formula], paired: Formula, split: Formula, local: tuple[str, Formula, Formula],
    ) -> Stage:
        """Loop stores use per-tile tags. A local write can emit side data even with host DMA off."""
        second = all_of(when, split, Symbols().apart)
        emit = all_of(any_of(when, local[1]), self.emit)
        return product.output.tiles.store(
            command, product.output.base, self.rows.port(paired, second, when=when), pitches=pitches, requires=(self.requires,),
            local=local, auxiliary=(self.sideband.write(emit),), valid=valid,
        )


@dataclass(frozen=True, kw_only=True)
class HostInterface:
    """Reusable declarations. Each projection resolves a fresh set of commands from the catalog."""

    buffer: RowBuffer
    dma: TileDMA | None = None
    configuration: Retained
    controls: Controls
    loads: tuple[TileLoad | PlaneLoad | TableLoad, ...]
    stores: tuple[RowStore, ...]

    def bind(self, isa: InstructionCatalog, stages: ProductStages) -> BlockPort:
        bus = BlockPort(isa, stages, buffer=self.buffer, dma=self.dma)
        self.configuration.bind(bus)
        for load in self.loads:
            if isinstance(load, PlaneLoad):
                load.select(bus)
        self.controls.bind(bus)
        for transfer in (*self.loads, *self.stores):
            transfer.bind(bus)
        return bus
