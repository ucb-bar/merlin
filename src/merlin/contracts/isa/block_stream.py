"""Host commands operating on resident codes and independently addressed scale blocks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ..formulas import Formula, all_of, maximum
from ..hardware.images import BlockImage
from ..numerics.blocks import PackedFormat
from ..programming import SoftwareTarget
from ..views import Record
from .effects import action, footprint, requires
from .equations import Address, Bytes, Equations, Rows, Transfer
from .operands import references
from .packing import DualReadout, InterleavedRows
from .ports import HostPort
from .projections import BlockOutputs, RowDMA, cases
from .rocc import Instruction, InstructionCatalog, SourceRegisters
from .rocc_binding import Fields
from .row_interface import LocalAddress
from .row_port import RowBuffer, ScalarPort
from .sequence import Sequencer
from .traffic import Traffic
from .traversal import Launches, ProductStages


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

    @property
    def fields(self) -> Fields:
        return Fields(self.registers, scope=f"{self.command}.{self.form}.{self.preserve_when}0")


@dataclass(frozen=True, kw_only=True)
class BlockConversion:
    instruction: Instruction
    elements: int
    group: Formula
    width: Formula
    input_bytes: Formula
    tiled: str
    resident: str

    def bind(self, instructions: list[Record], port: Traffic, memory: str, beat: int) -> BlockOutputs:
        name = self.instruction.name
        data = BlockOutputs.from_command(instructions, name, elements=self.elements)
        port.add(
            "compute",
            name,
            local=data.local(memory, group=self.group, width=self.width, input_bytes=self.input_bytes),
            writes=data.aligned_scales(self.group, beat=beat),
            operation=action(
                "requantize", tiled=self.tiled, resident=self.resident, m=str(data.rows), n=str(data.columns)
            ),
        )
        return data


@dataclass(frozen=True, kw_only=True)
class ResidentProduct:
    """Physical layout used for direct resident products in one numerical mode."""

    controller: type[Sequencer]
    settings: tuple[str, ...]
    when: dict[str, list[int]]
    accumulate: str
    destination: str
    advance: str
    tiled: str
    format: PackedFormat
    encoding: str
    scale_encoding: str
    dma_alignment: int
    outputs: dict[int, str]
    accumulator_group: int
    accumulator_bits: int
    left_base: str
    right_end: str
    unused_addresses: tuple[str, ...]

    def bind(
        self, bus: BlockPort, traffic: Traffic, others: tuple[type[Sequencer], ...]
    ) -> Launches:
        """Resolve the resident path against its own launch and named setup ports."""
        models = (self.controller, *others)
        if len({model.command for model in models}) != len(models):
            raise ValueError("a launch has more than one sequencer model")
        loops = {model.command: model(bus.isa).expand() for model in models}
        name = self.controller.command
        addresses = (self.left_base, self.right_end, *self.unused_addresses)
        if len(set(addresses)) != len(addresses) or set(addresses) - loops[name].inputs.addresses.keys():
            raise ValueError("expected distinct declared resident address ports")
        (group,) = (g for rule, g in bus.isa.sequencers if rule.launch.name == name)
        settings = tuple(op.name for op in group.settings(*self.settings).values())
        product = action(
            "product", accumulate=self.accumulate, destination=self.destination,
            advance=self.advance, tiled=self.tiled, when=self.when,
        )
        launches = Launches.bind(bus.isa.controllers, bus.stages, **loops)
        traffic.launch(launches, settings=settings, operand_only=(name,), **{name: product})
        return launches

    def record(self, stages: ProductStages, commands: Record) -> Record:
        if min(self.dma_alignment, self.accumulator_group, self.accumulator_bits) <= 0:
            raise ValueError("expected positive transfer alignment and accumulator geometry")
        return {
            "format": self.format.operand.name,
            "config_code": self.format.config_code,
            "encoding": self.encoding,
            "scale_encoding": self.scale_encoding,
            "dma_alignment": self.dma_alignment,
            "outputs": {str(key): name for key, name in self.outputs.items()},
            "accumulator_group": self.accumulator_group,
            "accumulator_bits": self.accumulator_bits,
            "product_stage": stages.setup,
            "left_base": self.left_base,
            "right_end": self.right_end,
            "unused_addresses": list(self.unused_addresses),
            "commands": commands,
        }


class BlockPort:
    """Bind a declaration to the selected catalog. Preserve absence of effects on unmodeled forms."""

    def __init__(self, isa: InstructionCatalog, stages: ProductStages, *, buffer: RowBuffer, address_limit: Formula) -> None:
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

    def setting(self, instruction: Instruction, *, retained: tuple[Retained, ...] = (), **updates: Record) -> None:
        """Bank selectors come from the ISA. Declare partial updates that preserve other state."""
        command, name = self._command(instruction), instruction.name
        retain = {}
        for bank in retained:
            (payload,) = (form for form in instruction.payloads if form.name == bank.form)
            if bank.command != command or bank.form in retain or payload.registers != bank.registers:
                raise ValueError("retained setting does not match the selected command and layout")
            retain[bank.form] = bank.preserve_when
        (row,) = (op for op in self.instructions if op["id"] == name)
        forms = {
            form["name"]: form
            for form in row["payloads"]
            if form.get("availability") not in ("disabled", "reserved")
        }
        if (updates.keys() | retain.keys()) - forms.keys():
            raise ValueError(f"{name} has no such available setting")
        operations = {}
        selectors: dict[str, str] = {}
        for key, form in forms.items():
            selector = form.get("bank")
            if key in retain:
                if selector or not any(
                    f["name"] == retain[key] and f["width"] == 1
                    for reg in form["registers"]
                    for f in reg["fields"]
                ):
                    raise ValueError(f"{key} needs one partial update flag")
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

    def configure(self, bank: Retained, *, output: str, **fields: int) -> None:
        """A full configuration writes the retained output selector and clears the preserve bit."""
        if bank.preserve_when in fields:
            raise ValueError("the retained setting owns its update predicate")
        instruction = self.isa[self.isa.aliases.get(bank.command, bank.command)]
        guard = requires(bank.form, **fields, **{bank.preserve_when: 0})
        update = action("configure", when=guard, output=f"{bank.form}.{output}")
        self.setting(instruction, retained=(bank,), **{bank.form: update})

    def select(self, instruction: Instruction, *direct: str, when: dict[str, list[int]], **fields: str) -> None:
        operation = action("select", *direct, when=when, **fields)
        self.commands.add("config", self._command(instruction), local={}, operation=operation)

    def _command(self, op: Instruction) -> str:
        if self.isa[op.name] is not op:
            raise ValueError("instruction belongs to another catalog")
        return self.names.get(op.name, op.name)

    def controls(
        self,
        *,
        reset: Instruction,
        wait: Instruction,
        settings: tuple[Instruction, ...],
        other: tuple[Instruction, ...],
    ) -> None:
        self.commands.group("config", *(self._command(op) for op in settings))
        self.commands.group("sync", self._command(wait))
        self.commands.add("control", self._command(reset), operation=action("reset"))
        self.commands.group("control", *(self._command(op) for op in other))

    def read(self, instruction: Instruction, regions: Record) -> None:
        self.commands.add("load", self._command(instruction), reads=regions)

    def move(self, instruction: Instruction, *, writes: Record) -> None:
        self.commands.add("move", self._command(instruction), writes=writes)

    def planes(self, instruction: Instruction, *, label: str) -> None:
        """A whole-beat load with zero pitch encoding contiguous rows and a minimum of one row."""
        command = self._command(instruction)
        (form,) = (p for op in self.instructions if op["id"] == instruction.name for p in op["payloads"])
        rule = form.get("issue_effect", {})
        if rule.get("kind") != "load_plane" or rule["alignment"] < 1:
            raise ValueError("expected a plane transfer with a positive beat")
        base, pitch, start, width, count = (
            Formula.symbol(rule[name]) for name in ("base", "pitch", "start", "width", "rows")
        )
        beat = rule["alignment"]
        span = width // beat * beat
        rows = maximum(count, 1)
        end = base + (rows - 1) * maximum(pitch, width) + width
        transfer = Transfer(label, Address(base), Bytes(span), Rows(rows), Bytes(pitch + (pitch == 0) * span))
        self.commands.add(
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
                requires=all_of(
                    base % beat == 0, pitch % beat == 0, start % beat == 0, width >= beat, end <= self.address_limit
                ),
            ),
        )

    def codes(
        self,
        instruction: Instruction,
        *,
        label: str,
        port: Formula,
        width: Formula,
        element: Bytes,
        when: tuple[Formula, ...],
        copy: tuple[Formula, ...],
    ) -> None:
        """Resolve the selected stream from ISA pitch references. Sibling banks retain unknown effects."""
        command = self._command(instruction)
        variants = cases(self.instructions, instruction.name)
        ((setting, bank),) = {
            (ref[1], ref[2]) for ref in references(variants) if ref[0] == "last" and len(ref) == 4
        }
        inp = RowDMA.derive(variants, direction="load", memory=self.buffer.backing, setting=(setting, bank), port=port)
        (selector,) = (field for path, field in self.banks.items() if path.endswith("." + setting))
        if not str(port).endswith(f".{setting}.{selector}{bank}"):
            raise ValueError("code DMA uses a different state bank from its declared pitch")
        end = inp.address + (inp.rows - 1) * inp.pitch + inp.columns * element.value
        self.commands.add(
            "load",
            command,
            local=inp.local(self.buffer.name, requires=all_of(*when, inp.rows <= width), copy_fields=copy),
            operation=action("codes", base=str(inp.row)),
            reads=footprint(
                inp.host(label, element).record(),
                requires=all_of(
                    *when,
                    inp.rows > 0,
                    inp.rows <= width,
                    inp.columns > 0,
                    inp.columns <= width,
                    inp.address > 0,
                    end <= self.address_limit,
                ),
            ),
        )
        siblings = []
        for op in self.instructions:
            if op["id"] == instruction.name:
                continue
            forms = op.get("payloads", [])
            if len(forms) != 1 or forms[0].get("availability") in ("disabled", "reserved"):
                continue
            rules = forms[0].get("cases", [])
            banks = {ref[2] for ref in references(rules) if len(ref) == 4 and ref[:2] == ["last", setting]}
            if banks and all(
                any(isinstance(x, dict) and x["memory"] == "host" for x in case["reads"]) for case in rules
            ):
                (index,) = banks
                name = str(op["id"])
                siblings.append((index, self.names.get(name, name)))
        self.commands.group("load", *(name for _, name in sorted(siblings)))

    def readout(
        self, instruction: Instruction, data: DualReadout, *, port: Formula, selector: Formula,
        local_when: Formula, pitch: Bytes, rows: InterleavedRows, split: Formula, second: Formula,
        mode: Equations, requires: Formula, auxiliary: tuple[Record, ...] = (),
        mirror: tuple[Instruction, Equations] | None = None,
    ) -> None:
        """A direct store and optional local move share the conversion's auxiliary outputs."""
        command = self._command(instruction)
        setting = self._setting(port)
        source = RowDMA.derive(
            cases(self.instructions, instruction.name), direction="store",
            memory=self.buffer.backing, setting=(setting,), port=port,
        )
        writes = data.writes(
            source, selector=selector, pitch=pitch, port=rows, split=split, second=second,
            mode=mode, requires=requires, auxiliary=auxiliary,
        )
        self.commands.add(
            "store", command, local=source.local(self.buffer.name, requires=local_when), writes=writes,
            operation=action("readout", width=str(source.columns), base=str(source.row), rows=str(source.rows)),
        )
        if mirror is not None:
            if not auxiliary:
                raise ValueError("expected auxiliary writes for the local command")
            move, local = mirror
            values = Equations({str(data.select): selector}, local)
            self.move(move, writes=footprint(*auxiliary, values=values))


@dataclass(frozen=True, kw_only=True)
class BlockStream:
    bus: BlockPort
    host: HostPort
    local: LocalAddress
    memories: dict[str, str]
    image: BlockImage
    conversion: BlockConversion
    product: ResidentProduct
    other_controllers: tuple[type[Sequencer], ...] = ()
    vector: ScalarPort | None = None
    profile: str
    limits: Record
    sources: list[str]

    def project(self, target: SoftwareTarget) -> Record:
        bus = self.bus
        isa = bus.isa
        if target.isa is not isa or isa.encoding is None:
            raise ValueError("expected the selected host catalog and its encoding")
        if isa[self.conversion.instruction.name] is not self.conversion.instruction:
            raise ValueError("conversion belongs to another catalog")
        traffic = deepcopy(bus.commands)
        launches = self.product.bind(bus, traffic, self.other_controllers)
        if self.vector is not None:
            scalar = self.vector
            if scalar.buffer is not bus.buffer:
                raise ValueError("scalar port and DMA must share the same row view")
            traffic.add("compute", scalar.binding.command, local=scalar.effect, operation=scalar.operation)
        ports = self.conversion.bind(bus.instructions, traffic, bus.buffer.name, self.image.host_word_bytes)
        commands = traffic.operations
        traffic.check_operations()
        return self.host.traffic(
            isa.encoding.rocc,
            row=self.local.row,
            select=self.local.select,
            garbage=self.local.garbage,
            memories=self.memories,
            block_object=self.image.bind(ports),
            dataflow={
                "protocol": self.product.record(bus.stages, commands),
                "profile": self.profile,
                "model_limits": self.limits,
            },
            effect_sources=self.sources,
            effect_memories=bus.buffer.bind(self.memories),
            config_banks=bus.banks,
            **traffic.views(launches),
        )
