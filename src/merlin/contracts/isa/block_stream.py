"""Host commands operating on resident codes and independently addressed scale blocks."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..formulas import Formula, all_of
from ..hardware.images import BlockImage
from ..numerics.blocks import BlockScale, PackedFormat
from ..programming import SoftwareTarget
from ..views import Record
from .effects import action
from .equations import Equations
from .host_interface import BlockPort, HostInterface, PlaneLoad, Retained, constrained
from .matrix import PlaneReads
from .ports import HostPort
from .projections import BlockOutputs
from .rocc import Instruction, InstructionCatalog
from .row_interface import LocalAddress
from .row_port import ScalarPort
from .sequence import Schedule
from .traffic import Traffic
from .traversal import Launches, ProductStages

__all__ = ["BlockConversion", "BlockDrain", "BlockPort", "BlockStream", "PlaneLayout", "PlaneMirror", "ResidentProduct", "Retained"]


@dataclass(frozen=True, kw_only=True)
class BlockDrain:
    """Reads return in order. After the last code write, wait for scale visibility."""

    read_slots: int
    delay: int

    def __post_init__(self) -> None:
        if type(self.read_slots) is not int or self.read_slots <= 0 or type(self.delay) is not int or self.delay < 0:
            raise ValueError("expected a positive read queue depth and nonnegative drain delay")


@dataclass(frozen=True, kw_only=True)
class BlockConversion:
    instruction: Instruction
    group: Formula
    width: Formula
    input_bytes: Formula
    tiled: str
    resident: str
    drain: BlockDrain | None = None

    def bind(self, instructions: list[Record], port: Traffic, memory: str, beat: int, scale: BlockScale) -> BlockOutputs:
        name = self.instruction.name
        data = BlockOutputs.from_command(instructions, name, elements=scale.elements)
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
class PlaneMirror:
    """A product can write its scale output back to the conversion plane."""

    when: Formula
    bank: Formula
    size: Formula

    def __post_init__(self) -> None:
        if not all(isinstance(x, Formula) for x in (self.when, self.bank, self.size)):
            raise TypeError("expected symbolic writeback equations")


@dataclass(frozen=True, kw_only=True)
class PlaneLayout:
    """A side plane is filed in the layout selected when each byte is written.

    The same tag equations apply at issue and at use. Sizes are valid only
    inside the stated launch domain. A producer name alone cannot prove reuse.
    """

    formats: Equations
    tags: tuple[Formula, ...]
    sizes: tuple[Formula, ...]
    when: Formula
    preserves: Formula
    reset: tuple[int, ...] = ()
    writeback: PlaneMirror | None = None

    @classmethod
    def resident(
        cls, loads: PlaneReads, *, formats: Equations, tags: tuple[Formula, ...], reset: tuple[int, ...],
        window: tuple[Formula, Formula, Formula], when: tuple[Formula, ...], preserves: Formula,
        mirror: Formula, bank: Formula,
    ) -> PlaneLayout:
        """Reuse complete resident windows. Write back one scale for each output block."""
        return cls(
            formats=formats, tags=tags, reset=reset, sizes=loads.sizes, preserves=preserves,
            when=all_of(*when, *loads.covers(*window)),
            writeback=PlaneMirror(when=mirror, bank=bank, size=loads.result_size),
        )

    def bind(self, bus: BlockPort, interface: HostInterface, consumer: str, ports: BlockOutputs) -> Record:
        load, = (item for item in interface.loads if isinstance(item, PlaneLoad))
        rule = load.rule(bus)
        acquire = rule["acquire"]
        setting, = (op for op in bus.isa.instructions
                    if len(op.payloads) == 1 and op.payloads[0].name == acquire["setting"])
        planes = rule["planes"]
        if not (len(planes) == len(self.sizes) == len(self.tags) == len(acquire["selectors"])):
            raise ValueError("each plane needs one layout, size and selector")
        if self.reset and (len(self.reset) != len(planes) or any(type(x) is not int for x in self.reset)):
            raise ValueError("expected one initial layout per plane")
        mirrors = {case["block"]["mirror"] for case in ports.variants if case["block"]["mirror"]}
        if len(mirrors) != 1 or not mirrors.issubset(planes):
            raise ValueError("conversion must mirror one of the loaded planes")
        if not all(isinstance(x, Formula) for x in (*self.tags, *self.sizes, self.when, self.preserves)):
            raise TypeError("expected symbolic plane equations")
        return {
            "consumer": consumer, "load": bus.command(load.instruction), "setting": bus.command(setting),
            "formats": {k: str(v) for k, v in self.formats.items()},
            "reset": list(self.reset),
            "writeback": [str(x) for x in (self.writeback.when, self.writeback.bank, self.writeback.size)]
            if self.writeback else [],
            "tags": list(map(str, self.tags)), "sizes": list(map(str, self.sizes)),
            "when": str(self.when), "preserves": str(self.preserves), "mirror": next(iter(mirrors)),
        }


@dataclass(frozen=True, kw_only=True)
class ResidentProduct:
    """Physical layout used for direct resident products in one numerical mode."""

    controller: type[Schedule]
    settings: tuple[str, ...]
    when: dict[str, list[int]]
    accumulate: str
    destination: str
    advance: str
    tiled: str
    format: PackedFormat
    scale: BlockScale
    dma_alignment: int
    outputs: dict[int, str]
    accumulator_group: int
    accumulator_bits: int
    left_base: str
    right_end: str
    unused_addresses: tuple[str, ...]
    planes: PlaneLayout | None = None

    def bind(
        self, bus: BlockPort, traffic: Traffic, others: tuple[type[Schedule], ...]
    ) -> Launches:
        """Resolve the resident path against its own launch and named setup ports."""
        models = (self.controller, *others)
        if len({model.command for model in models}) != len(models):
            raise ValueError("a launch has more than one sequencer model")
        loops = {model.command: model(bus.isa, products=bus.stages).expand() for model in models}
        name = self.controller.command
        addresses = (self.left_base, self.right_end, *self.unused_addresses)
        if len(set(addresses)) != len(addresses) or set(addresses) - loops[name].inputs.addresses.keys():
            raise ValueError("expected distinct declared resident address ports")
        (group,) = (g for rule, g in bus.isa.sequencers if rule.launch.name == name)
        settings = tuple(op.name for op in group.settings(*self.settings).values())
        product = action(
            "product", accumulate=self.accumulate, destination=self.destination,
            advance=self.advance, tiled=self.tiled, when=constrained(bus.isa[name], self.when),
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
            "encoding": self.format.operand.layout,
            "scale_encoding": self.scale.exponent_codec,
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


@dataclass(frozen=True, kw_only=True)
class BlockStream:
    bus: HostInterface
    host: HostPort
    local: LocalAddress
    memories: dict[str, str]
    image: BlockImage
    conversion: BlockConversion
    product: ResidentProduct
    other_controllers: tuple[type[Schedule], ...] = ()
    vector: ScalarPort | None = None
    profile: str
    limits: Record
    sources: list[str]

    def project(self, target: SoftwareTarget) -> Record:
        isa = target.isa
        if not isinstance(isa, InstructionCatalog) or isa.encoding is None:
            raise ValueError("expected the selected host catalog and its encoding")
        if isa[self.conversion.instruction.name] is not self.conversion.instruction:
            raise ValueError("conversion belongs to another catalog")
        bus = self.bus.bind(isa)
        traffic = bus.commands
        launches = self.product.bind(bus, traffic, self.other_controllers)
        if self.vector is not None:
            scalar = self.vector
            if scalar.buffer is not bus.buffer:
                raise ValueError("scalar port and DMA must share the same row view")
            traffic.add("compute", scalar.binding.command, local=scalar.effect, operation=scalar.operation)
        ports = self.conversion.bind(bus.instructions, traffic, bus.buffer.name, self.image.host_word_bytes, self.product.scale)
        commands = traffic.operations
        traffic.check_operations()
        protocol = self.product.record(bus.stages, commands)
        if self.product.planes is not None:
            protocol["planes"] = {
                **self.product.planes.bind(bus, self.bus, self.product.controller.command, ports),
                "convert": self.conversion.instruction.name,
            }
        if self.conversion.drain is not None:
            protocol["conversion"] = {
                "instruction": self.conversion.instruction.name,
                "host_bytes": self.image.host_word_bytes,
                "mirror_bytes": self.image.scale_word_bytes,
                **asdict(self.conversion.drain),
            }
        return self.host.traffic(
            isa.encoding.rocc,
            row=self.local.row,
            select=self.local.select,
            garbage=self.local.garbage,
            memories=self.memories,
            block_object=self.image.bind(ports),
            dataflow={"protocol": protocol, "profile": self.profile, "model_limits": self.limits},
            effect_sources=self.sources,
            effect_memories=bus.buffer.bind(self.memories),
            config_banks=bus.banks,
            **traffic.views(launches),
        )
