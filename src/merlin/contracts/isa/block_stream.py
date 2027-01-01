"""Host commands operating on resident codes and independently addressed scale blocks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

from ..formulas import Formula, all_of
from ..hardware.images import BlockImage
from ..hardware.storage import TileEntry
from ..numerics.blocks import BlockScale, PackedFormat
from ..programming import SoftwareTarget
from ..views import Record
from .effects import action, requires
from .equations import Equations
from .host_interface import BlockPort, HostInterface, PlaneLoad, constrained
from .matrix import PlaneReads
from .ports import HostPort
from .projections import BlockOutputs
from .rocc import Instruction, InstructionCatalog
from .row_port import ScalarPort
from .sequence import Schedule
from .traversal import Launches


@dataclass(frozen=True, kw_only=True)
class BlockDrain:
    """Reads return in order. After the last code write, wait for scale visibility."""

    read_slots: int
    delay: int

    def __post_init__(self) -> None:
        if type(self.read_slots) is not int or self.read_slots <= 0 or type(self.delay) is not int or self.delay < 0:
            raise ValueError("expected a positive read queue depth and nonnegative drain delay")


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
        setting, rule = load.setting(bus.isa)
        planes = rule.planes
        if not (len(planes) == len(self.sizes) == len(self.tags) == len(rule.acquire.selectors)):
            raise ValueError("each plane needs one layout, size and selector")
        if self.reset and (len(self.reset) != len(planes) or any(type(x) is not int for x in self.reset)):
            raise ValueError("expected one initial layout per plane")
        mirrors = {case.block_layout["mirror"] for case in ports.variants if case.block_layout["mirror"]}
        if len(mirrors) != 1 or not mirrors.issubset(planes):
            raise ValueError("conversion must mirror one of the loaded planes")
        if not all(isinstance(x, Formula) for x in (*self.tags, *self.sizes, self.when, self.preserves)):
            raise TypeError("expected symbolic plane equations")
        return {
            "consumer": consumer, "load": bus.command(bus.isa[load.command]), "setting": bus.command(setting),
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

    controller: Schedule
    settings: tuple[str, ...]
    when: Mapping[str, int]
    accumulate: Formula
    destination: Formula
    advance: Formula
    tiled: Formula
    format: PackedFormat
    scale: BlockScale
    dma_alignment: int
    outputs: dict[int, str]
    endpoints: tuple[Formula, Formula]
    unused_addresses: tuple[Formula, ...] = ()
    planes: PlaneLayout | None = None

    def bind(self, bus: BlockPort, others: tuple[type[Schedule], ...] = ()) -> Launches:
        """Resolve the resident path against its own launch and named setup ports."""
        loop = self.controller
        if loop.isa is not bus.isa or loop.products != bus.stages:
            raise ValueError("resident loop belongs to another catalog or product sequence")
        name = loop.command
        if len({name, *(other.command for other in others)}) != 1 + len(others):
            raise ValueError("a launch has more than one sequencer model")
        loops = {name: loop.expand()}
        loops.update((other.command, other(bus.isa, products=bus.stages).expand()) for other in others)
        inputs = *self.endpoints, *self.unused_addresses
        addresses = {str(x) for x in inputs if isinstance(x, Formula) and x.origin is None}
        if len(self.endpoints) != 2 or len(addresses) != len(inputs) or addresses - loops[name].inputs.addresses.keys():
            raise ValueError("expected distinct declared resident address ports")
        settings = tuple(op.name for op in loop.registers.settings(*self.settings).values())
        launch = bus.isa[name]

        def operand(field: Formula) -> str:
            origin = field.origin if isinstance(field, Formula) else None
            if origin is None or origin.layout is not launch.payload().registers or str(field) != origin.encoding.name:
                raise ValueError(f"{name}: expected an operand of this launch")
            return origin.encoding.name

        product = action(
            "product", accumulate=operand(self.accumulate), destination=operand(self.destination),
            advance=operand(self.advance), tiled=operand(self.tiled),
            when=constrained(launch, requires("", **self.when)),
        )
        launches = Launches.bind(bus.isa.controllers, bus.stages, **loops)
        bus.commands.launch(launches, settings=settings, operand_only=(name,), **{name: product})
        return launches

    def record(self, commands: Record, entry: TileEntry) -> Record:
        if type(self.dma_alignment) is not int or self.dma_alignment <= 0 or entry.rows != entry.columns:
            raise ValueError("resident products need a positive transfer alignment and square entries")
        return {
            "format": self.format.operand.name,
            "config_code": self.format.config_code,
            "encoding": self.format.operand.layout,
            "scale_encoding": self.scale.exponent_codec,
            "dma_alignment": self.dma_alignment,
            "outputs": {str(key): name for key, name in self.outputs.items()},
            "accumulator_group": entry.rows,
            "accumulator_bits": 8 * entry.bytes,
            "product_stage": self.controller.products.setup,
            "left_base": str(self.endpoints[0]),
            "right_end": str(self.endpoints[1]),
            "unused_addresses": list(map(str, self.unused_addresses)),
            "commands": commands,
        }


@dataclass(frozen=True, kw_only=True)
class BlockStream(HostInterface):
    """A row interface extended with conversion, resident products and an optional vector unit."""
    host: HostPort
    image: BlockImage
    convert: Instruction
    group: Formula
    drain: BlockDrain | None = None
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
        if isa[self.convert.name] is not self.convert:
            raise ValueError("conversion belongs to another catalog")
        bus = self.bind(isa, self.product.controller.products)
        traffic = bus.commands
        launches = self.product.bind(bus, self.other_controllers)
        if self.vector is not None:
            scalar = self.vector
            if isa[scalar.instruction.name] is not scalar.instruction:
                raise ValueError("scalar operations belong to another catalog")
            if scalar.buffer is not bus.buffer:
                raise ValueError("scalar port and DMA must share the same row view")
            scan = scalar.scan
            traffic.add("compute", scalar.instruction.name, local=scan.effect,
                        operation=action("pointwise", when=scan.guards, op=scan.selector, immediate=scan.immediate))
        ports = BlockOutputs.from_command(self.convert, elements=self.product.scale.elements)
        traffic.add(
            "compute", self.convert.name,
            local=ports.local(bus.buffer.name, group=self.group, width=bus.dma.lanes),
            writes=ports.aligned_scales(self.group, beat=self.image.host_word_bytes),
            operation=action("requantize", tiled=ports.selector("tile"), resident=ports.selector("mirror"),
                             m=str(ports.rows), n=str(ports.columns)),
        )
        commands = traffic.operations
        traffic.check_operations()
        protocol = self.product.record(commands, bus.dma.accumulator)
        if self.product.planes is not None:
            protocol["planes"] = {
                **self.product.planes.bind(bus, self, self.product.controller.command, ports),
                "convert": self.convert.name,
            }
        if self.drain is not None:
            protocol["conversion"] = {
                "instruction": self.convert.name,
                "host_bytes": self.image.host_word_bytes,
                "mirror_bytes": self.image.scale_word_bytes,
                **asdict(self.drain),
            }
        memories = target.physical_stores
        return self.host.traffic(
            isa.encoding.rocc,
            memories=memories,
            block_object=self.image.bind(ports),
            dataflow={"protocol": protocol, "profile": self.profile, "model_limits": self.limits},
            effect_sources=self.sources,
            effect_memories=bus.buffer.bind(memories),
            config_banks=bus.banks,
            **traffic.views(launches),
        )
