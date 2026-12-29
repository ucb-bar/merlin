"""Host commands operating on resident codes and independently addressed scale blocks."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula
from ..hardware.images import BlockImage
from ..numerics.blocks import BlockScale, PackedFormat
from ..programming import SoftwareTarget
from ..views import Record
from .effects import action
from .host_interface import BlockPort, HostInterface, Retained, constrained
from .ports import HostPort
from .projections import BlockOutputs
from .rocc import Instruction, InstructionCatalog
from .row_interface import LocalAddress
from .row_port import ScalarPort
from .sequence import Sequencer
from .traffic import Traffic
from .traversal import Launches, ProductStages

__all__ = ["BlockConversion", "BlockPort", "BlockStream", "ResidentProduct", "Retained"]


@dataclass(frozen=True, kw_only=True)
class BlockConversion:
    instruction: Instruction
    group: Formula
    width: Formula
    input_bytes: Formula
    tiled: str
    resident: str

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
    scale: BlockScale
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
    other_controllers: tuple[type[Sequencer], ...] = ()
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
