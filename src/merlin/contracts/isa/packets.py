"""Fixed-size command packets sharing the instruction catalog's field and padding checks."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ..hardware.channels import ChannelTrace, Handshake
from ..views import Record
from .encoding import decode, encode, padding, unnamed, validate_modes
from .fields import OperandField
from .pipeline import Pipeline


@dataclass(frozen=True)
class Packet:
    name: str
    selector: int
    fields: tuple[OperandField, ...] = ()
    ignored: int | Literal["padding"] = 0


@dataclass(frozen=True)
class PacketPort:
    width: int
    byteorder: Literal["little", "big"]
    opcode: OperandField
    packets: tuple[Packet, ...]

    def __post_init__(self) -> None:
        if (type(self.width) is not int or not 8 <= self.width <= 128 or self.width % 8
                or self.byteorder not in ("little", "big") or not self.packets):
            raise ValueError("expected a byte-aligned packet port with explicit byte order")
        if not 0 <= self.opcode.offset < self.opcode.offset + self.opcode.bit_width <= self.width:
            raise ValueError("invalid opcode field")
        if len({p.selector for p in self.packets}) != len(self.packets):
            raise ValueError("ambiguous packet selector")
        validate_modes(self.modes())

    def modes(self) -> list[Record]:
        mask = ((1 << self.opcode.bit_width) - 1) << self.opcode.offset
        modes: list[Record] = []
        for index, packet in enumerate(self.packets):
            if not self.opcode.accepts(packet.selector, xlen=self.width):
                raise ValueError("packet selector outside opcode domain")
            mode: Record = {"id": packet.name, "encoding": "word", "priority": index, "width": self.width,
                                "match": packet.selector << self.opcode.offset, "mask": mask,
                                "operands": [f.record() for f in packet.fields]}
            padding(mode, ignored=unnamed(mode) if packet.ignored == "padding" else packet.ignored)
            modes.append(mode)
        return modes

    def pack(self, name: str, values: Mapping[str, int]) -> bytes:
        return encode(self.modes(), name, values).to_bytes(self.width // 8, self.byteorder)

    def unpack(self, packet: bytes) -> tuple[str, dict[str, int]]:
        if not isinstance(packet, bytes) or len(packet) != self.width // 8:
            raise ValueError("expected exactly one complete packet")
        modes = self.modes()
        name, values = decode(modes, int.from_bytes(packet, self.byteorder))
        encode(modes, name, values)  # Reject out-of-domain fields even on imported images.
        return name, values


class InstructionCatalog:
    """A single typed packet layout shared by the encoder and the exported ISA."""

    port: PacketPort
    pipeline: Pipeline

    def __init_subclass__(cls, *, encoding: type | None = None) -> None:
        super().__init_subclass__()
        if encoding is not None:
            cls.port = vars(encoding)["port"]

    @classmethod
    def trace(cls) -> ChannelTrace:
        return cls.pipeline.trace()

    @classmethod
    def dependencies(cls, packet: bytes) -> Handshake:
        return cls.pipeline.route(*cls.port.unpack(packet))[1]

    def build(self) -> list[Record]:
        return [dict(mode, byteorder=self.port.byteorder, operand_domains=[]) for mode in self.port.modes()]
