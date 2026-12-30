"""Runtime formats for moving typed arrays across the device boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING

from ..views import Record

if TYPE_CHECKING:
    from ..isa.dma_effects import Channel
    from ..isa.projections import BlockOutputs
    from ..isa.registers import ProductCommands


@dataclass(frozen=True)
class ImageLayout:
    format: str
    order: str
    element_bytes: int
    transfer_bytes: int = 1

    def __post_init__(self) -> None:
        if not self.format or not self.order or type(self.element_bytes) is not int or self.element_bytes < 1:
            raise ValueError("expected a named layout with a positive byte width")
        if type(self.transfer_bytes) is not int or self.transfer_bytes < 1:
            raise ValueError("expected a positive transfer unit in bytes")

    def port(self, elements: int) -> Record:
        logical = elements * self.element_bytes
        size = logical + (-logical % self.transfer_bytes)
        return {"dtype": self.format, "layout": self.order, "bytes": size,
                **({"logical_bytes": logical} if logical != size else {})}


@dataclass(frozen=True, kw_only=True)
class TileFrame:
    """A contiguous slot per argument. Exact tensor shapes can override the square tile layout."""

    base: int
    size: int
    guard: int
    window: int
    register_bytes: int
    result_registers: int
    mapping_fields: Record
    shaped_ports: dict[tuple[str, tuple[int, ...]], ImageLayout] = field(default_factory=dict)

    def bind(self, image: WordImage, capacity: int, tile: int) -> Record:
        slot = self.register_bytes * self.result_registers
        ports = {key: layout.port(tile**2) for key, layout in image.layouts.items()}
        for (element, shape), layout in self.shaped_ports.items():
            if not element or not shape or any(type(dim) is not int or dim < 1 for dim in shape):
                raise ValueError("an image port needs an element type and a positive static shape")
            ports[f"tensor<{'x'.join(map(str, shape))}x{element}>"] = layout.port(prod(shape))
        if (min(self.register_bytes, self.result_registers) <= 0 or self.base < 0 or self.base % slot
                or self.guard < 0 or self.size - self.guard < slot or self.window < slot
                or any(port["bytes"] > slot for port in ports.values())):
            raise ValueError("a tile frame requires aligned slots large enough for each port")
        return {
            "format": "raw-le32", "schema": f"{image.namespace}.oot.tile-abi.v1",
            "geometry": {
                "tile_m": tile, "tile_n": tile, "tile_k": tile, "register_bytes": self.register_bytes,
                "result_registers": self.result_registers, "input_slots": self.window // slot,
                "output_slots": self.window // slot, "imem_bytes": capacity, "input_base": self.base,
            },
            "frame_bytes": self.size, "frame_guard_bytes": self.guard, "slot_bytes": slot,
            "ports": ports,
            "mapping_fields": self.mapping_fields,
        }


@dataclass(frozen=True, kw_only=True)
class WordImage:
    namespace: str
    revision: str
    stage: str
    emitter_digest: str
    layouts: dict[str, ImageLayout]
    product_policy: str
    pack_policy: str
    frame: TileFrame | None = None

    def bind(self, dma: Channel, matrix: ProductCommands, *, delay: str, capacity: int, tile: int) -> Record:
        if not self.layouts or min(capacity, tile) <= 0 or capacity % 4:
            raise ValueError("expected layouts, a tile size and a whole number of instruction words")
        return {
            "namespace": self.namespace,
            "revision": self.revision,
            "stage": self.stage,
            "emitter_digest": self.emitter_digest,
            "capacity": capacity,
            "tile": tile,
            "layouts": {k: [v.format, v.order, v.element_bytes] for k, v in self.layouts.items()},
            "delay_instruction": delay,
            "load": dma.load,
            "store": dma.store,
            "wait": dma.wait,
            "local": dma.transfer.memory,
            "slot": matrix.slot,
            "weight_writes": matrix.writes,
            "weight_reads": matrix.reads,
            "product_policy": self.product_policy,
            "pack_policy": self.pack_policy,
            **({"abi": self.frame.bind(self, capacity, tile)} if self.frame else {}),
        }


@dataclass(frozen=True, kw_only=True)
class BlockImage:
    namespace: str
    model: str
    revision_field: str
    layout: str
    scale_axes: tuple[str, str]
    ordered_outputs: dict[str, str]
    host_word_bytes: int
    scale_word_bytes: int

    def __post_init__(self) -> None:
        if len(set(self.scale_axes)) != 2 or not all(self.scale_axes) or not self.ordered_outputs:
            raise ValueError("expected two distinct scale axes and named output layouts")
        if any(type(n) is not int or n <= 0 for n in (self.host_word_bytes, self.scale_word_bytes)):
            raise ValueError("expected positive word widths")

    def bind(self, ports: BlockOutputs) -> Record:
        return {
            "namespace": self.namespace,
            "model": self.model,
            "revision_field": self.revision_field,
            "layout": self.layout,
            "scale_axes": list(self.scale_axes),
            "ordered_outputs": self.ordered_outputs,
            "port_fields": {
                "src": ports.src,
                "dst": ports.dst,
                "m": ports.rows,
                "n": ports.columns,
                "scale_addr": ports.scales,
            },
            "host_word_bytes": self.host_word_bytes,
            "scale_word_bytes": self.scale_word_bytes,
        }
