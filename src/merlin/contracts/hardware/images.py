"""Runtime formats for moving typed arrays across the device boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..views import Record

if TYPE_CHECKING:
    from ..isa.dma_effects import Channel
    from ..isa.projections import BlockOutputs
    from ..isa.registers import RegisterProducts


@dataclass(frozen=True)
class ImageLayout:
    format: str
    order: str
    element_bytes: int

    def __post_init__(self) -> None:
        if not self.format or not self.order or type(self.element_bytes) is not int or self.element_bytes < 1:
            raise ValueError("expected a named layout with a positive byte width")


@dataclass(frozen=True, kw_only=True)
class WordImage:
    namespace: str
    revision: str
    stage: str
    emitter_digest: str
    layouts: dict[str, ImageLayout]
    product_policy: str
    pack_policy: str

    def bind(self, dma: Channel, matrix: RegisterProducts, *, delay: str, capacity: int, tile: int) -> Record:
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
