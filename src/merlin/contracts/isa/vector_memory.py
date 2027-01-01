"""Unit-stride, strided and ordered indexed transfers of vector records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from ..views import Record
from .fields import OperandField
from .lane_ops import register_layout


@dataclass(frozen=True)
class StripTransfer:
    """Each field of a record occupies a register group. Fields are contiguous
    in memory. Records are packed unless a scalar stride or vector index supplies
    the byte displacement. The encoded field count is biased by one.
    """

    element_bits: int
    segments_minus_one: str
    bypass: str
    max_registers: int
    alignment: int
    restart: bool
    byteorder: Literal["little", "big"]
    # With an index, element_bits gives the byte-offset width. Data width follows the live mode.
    ordered_index: str | None = None
    byte_stride: str | None = None

    def __post_init__(self) -> None:
        if (type(self.element_bits) is not int or self.element_bits not in (8, 16, 32, 64)
                or type(self.max_registers) is not int or self.max_registers <= 0
                or type(self.alignment) is not int or self.alignment < 1 or self.element_bits % (8 * self.alignment)
                or self.byteorder not in ("little", "big") or type(self.restart) is not bool):
            raise ValueError("invalid vector transfer width, alignment or group limit")
        if self.ordered_index is not None and self.byte_stride is not None:
            raise ValueError("a transfer cannot have both an index and a stride")
        for port in (self.ordered_index, self.byte_stride):
            if port is not None and (not isinstance(port, str) or not port.isidentifier()):
                raise ValueError("expected a register for the index or stride")
        if any(not isinstance(f, str) or not f.isidentifier() for f in (self.segments_minus_one, self.bypass)):
            raise ValueError("expected segment and mask fields")

    @property
    def description(self) -> str:
        if self.ordered_index:
            return f"Transfer active records in lane order at unsigned {self.element_bits}-bit byte offsets."
        if self.byte_stride:
            return f"Transfer records of {self.element_bits}-bit fields with a byte stride from {self.byte_stride}."
        return f"Transfer consecutive records of {self.element_bits}-bit fields for the active lanes."

    def record(self) -> Record:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class TransferBinding:
    rule: StripTransfer
    base: str
    registers: str
    store: bool
    scalar_file: str
    vector_file: str
    fields: dict[str, OperandField]

    @classmethod
    def read(cls, mode: Record) -> TransferBinding:
        try:
            rule = StripTransfer(**mode["vector_transfer"])
            fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
            ports = mode["register_operands"]
            scalars = [p for p in ports if p["hardwired_zero"]]
            scalar, = (p for p in scalars if p["field"] != rule.byte_stride)
            vectors = [p for p in ports if not p["hardwired_zero"]]
            vector, = (p for p in vectors if p["field"] != rule.ordered_index)
            if rule.ordered_index:
                index, = (p for p in vectors if p["field"] == rule.ordered_index)
                if index["access"] != "read":
                    raise ValueError("expected a readable index group")
            scalar_file, _ = register_layout(scalars, fields)
            vector_file, _ = register_layout(vectors, fields)
            keys: tuple[str, ...] = scalar["field"], vector["field"], rule.segments_minus_one, rule.bypass
            if rule.ordered_index:
                keys += (rule.ordered_index,)
            if rule.byte_stride:
                keys += (rule.byte_stride,)
            if (len(fields) != len(keys) or set(keys) != fields.keys() or scalar_file == vector_file
                    or len(scalars) != 1 + int(rule.byte_stride is not None)
                    or any(p["access"] != "read" for p in scalars) or vector["access"] not in ("read", "write")
                    or fields[rule.bypass].bit_width != 1 or mode.get("payloads") or mode.get("operand_domains")
                    or any(k in mode for k in ("mask_control", "lane_operation", "scalar", "vector_operation"))):
                raise ValueError("expected one address, vector, count and mask field")
            return cls(rule, scalar["field"], vector["field"], vector["access"] == "read",
                       scalar_file, vector_file, fields)
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid vector transfer ({error})") from error
