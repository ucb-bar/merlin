"""Infer aligned DMA traffic from a symmetric pair of contiguous ISA transfers."""

from __future__ import annotations

from dataclasses import dataclass


def _ports(op):
    case, = op["cases"]
    if case["op"] != "move" or case["when"]:
        raise ValueError("DMA must be an unconditional move")
    src, = case["reads"]
    dst, = case["writes"]
    for tile in (src, dst):
        if (tile["transposed"] or tile["accumulate"] or tile["null_is_zero"]
                or tile["stride"] is not None or tile["block_stride"] is not None
                or tile["through"] is not None or tile["format"] is not None or tile["copy"] is not None):
            raise ValueError("expected contiguous DMA operands")
    return src, dst


@dataclass(frozen=True)
class AlignedDMA:
    """Upper address bits come from a configuration, lower bits from the issuing command."""
    memory: str
    address: str
    size: str
    aligned: str
    row: str
    row_bytes: str
    beat_bytes: str
    address_bits: int

    @classmethod
    def from_moves(cls, load: dict, store: dict, *, line_slice: tuple[int, int], row_bytes: str, beat_bytes: str,
                   address_bits: int, reset_high: int) -> AlignedDMA:
        host, local = _ports(load)
        if _ports(store) != (local, host):
            raise ValueError("DMA store must reverse the load ports")
        if host["memory"] != "host" or host["rows"] != 1 or local["memory"] == "host":
            raise ValueError("expected one contiguous host region and a local memory")
        if local["rows"] is not None or local["columns"] is not None:
            raise ValueError("the host byte count must determine the local extent")
        match host["at"], host["columns"], local["at"]:
            case (["+", ["<<", ["last", command, high], shift], ["this", low]],
                  ["low", ["this", size], width], ["this", base]):
                if not (0 < shift < address_bits and 0 < width <= shift):
                    raise ValueError("inconsistent DMA field widths")
            case _:
                raise ValueError("expected a configured upper address and a low-bit byte count")
        offset, bits = line_slice
        if offset < 0 or bits <= 0 or offset + bits > shift:
            raise ValueError("invalid DMA row address slice")
        address = f"latest({command}.{high}, {reset_high}) * (1 << {shift}) + {low}"
        count = f"bits({size}, 0, {width})"
        aligned = f"{count} % {beat_bytes} == 0 and {low} % {beat_bytes} == 0"
        return cls(local["memory"], address, count, aligned, f"bits({base}, {offset}, {bits})",
                   row_bytes, beat_bytes, address_bits)

    def host_region(self) -> dict:
        guard = f"{self.size} > 0 and {self.aligned} and ({self.address} + {self.size}) <= 1 << {self.address_bits}"
        return dict(requires=guard, regions=[dict(name="aligned DMA host data", address=self.address, row_bytes=self.size)])

    def local_write(self) -> dict:
        size = f"({self.size} + {self.row_bytes} - 1) // {self.row_bytes} * {self.row_bytes}"
        return dict(regions=[dict(address=f"{self.row} * {self.row_bytes}", row_bytes=size)])

    def local_rows(self) -> dict:
        """One aligned beat per local row."""
        return dict(memory=self.memory, row=self.row, rows=f"{self.size} // {self.beat_bytes}", columns=self.row_bytes)
