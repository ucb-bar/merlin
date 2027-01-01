"""Infer aligned DMA traffic from a symmetric pair of contiguous ISA transfers."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula
from ..views import Record


def _ports(op: Record) -> tuple[Record, Record]:
    cases = op.get("cases", ())
    if len(cases) != 1 or op.get("availability") in ("disabled", "reserved"):
        raise ValueError("expected one active DMA case")
    (case,) = cases
    if case["op"] != "move" or case["when"]:
        raise ValueError("DMA must be an unconditional move")
    (src,) = case["reads"]
    (dst,) = case["writes"]
    for tile in (src, dst):
        if (
            tile["transposed"]
            or tile["accumulate"]
            or tile["null_is_zero"]
            or tile["stride"] is not None
            or tile["block_stride"] is not None
            or tile["through"] is not None
            or tile["format"] is not None
            or tile["copy"] is not None
        ):
            raise ValueError("expected contiguous DMA operands")
    return src, dst


@dataclass(frozen=True)
class AlignedDMA:
    """Upper address bits come from a configuration, lower bits from the issuing command."""

    configure: str
    memory: str
    address: str
    size: str
    requires: str
    row: str
    row_bytes: str
    beat_bytes: str
    address_bits: int

    @classmethod
    def from_moves(
        cls,
        load: Record,
        store: Record,
        *,
        line_slice: tuple[int, int],
        row_bytes: str,
        beat_bytes: str,
        address_bits: int,
        reset_high: int | Record,
        max_bytes: int,
        capacity: str,
        local_alias: int | None = None,
    ) -> AlignedDMA:
        host, local = _ports(load)
        if _ports(store) != (local, host):
            raise ValueError("DMA store must reverse the load ports")
        if host["memory"] != "host" or host["rows"] != 1 or local["memory"] == "host":
            raise ValueError("expected one contiguous host region and a local memory")
        if local["rows"] is not None or local["columns"] is not None:
            raise ValueError("the host byte count must determine the local extent")
        match host["at"], host["columns"], local["at"]:
            case (
                ["+", ["<<", ["last", command, high], shift], ["this", low]],
                ["low", ["this", size], width],
                ["this", base],
            ):
                if not (0 < shift <= address_bits and 0 < width <= shift):
                    raise ValueError("inconsistent DMA field widths")
            case _:
                raise ValueError("expected a configured upper address and a low-bit byte count")
        if isinstance(reset_high, dict):
            key = f"{command}.{high}"
            if key not in reset_high:
                raise ValueError(f"no reset value for {key}")
            reset_high = reset_high[key]
        if type(reset_high) is not int or not 0 <= reset_high < 1 << (address_bits - shift):
            raise ValueError("invalid upper address reset")
        offset, bits = line_slice
        if offset < 0 or bits <= 0 or offset + bits > shift:
            raise ValueError("invalid DMA row address slice")
        address = f"latest({command}.{high}, {reset_high}) * (1 << {shift}) + {low}"
        count = f"bits({size}, 0, {width})"
        if type(max_bytes) is not int or not 0 < max_bytes < 1 << width:
            raise ValueError("DMA limit must fit in the command byte count")
        row = f"bits({base}, {offset}, {bits})"
        # Compare the complete operand so a misaligned or wrapped address cannot
        # masquerade as a valid row. An explicit second base must select the same rows.
        local_address = f"{base} == {row} << {offset}"
        if local_alias is not None:
            if type(local_alias) is not int or not 0 < local_alias < 1 << shift or local_alias % (1 << (offset + bits)):
                raise ValueError("DMA alias must fit the register and leave the row and alignment bits clear")
            local_address = f"({local_address} or {base} == {local_alias} + ({row} << {offset}))"
        requires = " and ".join((
            f"{count} > 0", f"{count} <= {max_bytes}", f"{count} % {beat_bytes} == 0",
            f"{low} % {beat_bytes} == 0", f"({address} + {count}) <= 1 << {address_bits}",
            local_address, f"{row} + {count} // {beat_bytes} <= {capacity}",
        ))
        return cls(
            command,
            local["memory"],
            address,
            count,
            requires,
            row,
            row_bytes,
            beat_bytes,
            address_bits,
        )

    def host_region(self) -> Record:
        return {
            "requires": self.requires,
            "regions": [{"name": "aligned DMA host data", "address": self.address, "row_bytes": self.size}],
        }

    def local_write(self) -> Record:
        size = f"({self.size} + {self.row_bytes} - 1) // {self.row_bytes} * {self.row_bytes}"
        return {"requires": self.requires, "regions": [{"address": f"{self.row} * {self.row_bytes}", "row_bytes": size}]}

    def local_rows(self) -> Record:
        """One aligned beat per local row."""
        return {
            "memory": self.memory,
            "row": self.row,
            "rows": f"{self.size} // {self.beat_bytes}",
            "columns": self.row_bytes,
        }

    @classmethod
    def channel(
        cls,
        instructions: Record,
        *,
        load: str | None = None,
        store: str | None = None,
        wait: str,
        rule: Record,
        line_slice: tuple[int, int],
        row_bytes: str,
        beat_bytes: str,
        address_bits: int,
        max_bytes: int,
        capacity: str,
        local_alias: int | None = None,
    ) -> Channel:
        """Bind the DMA pair and its completion event from one wait protocol."""
        issues = rule.get("issues", ())
        if (
            rule.get("kind") != "wait" or len(issues) != 2 or len({wait, *issues}) != 3
            or not {wait, *issues} <= instructions.keys()
        ):
            raise ValueError("wait must retire exactly the two DMA operations")
        first, second = issues
        if _ports(instructions[first])[0]["memory"] != "host":
            first, second = second, first
        if (load, store) not in ((None, None), (first, second)):
            raise ValueError("declared directions disagree with the DMA operands")
        load, store = first, second
        dma = cls.from_moves(
            instructions[load],
            instructions[store],
            line_slice=line_slice,
            row_bytes=row_bytes,
            beat_bytes=beat_bytes,
            address_bits=address_bits,
            reset_high=rule["initial"],
            max_bytes=max_bytes,
            capacity=capacity,
            local_alias=local_alias,
        )
        config = instructions.get(dma.configure, {})
        cases = config.get("cases", ())
        if (
            dma.configure in {load, store, wait} or config.get("availability") in ("disabled", "reserved")
            or len(cases) != 1 or cases[0]["op"] != "config" or cases[0]["when"]
        ):
            raise ValueError("upper DMA address must come from a separate setting")
        return Channel(dma, load, store, wait, rule["channel"])


@dataclass(frozen=True)
class Channel:
    transfer: AlignedDMA
    load: str
    store: str
    wait: str
    selector: str

    def effects(self, line: Formula) -> Record:
        dma = self.transfer
        if str(line) != dma.row_bytes:
            raise ValueError("copy width disagrees with the DMA row")
        return {
            self.wait: {"completes": self.selector},
            self.load: {
                "host_write": False,
                "issues": self.selector,
                "writes": [dma.local_rows()],
                "copy_fields": [line],
                "requires": dma.requires,
            },
            self.store: {"issues": self.selector, "reads": [dma.local_rows()], "requires": dma.requires},
        }

    def reads(self) -> Record:
        return {self.load: self.transfer.host_region()}

    def writes(self) -> Record:
        return {self.store: self.transfer.host_region(), self.load: self.transfer.local_write()}
