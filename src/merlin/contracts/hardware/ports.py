"""Software-managed row streams into an interleaved register file."""

from __future__ import annotations

from dataclasses import dataclass

from ..views import Record


@dataclass(frozen=True)
class RowPorts:
    """One read and one write per bank per cycle. Offsets refer to the first row after issue."""

    file: str
    banks: int
    load_write: int
    store_read: int
    operand_read: int
    result_write: int
    shared_accumulator_read: bool

    def __post_init__(self) -> None:
        if not isinstance(self.file, str) or not self.file.isidentifier() or type(self.banks) is not int or self.banks < 1:
            raise ValueError("expected a register file and a positive bank count")
        offsets = (self.load_write, self.store_read, self.operand_read, self.result_write)
        if (any(type(x) is not int or x < 0 for x in offsets)
                or type(self.shared_accumulator_read) is not bool):
            raise ValueError("expected nonnegative first-row offsets and a read port sharing policy")

    @classmethod
    def read(cls, isa: Record, programming: Record) -> RowPorts:
        try:
            ports = cls(**programming["row_ports"])
            count = isa["state"][ports.file]["count"]
        except (KeyError, TypeError) as error:
            raise ValueError("expected a complete row port declaration for a register file") from error
        if type(count) is not int or count < 1 or count % ports.banks:
            raise ValueError("row port banks must evenly divide the register file")
        for group in isa.get("stream", {}).get("lockstep_reads", ()):
            if group["file"] == ports.file and group["banks"] != ports.banks:
                raise ValueError("row port banks disagree with the simultaneous ISA register reads")
        return ports
