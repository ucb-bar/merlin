"""Bind scalar values to an already encoded RISC-V R-type instruction template."""

from dataclasses import dataclass

from merlin.contracts.isa.issue import NoCommand


@dataclass(frozen=True)
class HostIssue:
    word: int
    sources: tuple

    @classmethod
    def bind(cls, mode, word, fields, values):
        """The declared payload order can differ from physical register order."""
        if mode["width"] != 32 or not 0 <= word < 1 << 32 or word & 0x3 != 3:
            raise NoCommand("expected a 32-bit host instruction")
        bindings = dict(zip(fields, values, strict=True))
        sources = {}
        for port in mode["register_operands"]:
            enabled = port.get("enable")
            if enabled and not (word >> enabled["offset"]) & 1:
                continue
            offset = port["offset"]
            if (port["register_file"] != "host_gpr" or port["width"] != 5 or port["span"] != 1
                    or port["access"] != "read" or offset not in (15, 20) or offset in sources
                    or port["field"] not in bindings):
                raise NoCommand("unsupported host register effect or missing scalar operand")
            sources[offset] = bindings.pop(port["field"])
        if bindings or word & (0x3ff << 15) or len(sources) != 2:
            raise NoCommand("expected two unallocated R-type source registers")
        return cls(word, (sources[15], sources[20]))

    def as_scalar_asm(self):
        """Only register allocation remains. The memory clobber preserves issue ordering."""
        from xdsl.dialects import llvm

        word = self.word
        asm = f".insn r {word & 127}, {word >> 12 & 7}, {word >> 25}, x{word >> 7 & 31}, $0, $1"
        return llvm.InlineAsmOp(asm, "r,r,~{memory}", self.sources, [], has_side_effects=True)
