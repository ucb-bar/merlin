"""MX-Gemmini RoCC instructions in decode order."""

from functools import lru_cache

from lib.protocols.rocc import ROCC_WORD, WORD_OPERANDS
from spec.dsl.intent.isa import InstructionCatalog, InstructionForm

from .isa_encoding import COMMON, SCALES, vector_and_requant


class MxGemminiISA(InstructionCatalog):
    """Bind the shared RoCC word and the selected local-address widths."""

    def __init__(self, *, row_bits=14, opcode=0x7B):
        super().__init__()
        if row_bits not in (14, 15) or opcode not in (0x7B, 0x5B):
            raise ValueError("unsupported MX row-address width or RoCC opcode")
        vector, requant = vector_and_requant(row_bits)
        words = InstructionForm(ROCC_WORD, WORD_OPERANDS, fixed={"opcode": opcode})
        family = self.family(words)
        for row in (*COMMON, *SCALES, vector, requant):
            family(row.name, funct=row.selectors, payloads=row.payloads)


@lru_cache
def catalog(row_bits=14, opcode=0x7B):
    return MxGemminiISA(row_bits=row_bits, opcode=opcode).build()


ISA = catalog()
