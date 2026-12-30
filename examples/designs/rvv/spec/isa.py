"""Vector length configuration, integer arithmetic and widening conversions."""

from dataclasses import replace

from merlin.contracts.isa.rv32 import InstructionCatalog
from merlin.contracts.isa.vector_memory import StripTransfer
from merlin.contracts.isa.vector_ops import FloatOp, Fold, SetLength
from merlin.contracts.numerics.words import Extend, Saturating, WordOp

from .isa_encoding import RvvEncoding, nf, vm


class RvvISA(InstructionCatalog):
    encoding = RvvEncoding

    def __init__(self) -> None:
        super().__init__()
        enc = self.encoding
        self.family(enc.immediate)("VSETIVLI", SetLength("avl", "vtype"))
        self.family(enc.length)("VSETVLI", SetLength("rs1", "vtype"))
        self.family(enc.registers)("VSETVL", SetLength("rs1", "rs2"))

        self.vector_arithmetic(
            enc.arithmetic, bypass=vm,
            VADD_VV=WordOp.ADD, VSUB_VV=WordOp.SUB,
            VMINU_VV=WordOp.MINU, VMIN_VV=WordOp.MIN, VMAXU_VV=WordOp.MAXU, VMAX_VV=WordOp.MAX,
            VAND_VV=WordOp.AND, VOR_VV=WordOp.OR, VXOR_VV=WordOp.XOR,
            VSLL_VV=WordOp.SLL, VSRL_VV=WordOp.SRL, VSRA_VV=WordOp.SRA,
            VSADDU_VV=Saturating(WordOp.ADD, signed=False), VSADD_VV=Saturating(WordOp.ADD, signed=True),
            VSSUBU_VV=Saturating(WordOp.SUB, signed=False), VSSUB_VV=Saturating(WordOp.SUB, signed=True),
        )
        self.vector_arithmetic(
            enc.reductions, bypass=vm,
            VREDSUM_VS=Fold(WordOp.ADD), VREDAND_VS=Fold(WordOp.AND),
            VREDOR_VS=Fold(WordOp.OR), VREDXOR_VS=Fold(WordOp.XOR),
            VREDMINU_VS=Fold(WordOp.MINU), VREDMIN_VS=Fold(WordOp.MIN),
            VREDMAXU_VS=Fold(WordOp.MAXU), VREDMAX_VS=Fold(WordOp.MAX),
        )
        self.vector_arithmetic(
            enc.floating, bypass=vm, VFADD_VV=FloatOp.ADD, VFSUB_VV=FloatOp.SUB, VFMUL_VV=FloatOp.MUL,
        )
        self.vector_arithmetic(enc.multiply, bypass=vm, VMUL_VV=WordOp.MUL)
        self.vector_arithmetic(
            enc.extend, bypass=vm,
            VZEXT_VF8=Extend(8, signed=False), VSEXT_VF8=Extend(8, signed=True),
            VZEXT_VF4=Extend(4, signed=False), VSEXT_VF4=Extend(4, signed=True),
            VZEXT_VF2=Extend(2, signed=False), VSEXT_VF2=Extend(2, signed=True),
        )

        load, store = self.family(enc.loads), self.family(enc.stores)
        gather, scatter = self.family(enc.gather), self.family(enc.scatter)
        for bits in (8, 16, 32, 64):
            strip = StripTransfer(
                bits, segments_minus_one=nf.name, bypass=vm.name, max_registers=8,
                alignment=bits // 8, restart=True, byteorder="little",
            )
            load(f"VLE{bits}", strip)
            store(f"VSE{bits}", strip)
            indexed = replace(strip, ordered_index="vs2")
            gather(f"VLOXEI{bits}", indexed)
            scatter(f"VSOXEI{bits}", indexed)


CATALOG = RvvISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "Fault-only-first, unordered memory and floating exception flags require separate observations.",
    "This profile requires a zero restart index for arithmetic. Optional type encodings need a separate profile.",
)
