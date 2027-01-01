"""RVV operations in decode order. Arithmetic reads vs2 first, then vs1."""

from merlin.contracts.isa.lane_ops import PortEffect
from merlin.contracts.isa.rv32 import InstructionCatalog
from merlin.contracts.isa.vector_ops import FloatOp, Lane, VectorMemory, set_length
from merlin.contracts.numerics.words import WordOp

from . import isa_encoding as fields
from .isa_encoding import RvvEncoding, avl, nf, rd, rs1, rs2, vm, vs3, vtype10, vtype11

vd, vs2, vs1 = Lane(fields.vd), Lane(fields.vs2), Lane(fields.vs1)
memory = VectorMemory(segments_minus_one=nf, mask=vm, max_registers=8, restart=True, byteorder="little")


def transfers(bits: int) -> tuple[PortEffect, ...]:
    """Ordered indexing uses bits for unsigned byte offsets and SEW for data."""
    return (
        vd.write(memory.load(rs1, bits)),
        memory.store(rs1, vs3, bits),
        vd.write(memory.load(rs1, bits, stride=rs2)),
        memory.store(rs1, vs3, bits, stride=rs2),
        vd.write(memory.ordered_gather(rs1, vs2, index_bits=bits)),
        memory.ordered_scatter(rs1, vs3, vs2, index_bits=bits),
    )


class RvvISA(InstructionCatalog, encoding=RvvEncoding):
    mask = vm

    class Configuration:
        VSETIVLI = set_length(rd, avl, vtype10)
        VSETVLI  = set_length(rd, rs1, vtype11)
        VSETVL   = set_length(rd, rs1, rs2)

    class Arithmetic:
        VADD_VV   = vd.write(vs2 + vs1)
        VSUB_VV   = vd.write(vs2 - vs1)
        VMINU_VV  = vd.write(vs2.minimum(vs1, signed=False))
        VMIN_VV   = vd.write(vs2.minimum(vs1, signed=True))
        VMAXU_VV  = vd.write(vs2.maximum(vs1, signed=False))
        VMAX_VV   = vd.write(vs2.maximum(vs1, signed=True))

        VAND_VV   = vd.write(vs2 & vs1)
        VOR_VV    = vd.write(vs2 | vs1)
        VXOR_VV   = vd.write(vs2 ^ vs1)
        VSLL_VV   = vd.write(vs2 << vs1)
        VSRL_VV   = vd.write(vs2.shift_right(vs1, signed=False))
        VSRA_VV   = vd.write(vs2.shift_right(vs1, signed=True))

        VSADDU_VV = vd.write((vs2 + vs1).saturate(signed=False))
        VSADD_VV  = vd.write((vs2 + vs1).saturate(signed=True))
        VSSUBU_VV = vd.write((vs2 - vs1).saturate(signed=False))
        VSSUB_VV  = vd.write((vs2 - vs1).saturate(signed=True))

        # Fold active vs2 elements into the scalar seed in vs1[0].
        VREDSUM_VS  = vd.write(vs2.fold(WordOp.ADD, seed=vs1))
        VREDAND_VS  = vd.write(vs2.fold(WordOp.AND, seed=vs1))
        VREDOR_VS   = vd.write(vs2.fold(WordOp.OR, seed=vs1))
        VREDXOR_VS  = vd.write(vs2.fold(WordOp.XOR, seed=vs1))
        VREDMINU_VS = vd.write(vs2.fold(WordOp.MINU, seed=vs1))
        VREDMIN_VS  = vd.write(vs2.fold(WordOp.MIN, seed=vs1))
        VREDMAXU_VS = vd.write(vs2.fold(WordOp.MAXU, seed=vs1))
        VREDMAX_VS  = vd.write(vs2.fold(WordOp.MAX, seed=vs1))

        # Binary32 and binary64 use the live rounding mode.
        VFADD_VV = vd.write(vs2.apply(FloatOp.ADD, vs1))
        VFSUB_VV = vd.write(vs2.apply(FloatOp.SUB, vs1))
        VFMUL_VV = vd.write(vs2.apply(FloatOp.MUL, vs1))

        VMUL_VV = vd.write(vs2 * vs1)  # Low SEW bits.

        VZEXT_VF8 = vd.write(vs2.extend(8, signed=False))
        VSEXT_VF8 = vd.write(vs2.extend(8, signed=True))
        VZEXT_VF4 = vd.write(vs2.extend(4, signed=False))
        VSEXT_VF4 = vd.write(vs2.extend(4, signed=True))
        VZEXT_VF2 = vd.write(vs2.extend(2, signed=False))
        VSEXT_VF2 = vd.write(vs2.extend(2, signed=True))

    class Memory:
        VLE8,  VSE8,  VLSE8,  VSSE8,  VLOXEI8,  VSOXEI8  = transfers(8)
        VLE16, VSE16, VLSE16, VSSE16, VLOXEI16, VSOXEI16 = transfers(16)
        VLE32, VSE32, VLSE32, VSSE32, VLOXEI32, VSOXEI32 = transfers(32)
        VLE64, VSE64, VLSE64, VSSE64, VLOXEI64, VSOXEI64 = transfers(64)


UNRESOLVED = (
    "Fault-only-first, unordered indexing and overlapping strided stores are outside this profile.",
    "Floating flags describe architectural results. Check the implementation's status path separately.",
    "This profile requires a zero restart index for arithmetic. Optional type encodings need a separate profile.",
)
