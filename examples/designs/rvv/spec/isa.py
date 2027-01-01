"""RVV operations in decode order. Arithmetic reads vs2 first, then vs1."""

from merlin.contracts.isa.lane_ops import PortEffect
from merlin.contracts.isa.rv32 import InstructionCatalog, RegisterOperand
from merlin.contracts.isa.vector_memory import StripTransfer
from merlin.contracts.isa.vector_ops import FloatOp, Lane, set_length
from merlin.contracts.numerics.words import WordOp

from . import isa_encoding as fields
from .isa_encoding import RvvEncoding, avl, nf, rd, rs1, rs2, vm, vtype10, vtype11

vd, vs2, vs1 = Lane(fields.vd), Lane(fields.vs2), Lane(fields.vs1)


class RvvISA(InstructionCatalog):
    encoding = RvvEncoding

    def __init__(self) -> None:
        super().__init__()
        enc = self.encoding

        class Configuration:
            VSETIVLI = set_length(rd, avl, vtype10)
            VSETVLI  = set_length(rd, rs1, vtype11)
            VSETVL   = set_length(rd, rs1, rs2)

        self.equations(Configuration, enc.immediate, enc.length, enc.registers)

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

            # Low SEW bits of the integer product.
            VMUL_VV = vd.write(vs2 * vs1)

            # Widen vs2 by the ratio in the mnemonic.
            VZEXT_VF8 = vd.write(vs2.extend(8, signed=False))
            VSEXT_VF8 = vd.write(vs2.extend(8, signed=True))
            VZEXT_VF4 = vd.write(vs2.extend(4, signed=False))
            VSEXT_VF4 = vd.write(vs2.extend(4, signed=True))
            VZEXT_VF2 = vd.write(vs2.extend(2, signed=False))
            VSEXT_VF2 = vd.write(vs2.extend(2, signed=True))

        self.equations(
            Arithmetic, enc.arithmetic, enc.reductions, enc.floating, enc.multiply, enc.extend, bypass=vm,
        )

        class Memory:
            # rs1 points to the first record. Each field has its own register group.
            # Ordered gather and scatter encode the offset width. SEW sets the data width.
            VLE8,     VSE8     = records(8)
            VLSE8,    VSSE8    = records(8, stride=rs2)
            VLOXEI8,  VSOXEI8  = records(8, offsets=fields.vs2)

            VLE16,    VSE16    = records(16)
            VLSE16,   VSSE16   = records(16, stride=rs2)
            VLOXEI16, VSOXEI16 = records(16, offsets=fields.vs2)

            VLE32,    VSE32    = records(32)
            VLSE32,   VSSE32   = records(32, stride=rs2)
            VLOXEI32, VSOXEI32 = records(32, offsets=fields.vs2)

            VLE64,    VSE64    = records(64)
            VLSE64,   VSSE64   = records(64, stride=rs2)
            VLOXEI64, VSOXEI64 = records(64, offsets=fields.vs2)

        self.equations(Memory, enc.loads, enc.stores, enc.strided_loads, enc.strided_stores, enc.gather, enc.scatter)


def records(bits: int, *, stride: RegisterOperand | None = None,
            offsets: RegisterOperand | None = None) -> tuple[PortEffect, PortEffect]:
    transfer = StripTransfer(
        bits, segments_minus_one=nf.name, bypass=vm.name, max_registers=8,
        alignment=bits // 8, restart=True, byteorder="little",
        byte_stride=stride.name if stride else None, ordered_index=offsets.name if offsets else None,
    )
    address = tuple(port for port in (rs1, stride, offsets) if port is not None)
    load = PortEffect(transfer, (fields.vd, *address, nf, vm))
    store = PortEffect(transfer, (fields.vs3, *address, nf, vm))
    return load, store


CATALOG = RvvISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "Fault-only-first, unordered indexing and overlapping strided stores are outside this profile.",
    "Floating flags describe architectural results. Check the implementation's status path separately.",
    "This profile requires a zero restart index for arithmetic. Optional type encodings need a separate profile.",
)
