"""OP-V words. The first arithmetic operand is vs2, including for subtraction."""

from merlin.contracts.hardware.strips import StripControl
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import (
    RV32I,
    Commands,
    InstructionForm,
    RegisterBankEncoding,
    RegisterOperand,
)

vr = RegisterBankEncoding("vector_register", count=32)
vd = vr.write(11, 7, name="vd")
vs2 = vr.read(24, 20, name="vs2")
vs1 = vr.read(19, 15, name="vs1")
f3, f6 = RV32I.funct3, bits("funct6", 31, 26)


nf, vm = bits("nf", 31, 29), bits("vm", 25)


def unit_stride(opcode: int, port: RegisterOperand) -> InstructionForm:
    # Only unit-stride, normal (non-fault-only-first), single-width accesses.
    return InstructionForm(
        opcode, (port, RV32I.rs1, nf, vm), (f3, bits("mode", 28, 26), bits("operation", 24, 20)),
        (("mode", 0), ("operation", 0)),
    )


def indexed(opcode: int, port: RegisterOperand) -> InstructionForm:
    return InstructionForm(
        opcode, (port, RV32I.rs1, vs2, nf, vm), (f3, bits("mode", 28, 26)), (("mode", 3),),
    )


class RvvEncoding:
    vtype = StripControl(
        width=bits("vsew", 5, 3), group=bits("vlmul", 2, 0),
        tails=bits("vta", 6), masked=bits("vma", 7),
        minimum_bits=8, maximum_bits=64, mask_register=0, restart=False,
    )
    immediate = Commands.by(InstructionForm(
        0x57, (RV32I.rd, bits("avl", 19, 15), bits("vtype", 29, 20)),
        (f3, bits("kind", 31, 30)), (("funct3", 7),),
    ), "kind", VSETIVLI=3)
    length = Commands.by(InstructionForm(
        0x57, (RV32I.rd, RV32I.rs1, bits("vtype", 30, 20)),
        (f3, bits("kind", 31)), (("funct3", 7),),
    ), "kind", VSETVLI=0)
    registers = Commands.by(InstructionForm(
        0x57, (RV32I.rd, RV32I.rs1, RV32I.rs2), (f3, RV32I.funct7), (("funct3", 7),),
    ), "funct7", VSETVL=0x40)

    arithmetic = Commands.by(
        InstructionForm(0x57, (vd, vs2, vs1, vm), (f3, f6), (("funct3", 0),)), "funct6",
        VADD_VV=0x00, VSUB_VV=0x02, VMINU_VV=0x04, VMIN_VV=0x05, VMAXU_VV=0x06, VMAX_VV=0x07,
        VAND_VV=0x09, VOR_VV=0x0A, VXOR_VV=0x0B, VSLL_VV=0x25, VSRL_VV=0x28, VSRA_VV=0x29,
        VSADDU_VV=0x20, VSADD_VV=0x21, VSSUBU_VV=0x22, VSSUB_VV=0x23,
    )
    reductions = Commands.by(
        InstructionForm(0x57, (vd, vs2, vs1, vm), (f3, f6), (("funct3", 2),)), "funct6",
        VREDSUM_VS=0, VREDAND_VS=1, VREDOR_VS=2, VREDXOR_VS=3,
        VREDMINU_VS=4, VREDMIN_VS=5, VREDMAXU_VS=6, VREDMAX_VS=7,
    )
    floating = Commands.by(
        InstructionForm(0x57, (vd, vs2, vs1, vm), (f3, f6), (("funct3", 1),)), "funct6",
        VFADD_VV=0, VFSUB_VV=2, VFMUL_VV=0x24,
    )
    multiply = Commands.by(
        InstructionForm(0x57, (vd, vs2, vs1, vm), (f3, f6), (("funct3", 2),)), "funct6", VMUL_VV=0x25,
    )
    extend = Commands.by(
        InstructionForm(0x57, (vd, vs2, vm), (f3, f6, bits("source", 19, 15)), (("funct3", 2), ("funct6", 0x12))),
        "source", VZEXT_VF8=2, VSEXT_VF8=3, VZEXT_VF4=4, VSEXT_VF4=5, VZEXT_VF2=6, VSEXT_VF2=7,
    )

    loads = Commands.by(unit_stride(0x07, vd), "funct3", VLE8=0, VLE16=5, VLE32=6, VLE64=7)
    stores = Commands.by(unit_stride(0x27, vd.read_as("vs3")), "funct3", VSE8=0, VSE16=5, VSE32=6, VSE64=7)
    gather = Commands.by(indexed(0x07, vd), "funct3", VLOXEI8=0, VLOXEI16=5, VLOXEI32=6, VLOXEI64=7)
    scatter = Commands.by(indexed(0x27, vd.read_as("vs3")), "funct3", VSOXEI8=0, VSOXEI16=5, VSOXEI32=6, VSOXEI64=7)
