"""OP-V words. The first arithmetic operand is vs2, including for subtraction."""

from merlin.contracts.hardware.strips import StripControl
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import RV32I, InstructionForm, RegisterBankEncoding

OP_V, LOAD_FP, STORE_FP = 0x57, 0x07, 0x27
VECTOR_REGISTERS = 32

rd, rs1, rs2 = RV32I.rd, RV32I.rs1, RV32I.rs2
avl = rs1.slot("avl")
vtype10 = bits("vtype", 29, 20)
vtype11 = bits("vtype", 30, 20)

vr = RegisterBankEncoding("vector_register", count=VECTOR_REGISTERS)
vd = vr.write(11, 7, name="vd")
vs2 = vr.read(24, 20, name="vs2")
vs1 = vr.read(19, 15, name="vs1")
vs3 = vd.read_as("vs3")

f3, f6 = RV32I.funct3, bits("funct6", 31, 26)
nf, vm = bits("nf", 31, 29), bits("vm", 25)


class RvvEncoding:
    vtype = StripControl(
        width=bits("vsew", 5, 3), group=bits("vlmul", 2, 0),
        tails=bits("vta", 6), masked=bits("vma", 7), alternate=bits("altfmt", 8),
        minimum_bits=8, maximum_bits=64, mask_register=0, restart=False,
    )

    # Vector length and type. Only VSETIVLI takes the length as an immediate.
    IVLI = InstructionForm(OP_V, (rd, avl, vtype10), (f3, bits("kind", 31, 30)))
    VLI  = InstructionForm(OP_V, (rd, rs1, vtype11), (f3, bits("kind", 31)))
    VL   = InstructionForm(OP_V, (rd, rs1, rs2),     (f3, RV32I.funct7))
    immediate = IVLI.select(funct3=0b111, VSETIVLI=3)
    length    = VLI.select(funct3=0b111, VSETVLI=0)
    registers = VL.select(funct3=0b111, VSETVL=0x40)

    # OP-V. funct3 selects the operand class and funct6 selects the operation.
    VV = InstructionForm(OP_V, (vd, vs2, vs1, vm), (f3, f6))

    arithmetic = VV.select(
        funct3=0b000,
        VADD_VV   = 0x00,
        VSUB_VV   = 0x02,
        VMINU_VV  = 0x04,
        VMIN_VV   = 0x05,
        VMAXU_VV  = 0x06,
        VMAX_VV   = 0x07,

        VAND_VV   = 0x09,
        VOR_VV    = 0x0A,
        VXOR_VV   = 0x0B,
        VSLL_VV   = 0x25,
        VSRL_VV   = 0x28,
        VSRA_VV   = 0x29,

        VSADDU_VV = 0x20,
        VSADD_VV  = 0x21,
        VSSUBU_VV = 0x22,
        VSSUB_VV  = 0x23,
    )

    reductions = VV.select(
        funct3=0b010,
        VREDSUM_VS  = 0x00,
        VREDAND_VS  = 0x01,
        VREDOR_VS   = 0x02,
        VREDXOR_VS  = 0x03,
        VREDMINU_VS = 0x04,
        VREDMIN_VS  = 0x05,
        VREDMAXU_VS = 0x06,
        VREDMAX_VS  = 0x07,
    )

    floating = VV.select(
        funct3=0b001,
        VFADD_VV = 0x00,
        VFSUB_VV = 0x02,
        VFMUL_VV = 0x24,
    )

    multiply = VV.select(funct3=0b010, VMUL_VV=0x25)

    # Extension uses the vs1 position to select width and signedness.
    EXT = InstructionForm(OP_V, (vd, vs2, vm), (f3, f6, vs1.slot("source")))
    extend = EXT.select(
        funct3=0b010, funct6=0x12,
        VZEXT_VF8 = 2,
        VSEXT_VF8 = 3,
        VZEXT_VF4 = 4,
        VSEXT_VF4 = 5,
        VZEXT_VF2 = 6,
        VSEXT_VF2 = 7,
    )

    # Memory funct3 encodes element width. Values 1 through 4 are unused here.
    E8, E16, E32, E64 = 0, 5, 6, 7

    # Unit stride. Loads write vd and stores read the same field as vs3.
    mode = bits("mode", 28, 26)
    unit = (f3, mode, vs2.slot("operation"))
    LOAD  = InstructionForm(LOAD_FP,  (vd,  rs1, nf, vm), unit)
    STORE = InstructionForm(STORE_FP, (vs3, rs1, nf, vm), unit)
    loads  = LOAD.select(mode=0b000, operation=0, VLE8=E8, VLE16=E16, VLE32=E32, VLE64=E64)
    stores = STORE.select(mode=0b000, operation=0, VSE8=E8, VSE16=E16, VSE32=E32, VSE64=E64)

    # Strided records. rs2 supplies the byte displacement between adjacent records.
    STRIDED_LOAD  = InstructionForm(LOAD_FP,  (vd,  rs1, rs2, nf, vm), (f3, mode))
    STRIDED_STORE = InstructionForm(STORE_FP, (vs3, rs1, rs2, nf, vm), (f3, mode))
    strided_loads  = STRIDED_LOAD.select(mode=0b010, VLSE8=E8, VLSE16=E16, VLSE32=E32, VLSE64=E64)
    strided_stores = STRIDED_STORE.select(mode=0b010, VSSE8=E8, VSSE16=E16, VSSE32=E32, VSSE64=E64)

    # Ordered indexing. funct3 selects the width of the byte offsets in vs2.
    GATHER  = InstructionForm(LOAD_FP,  (vd,  rs1, vs2, nf, vm), (f3, mode))
    SCATTER = InstructionForm(STORE_FP, (vs3, rs1, vs2, nf, vm), (f3, mode))
    gather  = GATHER.select(mode=0b011, VLOXEI8=E8, VLOXEI16=E16, VLOXEI32=E32, VLOXEI64=E64)
    scatter = SCATTER.select(mode=0b011, VSOXEI8=E8, VSOXEI16=E16, VSOXEI32=E32, VSOXEI64=E64)
