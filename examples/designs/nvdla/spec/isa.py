"""The NVDLA registers one INT8 convolution layer needs, as instructions.

Each instruction is one register access. A layer is a group of configuration writes followed by
one launch write per block. Registers that keep their reset value are left out, and so is every
block the layer does not use.
"""

from dataclasses import dataclass

from merlin.contracts.isa.encoding import validate_modes

from .config import NvdlaConfig
from .isa_encoding import REQUEST_BITS, aligned, bits, minus_one, request


@dataclass(frozen=True)
class Instruction:
    name: str
    effect: str
    offset: int
    operands: tuple = ()
    write: bool = True
    data: int = 0  # value of the bits that are not operands

    def record(self, priority):
        mask, match = request(self.offset, self.operands, write=self.write, data=self.data)
        return {"id": self.name, "priority": priority, "encoding": "word", "width": REQUEST_BITS, "mask": mask,
                "match": match, "operands": [field.record() for field in self.operands], "operand_domains": [],
                "effect": self.effect}


class RegisterBlock:
    """The registers of one hardware block, at `base` in the CSB byte address space."""

    def __init__(self, name, base, catalog):
        self.name, self.base, self.catalog = name, base, catalog

    def write(self, register, offset, effect, *operands, data=0):
        self.catalog.append(Instruction(f"{self.name}_{register}", effect, self.base + offset, operands, data=data))

    def read(self, register, offset, effect):
        self.catalog.append(Instruction(f"{self.name}_READ_{register}", effect, self.base + offset, write=False))

    def layer_control(self, launch_offset):
        """Every block keeps two register groups, so one layer can be configured while another runs."""
        self.write("S_POINTER", 0x04, "Select the register group that later D_ writes to this block configure.",
                   bits("producer", 0, unit="register_group"))
        self.write("D_OP_ENABLE", launch_offset, "Launch the selected register group. Hardware clears it when the "
                   "layer is done and moves on to the other group.", data=1)


class NvdlaISA:
    """Register accesses in address order. Every address is unique, so decode order does not matter."""

    def __init__(self, cfg):
        self.cfg, self.instructions = cfg, []
        self.interrupts()
        self.convolution_dma()
        self.convolution_sequencer()
        self.multipliers()
        self.accumulator()
        self.output()

    def block(self, name, base):
        return RegisterBlock(name, base, self.instructions)

    def interrupts(self):
        glb = self.block("GLB", 0x1000)
        glb.write("S_INTR_MASK", 0x04, "Raise the interrupt line only when a layer's output is in memory. Reset also "
                  "enables the CDMA and CACC events.", data=0x3F0000)
        glb.write("S_INTR_STATUS", 0x0C, "Clear the finished layers written as 1.",
                  bits("sdp_done", 1, 0, unit="register_group_mask"))
        glb.read("S_INTR_STATUS", 0x0C, "Return the finished layers in sdp_done, laid out as in GLB_S_INTR_STATUS.")

    def convolution_dma(self):
        """CDMA copies features and weights from memory into the convolution buffer (CBUF)."""
        atom = self.cfg.atom_bytes
        cdma = self.block("CDMA", 0x3000)
        cdma.read("S_CBUF_FLUSH_STATUS", 0x0C, "Return 1 once the CBUF is cleared after reset. Wait for it before the "
                  "first launch.")
        cdma.layer_control(0x10)
        cdma.write("D_MISC_CFG", 0x14, "Select direct INT8 convolution. The reset value selects INT16.")
        cdma.write("D_DATAIN_SIZE_0", 0x1C, "Input size.", minus_one("width", 12), minus_one("height", 28, 16))
        cdma.write("D_DATAIN_SIZE_1", 0x20, "Input size.", minus_one("channels", 12))
        cdma.write("D_DAIN_RAM_TYPE", 0x2C, "Read features through the primary memory port.", data=1)
        cdma.write("D_DAIN_ADDR_LOW_0", 0x34, "Address of the features.", aligned("address", atom))
        cdma.write("D_LINE_STRIDE", 0x40, "Bytes between two lines of one surface.", aligned("stride", atom))
        cdma.write("D_SURF_STRIDE", 0x48, "Bytes between two surfaces of eight channels.", aligned("stride", atom))
        cdma.write("D_DAIN_MAP", 0x4C, "line_packed is 1 exactly when the line stride is 8 * width. The C model checks it.",
                   bits("line_packed", 0))
        cdma.write("D_ENTRY_PER_SLICE", 0x60, "CBUF entries per input line: width * ceil(channels / 8).",
                   minus_one("entries", 13))
        cdma.write("D_WEIGHT_SIZE_0", 0x6C, "Bytes of one kernel.", minus_one("kernel_bytes", 17))
        cdma.write("D_WEIGHT_SIZE_1", 0x70, "Number of kernels, which is the number of output channels.",
                   minus_one("kernels", 12))
        cdma.write("D_WEIGHT_RAM_TYPE", 0x74, "Read weights through the primary memory port.", data=1)
        cdma.write("D_WEIGHT_ADDR_LOW", 0x7C, "Address of the weights.", aligned("address", atom))
        cdma.write("D_WEIGHT_BYTES", 0x80, "Bytes of all kernels, rounded up to 8 and no further. The CBUF "
                   "frees only what the layer reads, so padding shifts the weights of the next layer.",
                   aligned("bytes", self.cfg.cbuf_entry_bytes))
        self.bank_split(cdma, 0xBC)

    def bank_split(self, block, offset):
        block.write("D_BANK", offset, "CBUF banks of 4 KiB for features, and after them for weights. CDMA and CSC "
                    "take the same split.", minus_one("data_banks", 4), minus_one("weight_banks", 20, 16))

    def convolution_sequencer(self):
        """CSC reads the CBUF and feeds the multipliers."""
        csc = self.block("CSC", 0x4000)
        csc.layer_control(0x08)
        csc.write("D_MISC_CFG", 0x0C, "Select direct INT8 convolution. The reset value selects INT16.")
        csc.write("D_DATAIN_SIZE_EXT_0", 0x14, "Input size.", minus_one("width", 12), minus_one("height", 28, 16))
        csc.write("D_DATAIN_SIZE_EXT_1", 0x18, "Input size.", minus_one("channels", 12))
        csc.write("D_ENTRY_PER_SLICE", 0x24, "CBUF entries per input line, as in CDMA.", minus_one("entries", 13))
        csc.write("D_WEIGHT_SIZE_EXT_0", 0x2C, "Kernel size.", minus_one("width", 4), minus_one("height", 20, 16))
        csc.write("D_WEIGHT_SIZE_EXT_1", 0x30, "Kernel depth and count.", minus_one("channels", 12),
                  minus_one("kernels", 28, 16))
        csc.write("D_DATAOUT_SIZE_0", 0x3C, "Output size.", minus_one("width", 12), minus_one("height", 28, 16))
        csc.write("D_DATAOUT_SIZE_1", 0x40, "Output size.", minus_one("channels", 12))
        csc.write("D_ATOMICS", 0x44, "Output width * output height.", minus_one("atoms", 20))
        csc.write("D_RELEASE", 0x48, "Input lines freed from the CBUF after the layer.", minus_one("lines", 11))
        self.bank_split(csc, 0x5C)

    def multipliers(self):
        """The 8x8 multiplier array is two halves with the same registers. A layer uses both."""
        for name, base in (("CMAC_A", 0x5000), ("CMAC_B", 0x6000)):
            cmac = self.block(name, base)
            cmac.layer_control(0x08)
            cmac.write("D_MISC_CFG", 0x0C, "Select direct INT8 convolution. The reset value selects INT16.")

    def accumulator(self):
        """CACC sums the products of one output value and hands 32 bits to SDP."""
        cacc = self.block("CACC", 0x7000)
        cacc.layer_control(0x08)
        cacc.write("D_MISC_CFG", 0x0C, "Select direct INT8 convolution. The reset value selects INT16.")
        cacc.write("D_DATAOUT_SIZE_0", 0x10, "Output size.", minus_one("width", 12), minus_one("height", 28, 16))
        cacc.write("D_DATAOUT_SIZE_1", 0x14, "Output size.", minus_one("channels", 12))

    def output(self):
        """SDP converts the sums to INT8 and writes them to memory. Its other stages reset to bypass."""
        atom = self.cfg.atom_bytes
        sdp = self.block("SDP", 0x9000)
        sdp.layer_control(0x38)
        sdp.write("D_DATA_CUBE_WIDTH", 0x3C, "Output size.", minus_one("width", 12))
        sdp.write("D_DATA_CUBE_HEIGHT", 0x40, "Output size.", minus_one("height", 12))
        sdp.write("D_DATA_CUBE_CHANNEL", 0x44, "Output size.", minus_one("channels", 12))
        sdp.write("D_DST_BASE_ADDR_LOW", 0x48, "Address of the output.", aligned("address", atom))
        sdp.write("D_DST_LINE_STRIDE", 0x50, "Bytes between two lines of one surface.", aligned("stride", atom))
        sdp.write("D_DST_SURFACE_STRIDE", 0x54, "Bytes between two surfaces of eight channels.", aligned("stride", atom))
        sdp.write("D_FEATURE_MODE_CFG", 0xB0, "Take the input from CACC and write the output to memory.", data=1)
        sdp.write("D_DST_DMA_CFG", 0xB4, "Write through the primary memory port.", data=1)
        sdp.write("D_CVT_OFFSET", 0xC0, "Signed offset subtracted from each sum.", bits("offset", 31, 0, unit="int32"))
        sdp.write("D_CVT_SCALE", 0xC4, "Signed factor applied after the offset. The reset value is 0.",
                  bits("scale", 15, 0, unit="int16"))
        sdp.write("D_CVT_SHIFT", 0xC8, "Rounding right shift applied after the scale.", bits("shift", 5, 0, unit="bit"))

    def build(self):
        rows = [instruction.record(priority) for priority, instruction in enumerate(self.instructions)]
        validate_modes(rows)
        return rows


ISA = NvdlaISA(NvdlaConfig()).build()
