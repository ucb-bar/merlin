"""The registers of nv_small as instructions, one for each register that software writes or reads.

Every instruction is one register access. Two rules hold for the names:

* ``CDMA_D_BANK`` writes the register ``D_BANK`` of the block ``CDMA``. ``CDMA_READ_S_STATUS`` reads one.
* ``D_`` registers exist twice, in two register groups, so that one layer can be configured while another one runs.
  ``S_POINTER`` selects the group that writes reach. ``S_`` registers exist once.


Registers of features that nv_small lacks stay in the ISA, and ``compiler_use`` says why a compiler must not write them.
"""

from dataclasses import dataclass

from merlin.contracts.isa.encoding import validate_modes

from .config import NvdlaConfig
from .isa_encoding import REQUEST_BITS, aligned, bits, flags, minus_one, request, word

PRECISION = "0 is INT8, 1 INT16 and 2 FP16. nv_small only has INT8"
MEMORY = "1 is the primary memory interface, the only one of nv_small."
NO_HIGH_ADDRESS = "Addresses of nv_small have 32 bits."
NO_COMPRESSION = "nv_small has no weight compression."
NO_BATCH = "nv_small computes one image at a time."
NO_FLOAT = "nv_small has no floating point."
NO_LUT = "The SDP of nv_small has no lookup table."
NO_EW = "The SDP of nv_small has no EW stage."
NO_USE = "The register has no function."
RAISES = "It raises interrupts without a finished layer, to test the software."


@dataclass(frozen=True)
class Instruction:
    name: str
    effect: str
    offset: int
    operands: tuple = ()
    write: bool = True
    csr_writes: tuple = ()
    lacks: str | None = None

    def record(self, priority):
        mask, match = request(self.offset, self.operands, write=self.write)
        row = {"id": self.name, "priority": priority, "encoding": "word", "width": REQUEST_BITS, "mask": mask,
               "match": match, "operands": [field.record() for field in self.operands], "operand_domains": [],
               "effect": self.effect}
        if self.csr_writes:
            row["csr_writes"] = list(self.csr_writes)
        if self.lacks:
            row["compiler_use"] = {"policy": "forbidden", "reason": self.lacks}
        return row


class RegisterBlock:
    """The registers of one hardware block, at ``base`` in the CSB byte address space.

    The CSR of a block has two copies: 0 is the register group of the next layer, 1 the other group."""

    def __init__(self, catalog, name, base, meaning):
        self.catalog, self.name, self.base, self.meaning = catalog, name, base, meaning

    @property
    def csr(self):
        return self.name.lower()

    def layer(self, register, offset, effect, *operands, reset=0, lacks=None):
        """A ``D_`` register: a setting of the next layer."""
        entry = self.catalog.state(self.csr, f"{self.meaning} Copy 0 configures the next layer. Copy 1 is the other register group.",
                                   operands, reset, count=2)
        self._write(register, offset, effect, operands, ({**entry, "index": 0},), lacks)

    def shared(self, csr, meaning, register, offset, effect, *operands, reset=0, lacks=None):
        """An ``S_`` register that holds a setting of every later layer."""
        self._write(register, offset, effect, operands, (self.catalog.state(csr, meaning, operands, reset),), lacks)

    def event(self, register, offset, effect, *operands, writes=(), lacks=None):
        """A write that does something and holds no setting."""
        self._write(register, offset, effect, operands, writes, lacks)

    def read(self, register, offset, effect, *awaited):
        """A read. ``awaited`` are the bits a program can wait for."""
        self.catalog.instructions.append(Instruction(f"{self.name}_READ_{register}", effect, self.base + offset, awaited, write=False))

    def counters(self, **registers):
        """Read-only counters of the last layer: {register: (offset, what it counts)}"""
        for register, (offset, counts) in registers.items():
            self.read(register, offset, f"Return {counts} of the register group that S_POINTER selects.")

    def _write(self, register, offset, effect, operands, csr_writes, lacks):
        self.catalog.instructions.append(Instruction(
            f"{self.name}_{register}", effect, self.base + offset, operands, csr_writes=csr_writes, lacks=lacks))

    def control(self, launch_offset):
        """What every block with two register groups has."""
        self.read("S_STATUS", 0x00, "Return the state of register group 0 in bits 1:0 and of group 1 in bits 17:16. 0 is idle, 1 "
                  "running, and 2 launched but waiting for the other group.")
        self.event("S_POINTER", 0x04, "Select the register group that later D_ writes to this block reach.",
                   bits("producer", 0, unit="register_group"))
        self.read("S_POINTER", 0x04, "Return the selected group in bit 0, and in bit 16 the group that runs or runs next.")
        self.event("D_OP_ENABLE", launch_offset, "Launch the selected register group with 1. Hardware clears the bit when the layer "
                   "is done, and goes on with the other group. The group ignores D_ writes until then.", bits("op_en", 0))
        self.read("D_OP_ENABLE", launch_offset, "Return 1 while the selected register group is launched and not done.")


class NvdlaISA:
    """Register accesses in address order. Every address is unique, so decode order does not matter."""

    def __init__(self, cfg):
        self.atom, self.instructions, self.csrs = cfg.atom_bytes, [], {}
        self.interrupts()
        self.memory_interface()
        self.convolution_dma()
        self.convolution_sequencer()
        self.multipliers()
        self.accumulator()
        self.sdp_rdma()
        self.sdp()
        self.pdp_rdma()
        self.pdp()
        self.cdp_rdma()
        self.cdp()

    def block(self, name, base, meaning=""):
        return RegisterBlock(self, name, base, meaning)

    def state(self, name, meaning, operands, reset, count=None):
        """Add the fields of a register to a CSR, and return the write that sets them."""
        csr = self.csrs.setdefault(name, {"meaning": meaning, "fields": {}, "reset": {}, **({"count": count} if count else {})})
        csr["fields"].update({field.name: field.width for field in operands})
        csr["reset"].update({field.name: field.value(reset) for field in operands})
        return {"csr": name, "fields": {field.name: field.name for field in operands}}

    def interrupts(self):
        glb = self.block("GLB", 0x1000)

        def layers(suffix):
            """Two bits for each block that finishes layers, one for each register group."""
            low = flags(9, *(f"{block}_done_{suffix}{group}" for block in ("sdp", "cdp", "pdp", "bdma", "rubik") for group in (0, 1)))
            return *low, *flags(21, *(f"{block}_done_{suffix}{group}" for block in ("cdma_dat", "cdma_wt", "cacc") for group in (0, 1)))

        glb.read("S_NVDLA_HW_VERSION", 0x00, "Return the hardware version.")
        glb.shared("interrupt_mask", "The finished layers that do not raise the interrupt line, for each block and register group.",
                   "S_INTR_MASK", 0x04, "Keep the interrupt line low for the events written as 1. S_INTR_STATUS still shows them.",
                   *layers("mask"))
        glb.event("S_INTR_SET", 0x08, "Raise the events written as 1.", *layers("set"), lacks=RAISES)
        glb.event("S_INTR_STATUS", 0x0C, "Clear the events written as 1.", *layers("status"))
        glb.read("S_INTR_STATUS", 0x0C, "Return the finished layers of each block and register group. The output of an SDP, PDP or CDP "
                 "layer is in memory when its bit is 1.", *layers("status"))

    def memory_interface(self):
        mcif = self.block("MCIF", 0x2000)
        meaning = "How the blocks share the primary memory interface."

        def clients(names):
            return tuple(bits(name, 8 * place + 7, 8 * place) for place, name in enumerate(names.split()))

        for register, offset, names in (
                ("CFG_RD_WEIGHT_0", 0x00, "rd_weight_bdma rd_weight_sdp rd_weight_pdp rd_weight_cdp"),
                ("CFG_RD_WEIGHT_1", 0x04, "rd_weight_sdp_b rd_weight_sdp_n rd_weight_sdp_e rd_weight_cdma_dat"),
                ("CFG_RD_WEIGHT_2", 0x08, "rd_weight_cdma_wt rd_weight_rbk rd_weight_rsv_1 rd_weight_rsv_0"),
                ("CFG_WR_WEIGHT_0", 0x0C, "wr_weight_bdma wr_weight_sdp wr_weight_pdp wr_weight_cdp"),
                ("CFG_WR_WEIGHT_1", 0x10, "wr_weight_rbk wr_weight_rsv_2 wr_weight_rsv_1 wr_weight_rsv_0")):
            mcif.shared("mcif", meaning, register, offset, "Share of each block among the requests, 1 to 255.", *clients(names),
                        reset=0x01010101)
        mcif.shared("mcif", meaning, "CFG_OUTSTANDING_CNT", 0x14, "Most requests that wait for the memory at a time.",
                    minus_one("rd_os_cnt", 7), minus_one("wr_os_cnt", 15, 8), reset=0xFFFF)
        mcif.read("STATUS", 0x18, "Return 1 in bit 8 when no request waits for the memory.", bits("idle", 8))

    def misc(self, block, reset, *more):
        block.layer("D_MISC_CFG", {"CDMA": 0x14}.get(block.name, 0x0C), "How the layer computes. conv_mode 0 is a direct "
                    f"convolution, and nv_small lacks 1, Winograd. Precision: {PRECISION}, and the reset value is INT16." + (
                        " A layer can use the features or the weights that the one before left in the CBUF (reuse), and leave its own "
                        "there (skip_rls)." if more else ""), bits("conv_mode", 0), *more, bits("proc_precision", 13, 12), reset=reset)

    @property
    def reuse(self):
        return (bits("in_precision", 9, 8), bits("data_reuse", 16), bits("weight_reuse", 20), bits("skip_data_rls", 24),
                bits("skip_weight_rls", 28))

    def bank_split(self, block, offset):
        block.layer("D_BANK", offset, "CBUF banks of 4 KiB for the features, and after them for the weights. CDMA and CSC take the "
                    "same split.", minus_one("data_bank", 4), minus_one("weight_bank", 20, 16))

    def convolution_dma(self):
        cdma = self.block("CDMA", 0x3000, "CDMA copies features and weights from memory into the convolution buffer (CBUF).")
        cdma.control(0x10)
        cdma.shared("cdma_arbiter", "How weights and compression masks share the memory port of CDMA.", "S_ARBITER", 0x08,
                    "Share of the weights and of the compression masks.", bits("arb_weight", 3, 0), bits("arb_wmb", 19, 16),
                    reset=0x3000F, lacks=NO_COMPRESSION)
        cdma.read("S_CBUF_FLUSH_STATUS", 0x0C, "Return 1 once the CBUF is cleared after reset. Wait for it before the first launch.",
                  bits("flush_done", 0))
        self.misc(cdma, 0x1100, *self.reuse)
        cdma.layer("D_DATAIN_FORMAT", 0x18, "What the input is. datain_format is 0 for a feature cube and 1 for an image of pixels. "
                   "pixel_format is the code of the pixels: 0 is one 8-bit channel, 12 A8B8G8R8, 13 A8R8G8B8, 14 B8G8R8A8, 15 R8G8B8A8, "
                   "16 to 19 the same with an unused X instead of A, 26 A8Y8U8V8, 27 V8U8Y8A8, 28 a plane of Y8 and one of U8V8, and 29 one "
                   "of Y8 and one of V8U8. pixel_mapping is 0 for lines of pixels. pixel_sign_override 1 reads them as signed.",
                   bits("datain_format", 0), bits("pixel_format", 13, 8), bits("pixel_mapping", 16), bits("pixel_sign_override", 20),
                   reset=0xC00)
        cdma.layer("D_DATAIN_SIZE_0", 0x1C, "Columns and lines of the input.", minus_one("datain_width", 12),
                   minus_one("datain_height", 28, 16))
        cdma.layer("D_DATAIN_SIZE_1", 0x20, "Channels of the input.", minus_one("datain_channel", 12))
        cdma.layer("D_DATAIN_SIZE_EXT_0", 0x24, "Input size after the channel extension of Winograd.",
                   minus_one("datain_width_ext", 12), minus_one("datain_height_ext", 28, 16), lacks="nv_small has no Winograd mode.")
        cdma.layer("D_PIXEL_OFFSET", 0x28, "Pixels before the first one in its atom.", bits("pixel_x_offset", 4, 0),
                   bits("pixel_y_offset", 18, 16))
        cdma.layer("D_DAIN_RAM_TYPE", 0x2C, f"Where the features are. {MEMORY}", bits("datain_ram_type", 0))
        cdma.layer("D_DAIN_ADDR_HIGH_0", 0x30, "Upper half of the address of the features.", word("datain_addr_high_0"),
                   lacks=NO_HIGH_ADDRESS)
        cdma.layer("D_DAIN_ADDR_LOW_0", 0x34, "Address of the features, or of the first plane of an image.",
                   aligned("datain_addr_low_0", self.atom))
        cdma.layer("D_DAIN_ADDR_HIGH_1", 0x38, "Upper half of the address of the second plane.", word("datain_addr_high_1"),
                   lacks=NO_HIGH_ADDRESS)
        cdma.layer("D_DAIN_ADDR_LOW_1", 0x3C, "Address of the second plane of an image.", aligned("datain_addr_low_1", self.atom))
        cdma.layer("D_LINE_STRIDE", 0x40, "Bytes from one line to the next.", aligned("line_stride", self.atom))
        cdma.layer("D_LINE_UV_STRIDE", 0x44, "Bytes from one line of the second plane to the next.",
                   aligned("uv_line_stride", self.atom))
        cdma.layer("D_SURF_STRIDE", 0x48, "Bytes from one surface of eight channels to the next.", aligned("surf_stride", self.atom))
        cdma.layer("D_DAIN_MAP", 0x4C, "line_packed is 1 exactly when the line stride is 8 * width, which the C model checks. "
                   "surf_packed has no effect.", bits("line_packed", 0), bits("surf_packed", 16))
        cdma.layer("D_RESERVED_X_CFG", 0x50, "CBUF atoms kept free for each line of an image.", bits("rsv_per_line", 9, 0),
                   bits("rsv_per_uv_line", 25, 16), lacks=NO_USE)
        cdma.layer("D_RESERVED_Y_CFG", 0x54, "Lines kept free for an image.", bits("rsv_height", 2, 0), bits("rsv_y_index", 20, 16),
                   lacks=NO_USE)
        cdma.layer("D_BATCH_NUMBER", 0x58, "Images in one layer.", minus_one("batches", 4), lacks=NO_BATCH)
        cdma.layer("D_BATCH_STRIDE", 0x5C, "Bytes from one image to the next.", aligned("batch_stride", self.atom), lacks=NO_BATCH)
        cdma.layer("D_ENTRY_PER_SLICE", 0x60, "CBUF entries of 8 bytes that one line takes: width * ceil(channels / 8).",
                   minus_one("entries", 13))
        cdma.layer("D_FETCH_GRAIN", 0x64, "Lines that one fetch brings. It is 1 if the lines are not packed.",
                   minus_one("grains", 11))
        cdma.layer("D_WEIGHT_FORMAT", 0x68, "Compressed weights with 1.", bits("weight_format", 0), lacks=NO_COMPRESSION)
        cdma.layer("D_WEIGHT_SIZE_0", 0x6C, "Bytes of one kernel.", minus_one("byte_per_kernel", 17))
        cdma.layer("D_WEIGHT_SIZE_1", 0x70, "Number of kernels, which is the number of output channels.",
                   minus_one("weight_kernel", 12))
        cdma.layer("D_WEIGHT_RAM_TYPE", 0x74, f"Where the weights are. {MEMORY}", bits("weight_ram_type", 0))
        cdma.layer("D_WEIGHT_ADDR_HIGH", 0x78, "Upper half of the address of the weights.", word("weight_addr_high"),
                   lacks=NO_HIGH_ADDRESS)
        cdma.layer("D_WEIGHT_ADDR_LOW", 0x7C, "Address of the weights.", aligned("weight_addr_low", self.atom))
        cdma.layer("D_WEIGHT_BYTES", 0x80, "Bytes of all kernels, rounded up to 8 and no further. A layer frees only the CBUF entries "
                   "it reads, so padding would shift the weights of the next layer.", aligned("weight_bytes", self.atom))
        for name, offset in (("WGS", 0x84), ("WMB", 0x8C)):
            field = f"{name.lower()}_addr"
            cdma.layer(f"D_{name}_ADDR_HIGH", offset, "Upper half of an address of compressed weights.", word(f"{field}_high"),
                       lacks=NO_COMPRESSION)
            cdma.layer(f"D_{name}_ADDR_LOW", offset + 4, "Address of the "
                       + ("group sizes" if name == "WGS" else "bit masks") + " of compressed weights.",
                       aligned(f"{field}_low", self.atom), lacks=NO_COMPRESSION)
        cdma.layer("D_WMB_BYTES", 0x94, "Bytes of the bit masks.", bits("wmb_bytes", 27, 0, unit="byte"), lacks=NO_COMPRESSION)
        cdma.layer("D_MEAN_FORMAT", 0x98, "Subtract the mean_ values from the channels of the input with 1, not cvt_offset.",
                   bits("mean_format", 0))
        cdma.layer("D_MEAN_GLOBAL_0", 0x9C, "Signed mean of the first and the second channel.",
                   bits("mean_ry", 15, 0, unit="int16"), bits("mean_gu", 31, 16, unit="int16"))
        cdma.layer("D_MEAN_GLOBAL_1", 0xA0, "Signed mean of the third and the fourth channel.",
                   bits("mean_bv", 15, 0, unit="int16"), bits("mean_ax", 31, 16, unit="int16"))
        cdma.layer("D_CVT_CFG", 0xA4, "Convert the input with 1: subtract the offset, multiply by cvt_scale, shift right by cvt_truncate "
                   "with rounding, and saturate.", bits("cvt_en", 0), bits("cvt_truncate", 9, 4, unit="bit"))
        cdma.layer("D_CVT_OFFSET", 0xA8, "Signed offset of the input conversion.", bits("cvt_offset", 15, 0, unit="int16"))
        cdma.layer("D_CVT_SCALE", 0xAC, "Signed factor of the input conversion.", bits("cvt_scale", 15, 0, unit="int16"))
        cdma.layer("D_CONV_STRIDE", 0xB0, "Columns and lines that a kernel moves.", minus_one("conv_x_stride", 2),
                   minus_one("conv_y_stride", 18, 16))
        cdma.layer("D_ZERO_PADDING", 0xB4, "Columns and lines added around the input.", bits("pad_left", 4, 0), bits("pad_right", 13, 8),
                   bits("pad_top", 20, 16), bits("pad_bottom", 29, 24))
        cdma.layer("D_ZERO_PADDING_VALUE", 0xB8, "Signed value of the added elements.", bits("pad_value", 15, 0, unit="int16"))
        self.bank_split(cdma, 0xBC)
        cdma.layer("D_NAN_FLUSH_TO_ZERO", 0xC0, "Read NaN as 0.", bits("nan_to_zero", 0), lacks=NO_FLOAT)
        cdma.counters(D_NAN_INPUT_DATA_NUM=(0xC4, "the NaN among the features"), D_NAN_INPUT_WEIGHT_NUM=(0xC8, "the NaN among the weights"),
                      D_INF_INPUT_DATA_NUM=(0xCC, "the infinite features"), D_INF_INPUT_WEIGHT_NUM=(0xD0, "the infinite weights"))
        cdma.layer("D_PERF_ENABLE", 0xD4, "Count the D_PERF_ events with 1.", bits("dma_en", 0))
        cdma.counters(D_PERF_DAT_READ_STALL=(0xD8, "the cycles in which a request for features waited"),
                      D_PERF_WT_READ_STALL=(0xDC, "the cycles in which a request for weights waited"),
                      D_PERF_DAT_READ_LATENCY=(0xE0, "the summed latency of the requests for features"),
                      D_PERF_WT_READ_LATENCY=(0xE4, "the summed latency of the requests for weights"))
        cdma.layer("D_CYA", 0xE8, "Spare bits.", word("cya"), lacks=NO_USE)

    def convolution_sequencer(self):
        csc = self.block("CSC", 0x4000, "CSC reads the CBUF and feeds the multipliers.")
        csc.control(0x08)
        self.misc(csc, 0x1100, *self.reuse)
        csc.layer("D_DATAIN_FORMAT", 0x10, "0 for a feature cube and 1 for an image of pixels, as in CDMA.", bits("datain_format", 0))
        csc.layer("D_DATAIN_SIZE_EXT_0", 0x14, "Columns and lines of the input.", minus_one("datain_width_ext", 12),
                  minus_one("datain_height_ext", 28, 16))
        csc.layer("D_DATAIN_SIZE_EXT_1", 0x18, "Channels of the input. For an image these are channels * kernel width.",
                  minus_one("datain_channel_ext", 12))
        csc.layer("D_BATCH_NUMBER", 0x1C, "Images in one layer.", minus_one("batches", 4), lacks=NO_BATCH)
        csc.layer("D_POST_Y_EXTENSION", 0x20, "Kernel lines computed together for an image: 1, 2 or 4 for the values 0, 1 and 2.",
                  bits("y_extension", 1, 0))
        csc.layer("D_ENTRY_PER_SLICE", 0x24, "CBUF entries that one line takes, as in CDMA.", minus_one("entries", 13))
        csc.layer("D_WEIGHT_FORMAT", 0x28, "Compressed weights with 1.", bits("weight_format", 0), lacks=NO_COMPRESSION)
        csc.layer("D_WEIGHT_SIZE_EXT_0", 0x2C, "Columns and lines of a kernel, without dilation.", minus_one("weight_width_ext", 4),
                  minus_one("weight_height_ext", 20, 16))
        csc.layer("D_WEIGHT_SIZE_EXT_1", 0x30, "Channels of a kernel, and the number of kernels.", minus_one("weight_channel_ext", 12),
                  minus_one("weight_kernel", 28, 16))
        csc.layer("D_WEIGHT_BYTES", 0x34, "Bytes of all kernels, as in CDMA.", aligned("weight_bytes", self.atom))
        csc.layer("D_WMB_BYTES", 0x38, "Bytes of the bit masks.", bits("wmb_bytes", 27, 0, unit="byte"), lacks=NO_COMPRESSION)
        csc.layer("D_DATAOUT_SIZE_0", 0x3C, "Columns and lines of the output.", minus_one("dataout_width", 12),
                  minus_one("dataout_height", 28, 16))
        csc.layer("D_DATAOUT_SIZE_1", 0x40, "Channels of the output.", minus_one("dataout_channel", 12))
        csc.layer("D_ATOMICS", 0x44, "Output columns * output lines.", minus_one("atomics", 20), reset=1)
        csc.layer("D_RELEASE", 0x48, "Input lines freed from the CBUF after the layer.", minus_one("rls_slices", 11), reset=1)
        csc.layer("D_CONV_STRIDE_EXT", 0x4C, "Columns and lines that a kernel moves.", minus_one("conv_x_stride_ext", 2),
                  minus_one("conv_y_stride_ext", 18, 16))
        csc.layer("D_DILATION_EXT", 0x50, "Input columns and lines from one kernel element to the next.",
                  minus_one("x_dilation_ext", 4), minus_one("y_dilation_ext", 20, 16))
        csc.layer("D_ZERO_PADDING", 0x54, "Columns and lines added before the input.", bits("pad_left", 4, 0), bits("pad_top", 20, 16))
        csc.layer("D_ZERO_PADDING_VALUE", 0x58, "Signed value of the added elements.", bits("pad_value", 15, 0, unit="int16"))
        self.bank_split(csc, 0x5C)
        csc.layer("D_PRA_CFG", 0x60, "Shift after the Winograd transform.", bits("pra_truncate", 1, 0),
                  lacks="nv_small has no Winograd mode.")
        csc.layer("D_CYA", 0x64, "Spare bits.", word("cya"), lacks=NO_USE)

    def multipliers(self):
        for name, base in (("CMAC_A", 0x5000), ("CMAC_B", 0x6000)):
            cmac = self.block(name, base, "One half of the 8x8 multiplier array. A layer uses both.")
            cmac.control(0x08)
            self.misc(cmac, 0x1000)

    def accumulator(self):
        cacc = self.block("CACC", 0x7000, "CACC sums the products of each output value and hands SDP 32 bits.")
        cacc.control(0x08)
        self.misc(cacc, 0x1000)
        cacc.layer("D_DATAOUT_SIZE_0", 0x10, "Columns and lines of the output.", minus_one("dataout_width", 12),
                   minus_one("dataout_height", 28, 16))
        cacc.layer("D_DATAOUT_SIZE_1", 0x14, "Channels of the output.", minus_one("dataout_channel", 12))
        cacc.layer("D_DATAOUT_ADDR", 0x18, "Address of the output.", word("dataout_addr"), lacks=NO_USE)
        cacc.layer("D_BATCH_NUMBER", 0x1C, "Images in one layer.", minus_one("batches", 4), lacks=NO_BATCH)
        cacc.layer("D_LINE_STRIDE", 0x20, "Bytes from one output line to the next.", bits("line_stride", 23, 0), lacks=NO_USE)
        cacc.layer("D_SURF_STRIDE", 0x24, "Bytes from one output surface to the next.", bits("surf_stride", 23, 0), lacks=NO_USE)
        cacc.layer("D_DATAOUT_MAP", 0x28, "Whether output lines and surfaces follow each other.", bits("line_packed", 0),
                   bits("surf_packed", 16), lacks=NO_USE)
        cacc.layer("D_CLIP_CFG", 0x2C, "Right shift of the 34-bit sum, with rounding, before it saturates to 32 bits.",
                   bits("clip_truncate", 4, 0, unit="bit"))
        cacc.counters(D_OUT_SATURATION=(0x30, "the saturated sums"))
        cacc.layer("D_CYA", 0x34, "Spare bits.", word("cya"), lacks=NO_USE)

    def cube(self, block, first, what):
        """Three registers with the size of a feature cube."""
        for place, (axis, name) in enumerate((("WIDTH", "Columns"), ("HEIGHT", "Lines"), ("CHANNEL", "Channels"))):
            block.layer(f"D_DATA_CUBE_{axis}", first + 4 * place, f"{name} of {what}.", minus_one(axis.lower(), 12))

    def surface(self, block, prefix, first, what, lacks=None):
        """Where a feature cube is in memory: its address and strides."""
        name = prefix.lower()
        block.layer(f"D_{prefix}_BASE_ADDR_LOW", first, f"Address of {what}.", aligned(f"{name}_base_addr_low", self.atom), lacks=lacks)
        block.layer(f"D_{prefix}_BASE_ADDR_HIGH", first + 4, f"Upper half of the address of {what}.", word(f"{name}_base_addr_high"),
                    lacks=lacks or NO_HIGH_ADDRESS)
        block.layer(f"D_{prefix}_LINE_STRIDE", first + 8, f"Bytes from one line of {what} to the next.",
                    aligned(f"{name}_line_stride", self.atom), lacks=lacks)
        block.layer(f"D_{prefix}_SURFACE_STRIDE", first + 12, f"Bytes from one surface of {what} to the next.",
                    aligned(f"{name}_surface_stride", self.atom), lacks=lacks)

    def sdp_rdma(self):
        rdma = self.block("SDP_RDMA", 0x8000, "SDP_RDMA reads the input and the operands of SDP from memory.")
        rdma.control(0x08)
        self.cube(rdma, 0x0C, "the output of SDP")
        self.surface(rdma, "SRC", 0x18, "the input")
        for stage, dma, first, lacks in (("BS", "BRDMA", 0x28, None), ("BN", "NRDMA", 0x40, None), ("EW", "ERDMA", 0x58, NO_EW)):
            name = dma.lower()
            rdma.layer(f"D_{dma}_CFG", first, f"The operands that the {stage} stage takes from memory. {name}_disable 1 reads none. data_use "
                       "is 0 for the factor of the multiplier, 1 for the operand of the ALU, and 2 for pairs of both, the ALU operand "
                       "first. data_size is 0 for int8 and 1 for int16. data_mode is 0 for one operand per channel and 1 for one per "
                       f"element. ram_type: {MEMORY}", bits(f"{name}_disable", 0), bits(f"{name}_data_use", 2, 1),
                       bits(f"{name}_data_size", 3), bits(f"{name}_data_mode", 4), bits(f"{name}_ram_type", 5), reset=1, lacks=lacks)
            self.surface(rdma, stage, first + 4, f"the operands of the {stage} stage", lacks)
            rdma.layer(f"D_{stage}_BATCH_STRIDE", first + 20, "Bytes from the operands of one image to the next.",
                       aligned(f"{stage.lower()}_batch_stride", self.atom), lacks=NO_BATCH)
        rdma.layer("D_FEATURE_MODE_CFG", 0x70, "flying_mode is 1 if SDP takes its input from CACC, and 0 if from memory. "
                   f"Precision: {PRECISION}, and the reset value is INT16. nv_small has no Winograd mode, and batch_number stays 0.",
                   bits("flying_mode", 0), bits("winograd", 1), bits("in_precision", 3, 2), bits("proc_precision", 5, 4),
                   bits("out_precision", 7, 6), minus_one("batch_number", 12, 8), reset=0x14)
        rdma.layer("D_SRC_DMA_CFG", 0x74, f"Where the input is. {MEMORY}", bits("src_ram_type", 0))
        rdma.counters(D_STATUS_NAN_INPUT_NUM=(0x78, "the NaN in the input"), D_STATUS_INF_INPUT_NUM=(0x7C, "the infinities in the input"))
        rdma.layer("D_PERF_ENABLE", 0x80, "Count the D_PERF_ events with 1.", bits("perf_dma_en", 0), bits("perf_nan_inf_count_en", 1))
        rdma.counters(**{f"D_PERF_{dma}_READ_STALL": (0x84 + 4 * place, f"the cycles in which {dma} waited")
                         for place, dma in enumerate(("MRDMA", "BRDMA", "NRDMA", "ERDMA"))})

    def lookup_table(self, block, starts, lacks=None):
        """The registers of a table with two parts, LE and LO. ``starts`` has the registers with the ranges they cover."""
        csr, name = f"{block.csr}_lut", block.name

        def table(register, offset, effect, *operands):
            block.shared(csr, f"The ranges of the lookup table of {name}, and what happens outside of them.", register, offset, effect,
                         *operands, lacks=lacks)

        block.shared(f"{csr}_access", f"The place in the lookup table of {name} that S_LUT_ACCESS_DATA reaches next.",
                     "S_LUT_ACCESS_CFG", 0x08, "Choose an entry. lut_table_id is 0 for LE with 65 entries and 1 for LO with 257. "
                     "lut_access_type is 0 to read and 1 to write.", bits("lut_addr", 9, 0), bits("lut_table_id", 16),
                     bits("lut_access_type", 17), lacks=lacks)
        block.event("S_LUT_ACCESS_DATA", 0x0C, "Write the chosen entry, a signed number, and choose the next one.",
                    bits("lut_data", 15, 0, unit="int16"), writes=({"csr": f"{csr}_access", "fields": {"lut_addr": None}},), lacks=lacks)
        block.read("S_LUT_ACCESS_DATA", 0x0C, "Return the chosen entry in bits 15:0 and choose the next one.")
        table("S_LUT_CFG", 0x10, "lut_le_function is 0 if the entries of LE lie at powers of two and 1 if they are evenly spaced. The "
              "priorities say which part gives the result for a number below both ranges (uflow), above both (oflow) or inside "
              "of both (hybrid): 0 is LE and 1 is LO.", bits("lut_le_function", 0), bits("lut_uflow_priority", 4),
              bits("lut_oflow_priority", 5), bits("lut_hybrid_priority", 6))
        table("S_LUT_INFO", 0x14, "Signed exponent of the first entry of LE, and of the distance between entries of LE and of LO.",
              bits("lut_le_index_offset", 7, 0, unit="int8"), bits("lut_le_index_select", 15, 8, unit="int8"),
              bits("lut_lo_index_select", 23, 16, unit="int8"))
        for register, offset, effect, high in starts:
            table(register, offset, effect, bits(register.removeprefix("S_").lower(), high, 0))
        slopes = {"LUT_LE_START": 0x28, "LUT_LE_START_LOW": 0x38}[starts[0][0].removeprefix("S_")]
        for place, part in enumerate(("le", "lo")):
            for kind, high, more in (("scale", 16, 0), ("shift", 5, 4)):
                table(f"S_LUT_{part.upper()}_SLOPE_{kind.upper()}", slopes + 8 * place + more,
                      f"Signed {kind} of the line that continues {part.upper()} below and above its range.",
                      *(bits(f"lut_{part}_slope_{side}_{kind}", high * (end + 1) - 1, high * end, unit=f"int{high}")
                        for end, side in enumerate(("uflow", "oflow"))))

    def stage(self, sdp, name, first):
        """One of the two stages BS and BN: add or compare, multiply, shift, and relu."""
        low = name.lower()
        sdp.layer(f"D_DP_{name}_CFG", first, f"The {name} stage computes ALU, multiplier, right shift and relu in this order. Each _bypass bit "
                  "leaves a part out, and the first one the whole stage. alu_algo is 0 for the maximum, 1 for the minimum and 2 for the "
                  "sum. With mul_prelu 1 only negative numbers are multiplied and shifted.",
                  bits(f"{low}_bypass", 0), bits(f"{low}_alu_bypass", 1), bits(f"{low}_alu_algo", 3, 2), bits(f"{low}_mul_bypass", 4),
                  bits(f"{low}_mul_prelu", 5), bits(f"{low}_relu_bypass", 6), reset={"BS": 0x73, "BN": 0x53}[name])
        sdp.layer(f"D_DP_{name}_ALU_CFG", first + 4, "The operand of the ALU comes from its register (0) or from memory (1), and is shifted "
                  "left first.", bits(f"{low}_alu_src", 0), bits(f"{low}_alu_shift_value", 13, 8, unit="bit"))
        sdp.layer(f"D_DP_{name}_ALU_SRC_VALUE", first + 8, "Signed operand of the ALU for every element.",
                  bits(f"{low}_alu_operand", 15, 0, unit="int16"))
        sdp.layer(f"D_DP_{name}_MUL_CFG", first + 12, "The factor comes from its register (0) or from memory (1). The product is shifted "
                  "right, halves are rounded away from zero, and the result saturates to 32 bits. The shift also applies when the "
                  "multiplier is left out.", bits(f"{low}_mul_src", 0), bits(f"{low}_mul_shift_value", 15, 8, unit="bit"))
        sdp.layer(f"D_DP_{name}_MUL_SRC_VALUE", first + 16, "Signed factor for every element.",
                  bits(f"{low}_mul_operand", 15, 0, unit="int16"))

    def sdp(self):
        sdp = self.block("SDP", 0x9000, "SDP computes on single elements, converts them to INT8 and writes them to memory.")
        sdp.control(0x38)
        self.lookup_table(sdp, [(f"S_LUT_{part}_{end}", 0x18 + 4 * place, f"Signed {end.lower()} of the range of {part}.", 31)
                                for place, (part, end) in enumerate((p, e) for p in ("LE", "LO") for e in ("START", "END"))], NO_LUT)
        self.cube(sdp, 0x3C, "the output")
        self.surface(sdp, "DST", 0x48, "the output")
        self.stage(sdp, "BS", 0x58)
        self.stage(sdp, "BN", 0x6C)
        self.element_wise(sdp)
        sdp.layer("D_FEATURE_MODE_CFG", 0xB0, "flying_mode is 1 if the input comes from CACC, and 0 if from memory. output_dst is 0 for "
                  "memory and 1 for PDP. nv_small has no Winograd mode and no NaN, and batch_number stays 0.", bits("flying_mode", 0),
                  bits("output_dst", 1), bits("winograd", 2), bits("nan_to_zero", 3), minus_one("batch_number", 12, 8))
        sdp.layer("D_DST_DMA_CFG", 0xB4, f"Where the output goes. {MEMORY}", bits("dst_ram_type", 0))
        sdp.layer("D_DST_BATCH_STRIDE", 0xB8, "Bytes from the output of one image to the next.",
                  aligned("dst_batch_stride", self.atom), lacks=NO_BATCH)
        sdp.layer("D_DATA_FORMAT", 0xBC, f"Precision: {PRECISION}.", bits("proc_precision", 1, 0), bits("out_precision", 3, 2))
        sdp.layer("D_CVT_OFFSET", 0xC0, "Signed offset that the output conversion subtracts first.", word("cvt_offset", unit="int32"))
        sdp.layer("D_CVT_SCALE", 0xC4, "Signed factor of the output conversion.", bits("cvt_scale", 15, 0, unit="int16"))
        sdp.layer("D_CVT_SHIFT", 0xC8, "Right shift of the output conversion after the factor. Halves are rounded away from zero, and the "
                  "result saturates to INT8.", bits("cvt_shift", 5, 0, unit="bit"))
        sdp.counters(D_STATUS=(0xCC, "in bit 0 whether the comparison of the EW stage found a difference"),
                     D_STATUS_NAN_INPUT_NUM=(0xD0, "the NaN in the input"), D_STATUS_INF_INPUT_NUM=(0xD4, "the infinities in the input"),
                     D_STATUS_NAN_OUTPUT_NUM=(0xD8, "the NaN in the output"))
        sdp.layer("D_PERF_ENABLE", 0xDC, "Count the D_PERF_ events with 1.", *flags(
            3, "perf_dma_en", "perf_lut_en", "perf_sat_en", "perf_nan_inf_count_en"))
        sdp.counters(D_PERF_WDMA_WRITE_STALL=(0xE0, "the cycles in which a write waited"),
                     D_PERF_LUT_UFLOW=(0xE4, "the numbers below the table"), D_PERF_LUT_OFLOW=(0xE8, "the numbers above the table"),
                     D_PERF_OUT_SATURATION=(0xEC, "the saturated results"), D_PERF_LUT_HYBRID=(0xF0, "the numbers in both tables or in none"),
                     D_PERF_LUT_LE_HIT=(0xF4, "the numbers in LE alone"), D_PERF_LUT_LO_HIT=(0xF8, "the numbers in LO alone"))

    def element_wise(self, sdp):
        """The third stage, which nv_small lacks."""
        sdp.layer("D_DP_EW_CFG", 0x80, "The EW stage computes ALU, multiplier and lookup table.", bits("ew_bypass", 0),
                  bits("ew_alu_bypass", 1), bits("ew_alu_algo", 3, 2), bits("ew_mul_bypass", 4), bits("ew_mul_prelu", 5),
                  bits("ew_lut_bypass", 6), reset=0x53, lacks=NO_EW)
        for part, first in (("ALU", 0x84), ("MUL", 0x98)):
            name = f"ew_{part.lower()}"
            sdp.layer(f"D_DP_EW_{part}_CFG", first, "Where the operand comes from, and whether it is converted.", bits(f"{name}_src", 0),
                      bits(f"{name}_cvt_bypass", 1), reset=2, lacks=NO_EW)
            sdp.layer(f"D_DP_EW_{part}_SRC_VALUE", first + 4, "Operand for every element.", word(f"{name}_operand"), lacks=NO_EW)
            sdp.layer(f"D_DP_EW_{part}_CVT_OFFSET_VALUE", first + 8, "Offset of the operand conversion.", word(f"{name}_cvt_offset"),
                      lacks=NO_EW)
            sdp.layer(f"D_DP_EW_{part}_CVT_SCALE_VALUE", first + 12, "Factor of the operand conversion.",
                      bits(f"{name}_cvt_scale", 15, 0), lacks=NO_EW)
            sdp.layer(f"D_DP_EW_{part}_CVT_TRUNCATE_VALUE", first + 16, "Shift of the operand conversion.",
                      bits(f"{name}_cvt_truncate", 5, 0), lacks=NO_EW)
        sdp.layer("D_DP_EW_TRUNCATE_VALUE", 0xAC, "Right shift after the multiplier.", bits("ew_truncate", 9, 0), lacks=NO_EW)

    def image(self, block, first, name, what):
        for place, (axis, label) in enumerate((("WIDTH", "Columns"), ("HEIGHT", "Lines"), ("CHANNEL", "Channels"))):
            block.layer(f"D_DATA_CUBE_{name}_{axis}", first + 4 * place, f"{label} of {what}.", minus_one(f"cube_{name}_{axis}".lower(), 12))

    def partial_width(self, block, offset, direction):
        block.layer(f"D_PARTIAL_WIDTH_{direction}", offset, "Columns of the first, the last and the other parts of a split image.", *(
            minus_one(f"partial_width_{direction}_{part}".lower(), 10 * place + 9, 10 * place)
            for place, part in enumerate(("first", "last", "mid"))))

    def pdp_rdma(self):
        rdma = self.block("PDP_RDMA", 0xA000, "PDP_RDMA reads the input of PDP from memory.")
        rdma.control(0x08)
        self.image(rdma, 0x0C, "IN", "the input")
        rdma.layer("D_FLYING_MODE", 0x18, "0 if PDP takes its input from SDP, and 1 if from memory.", bits("flying_mode", 0))
        self.surface(rdma, "SRC", 0x1C, "the input")
        rdma.layer("D_SRC_RAM_CFG", 0x2C, f"Where the input is. {MEMORY}", bits("src_ram_type", 0))
        rdma.layer("D_DATA_FORMAT", 0x30, f"{PRECISION}.", bits("input_data", 1, 0))
        rdma.layer("D_OPERATION_MODE_CFG", 0x34, "Parts that the image is split into along its columns.", minus_one("split_num", 7))
        rdma.layer("D_POOLING_KERNEL_CFG", 0x38, "Columns of a window, and columns that it moves.", minus_one("kernel_width", 3),
                   minus_one("kernel_stride_width", 7, 4))
        rdma.layer("D_POOLING_PADDING_CFG", 0x3C, "Columns added before the input.", bits("pad_width", 3, 0))
        self.partial_width(rdma, 0x40, "IN")
        rdma.layer("D_PERF_ENABLE", 0x44, "Count the D_PERF_ events with 1.", bits("dma_en", 0))
        rdma.counters(D_PERF_READ_STALL=(0x48, "the cycles in which a read waited"))
        rdma.layer("D_CYA", 0x4C, "Spare bits.", word("cya"), lacks=NO_USE)

    def pdp(self):
        pdp = self.block("PDP", 0xB000, "PDP pools the windows of an image and writes the result to memory.")
        pdp.control(0x08)
        self.image(pdp, 0x0C, "IN", "the input")
        self.image(pdp, 0x18, "OUT", "the output")
        pdp.layer("D_OPERATION_MODE_CFG", 0x24, "pooling_method is 0 for the average, 1 for the maximum and 2 for the minimum. flying_mode is 0 "
                  "if the input comes from SDP, and 1 if from memory. split_num is the number of parts along the columns.",
                  bits("pooling_method", 1, 0), bits("flying_mode", 4), minus_one("split_num", 15, 8))
        pdp.layer("D_NAN_FLUSH_TO_ZERO", 0x28, "Read NaN as 0.", bits("nan_to_zero", 0), lacks=NO_FLOAT)
        self.partial_width(pdp, 0x2C, "IN")
        self.partial_width(pdp, 0x30, "OUT")
        pdp.layer("D_POOLING_KERNEL_CFG", 0x34, "Columns and lines of a window, 1 to 8, and those that it moves.",
                  minus_one("kernel_width", 3), minus_one("kernel_height", 11, 8), minus_one("kernel_stride_width", 19, 16),
                  minus_one("kernel_stride_height", 23, 20))
        for axis, offset in (("WIDTH", 0x38), ("HEIGHT", 0x3C)):
            pdp.layer(f"D_RECIP_KERNEL_{axis}", offset, "The average multiplies by this, which is 65536 / the size of the window along the "
                      "axis.", bits(f"recip_kernel_{axis.lower()}", 16, 0))
        pdp.layer("D_POOLING_PADDING_CFG", 0x40, "Columns and lines added around the input. The maximum and the minimum ignore them.",
                  bits("pad_left", 2, 0), bits("pad_top", 6, 4), bits("pad_right", 10, 8), bits("pad_bottom", 14, 12))
        for times in range(1, 8):
            pdp.layer(f"D_POOLING_PADDING_VALUE_{times}_CFG", 0x40 + 4 * times, f"What {times} added elements contribute to an average: "
                      f"{times} times the value of one, signed.", bits(f"pad_value_{times}x", 18, 0, unit="int19"))
        self.surface(pdp, "SRC", 0x60, "the input")
        self.surface(pdp, "DST", 0x70, "the output")
        pdp.layer("D_DST_RAM_CFG", 0x80, f"Where the output goes. {MEMORY}", bits("dst_ram_type", 0))
        pdp.layer("D_DATA_FORMAT", 0x84, f"{PRECISION}.", bits("input_data", 1, 0))
        pdp.counters(D_INF_INPUT_NUM=(0x88, "the infinities in the input"), D_NAN_INPUT_NUM=(0x8C, "the NaN in the input"),
                     D_NAN_OUTPUT_NUM=(0x90, "the NaN in the output"))
        pdp.layer("D_PERF_ENABLE", 0x94, "Count the D_PERF_ events with 1.", bits("dma_en", 0))
        pdp.counters(D_PERF_WRITE_STALL=(0x98, "the cycles in which a write waited"))
        pdp.layer("D_CYA", 0x9C, "Spare bits.", word("cya"), lacks=NO_USE)

    def cdp_rdma(self):
        rdma = self.block("CDP_RDMA", 0xC000, "CDP_RDMA reads the input of CDP from memory.")
        rdma.control(0x08)
        self.cube(rdma, 0x0C, "the input")
        self.surface(rdma, "SRC", 0x18, "the input")
        rdma.layer("D_SRC_DMA_CFG", 0x28, f"Where the input is. {MEMORY}", bits("src_ram_type", 0))
        rdma.read("D_SRC_COMPRESSION_EN", 0x2C, "Return 0. The input is never compressed.")
        rdma.read("D_OPERATION_MODE", 0x30, "Return 0.")
        rdma.layer("D_DATA_FORMAT", 0x34, f"{PRECISION}.", bits("input_data", 1, 0))
        rdma.layer("D_PERF_ENABLE", 0x38, "Count the D_PERF_ events with 1.", bits("dma_en", 0))
        rdma.counters(D_PERF_READ_STALL=(0x3C, "the cycles in which a read waited"))
        rdma.layer("D_CYA", 0x40, "Spare bits.", word("cya"), lacks=NO_USE)

    def cdp(self):
        cdp = self.block("CDP", 0xD000, "CDP divides each element by a function of its neighbours along the channels (LRN).")
        cdp.control(0x48)
        self.lookup_table(cdp, [
            (f"S_LUT_{part}_{end}_{half}", 0x18 + 4 * place, f"{'Lower 32' if half == 'LOW' else 'Upper 6'} bits of the {end.lower()} of the range "
             f"of {part}.", 31 if half == "LOW" else 5)
            for place, (part, end, half) in enumerate((p, e, h) for p in ("LE", "LO") for e in ("START", "END") for h in ("LOW", "HIGH"))])
        cdp.layer("D_FUNC_BYPASS", 0x4C, "sqsum_bypass 1 looks the element itself up in the table and not the sum of squares of its "
                  "neighbours. mul_bypass 1 gives the entry of the table as the result, not multiplied by the element.",
                  bits("sqsum_bypass", 0), bits("mul_bypass", 1))
        self.surface(cdp, "DST", 0x50, "the output")
        cdp.layer("D_DST_DMA_CFG", 0x60, f"Where the output goes. {MEMORY}", bits("dst_ram_type", 0))
        cdp.read("D_DST_COMPRESSION_EN", 0x64, "Return 0. The output is never compressed.")
        cdp.layer("D_DATA_FORMAT", 0x68, f"{PRECISION}, and the reset value is INT16.", bits("input_data_type", 1, 0), reset=1)
        cdp.layer("D_NAN_FLUSH_TO_ZERO", 0x6C, "Read NaN as 0.", bits("nan_to_zero", 0), lacks=NO_FLOAT)
        cdp.layer("D_LRN_CFG", 0x70, "Channels in the sum of squares: 3, 5, 7 or 9 for the values 0 to 3.", bits("normalz_len", 1, 0))
        cdp.layer("D_DATIN_OFFSET", 0x74, "Signed offset subtracted from the input.", bits("datin_offset", 15, 0, unit="int16"))
        cdp.layer("D_DATIN_SCALE", 0x78, "Signed factor of the input.", bits("datin_scale", 15, 0, unit="int16"), reset=1)
        cdp.layer("D_DATIN_SHIFTER", 0x7C, "Right shift of the input after the factor.", bits("datin_shifter", 4, 0, unit="bit"))
        cdp.layer("D_DATOUT_OFFSET", 0x80, "Signed offset subtracted from the result.", word("datout_offset", unit="int32"))
        cdp.layer("D_DATOUT_SCALE", 0x84, "Signed factor of the result.", bits("datout_scale", 15, 0, unit="int16"), reset=1)
        cdp.layer("D_DATOUT_SHIFTER", 0x88, "Right shift of the result after the factor.", bits("datout_shifter", 5, 0, unit="bit"))
        cdp.counters(D_NAN_INPUT_NUM=(0x8C, "the NaN in the input"), D_INF_INPUT_NUM=(0x90, "the infinities in the input"),
                     D_NAN_OUTPUT_NUM=(0x94, "the NaN in the output"), D_OUT_SATURATION=(0x98, "the saturated results"))
        cdp.layer("D_PERF_ENABLE", 0x9C, "Count the D_PERF_ events with 1.", bits("dma_en", 0), bits("lut_en", 1))
        cdp.counters(D_PERF_WRITE_STALL=(0xA0, "the cycles in which a write waited"),
                     D_PERF_LUT_UFLOW=(0xA4, "the numbers below the table"), D_PERF_LUT_OFLOW=(0xA8, "the numbers above the table"),
                     D_PERF_LUT_HYBRID=(0xAC, "the numbers in both tables or in none"),
                     D_PERF_LUT_LE_HIT=(0xB0, "the numbers in LE alone"), D_PERF_LUT_LO_HIT=(0xB4, "the numbers in LO alone"))
        cdp.layer("D_CYA", 0xB8, "Spare bits.", word("cya"), lacks=NO_USE)

    def build(self):
        rows = [instruction.record(priority) for priority, instruction in enumerate(self.instructions)]
        validate_modes(rows)
        return rows


CATALOG = NvdlaISA(NvdlaConfig())
ISA, CSRS = CATALOG.build(), CATALOG.csrs
