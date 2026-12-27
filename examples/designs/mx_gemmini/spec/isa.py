"""MX-Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from merlin.contracts.isa.operands import Operand, Result, Tile, assume, last, undescribed
from merlin.contracts.isa.policy import allow
from merlin.contracts.isa.rocc import InstructionCatalog

from .config import MxGemminiConfig
from .isa_encoding import VPU_OPS, MxGemminiEncoding

ONE = 0x3F800000  # binary32

# Whether a compiler for this design may emit the hardware loops.
HARDWARE_LOOP = allow(
    "MX-Gemmini issues a projection as one native weight-stationary loop: the loop unrollers "
    "sequence the scale and codebook bindings with the moves and computes, and the projection "
    "mapping in sw.py is written with LOOP_WS and its configuration commands. A compiler for this "
    "design may emit the loop instructions and their configuration commands."
)


class Host(Operand):
    """Rows in host memory. The last CONFIG of the stream says how far apart they are."""

    def tile(self, **reads):
        return Tile("host", self.address, stride=self.setting.byte_stride, **reads)

    def read(self):
        return self.tile(null_is_zero=True)


class Local(Operand):
    """Rows of the scratchpad, named by a local address."""

    def tile(self, **layout):
        assume(not self.is_accumulator)
        return Tile("scratchpad", self.row, self.rows, self.columns, **layout)

    def write(self, value):
        self.tile(block_stride=self.setting.block_stride)[:] = value


class MxGemminiISA(InstructionCatalog):
    """Gemmini command families and MX extensions in the native catalog order."""

    hardware_control = HARDWARE_LOOP

    def __init__(self, cfg):
        op = MxGemminiEncoding.for_config(cfg)
        super().__init__(encoding=op)
        self.command = self.family(op.rocc)
        self.loop = self.family(op.rocc, hw_ctrl=True)

        self.config_and_tiles(op, cfg.dim)
        self.command(op.FLUSH, "Flush translation state.")
        self.matrix_loop(op)
        self.convolution_loop(op)
        self.command(op.CLKGATE_EN, "Select clock gating.", availability="disabled",
                     requirement="The selected RTL has no clock gate (clock_gate is false): the command changes "
                                 "nothing.")
        self.scratchpad_commands(op)

        # Keep the upstream first-match order across the MX extensions.
        self.scale_memory(op)
        self.mixed_precision_loop(op)
        self.control(op)
        self.vector_commands(op)

    def config_and_tiles(self, op, dim):
        command = self.command
        config = MxGemminiEncoding.Config
        configure = command(op.CONFIG)
        configure.fields("execute", "Configure the mesh dataflow, operand formats and strides.", config.execute,
                         requirement="Weight-stationary only. a_stride must be 1: the execute controller uses 1 whatever is "
                             "sent, and the reservation station sizes hazards with the value sent. relu6_shift and "
                             "scale have no effect. The activation and weight formats must select a pair this mesh "
                             "builds: FP4 with FP4, FP6 through the codebook with FP6 through the codebook, or two "
                             "one-byte operands (E4M3 or direct FP6). The alternate sub-formats are not built.")

        @configure(config.load, bank="stream",
                   requirement="scale has no effect: this configuration has no load scaler. Streams 0, 1 and 2 belong "
                             "to MVIN, MVIN2 and MVIN3.")
        def load(shrunk, pixel_repeats):
            "Configure one load stream."
            assume(not shrunk and pixel_repeats <= 1)

        @configure(config.store,
                   requirement="No max-pool is built. A non-zero pool_size selects the 1-D store mode. activation and "
                             "scale are not applied on the MX store path; an all-ones scale keeps the previous "
                             "value.")
        def store(pool_stride, pool_size):
            "Configure output layout, pooling and scale."
            assume(not pool_stride and not pool_size)

        configure.fields("norm", "Configure normalization statistics.", config.normalization, availability="disabled",
                         requirement="The selected RTL has no normalizer (has_normalizations is false): the store "
                                     "controller runs this payload as a host store.")

        def move_in(instruction, stream):
            @command(instruction, name=instruction.name.lower())
            def load(host: Host[stream], destination: Local[stream]):
                "Transfer a tile using the configured load or store stream."
                destination[:] = host if stream.scale == ONE else undescribed(host)

        move_in(op.MVIN2, last.load[1])
        move_in(op.MVIN, last.load[0])

        @command(op.MVOUT)
        def mvout(host: Host[last.store], source: Local):
            "Transfer a tile using the configured load or store stream."
            assume(source.columns <= dim)  # how a wider store continues has not been compared with the RTL
            host[:] = source

        move_in(op.MVIN3, last.load[2])
        scratchpad_operands = ("Operands are scratchpad rows or the no-op address: this configuration cannot read "
                               "mesh operands from the accumulator.")
        command(op.COMPUTE_PRELOADED, "Compute with newly preloaded operands.",
                requirement=scratchpad_operands)
        command(op.COMPUTE_ACCUMULATE, "Compute with the resident operands.",
                requirement=scratchpad_operands)
        command(op.PRELOAD, "Preload mesh operands and select output.",
                requirement="The preloaded operand is a scratchpad row or the no-op address. The destination is an "
                            "accumulator row or the no-op address: the mesh never writes the scratchpad.")

    def matrix_loop(self, op):
        command = self.loop
        command(op.LOOP_WS, "Launch the configured weight-stationary loop.")
        command.setting(op.LOOP_WS_CONFIG_BOUNDS, "Set loop padding and tile counts.",
                        requirement="With scales bound by LOOP_WS_CONFIG_SCALES, i, j and k must be below 512.")
        command.setting(op.LOOP_WS_CONFIG_ADDRS_AB, "Set operand base addresses.")
        command.setting(op.LOOP_WS_CONFIG_ADDRS_DC, "Set bias and result addresses.")
        command.setting(op.LOOP_WS_CONFIG_STRIDES_AB, "Set operand row pitches.")
        command.setting(op.LOOP_WS_CONFIG_STRIDES_DC, "Set bias and result row pitches.")

    def convolution_loop(self, op):
        command = self.loop
        command(op.LOOP_CONV_WS, "Launch the configured convolution.")
        command(op.LOOP_CONV_WS_CONFIG_1, "Set input and output geometry.")
        command(op.LOOP_CONV_WS_CONFIG_2, "Set pooling, kernel and output tile extents.")
        command(op.LOOP_CONV_WS_CONFIG_3, "Set kernel tile extents and padding.")
        command(op.LOOP_CONV_WS_CONFIG_4, "Set output bounds, kernel dilation and strides.")
        command(op.LOOP_CONV_WS_CONFIG_5, "Set weights and output addresses.")
        command(op.LOOP_CONV_WS_CONFIG_6, "Set bias and input addresses.")

    def scratchpad_commands(self, op):
        command = self.command
        command(op.STORE_SPAD, "Store to scratchpad.",
                requirement="The destination is a scratchpad row. Bit 63 of rs1 (the top bit of stride) marks the "
                            "step as absolute; without it the step is multiplied by j of CONFIG_SCALE_MEM and a "
                            "factor of the operand and output formats.")
        self.loop.setting(op.LOOP_WS_CONFIG_SPAD_AB, "Set local A start and exclusive B end.")

        self.loop(op.LOOP_WS_CONFIG_SPAD_C, "Consume the selector without updating the loop configuration.",
                  availability="reserved",
                  requirement="The selected loop controller has no payload for this selector.")

    def scale_memory(self, op):
        command = self.command
        command(op.CONFIG_SCALE_MEM, "Select scale windows, tile bounds and LUT granularity.",
                requirement="Bits 19 to 24 of rs2 are set by LOOP_WS in the config it issues. A host command that "
                            "sets them selects the loop's layouts; leave them 0 in a flat program. managed makes the "
                            "command wait for gated MX_LOAD_SCALES of its two halves, which must be directly next "
                            "to it.")
        command(op.MX_LOAD_SCALES,
                "Load rows of scale bytes into the weight window (select 1) or the activation window (select 0), at "
                "byte offset destination; bit 12 of the offset is the half.",
                requirement="dram, pitch, row_bytes and destination are multiples of 8 bytes. rows 0 means one row.")
        command(op.MX_READ_SMEM, "Drain BF16 values to host memory.",
                availability="disabled",
                requirement="The pinned RTL neither names nor decodes funct 28.")
        command(op.MX_LOAD_LUT,
                "Load little-endian packed 16-entry codebooks into table bank (0 weight, 1 activation in, 2 "
                "activation out); with half_mode, into half half. Turns the codebook flag on unless gated is set "
                "(see MX_LUT_DISABLE).",
                requirement="At most 64 codebooks in a full load and 32 in a half load; entries are 6 bits. gated, "
                            "which LOOP_WS sets in the loads it issues, needs half_mode and bank 0 or 1.")
        command(op.MX_LUT_DISABLE,
                "Turn the codebook flag off. While it is on (after an MX_LOAD_LUT without gated), a store with "
                "output format 0 and a plain SPAD_REQUANT write 4-bit codebook indices; this configuration has no "
                "E4M3 finder, so issue this command between such a load and E4M3 output.")

    def mixed_precision_loop(self, op):
        command = self.loop
        command.setting(op.LOOP_WS_CONFIG_SCALES, "Bind scale planes to the loop.",
                        requirement="Addresses are multiples of 8 bytes. 0 means the loop does not manage scales.")
        command.setting(op.LOOP_WS_CONFIG_SCALE_STRIDES, "Bind scale byte pitches.",
                        requirement="Pitches are multiples of 8 bytes.")
        command.setting(op.LOOP_WS_CONFIG_LUTS, "Bind activation and weight codebooks.",
                        requirement="Needs loop-managed scales bound by LOOP_WS_CONFIG_SCALES.")

        command(op.LOOP_WS_CONFIG_KMIX, "Select alternate B and direct FP6 subformat.",
                requirement="Mixed-K execution needs DIM >= 16, supported operand formats and at most 16 "
                            "low-precision K blocks.")
        command.setting(op.LOOP_WS_CONFIG_KMASK, "Select low precision per 32-element K block.")

        self.command(op.MX_SCALE_FMT, "Select scale codecs and signed exponent-base byte patterns.",
                     availability="disabled",
                     requirement="The selected RTL is built without mx_flex_scales: the command is accepted and ignored, "
                                 "and scales are E8M0.")
        command(op.LOOP_WS_CONFIG_KMIX_A, "Select alternate A using the primary row stride.",
                requirement="Mixed-K execution needs DIM >= 16, loop-managed activation scales, no A transpose "
                            "and no row padding.")

    def control(self, op):
        command = self.command
        command(op.QUEUE_FREE, "Return free raw command queue entries in rd.")
        command(op.COUNTER_OP, "Read the selected live or snapshotted counter in rd and apply requested updates.")

    def vector_commands(self, codes):
        command = self.command

        @command(codes.VPU_EXEC)
        def vpu_exec(src1, dst, rows, op, broadcast, immediate):
            """Operate on BF16 scratchpad rows. Immediate is a BF16 scalar for operations 3 and 4.
            For operation 13 its low 14 bits name the row for sums. Row length zero means 1,024.
            """
            assume(not broadcast)

            def vector(row):
                return Tile("scratchpad", row, rows=rows, format="bf16")

            if op == VPU_OPS.index("adds"):
                vector(dst)[:] = Result("adds", vector(src1), immediate)
            else:
                assume(op == VPU_OPS.index("muls"))
                vector(dst)[:] = Result("muls", vector(src1), immediate)

        command(codes.SPAD_REQUANT, "Convert BF16 rows to packed operands and block scales.",
                requirement="M*N/32 must be a multiple of 32 and at most 2048. With lut set, this configuration has "
                            "a finder only for fp6 1 and alt 0. The command reads the live codebook flag (see "
                            "MX_LUT_DISABLE).")


mx_gemmini = MxGemminiISA(MxGemminiConfig())
ISA = mx_gemmini.build()
