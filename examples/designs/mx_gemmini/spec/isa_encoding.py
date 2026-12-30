"""MX-Gemmini instruction layouts grouped by the commands that use them."""

from merlin.contracts.isa.fields import Flags
from merlin.contracts.isa.rocc import (
    Command,
    ConfiguredEncoding,
    OperandField,
    SourceRegisters,
    bits,
    flags,
    halfwords,
    limit,
    packed,
    prefixed,
    whole,
    word,
    words,
)

from .config import (
    ADDRESS_BITS,
    ROCC_OPCODE,
    SCALE_BLOCK,
    SCALE_WORD_BYTES,
    XLEN,
    MxGemminiConfig,
)

SKIP = Flags(bits("skip_stages", 7, 3), ("A", "B", "D", "ex", "store"))

VPU_OPS = (
    "add",
    "sub",
    "mul",
    "adds",
    "muls",
    "exp",
    "rcp",
    "rsqrt",
    "rmax",
    "rsum",
    "ramax",
    "max",
    "expsub",
    "expsum",
)
VPU_SELECTOR_BITS = (len(VPU_OPS) - 1).bit_length()

VECTOR_ROWS_BITS = 16
VECTOR_ROW_LENGTH_BITS = 10
BF16_BITS = 16

# CONFIG.execute operand and result format field.
MX_FP8, MX_FP6, MX_FP4, FULL_PRECISION = range(4)
FORMAT_SELECTOR_BITS = FULL_PRECISION.bit_length()

# Activation selectors: the selected build has no nonlinear activations, so each must be 0.
NO_ACTIVATION = 0
LUT_GROUP_BITS = 5

config_type = bits("config_type", 1, 0)
loop_bounds = halfwords("i", "j", "k")
loop_halves = (bits("b_half", 17, 16), bits("a_half", 19, 18))


class MxGemminiEncoding(ConfiguredEncoding):
    """Bind each function code to its operand layout for the selected geometry."""

    @classmethod
    def for_config(cls, cfg: MxGemminiConfig, opcode: int = ROCC_OPCODE) -> "MxGemminiEncoding":
        return cls(cfg, opcode)

    def __init__(self, cfg: MxGemminiConfig, opcode: int = ROCC_OPCODE) -> None:
        if cfg.row_bits not in (14, 15) or opcode not in (0x7B, 0x5B):
            raise ValueError("unsupported MX row-address width or RoCC opcode")
        tiles = self.Tiles(cfg.row_bits)
        matrix = self.MatrixLoop(cfg.scratchpad.rows)
        conv = self.ConvolutionLoop
        scales = self.ScaleMemory(cfg.codebook_tables)
        mixed = self.MixedPrecisionLoop
        vector = self.Vector(cfg)

        def scale_pair(funct: int, left: str, right: str) -> Command:
            return Command(funct, rs1=limit(whole(left), left, step=SCALE_WORD_BYTES),
                           rs2=limit(whole(right), right, step=SCALE_WORD_BYTES))

        self.rocc = word(opcode, xlen=XLEN)
        self.CONFIG = Command(0, rtl="CONFIG_CMD")
        self.MVIN2 = Command(1, tiles.move_in, rtl="LOAD2_CMD")
        self.MVIN = Command(2, tiles.move_in, rtl="LOAD_CMD")
        self.MVOUT = Command(3, tiles.move_out, rtl="STORE_CMD")
        self.COMPUTE_PRELOADED = Command(4, tiles.compute, rtl="COMPUTE_AND_FLIP_CMD")
        self.COMPUTE_ACCUMULATE = Command(5, tiles.compute, rtl="COMPUTE_AND_STAY_CMD")
        self.PRELOAD = Command(6, tiles.preload, rtl="PRELOAD_CMD")
        self.FLUSH = Command(7, self.Control.flush, rtl="FLUSH_CMD")

        self.LOOP_WS = Command(8, matrix.launch)
        self.LOOP_WS_CONFIG_BOUNDS = Command(9, matrix.bounds)
        self.LOOP_WS_CONFIG_ADDRS_AB = Command.pair(10, "a", "b")
        self.LOOP_WS_CONFIG_ADDRS_DC = Command.pair(11, "d", "c")
        self.LOOP_WS_CONFIG_STRIDES_AB = Command.pair(12, "a_stride", "b_stride")
        self.LOOP_WS_CONFIG_STRIDES_DC = Command.pair(13, "d_stride", "c_stride")
        self.MVIN3 = Command(14, tiles.move_in, rtl="LOAD3_CMD")

        self.LOOP_CONV_WS = Command(15, conv.launch)
        self.LOOP_CONV_WS_CONFIG_1 = Command(16, conv.tensor_shape)
        self.LOOP_CONV_WS_CONFIG_2 = Command(17, conv.pool_bounds)
        self.LOOP_CONV_WS_CONFIG_3 = Command(18, conv.kernel_bounds)
        self.LOOP_CONV_WS_CONFIG_4 = Command(19, conv.tensor_strides)
        self.LOOP_CONV_WS_CONFIG_5 = Command.pair(20, "weights", "output")
        self.LOOP_CONV_WS_CONFIG_6 = Command.pair(21, "bias", "input")

        self.CLKGATE_EN = Command(22, self.Control.clock_gate)
        self.STORE_SPAD = Command(23, tiles.store_scratchpad, rtl="STORE_SPAD_CMD")
        self.LOOP_WS_CONFIG_SPAD_AB = Command(24, matrix.scratchpad_bounds)
        self.LOOP_WS_CONFIG_SPAD_C = Command(25, SourceRegisters())
        self.CONFIG_SCALE_MEM = Command(26, scales.configure)
        self.MX_LOAD_SCALES = Command(27, scales.load_scales)
        self.MX_READ_SMEM = Command(28, scales.read_bf16)
        self.MX_LOAD_LUT = Command(29, scales.load_lut)
        self.MX_LUT_DISABLE = Command(30, SourceRegisters())
        self.LOOP_WS_CONFIG_SCALES = scale_pair(31, "a", "b")
        self.LOOP_WS_CONFIG_SCALE_STRIDES = scale_pair(32, "a_stride", "b_stride")
        self.VPU_EXEC = Command(33, vector.execute)
        self.SPAD_REQUANT = Command(34, vector.requantize)
        self.LOOP_WS_CONFIG_LUTS = Command.pair(35, "a", "b")
        self.LOOP_WS_CONFIG_KMIX = Command(36, mixed.select_b)
        self.LOOP_WS_CONFIG_KMASK = Command.pair(37, "low64", "high64")
        self.MX_SCALE_FMT = Command(38, scales.format)
        self.LOOP_WS_CONFIG_KMIX_A = Command(39, mixed.select_a)
        self.QUEUE_FREE = Command(125, SourceRegisters())
        self.COUNTER_OP = Command(126, self.Control.counter)

    class Config:
        """CONFIG forms, selected by the low two bits of rs1."""
        execute = SourceRegisters.selected(config_type, 0,
            # Weight-stationary only, with an A stride of one and a six-bit shift.
            rs1=(bits("ws", 2, minimum=1), bits("activation", 4, 3, maximum=NO_ACTIVATION), bits("lut", 5),
                 bits("alt_format", 6), bits("strides_only", 7), bits("transpose_a", 8), bits("transpose_b", 9),
                 *packed("a_format", "b_format", "out_format", width=FORMAT_SELECTOR_BITS, offset=10),
                 bits("a_stride", 30, 16, minimum=1, maximum=1), bits("weight_alt_xor", 31), bits("scale", 63, 32)),
            rs2=(bits("shift", 31, 0, maximum=63), *packed(relu6_shift=16, c_stride=16, offset=32)))
        load = SourceRegisters.selected(config_type, 1,
            # The load controller keeps five bits of pixel_repeats and fourteen of block_stride.
            rs1=(bits("shrunk", 2), bits("stream", 4, 3, maximum=2), bits("pixel_repeats", 12, 8),
                 bits("block_stride", 29, 16),
                 bits("scale", 63, 32)),
            rs2=(bits("byte_stride", 63, 0),))
        store = SourceRegisters.selected(config_type, 2,
            # No max-pool is built, so there is no pool stride.
            rs1=(bits("activation", 3, 2, maximum=NO_ACTIVATION), bits("pool_stride", 5, 4, maximum=0),
                 *packed("pool_size", "up_pad", "left_pad", width=2, offset=6),
                 *packed("pool_out_dim", "pool_rows", "pool_cols", "out_rows", "out_cols", width=8, offset=24)),
            rs2=words("byte_stride", "scale"))
        normalization = SourceRegisters.selected(config_type, 3,
            rs1=(bits("stat_id", 15, 8), bits("act_msb", 16), bits("stat_id_only", 17), bits("q_const_type", 18),
                 bits("q_const", 63, 32)),
            rs2=words("qb", "qc"))

    class Tiles:
        # A local address names a row, then the garbage, normalization, read-full,
        # accumulate and accumulator bits of the selected RTL (LocalAddr.scala).
        def __init__(self, row_bits: int) -> None:
            address = (OperandField("row", 0, row_bits), OperandField("garbage", row_bits, 1),
                       bits("norm_command", 28, 26), bits("read_full", 29), bits("accumulate", 30),
                       bits("is_accumulator", 31))

            # Use the field widths here. Legal transfer extents depend on the configured stream;
            # for example, a zero-stride load reads one row and repeats it in local memory.
            move = (*address, bits("columns", 38, 32), bits("rows", 53, 48))
            mesh = (*address, bits("columns", 36, 32), bits("rows", 52, 48))
            # A store names its MX output chunk and whether the tile is reused.
            source = (*prefixed("source", move), bits("mx_chunk_id", 56, 54), bits("reuse_tiled", 57))
            # The block-scale lookup reads the tile position from a preload: a flat program that leaves
            # these zero uses tile (0, 0, 0)'s scales for every tile.
            tile_k, tile_j, tile_i = bits("tile_k", 63, 55), bits("tile_j", 47, 39), bits("tile_i", 63, 55)
            preloaded = (*mesh, tile_k)
            destination = (*mesh[:-1], tile_j, mesh[-1], tile_i)

            host = whole("host_address")
            self.move_in = SourceRegisters(host, prefixed("destination", move))
            self.move_out = SourceRegisters(host, source)
            self.compute = SourceRegisters(prefixed("a", mesh), prefixed("b", mesh))
            self.preload = SourceRegisters(prefixed("preload", preloaded), prefixed("destination", destination))
            # Bit 63 of rs2 marks a BF16 store. The destination is a scratchpad row, never the accumulator.
            scratchpad = limit(prefixed("destination", address), "destination_is_accumulator", maximum=0)
            self.store_scratchpad = SourceRegisters((*scratchpad, bits("stride", 63, 32)),
                                                    (*source, bits("source_bf16", 63)))

    class MatrixLoop:
        def __init__(self, scratchpad_rows: int) -> None:
            # The half selects stop at 2, and a scratchpad result names a scratchpad row.
            self.launch = SourceRegisters(
                (*flags("accumulate", "full_c", "low_d"), bits("activation", 10, 8, maximum=NO_ACTIVATION),
                 *limit(loop_halves, "a_half", "b_half", maximum=2)),
                (*flags("transpose_a", "transpose_b", "resadd"), SKIP.field,
                 bits("inc_acc_address", 8), bits("spad_only", 9), bits("reuse_tiled", 10),
                 bits("lut_per_k_block", 12), bits("c_spad_row", 63, 32, maximum=scratchpad_rows - 1)))
            self.bounds = SourceRegisters(prefixed("pad", loop_bounds), loop_bounds)
            # A names the first row. B names the exclusive end row.
            self.scratchpad_bounds = SourceRegisters(
                (OperandField.row("a", XLEN, "scratchpad", scratchpad_rows),),
                (OperandField.row("b", XLEN, "scratchpad", scratchpad_rows, exclusive_end=True),),
            )

    class ConvolutionLoop:
        # The selected build forces weight rotation, the transposes, pooling and input dilation off.
        launch = SourceRegisters(
            (*limit(flags("no_bias", "rotate_weights", "transpose_output", "transpose_weights_1203",
                          "transpose_weights_0132", "transpose_input", "depthwise"),
                    "rotate_weights", "transpose_output", "transpose_weights_1203", "transpose_weights_0132",
                    "transpose_input", maximum=0),
             bits("pixels_per_row", 15, 8), *loop_halves),
            (bits("no_pool", 0, minimum=1), bits("downsample", 1), bits("input_dilated", 2, maximum=0),
             bits("activation", 4, 3, maximum=NO_ACTIVATION)))
        tensor_shape = SourceRegisters(
            halfwords("batch", "input_rows", "input_channels", "output_channels"),
            packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8))
        pool_bounds = SourceRegisters(
            packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_size=16),
            halfwords("channels", "columns", "rows", "batches"))
        kernel_bounds = SourceRegisters(
            halfwords("left_pad", "kernel_channels", "kernel_cols", "kernel_rows"),
            packed(input_cols=16, pool_left_pad=8, down_pad=8, up_pad=16, right_pad=16))
        tensor_strides = SourceRegisters(
            packed(kernel_dilation=10, pool_down_pad=11, pool_up_pad=11, pool_right_pad=16, output_rows=16),
            halfwords("output_cols", "output_stride", "weight_stride", "input_stride"))

    class Control:
        flush = SourceRegisters((bits("skip", 0),))
        clock_gate = SourceRegisters((bits("enable", 0),))
        counter = SourceRegisters((*flags("reset_counters", "reset_snapshot", "snapshot", "configure"),
                                   bits("counter", 6, 4), bits("event", 17, 12), bits("external", 31)))

    class ScaleMemory:
        read_bf16 = SourceRegisters(whole("dram"), words("bf16_offset", "bf16_count"))
        format = SourceRegisters(packed("a", "b", "output", width=3),
                                 packed("a_base", "b_base", "output_base", width=8))

        # Bits 19 to 24 of rs2 are the layouts a LOOP_WS selects in the configuration it issues. The loop keeps the
        # low five bits of lut_log2_rows.
        configure = SourceRegisters(
            packed(dram=33, i=9, j=9, k=9, act_half=1, weight_half=1, counter_reset=1, resident=1),
            limit(packed(lut_log2_rows=16, wait=1, managed=1, act_in_place=1, shared_accumulator=1,
                         act_codebooks_in_half=1, weight_codebooks_in_half=1, weight_codebooks_per_k_block=1,
                         weight_mixed_k=1, act_mixed_k=1), "lut_log2_rows", maximum=(1 << LUT_GROUP_BITS) - 1))
        load_scales = SourceRegisters(
            limit(packed(dram=ADDRESS_BITS, pitch=XLEN - ADDRESS_BITS), "dram", "pitch", step=SCALE_WORD_BYTES),
            limit(packed(row_bytes=32, select=1, destination=13, rows=8, gated=1),
                  "row_bytes", "destination", step=SCALE_WORD_BYTES))

        def __init__(self, codebook_tables: int) -> None:
            # Bank 0 holds weight codebooks, 1 activation input and 2 activation output. Entries are six bits.
            self.load_lut = SourceRegisters(whole("dram"), (
                OperandField("books", 0, 32, maximum=codebook_tables), OperandField("bank", 32, 2, maximum=2),
                OperandField("entry_bits", 34, 6, maximum=6, minimum=6),
                *packed("half_mode", "half", "gated", width=1, offset=40)))

    class MixedPrecisionLoop:
        select_b = SourceRegisters(whole("b"), packed(stride=62, alt=1, direct_fp6=1))
        select_a = SourceRegisters(whole("a"), (bits("alt", 62), bits("direct_fp6", 63)))

    class Vector:
        def __init__(self, cfg: MxGemminiConfig) -> None:
            row_bits = cfg.row_bits
            # MxGeom.scala and SpadRequant.scala require complete beats of one or two scale blocks.
            lanes_per_beat = 2 * max(cfg.dim, SCALE_BLOCK // 2)
            self.execute = SourceRegisters(
                packed(src1=row_bits, src2=row_bits, dst=row_bits, rows=VECTOR_ROWS_BITS),
                (OperandField("op", 0, VPU_SELECTOR_BITS, maximum=len(VPU_OPS) - 1), bits("broadcast", 4),
                 OperandField("row_length", 5, VECTOR_ROW_LENGTH_BITS), OperandField("immediate", 16, BF16_BITS)))
            self.requantize = SourceRegisters(
                packed(src=row_bits, dst=row_bits, tiled=1, resident=1, scale_dram=min(33, 62 - 2 * row_bits)),
                limit(limit(packed(m=16, n=16, fp4=1, lut=1, fp6=1, alt=1, lut_log2_rows=LUT_GROUP_BITS), "m", step=SCALE_WORD_BYTES),
                      "n", step=lanes_per_beat))
