"""MX-Gemmini instruction layouts grouped by the commands that use them."""

from merlin.contracts.isa import rocc as layout
from merlin.contracts.isa.fields import Flags
from merlin.contracts.isa.rocc import Command, SourceRegisters, bits, packed, whole

from .config import (
    ADDRESS_BITS,
    PHYSICAL_BITS,
    ROCC_OPCODE,
    SCALE_DMA_BYTES,
    SCALE_WORD_BYTES,
    XLEN,
    MxGemminiConfig,
)

SKIP = Flags(bits("skip_stages", 7, 3), ("A", "B", "D", "ex", "store"))

# VPU_EXEC op, in selector order.
VPU_OPS = (
    "ADD", "SUB", "MUL",             # Two scratchpad sources.
    "ADDS", "MULS",                  # BF16 immediate.
    "EXP", "RCP", "RSQRT",
    "RMAX", "RSUM", "RAMAX",         # Reduce a logical row.
    "MAX", "EXPSUB", "EXPSUM",       # The last two require the corresponding fused units.
)

# CONFIG.execute operand and result format field.
MX_FP8, MX_FP6, MX_FP4, FULL_PRECISION = range(4)
FORMAT_SELECTOR_BITS = FULL_PRECISION.bit_length()

# Activation selectors: the selected build has no nonlinear activations, so each must be 0.
NO_ACTIVATION = 0
LUT_GROUP_BITS = 5

SCRATCHPAD_IDS = packed("b_half", "a_half", width=2, offset=16)


class MxGemminiEncoding(layout.ConfiguredEncoding):
    """Bind each function code to its operand layout for the selected geometry."""

    def __init__(self, cfg: MxGemminiConfig, opcode: int = ROCC_OPCODE) -> None:
        if opcode not in (0x7B, 0x5B):
            raise ValueError("unsupported MX RoCC opcode")
        self.tiles = self.Tiles(cfg)
        base = self.tiles.base
        self.config = self.Config(cfg)
        self.rocc = layout.word(opcode, xlen=XLEN)

        # The ISA determines first-match order across families.
        self.CONFIG = Command(0, rtl="CONFIG_CMD")
        self.MVIN2  = Command(1, base.move_in, rtl="LOAD2_CMD")
        self.MVIN   = Command(2, base.move_in, rtl="LOAD_CMD")
        self.MVOUT  = Command(3, self.tiles.move_out, rtl="STORE_CMD")

        self.COMPUTE_PRELOADED  = Command(4, base.compute, rtl="COMPUTE_AND_FLIP_CMD")
        self.COMPUTE_ACCUMULATE = Command(5, base.compute, rtl="COMPUTE_AND_STAY_CMD")
        self.PRELOAD            = Command(6, self.tiles.preload, rtl="PRELOAD_CMD")
        self.FLUSH              = Command(7, self.Control.flush, rtl="FLUSH_CMD")

        self.matrix = self.MatrixLoop(cfg.scratchpad.rows)
        self.MVIN3 = Command(14, base.move_in, rtl="LOAD3_CMD")

        self.CLKGATE_EN = Command(22, self.Control.clock_gate)
        self.STORE_SPAD = Command(23, self.tiles.store_scratchpad, rtl="STORE_SPAD_CMD")

        self.mx_extensions(cfg)
        self.COUNTER_OP = Command(126, self.Control.counter)

    def mx_extensions(self, cfg: MxGemminiConfig) -> None:
        scales = self.ScaleMemory(cfg.codebook_tables)
        mixed = self.MixedPrecisionLoop
        vector = self.Vector(cfg)

        self.CONFIG_SCALE_MEM = Command(26, scales.configure)
        self.MX_LOAD_SCALES   = Command(27, scales.load_scales)
        self.MX_READ_SMEM     = Command(28, scales.read_bf16)
        self.MX_LOAD_LUT      = Command(29, scales.load_lut)
        self.MX_LUT_DISABLE   = Command(30, SourceRegisters())

        self.LOOP_WS_CONFIG_SCALES        = Command.pair(31, "a", "b", step=SCALE_WORD_BYTES)
        self.LOOP_WS_CONFIG_SCALE_STRIDES = Command.pair(32, "a_stride", "b_stride", step=SCALE_WORD_BYTES)

        self.VPU_EXEC     = Command(33, vector.execute)
        self.SPAD_REQUANT = Command(34, vector.requantize)

        self.LOOP_WS_CONFIG_LUTS   = Command.pair(35, "a", "b")
        self.LOOP_WS_CONFIG_KMIX   = Command(36, mixed.select_b)
        self.LOOP_WS_CONFIG_KMASK  = Command.pair(37, "low64", "high64")
        self.MX_SCALE_FMT          = Command(38, scales.format)
        self.LOOP_WS_CONFIG_KMIX_A = Command(39, mixed.select_a)

        self.QUEUE_FREE = Command(125, SourceRegisters())

    class Config:
        """CONFIG forms, selected by the low two bits of rs1."""
        selector = bits("config_type", 1, 0)
        execute = SourceRegisters.selected(
            selector, 0,
            rs1=(
                bits("ws", 2, minimum=1),
                bits("activation", 4, 3, maximum=NO_ACTIVATION),
                bits("lut", 5),
                bits("alt_format", 6),
                *packed("strides_only", "transpose_a", "transpose_b", width=1, offset=7),
                *packed("a_format", "b_format", "out_format", width=FORMAT_SELECTOR_BITS, offset=10),
                bits("a_stride", 30, 16, minimum=1, maximum=1),
                bits("weight_alt_xor", 31),
                bits("scale", 63, 32),
            ),
            rs2=(bits("shift", 31, 0, maximum=63), *packed(relu6_shift=16, c_stride=16, offset=32)),
        )

        def __init__(self, cfg: MxGemminiConfig) -> None:
            self.load = SourceRegisters.selected(
                self.selector, 1,
                rs1=(
                    bits("shrunk", 2),
                    bits("stream", 4, 3, maximum=2),
                    layout.OperandField("pixel_repeats", offset=8, width=cfg.dim.bit_length()),
                    layout.OperandField("block_stride", offset=16, width=cfg.row_bits),
                    bits("scale", 63, 32),
                ),
                rs2=whole("byte_stride"),
            )

        # Pool stride is tied low. A nonzero size selects the one-dimensional store mode.
        pool = (
            bits("activation", 3, 2, maximum=NO_ACTIVATION),
            bits("pool_stride", 5, 4, maximum=0),
            *packed("pool_size", "up_pad", "left_pad", width=2, offset=6),
        )
        shape = packed(
            "pool_out_dim", "pool_rows", "pool_cols", "out_rows", "out_cols",
            width=8, offset=24,
        )
        store = SourceRegisters.selected(
            selector, 2,
            rs1=pool + shape,
            rs2=layout.words("byte_stride", "scale"),
        )
        normalization = SourceRegisters.selected(
            selector, 3,
            rs1=(
                bits("stat_id", 15, 8),
                *packed("act_msb", "stat_id_only", "q_const_type", width=1, offset=16),
                bits("q_const", 63, 32),
            ),
            rs2=layout.words("qb", "qc"),
        )

    class Tiles:
        """Start with the preloaded array, then fill the MX fields in its unused bits."""

        def __init__(self, cfg: MxGemminiConfig) -> None:
            address = (
                bits("row", cfg.row_bits - 1, 0), bits("garbage", cfg.row_bits),
                bits("norm_command", 28, 26), bits("read_full", 29),
                bits("accumulate", 30), bits("is_accumulator", 31),
            )
            # DMA can move a double-height tile. A mesh operand spans one tile.
            move_rows = (2 * cfg.dim).bit_length()
            move_cols = max(cfg.dma.max_bytes, cfg.dim).bit_length()
            side = cfg.dim.bit_length()
            move = (*address, layout.OperandField("columns", 32, move_cols), layout.OperandField("rows", 48, move_rows))
            mesh = (*address, layout.OperandField("columns", 32, side), layout.OperandField("rows", 48, side))
            # gemmini.h uses GARBAGE_ADDR for an absent mesh operand. Transfers require zero padding.
            self.base = layout.TileRegisters(host=whole("host_address"), move=move, mesh=mesh, absent=0xFFFFFFFF)

            self.move_out = self.base.move_out.extend(
                rs2=packed(mx_chunk_id=3, reuse_tiled=1, offset=48 + move_rows),
            )
            # A flat program leaving these zero reuses tile (0, 0, 0)'s scales.
            self.preload = self.base.preload.extend(
                rs1=(bits("preload_tile_k", 63, 55),),
                rs2=(bits("destination_tile_j", 47, 39), bits("destination_tile_i", 63, 55)),
            )

            # Local stores share the MX output controls and add a BF16 bypass.
            scratchpad = layout.limit(layout.prefixed("destination", address), "destination_is_accumulator", maximum=0)
            self.store_scratchpad = SourceRegisters(
                rs1=(*scratchpad, bits("stride", 63, 32)),
                rs2=self.move_out.rs2,
            ).extend(rs2=(bits("source_bf16", 63),))

    class MatrixLoop(layout.ConfiguredEncoding):
        """Same A, B, D and C ports, with tile reuse and per-block codebook selection."""

        options = (*layout.flags("accumulate", "full_c", "low_d"), bits("activation", 10, 8, maximum=NO_ACTIVATION))
        control = (
            *layout.flags("transpose_a", "transpose_b", "resadd"), SKIP.field,
            bits("inc_acc_address", 8), bits("spad_only", 9),
        )
        counts = layout.halfwords("i", "j", "k")

        def __init__(self, scratchpad_rows: int) -> None:
            halves = layout.limit(SCRATCHPAD_IDS, "a_half", "b_half", maximum=2)
            launch = SourceRegisters(
                rs1=self.options + halves,
                rs2=(*self.control, bits("c_spad_row", 63, 32, maximum=scratchpad_rows - 1)),
            )
            self.LOOP_WS = Command(
                8, launch.extend(rs2=(bits("reuse_tiled", 10), bits("lut_per_k_block", 12))),
                description="Launch the configured weight-stationary loop.",
            )
            self.LOOP_WS_CONFIG_BOUNDS = Command(
                9, port="bounds", description="Set matrix tile counts and padding.",
                rs1=layout.prefixed("pad", self.counts), rs2=self.counts,
            )
            self.LOOP_WS_CONFIG_ADDRS_AB   = Command.pair(10, "a", "b", port="operands")
            self.LOOP_WS_CONFIG_ADDRS_DC   = Command.pair(11, "d", "c", port="result")
            self.LOOP_WS_CONFIG_STRIDES_AB = Command.pair(12, "a_stride", "b_stride", port="operand_strides")
            self.LOOP_WS_CONFIG_STRIDES_DC = Command.pair(13, "d_stride", "c_stride", port="result_stride")

            # A names the first row. B names the exclusive end row.
            self.LOOP_WS_CONFIG_SPAD_AB = Command(
                24,
                rs1=(layout.OperandField.row("a", XLEN, "scratchpad", scratchpad_rows),),
                rs2=(layout.OperandField.row("b", XLEN, "scratchpad", scratchpad_rows, exclusive_end=True),),
            )
            self.LOOP_WS_CONFIG_SPAD_C = Command(25, SourceRegisters())

    class ConvolutionLoop:
        """Word 1 describes the whole image. Words 2 through 4 bound the current tile."""

        # This build ties the rotation and transpose bits low.
        disabled = (
            "rotate_weights", "transpose_output", "transpose_weights_1203",
            "transpose_weights_0132", "transpose_input",
        )
        transforms = layout.limit(layout.flags("no_bias", *disabled, "depthwise"), *disabled, maximum=0)
        LOOP_CONV_WS = Command(
            15, description="Launch the configured convolution.",
            rs1=(*transforms, bits("pixels_per_row", 15, 8), *SCRATCHPAD_IDS),
            rs2=(
                bits("no_pool", 0, minimum=1), bits("downsample", 1), bits("input_dilated", 2, maximum=0),
                bits("activation", 4, 3, maximum=NO_ACTIVATION),
            ),
        )
        LOOP_CONV_WS_CONFIG_1 = Command(
            16, port="image", description="Set input and output geometry.",
            rs1=layout.halfwords("batch", "input_rows", "input_channels", "output_channels"),
            rs2=packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8),
        )
        LOOP_CONV_WS_CONFIG_2 = Command(
            17, port="tile", description="Set pooling, kernel and output tile extents.",
            rs1=packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
            rs2=layout.halfwords("channels", "columns", "rows", "batches"),
            exported={"kernel_dim": "kernel_size"},
        )
        LOOP_CONV_WS_CONFIG_3 = Command(
            18, port="kernel", description="Set kernel tile extents and padding.",
            rs1=layout.halfwords("left_padding", "kernel_channels", "kernel_columns", "kernel_rows"),
            rs2=packed(input_columns=16, pool_left_padding=8, down_padding=8, up_padding=16, right_padding=16),
            exported={
                "left_padding": "left_pad", "kernel_columns": "kernel_cols",
                "input_columns": "input_cols", "pool_left_padding": "pool_left_pad",
                "down_padding": "down_pad", "up_padding": "up_pad",
                "right_padding": "right_pad",
            },
        )
        LOOP_CONV_WS_CONFIG_4 = Command(
            19, port="strides", description="Set output bounds, kernel dilation and strides.",
            rs1=packed(
                kernel_dilation=10, pool_down_padding=11, pool_up_padding=11,
                pool_right_padding=16, output_rows=16,
            ),
            rs2=layout.halfwords("output_columns", "output_stride", "weight_stride", "input_stride"),
            exported={
                "pool_down_padding": "pool_down_pad", "pool_up_padding": "pool_up_pad",
                "pool_right_padding": "pool_right_pad", "output_columns": "output_cols",
            },
        )
        LOOP_CONV_WS_CONFIG_5 = Command.pair(
            20, "weight_address", "output_address", port="outputs", exported=("weights", "output"),
        )
        LOOP_CONV_WS_CONFIG_6 = Command.pair(
            21, "bias_address", "input_address", port="inputs", exported=("bias", "input"),
        )

    class Control:
        flush = SourceRegisters(rs1=(bits("skip", 0),))
        clock_gate = SourceRegisters(rs1=(bits("enable", 0),))
        counter = SourceRegisters(rs1=(
            *layout.flags("reset_counters", "reset_snapshot", "snapshot", "configure"),
            bits("counter", 6, 4), bits("event", 17, 12), bits("external", 31),
        ))

    class ScaleMemory:
        read_bf16 = SourceRegisters(rs1=whole("dram"), rs2=layout.words("bf16_offset", "bf16_count"))
        format = SourceRegisters(
            rs1=packed("a", "b", "output", width=3),
            rs2=packed("a_base", "b_base", "output_base", width=8),
        )

        # LOOP_WS supplies rs2[24:19]. Only the low five bits of lut_log2_rows are live.
        dimensions = packed(
            lut_log2_rows=16, wait=1, managed=1, act_in_place=1, shared_accumulator=1,
            act_codebooks_in_half=1, weight_codebooks_in_half=1, weight_codebooks_per_k_block=1,
            weight_mixed_k=1, act_mixed_k=1,
        )
        configure = SourceRegisters(
            rs1=packed(dram=33, i=9, j=9, k=9, act_half=1, weight_half=1, counter_reset=1, resident=1),
            rs2=layout.limit(dimensions, "lut_log2_rows", maximum=(1 << LUT_GROUP_BITS) - 1),
        )
        source = packed(dram=ADDRESS_BITS, pitch=XLEN - ADDRESS_BITS)
        window = packed(row_bytes=32, select=1, destination=13, rows=8, gated=1)
        load_scales = SourceRegisters(
            rs1=layout.limit(source, "dram", "pitch", step=SCALE_WORD_BYTES),
            rs2=layout.limit(window, "row_bytes", "destination", step=SCALE_WORD_BYTES),
        )

        def __init__(self, codebook_tables: int) -> None:
            # Bank 0 holds weights, 1 activation input and 2 activation output.
            self.load_lut = SourceRegisters(
                rs1=whole("dram"),
                rs2=(
                    bits("books", 31, 0, maximum=codebook_tables),
                    bits("bank", 33, 32, maximum=2),
                    bits("entry_bits", 39, 34, minimum=6, maximum=6),
                    *packed("half_mode", "half", "gated", width=1, offset=40),
                ),
            )

    class MixedPrecisionLoop:
        select_b = SourceRegisters(rs1=whole("b"), rs2=packed(stride=62, alt=1, direct_fp6=1))
        select_a = SourceRegisters(rs1=whole("a"), rs2=(bits("alt", 62), bits("direct_fp6", 63)))

    class Vector:
        operation = (
            bits("op", 3, 0, maximum=len(VPU_OPS) - 1), bits("broadcast", 4),
            bits("row_length", 14, 5), bits("immediate", 31, 16),
        )

        def __init__(self, cfg: MxGemminiConfig) -> None:
            # Both vector commands reserve at least 14 bits per scratchpad row.
            row = max(14, cfg.scratchpad.address_bits)
            last = cfg.scratchpad.rows - 1
            operands = packed(src1=row, src2=row, dst=row, rows=16)
            addresses = packed(src=row, dst=row, tiled=1, resident=1, scale_dram=min(33, 62 - 2 * row))
            if row > cfg.scratchpad.address_bits:
                operands = layout.limit(operands, "src1", "src2", "dst", maximum=last)
                addresses = layout.limit(addresses, "src", "dst", maximum=last)
            self.execute = SourceRegisters(rs1=operands, rs2=self.operation)
            # MxGeom.scala and SpadRequant.scala require complete beats of one or two scale blocks.
            self.requantize = SourceRegisters(
                rs1=layout.limit(addresses, "scale_dram", step=SCALE_DMA_BYTES, maximum=(1 << PHYSICAL_BITS) - 1),
                rs2=(
                    bits("m", 15, 0, step=SCALE_WORD_BYTES),
                    bits("n", 31, 16, step=cfg.result_columns),
                    *packed(fp4=1, lut=1, fp6=1, alt=1, lut_log2_rows=LUT_GROUP_BITS, offset=32),
                ),
            )
