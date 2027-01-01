"""MX-Gemmini instruction layouts grouped by the commands that use them."""

from merlin.contracts.isa import rocc as layout
from merlin.contracts.isa.fields import BitLayout, Flags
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

# VPU_EXEC.op. Codes 14 and 15 are reserved.
VPU_OPS = bits("op", 3, 0).select(
    ADD=0, SUB=1, MUL=2, ADDS=3, MULS=4,
    EXP=5, RCP=6, RSQRT=7,
    RMAX=8, RSUM=9, RAMAX=10, MAX=11,
    EXPSUB=12, EXPSUM=13,
)

# CONFIG.execute operand and result format field.
MX_FP8, MX_FP6, MX_FP4, FULL_PRECISION = range(4)
FORMAT_SELECTOR_BITS = FULL_PRECISION.bit_length()

# Activation selectors: the selected build has no nonlinear activations, so each must be 0.
NO_ACTIVATION = 0
LUT_GROUP_BITS = 5

class MxGemminiEncoding(layout.ConfiguredEncoding):
    """Bind each function code to its operand layout for the selected geometry."""

    class Config(layout.ConfiguredEncoding):
        """CONFIG forms, selected by the low two bits of rs1."""
        selector = bits("config_type", 1, 0)
        execute = SourceRegisters.selected(selector, 0,
            rs1=(
                bits("ws", 2, fixed=1),
                bits("activation", 4, 3, fixed=NO_ACTIVATION),
                *packed(lut=1, alt_format=1, strides_only=1, transpose_a=1, transpose_b=1, offset=5),
                *packed("a_format", "b_format", "out_format", width=FORMAT_SELECTOR_BITS, offset=10),
                bits("a_stride", 30, 16, fixed=1),
                *packed(weight_alt_xor=1, scale=32, offset=31),
            ),
            rs2=(bits("shift", 31, 0, maximum=63), *packed(relu6_shift=16, c_stride=16, offset=32)),
        )

        def __init__(self, cfg: MxGemminiConfig) -> None:
            self.load = SourceRegisters.selected(self.selector, 1,
                rs1=(
                    bits("shrunk", 2),
                    bits("stream", 4, 3, maximum=2),
                    bits("pixel_repeats", 8, width=cfg.dim.bit_length()),
                    bits("block_stride", 16, width=cfg.row_bits),
                    bits("scale", 63, 32),
                ),
                rs2=whole("byte_stride"),
            )

        # Pool stride is tied low. A nonzero size selects the one-dimensional store mode.
        pool = (
            bits("activation", 3, 2, fixed=NO_ACTIVATION),
            bits("pool_stride", 5, 4, fixed=0),
            *packed("pool_size", "up_pad", "left_pad", width=2, offset=6),
        )
        shape = packed(
            "pool_out_dim", "pool_rows", "pool_cols", "out_rows", "out_cols",
            width=8, offset=24,
        )
        store = SourceRegisters.selected(selector, 2, rs1=pool + shape, rs2=packed(byte_stride=32, scale=32))
        norm = SourceRegisters.selected(selector, 3,
            rs1=(
                *packed(stat_id=8, act_msb=1, stat_id_only=1, q_const_type=1, offset=8),
                bits("q_const", 63, 32),
            ),
            rs2=packed(qb=32, qc=32),
        )

    CONFIG = Command(0, rtl="CONFIG_CMD", forms=Config)

    def __init__(self, cfg: MxGemminiConfig, opcode: int = ROCC_OPCODE) -> None:
        if opcode not in (0x7B, 0x5B):
            raise ValueError("unsupported MX RoCC opcode")
        self.tiles = self.Tiles(cfg)
        base = self.tiles.base
        # The comparator ignores the normalization command.
        local = base.compare(row="row", select="is_accumulator", tags=("garbage", "read_full", "accumulate"))
        self.rocc = layout.word(opcode, xlen=XLEN, local=local)

        # First-match order, including the two loop command groups.
        self.MVIN2  = Command(1, base.move_in, rtl="LOAD2_CMD")
        self.MVIN   = Command(2, base.move_in, rtl="LOAD_CMD")
        self.MVOUT  = Command(3, self.tiles.move_out, rtl="STORE_CMD")
        self.MVIN3  = Command(14, base.move_in, rtl="LOAD3_CMD")

        self.COMPUTE_PRELOADED  = Command(4, base.compute, rtl="COMPUTE_AND_FLIP_CMD")
        self.COMPUTE_ACCUMULATE = Command(5, base.compute, rtl="COMPUTE_AND_STAY_CMD")
        self.PRELOAD            = Command(6, self.tiles.preload, rtl="PRELOAD_CMD")
        self.FLUSH              = Command(7, rs1=(bits("skip", 0),), rtl="FLUSH_CMD")

        self.matrix = self.MatrixLoop(cfg.scratchpad.rows)
        self.convolution = ConvolutionLoop

        self.CLKGATE_EN = Command(22, rs1=(bits("enable", 0),))
        self.STORE_SPAD = Command(23, self.tiles.store_scratchpad, rtl="STORE_SPAD_CMD")

        # A names the first row. B names the exclusive end row.
        self.LOOP_WS_CONFIG_SPAD_AB = Command(
            24, port="local",
            rs1=whole("a", store="scratchpad", rows=cfg.scratchpad.rows),
            rs2=whole("b", store="scratchpad", rows=cfg.scratchpad.rows, exclusive_end=True),
        )
        self.LOOP_WS_CONFIG_SPAD_C = Command(
            25, SourceRegisters(), reserved="The selected loop controller has no payload for this selector.",
        )

        # Scale and lookup-table memory.
        scales = self.ScaleMemory(cfg.codebook_tables)

        self.CONFIG_SCALE_MEM = Command(26, scales.configure)
        self.MX_LOAD_SCALES   = Command(27, scales.load_scales)
        self.MX_READ_SMEM     = Command(28, scales.read_bf16)
        self.MX_LOAD_LUT      = Command(29, scales.load_lut)
        self.MX_LUT_DISABLE   = Command(30, SourceRegisters())

        self.LOOP_WS_CONFIG_SCALES        = Command.pair(31, "a", "b", port="bind_scales", step=SCALE_WORD_BYTES)
        self.LOOP_WS_CONFIG_SCALE_STRIDES = Command.pair(
            32, "a_stride", "b_stride", port="bind_scale_strides", step=SCALE_WORD_BYTES,
        )

        self.LOOP_WS_CONFIG_LUTS   = Command.pair(35, "a", "b", port="bind_weight_codebooks")
        self.LOOP_WS_CONFIG_KMIX   = Command(36, rs1=whole("b"), rs2=packed(stride=62, alt=1, direct_fp6=1))
        self.LOOP_WS_CONFIG_KMASK  = Command.pair(37, "low64", "high64")
        self.MX_SCALE_FMT          = Command(38, scales.format)
        self.LOOP_WS_CONFIG_KMIX_A = Command(39, rs1=whole("a"), rs2=packed(alt=1, direct_fp6=1, offset=62))

        self.QUEUE_FREE = Command(125, SourceRegisters())
        self.COUNTER_OP = Command(126, rs1=(
            *packed(reset_counters=1, reset_snapshot=1, snapshot=1, configure=1),
            bits("counter", 6, 4), bits("event", 17, 12), bits("external", 31),
        ))

        vector = self.Vector(cfg)
        self.VPU_EXEC     = Command(33, vector.execute)
        self.SPAD_REQUANT = Command(34, vector.requantize)

    class Tiles:
        """Start with the preloaded array, then fill the MX fields in its unused bits."""

        def __init__(self, cfg: MxGemminiConfig) -> None:
            # DMA can move a double-height tile. A mesh operand spans one tile.
            move_rows = (2 * cfg.dim).bit_length()
            move_cols = max(cfg.dma.max_bytes, cfg.dim).bit_length()
            side = cfg.dim.bit_length()

            class Row(BitLayout):
                row            = bits(0, width=cfg.row_bits)
                garbage        = bits(cfg.row_bits)
                norm_command   = bits(28, 26)
                read_full      = bits(29)
                accumulate     = bits(30)

            class LocalAddress(Row):
                is_accumulator = bits(31)

            class MeshTile(LocalAddress):
                columns = bits(32, width=side)
                rows    = bits(48, width=side)

            class TransferTile(LocalAddress):
                columns = bits(32, width=move_cols)
                rows    = bits(48, width=move_rows)

            self.base = layout.TileRegisters(
                host=whole("host_address"), move=TransferTile.fields(), mesh=MeshTile.fields(), absent=0xFFFFFFFF,
            )
            self.move_out = self.base.move_out.extend(
                rs2=packed(mx_chunk_id=3, reuse_tiled=1, offset=48 + move_rows),
            )
            # A flat program leaving these zero reuses tile (0, 0, 0)'s scales.
            self.preload = self.base.preload.extend(
                rs1=(bits("preload_tile_k", 63, 55),),
                rs2=(bits("destination_tile_j", 47, 39), bits("destination_tile_i", 63, 55)),
            )

            # Local stores share the MX output controls and add a BF16 bypass.
            class Scratchpad(Row):
                is_accumulator = bits(31, fixed=0)

            self.store_scratchpad = SourceRegisters(
                rs1=(*layout.prefixed("destination", Scratchpad.fields()), bits("stride", 63, 32)),
                rs2=self.move_out.rs2,
            ).extend(rs2=(bits("source_bf16", 63),))

    class MatrixLoop(layout.ConfiguredEncoding):
        """Same A, B, D and C ports, with tile reuse and per-block codebook selection."""

        options = (*packed(accumulate=1, full_c=1, low_d=1), bits("activation", 10, 8, fixed=NO_ACTIVATION))
        control = (
            *packed(transpose_a=1, transpose_b=1, resadd=1), SKIP.field,
            *packed(inc_acc_address=1, spad_only=1, reuse_tiled=1, offset=8), bits("lut_per_k_block", 12),
        )
        counts = packed(i=16, j=16, k=16)

        def __init__(self, scratchpad_rows: int) -> None:
            half = bits(width=2, maximum=2)
            self.LOOP_WS = Command(
                8, description="Launch the configured weight-stationary loop.",
                rs1=self.options + packed(b_half=half, a_half=half, offset=16),
                rs2=(*self.control, bits("c_spad_row", 63, 32, maximum=scratchpad_rows - 1)),
            )
            self.LOOP_WS_CONFIG_BOUNDS = Command(
                9, port="bounds", description="Set matrix tile counts and padding.",
                rs1=layout.prefixed("pad", self.counts), rs2=self.counts,
            )
            self.LOOP_WS_CONFIG_ADDRS_AB   = Command.pair(10, "a", "b", port="operands")
            self.LOOP_WS_CONFIG_ADDRS_DC   = Command.pair(11, "d", "c", port="result")
            self.LOOP_WS_CONFIG_STRIDES_AB = Command.pair(12, "a_stride", "b_stride", port="operand_strides")
            self.LOOP_WS_CONFIG_STRIDES_DC = Command.pair(13, "d_stride", "c_stride", port="result_stride")

    class ScaleMemory:
        read_bf16 = SourceRegisters(rs1=whole("dram"), rs2=packed(bf16_offset=32, bf16_count=32))
        format = SourceRegisters(
            rs1=packed("a", "b", "output", width=3),
            rs2=packed("a_base", "b_base", "output_base", width=8),
        )

        # LOOP_WS supplies rs2[24:19]. Only the low five bits of lut_log2_rows are live.
        dimensions = packed(
            lut_log2_rows=bits(width=16, maximum=(1 << LUT_GROUP_BITS) - 1),
            wait=1, managed=1, act_in_place=1, shared_accumulator=1,
            act_codebooks_in_half=1, weight_codebooks_in_half=1, weight_codebooks_per_k_block=1,
            weight_mixed_k=1, act_mixed_k=1,
        )
        configure = SourceRegisters(
            rs1=packed(dram=33, i=9, j=9, k=9, act_half=1, weight_half=1, counter_reset=1, resident=1),
            rs2=dimensions,
        )

        class Source(BitLayout):
            dram  = bits(0, width=ADDRESS_BITS, step=SCALE_WORD_BYTES)
            pitch = bits(XLEN - 1, ADDRESS_BITS, step=SCALE_WORD_BYTES)

        class Window(BitLayout):
            row_bytes   = bits(31, 0, step=SCALE_WORD_BYTES)
            select      = bits(32)
            destination = bits(45, 33, step=SCALE_WORD_BYTES)
            rows        = bits(53, 46)
            gated       = bits(54)

        load_scales = SourceRegisters(rs1=Source.fields(), rs2=Window.fields())

        def __init__(self, codebook_tables: int) -> None:
            # Bank 0 holds weights, 1 activation input and 2 activation output.
            self.load_lut = SourceRegisters(
                rs1=whole("dram"),
                rs2=(
                    bits("books", 31, 0, maximum=codebook_tables),
                    bits("bank", 33, 32, maximum=2),
                    bits("entry_bits", 39, 34, fixed=6),
                    *packed("half_mode", "half", "gated", width=1, offset=40),
                ),
            )

    class Vector:
        operation = (
            VPU_OPS, bits("broadcast", 4),
            bits("row_length", 14, 5), bits("immediate", 31, 16),
        )

        def __init__(self, cfg: MxGemminiConfig) -> None:
            # Both vector commands reserve at least 14 bits per scratchpad row.
            width = max(14, cfg.scratchpad.address_bits)
            last = cfg.scratchpad.rows - 1 if width > cfg.scratchpad.address_bits else None
            row = bits(width=width, maximum=last)
            self.execute = SourceRegisters(rs1=packed(src1=row, src2=row, dst=row, rows=16), rs2=self.operation)

            # MxGeom.scala and SpadRequant.scala require complete beats of one or two scale blocks.
            scales = bits(width=min(33, 62 - 2 * width), step=SCALE_DMA_BYTES, maximum=(1 << PHYSICAL_BITS) - 1)
            self.requantize = SourceRegisters(
                rs1=packed(src=row, dst=row, tiled=1, resident=1, scale_dram=scales),
                rs2=(
                    bits("m", 15, 0, step=SCALE_WORD_BYTES),
                    bits("n", 31, 16, step=cfg.accumulator.columns),
                    *packed(fp4=1, lut=1, fp6=1, alt=1, lut_log2_rows=LUT_GROUP_BITS, offset=32),
                ),
            )


class ConvolutionLoop:
    """Word 1 describes the whole image. Words 2 through 4 bound the current tile."""

    # This build ties the rotation and transpose bits low.
    off = bits(width=1, fixed=0)
    transforms = packed(
        no_bias=1, rotate_weights=off, transpose_output=off, transpose_weights_1203=off,
        transpose_weights_0132=off, transpose_input=off, depthwise=1,
    )
    LOOP_CONV_WS = Command(
        15, description="Launch the configured convolution.",
        rs1=transforms + packed(pixels_per_row=8, b_half=2, a_half=2, offset=8),
        rs2=(
            bits("no_pool", 0, fixed=1), bits("downsample", 1), bits("input_dilated", 2, fixed=0),
            bits("activation", 4, 3, fixed=NO_ACTIVATION),
        ),
    )
    LOOP_CONV_WS_CONFIG_1 = Command(
        16, port="image", description="Set input and output geometry.",
        rs1=packed(batch=16, input_rows=16, input_channels=16, output_channels=16),
        rs2=packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8),
    )
    LOOP_CONV_WS_CONFIG_2 = Command(
        17, port="tile", description="Set pooling, kernel and output tile extents.",
        rs1=packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
        rs2=packed(channels=16, columns=16, rows=16, batches=16),
        exported={"kernel_dim": "kernel_size"},
    )
    LOOP_CONV_WS_CONFIG_3 = Command(
        18, port="kernel", description="Set kernel tile extents and padding.",
        rs1=packed(left_padding=16, kernel_channels=16, kernel_columns=16, kernel_rows=16),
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
        rs2=packed(output_columns=16, output_stride=16, weight_stride=16, input_stride=16),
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
