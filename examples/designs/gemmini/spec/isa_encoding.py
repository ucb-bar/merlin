"""Gemmini RoCC encoding. Each Command starts with the seven-bit funct value.

bits(name, high, low) includes both ends. packed() lists fields from low
to high. An omitted register is unused. The ISA defines command behavior.
"""

from merlin.contracts.isa import rocc as layout
from merlin.contracts.isa.rocc import Command, SourceRegisters, bits, packed, whole

from .config import CONFIG as cfg
from .config import POOL_BITS, ROCC_OPCODE, XLEN
from .nums import Element

ROW_BITS = max(1, cfg.scratchpad.address_bits, cfg.accumulator.address_bits)
COUNT_BITS = cfg.mesh_dim.bit_length()
MOVE_COL_BITS = max(cfg.dma.max_bytes // (Element.bits // 8), cfg.mesh_dim).bit_length()
SCRATCHPAD_IDS = packed("b_scratchpad", "a_scratchpad", width=2, offset=16)


class GemminiEncoding:
    """A RoCC word selects a command. CONFIG also checks the low two bits of rs1."""

    rocc = layout.word(ROCC_OPCODE, xlen=XLEN)
    CONFIG = Command(0, rtl="CONFIG_CMD")

    class Config:
        selector = bits("config_type", 1, 0)
        execute = SourceRegisters.selected(
            selector, 0,
            rs1=(
                bits("dataflow", 2),
                bits("activation", 4, 3),
                *packed("strides_only", "transpose_a", "transpose_b", width=1, offset=7),
                bits("a_stride", 31, 16),
                bits("accumulator_scale_bits", 63, 32),
            ),
            rs2=packed(input_shift=32, relu6_shift=16, c_stride=16),
        )
        load = SourceRegisters.selected(
            selector, 1,
            rs1=(
                bits("shrink", 2),
                bits("state", 4, 3, maximum=2),
                layout.OperandField("pixel_repeats", offset=8, width=COUNT_BITS),
                layout.OperandField("block_stride", offset=16, width=ROW_BITS),
                bits("scale_bits", 63, 32),
            ),
            rs2=whole("host_stride_bytes"),
        )

        pool = packed(
            "activation", "pool_stride", "pool_size", "upper_padding", "left_padding",
            width=POOL_BITS, offset=2,
        )
        shape = packed(
            "pool_out_dim", "pool_out_rows", "pool_out_columns", "out_rows", "out_columns",
            width=8, offset=24,
        )
        store = SourceRegisters.selected(
            selector, 2,
            rs1=pool + shape,
            rs2=layout.words("host_stride_bytes", "accumulator_scale_bits"),
        )
        normalization = SourceRegisters.selected(
            selector, 3,
            rs1=(
                bits("statistics_id", 15, 8),
                *packed("activation_msb", "statistics_id_only", "constant_type", width=1, offset=16),
                bits("constant", 63, 32),
            ),
            rs2=layout.words("qb", "qc"),
        )

    class Tiles:
        """Moves can span several blocks. Each mesh dimension fits one tile."""

        address = (
            bits("row", ROW_BITS - 1, 0), bits("garbage", ROW_BITS),
            bits("norm_command", 28, 26), bits("read_full", 29),
            bits("accumulate", 30), bits("is_accumulator", 31),
        )
        rows = layout.OperandField("rows", offset=48, width=COUNT_BITS, maximum=cfg.mesh_dim)
        columns = layout.OperandField("columns", offset=32, width=COUNT_BITS, maximum=cfg.mesh_dim)
        move = (*address, layout.OperandField("columns", 32, MOVE_COL_BITS), rows)
        mesh = (*address, columns, rows)

        # gemmini.h uses GARBAGE_ADDR for an absent mesh operand. Transfers require zero padding.
        base = layout.TileRegisters(host=whole("host_address"), move=move, mesh=mesh, absent=0xFFFFFFFF)

        MVIN2      = Command(1, base.move_in, rtl="LOAD2_CMD")
        MVIN       = Command(2, base.move_in, rtl="LOAD_CMD")
        MVIN3      = Command(14, base.move_in, rtl="LOAD3_CMD")
        MVOUT      = Command(3, base.move_out, rtl="STORE_CMD")
        STORE_SPAD = Command(
            23, rtl="STORE_SPAD_CMD",
            rs1=(*layout.prefixed("destination", address), bits("stride", 63, 32, unit="scratchpad_row")),
            rs2=base.move_out.rs2,
        )

        COMPUTE_PRELOADED  = Command(4, base.compute, rtl="COMPUTE_AND_FLIP_CMD")
        COMPUTE_ACCUMULATE = Command(5, base.compute, rtl="COMPUTE_AND_STAY_CMD")
        PRELOAD            = Command(6, base.preload, rtl="PRELOAD_CMD")

    class MatrixLoop:
        """Hardware-controlled matrix or residual loop. B's end is exclusive."""

        options = (*layout.flags("accumulate", "full_c", "low_d"), bits("activation", 10, 8))
        control = layout.flags(
            "transpose_a", "transpose_b", "residual_add",
            "skip_load_a", "skip_load_b", "skip_load_d", "skip_execute", "skip_store",
            "advance_accumulator", "scratchpad_only",
        )
        counts = layout.halfwords("i", "j", "k")

        LOOP_WS = Command(
            8, description="Launch a weight-stationary matrix or residual loop.",
            rs1=options + SCRATCHPAD_IDS,
            rs2=(*control, bits("c_scratchpad_address", 63, 32)),
        )
        LOOP_WS_CONFIG_BOUNDS = Command(
            9, port="bounds", description="Set matrix tile counts and padding.",
            rs1=layout.prefixed("pad", counts), rs2=layout.prefixed("max", counts),
        )
        LOOP_WS_CONFIG_ADDRS_AB   = Command.pair(10, "a_address", "b_address", port="operands")
        LOOP_WS_CONFIG_ADDRS_DC   = Command.pair(11, "d_address", "c_address", port="result")
        LOOP_WS_CONFIG_STRIDES_AB = Command.pair(12, "a_stride", "b_stride", port="operand_strides")
        LOOP_WS_CONFIG_STRIDES_DC = Command.pair(13, "d_stride", "c_stride", port="result_stride")

        first_bits = max(1, cfg.scratchpad.address_bits)
        end_bits = cfg.scratchpad.rows.bit_length()
        LOOP_WS_CONFIG_SPAD_AB = Command(
            24, description="Set local A start and exclusive B end.",
            rs1=(bits("a_start", first_bits - 1, 0, unit="scratchpad_row"),),
            rs2=(bits("b_end", end_bits - 1, 0, unit="scratchpad_row"),),
        )
        LOOP_WS_CONFIG_SPAD_C = Command(
            25, SourceRegisters(), description="Consume the selector.",
            reserved="This selector has no payload or configuration update.",
        )

    class ConvolutionLoop:
        """Word 1 describes the whole image. Words 2 through 4 bound the current tile."""

        transforms = layout.flags(
            "no_bias", "rotate_weights", "transpose_output_1203", "transpose_weight_1203",
            "transpose_weight_0132", "transpose_input_3120", "depthwise",
        )
        LOOP_CONV_WS = Command(
            15, description="Launch a weight-stationary convolution.",
            rs1=(*transforms, bits("max_pixels_per_row", 15, 8), *SCRATCHPAD_IDS),
            rs2=(*layout.flags("no_pool", "downsample", "input_dilated"), bits("activation", 4, 3)),
        )
        LOOP_CONV_WS_CONFIG_1 = Command(
            16, port="image", description="Set tensor geometry.",
            rs1=layout.halfwords("batch", "input_rows", "input_channels", "output_channels"),
            rs2=packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8),
        )
        LOOP_CONV_WS_CONFIG_2 = Command(
            17, port="tile", description="Set pooling geometry and loop bounds.",
            rs1=packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
            rs2=layout.halfwords("channels", "columns", "rows", "batches"),
        )
        LOOP_CONV_WS_CONFIG_3 = Command(
            18, port="kernel", description="Set kernel bounds and input padding.",
            rs1=layout.halfwords("left_padding", "kernel_channels", "kernel_columns", "kernel_rows"),
            rs2=packed(input_columns=16, pool_left_padding=8, down_padding=8, up_padding=16, right_padding=16),
        )
        LOOP_CONV_WS_CONFIG_4 = Command(
            19, port="strides", description="Set bounds, dilation and tensor strides.",
            rs1=packed(
                kernel_dilation=10, pool_down_padding=11, pool_up_padding=11,
                pool_right_padding=16, output_rows=16,
            ),
            rs2=layout.halfwords("output_columns", "output_stride", "weight_stride", "input_stride"),
        )
        LOOP_CONV_WS_CONFIG_5 = Command.pair(20, "weight_address", "output_address", port="outputs")
        LOOP_CONV_WS_CONFIG_6 = Command.pair(21, "bias_address", "input_address", port="inputs")

    class Control:
        FLUSH      = Command(7, rs1=(bits("skip", 0),), rtl="FLUSH_CMD")
        CLKGATE_EN = Command(22, rs1=(bits("enable", 0),))
        COUNTER_OP = Command(
            126,
            rs1=(
                *layout.flags("reset_counters", "reset_snapshot", "snapshot", "configure"),
                bits("index", 6, 4),
                bits("event", 17, 12),
                bits("external", 31),
            ),
        )
