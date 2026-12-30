"""Gemmini RoCC encoding. Each Command starts with the seven-bit funct value.

bits(name, high, low) includes both ends. packed() lists fields from low
to high. An omitted register is unused. The ISA defines command behavior.
"""

from merlin.contracts.isa.rocc import (
    Command, OperandField, SourceRegisters, bits, flags, halfwords, packed, prefixed,
    whole, word, words,
)

from .config import CONFIG as cfg
from .config import POOL_BITS, ROCC_OPCODE, XLEN

ROW_BITS = max(1, (max(cfg.scratchpad.rows, cfg.accumulator.rows) - 1).bit_length())
COUNT_BITS = cfg.mesh_dim.bit_length()
SCRATCHPAD_IDS = packed("b_scratchpad", "a_scratchpad", width=2, offset=16)


class GemminiEncoding:
    """A RoCC word selects a command. CONFIG also checks the low two bits of rs1."""

    rocc = word(ROCC_OPCODE, xlen=XLEN)
    CONFIG = Command(0, rtl="CONFIG_CMD")

    class Config:
        selector = bits("config_type", 1, 0)
        execute = SourceRegisters.selected(
            selector, 0,
            rs1=(
                bits("dataflow", 2),
                bits("activation", 4, 3),
                bits("strides_only", 7),
                bits("transpose_a", 8),
                bits("transpose_b", 9),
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
                OperandField("pixel_repeats", offset=8, width=COUNT_BITS),
                OperandField("block_stride", offset=16, width=ROW_BITS),
                bits("scale_bits", 63, 32),
            ),
            rs2=whole("host_stride_bytes"),
        )

        pool = packed("activation", "pool_stride", "pool_size", "upper_padding", "left_padding",
                      width=POOL_BITS, offset=2)
        shape = packed("pool_out_dim", "pool_out_rows", "pool_out_columns", "out_rows", "out_columns",
                       width=8, offset=24)
        store = SourceRegisters.selected(
            selector, 2,
            rs1=pool + shape,
            rs2=words("host_stride_bytes", "accumulator_scale_bits"),
        )
        normalization = SourceRegisters.selected(
            selector, 3,
            rs1=(
                bits("statistics_id", 15, 8),
                bits("activation_msb", 16),
                bits("statistics_id_only", 17),
                bits("constant_type", 18),
                bits("constant", 63, 32),
            ),
            rs2=words("qb", "qc"),
        )

    class Tiles:
        """Moves can span several blocks. Each mesh dimension fits one tile."""

        host = whole("host_address")
        address = (
            bits("row", ROW_BITS - 1, 0),
            bits("garbage", ROW_BITS),
            bits("norm_command", 28, 26),
            bits("read_full", 29),
            bits("accumulate", 30),
            bits("is_accumulator", 31),
        )
        rows = OperandField("rows", offset=48, width=COUNT_BITS, maximum=cfg.mesh_dim)
        columns = OperandField("columns", offset=32, width=COUNT_BITS, maximum=cfg.mesh_dim)
        move = (*address, bits("columns", 38, 32), rows)
        mesh = (*address, columns, rows)

        load = SourceRegisters(rs1=host, rs2=prefixed("destination", move))
        MVIN2 = Command(1, load, rtl="LOAD2_CMD")
        MVIN = Command(2, load, rtl="LOAD_CMD")
        MVIN3 = Command(14, load, rtl="LOAD3_CMD")
        MVOUT = Command(3, rs1=host, rs2=prefixed("source", move), rtl="STORE_CMD")
        STORE_SPAD = Command(
            23, rtl="STORE_SPAD_CMD",
            rs1=(*prefixed("destination", address), bits("stride", 63, 32, unit="scratchpad_row")),
            rs2=prefixed("source", move),
        )

        product = SourceRegisters(rs1=prefixed("a", mesh), rs2=prefixed("b", mesh))
        COMPUTE_PRELOADED = Command(4, product, rtl="COMPUTE_AND_FLIP_CMD")
        COMPUTE_ACCUMULATE = Command(5, product, rtl="COMPUTE_AND_STAY_CMD")
        PRELOAD = Command(6, rs1=prefixed("preload", mesh), rs2=prefixed("destination", mesh), rtl="PRELOAD_CMD")

    class MatrixLoop:
        """Hardware-controlled matrix or residual loop. B's end is exclusive."""

        options = (*flags("accumulate", "full_c", "low_d"), bits("activation", 10, 8))
        control = flags(
            "transpose_a", "transpose_b", "residual_add",
            "skip_load_a", "skip_load_b", "skip_load_d", "skip_execute", "skip_store",
            "advance_accumulator", "scratchpad_only",
        )
        LOOP_WS = Command(
            8, description="Launch a weight-stationary matrix or residual loop.",
            rs1=options + SCRATCHPAD_IDS,
            rs2=(*control, bits("c_scratchpad_address", 63, 32)),
        )
        LOOP_WS_CONFIG_BOUNDS = Command(
            9, description="Set matrix tile counts and padding.",
            rs1=halfwords("pad_i", "pad_j", "pad_k"),
            rs2=halfwords("max_i", "max_j", "max_k"),
        )
        LOOP_WS_CONFIG_ADDRS_AB = Command.pair(10, "a_address", "b_address")
        LOOP_WS_CONFIG_ADDRS_DC = Command.pair(11, "d_address", "c_address")
        LOOP_WS_CONFIG_STRIDES_AB = Command.pair(12, "a_stride", "b_stride")
        LOOP_WS_CONFIG_STRIDES_DC = Command.pair(13, "d_stride", "c_stride")

        first_bits = max(1, (cfg.scratchpad.rows - 1).bit_length())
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
        transforms = flags(
            "no_bias", "rotate_weights", "transpose_output_1203", "transpose_weight_1203",
            "transpose_weight_0132", "transpose_input_3120", "depthwise",
        )
        LOOP_CONV_WS = Command(
            15, description="Launch a weight-stationary convolution.",
            rs1=(*transforms, bits("max_pixels_per_row", 15, 8), *SCRATCHPAD_IDS),
            rs2=(*flags("no_pool", "downsample", "input_dilated"), bits("activation", 4, 3)),
        )
        LOOP_CONV_WS_CONFIG_1 = Command(
            16, description="Set tensor geometry.",
            rs1=halfwords("batch", "input_rows", "input_channels", "output_channels"),
            rs2=packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8),
        )
        LOOP_CONV_WS_CONFIG_2 = Command(
            17, description="Set pooling geometry and loop bounds.",
            rs1=packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
            rs2=halfwords("channels", "columns", "rows", "batches"),
        )
        LOOP_CONV_WS_CONFIG_3 = Command(
            18, description="Set kernel bounds and input padding.",
            rs1=halfwords("left_padding", "kernel_channels", "kernel_columns", "kernel_rows"),
            rs2=packed(input_columns=16, pool_left_padding=8, down_padding=8, up_padding=16, right_padding=16),
        )
        LOOP_CONV_WS_CONFIG_4 = Command(
            19, description="Set bounds, dilation and tensor strides.",
            rs1=packed(kernel_dilation=10, pool_down_padding=11, pool_up_padding=11,
                       pool_right_padding=16, output_rows=16),
            rs2=halfwords("output_columns", "output_stride", "weight_stride", "input_stride"),
        )
        LOOP_CONV_WS_CONFIG_5 = Command.pair(20, "weight_address", "output_address")
        LOOP_CONV_WS_CONFIG_6 = Command.pair(21, "bias_address", "input_address")

    class Control:
        FLUSH = Command(7, rs1=(bits("skip", 0),), rtl="FLUSH_CMD")
        CLKGATE_EN = Command(22, rs1=(bits("enable", 0),))
        COUNTER_OP = Command(
            126,
            rs1=(
                *flags("reset_counters", "reset_snapshot", "snapshot", "configure"),
                bits("index", 6, 4),
                bits("event", 17, 12),
                bits("external", 31),
            ),
        )
