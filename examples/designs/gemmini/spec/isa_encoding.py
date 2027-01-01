"""Gemmini RoCC encoding. Each Command starts with the seven-bit funct value.

bits(name, high, low) includes both ends. packed() lists fields from low
to high. An omitted register is unused. The ISA defines command behavior.
"""

from merlin.contracts.isa import rocc as layout
from merlin.contracts.isa.fields import BitLayout, bits, packed
from merlin.contracts.isa.rocc import Command, SourceRegisters, registers, whole

from .config import CONFIG as cfg
from .config import POOL_BITS, ROCC_OPCODE, XLEN
from .nums import Element

ROW_BITS = max(1, cfg.scratchpad.address_bits, cfg.accumulator.address_bits)
COUNT_BITS = cfg.mesh_dim.bit_length()
MOVE_COL_BITS = max(cfg.dma.max_bytes // (Element.bits // 8), cfg.mesh_dim).bit_length()
SCRATCHPAD_IDS = packed("b_scratchpad", "a_scratchpad", width=2, offset=16)


class LocalAddress(BitLayout):
    row            = bits(0, width=ROW_BITS)
    garbage        = bits(ROW_BITS)
    norm_command   = bits(28, 26)
    read_full      = bits(29)
    accumulate     = bits(30)
    is_accumulator = bits(31)

    # The comparator ignores the normalization command.
    compare = row, garbage, read_full, accumulate, is_accumulator


class MeshTile(LocalAddress):
    columns = bits(32, width=COUNT_BITS, maximum=cfg.mesh_dim)
    rows    = bits(48, width=COUNT_BITS, maximum=cfg.mesh_dim)
    # gemmini.h passes GARBAGE_ADDR for an absent mesh operand. Transfers require zero padding.
    absent  = 0xFFFFFFFF


class TransferTile(LocalAddress):
    columns = bits(32, width=MOVE_COL_BITS)
    rows    = MeshTile.rows


MoveIn  = registers(host_address=whole, destination=TransferTile)
MoveOut = registers(host_address=whole, source=TransferTile)
Compute = registers(a=MeshTile, b=MeshTile)
Preload = registers(preload=MeshTile, destination=MeshTile)


class GemminiEncoding:
    """A RoCC word selects a command. CONFIG also checks the low two bits of rs1."""

    rocc = layout.word(ROCC_OPCODE, xlen=XLEN, local=MeshTile)

    class Config:
        selector = bits("config_type", 1, 0)
        execute = SourceRegisters.selected(selector, 0,
            rs1=(
                *packed(dataflow=1, activation=2, offset=2),
                *packed(strides_only=1, transpose_a=1, transpose_b=1, offset=7),
                *packed(a_stride=16, accumulator_scale_bits=32, offset=16),
            ),
            rs2=packed(input_shift=32, relu6_shift=16, c_stride=16),
        )
        load = SourceRegisters.selected(selector, 1,
            rs1=(
                bits("shrink", 2),
                bits("state", 4, 3, maximum=2),
                bits("pixel_repeats", 8, width=COUNT_BITS),
                bits("block_stride", 16, width=ROW_BITS),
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
            selector, 2, rs1=pool + shape, rs2=packed(host_stride_bytes=32, accumulator_scale_bits=32),
        )
        normalization = SourceRegisters.selected(selector, 3,
            rs1=(
                *packed(statistics_id=8, activation_msb=1, statistics_id_only=1, constant_type=1, offset=8),
                bits("constant", 63, 32),
            ),
            rs2=packed(qb=32, qc=32),
        )

    CONFIG = Command(0, Config, rtl="CONFIG_CMD")

    MVIN2      = Command(1, MoveIn, rtl="LOAD2_CMD")
    MVIN       = Command(2, MoveIn, rtl="LOAD_CMD")
    MVIN3      = Command(14, MoveIn, rtl="LOAD3_CMD")
    MVOUT      = Command(3, MoveOut, rtl="STORE_CMD")
    STORE_SPAD = Command(
        23, rtl="STORE_SPAD_CMD",
        rs1=(*registers(destination=LocalAddress).fields, bits("stride", 63, 32, unit="scratchpad_row")),
        rs2=MoveOut.rs2,
    )

    COMPUTE_PRELOADED  = Command(4, Compute, rtl="COMPUTE_AND_FLIP_CMD")
    COMPUTE_ACCUMULATE = Command(5, Compute, rtl="COMPUTE_AND_STAY_CMD")
    PRELOAD            = Command(6, Preload, rtl="PRELOAD_CMD")

    class MatrixLoop:
        """Hardware-controlled matrix or residual loop. B's end is exclusive."""

        options = (*packed(accumulate=1, full_c=1, low_d=1), bits("activation", 10, 8))
        control = packed(
            transpose_a=1, transpose_b=1, residual_add=1,
            skip_load_a=1, skip_load_b=1, skip_load_d=1, skip_execute=1, skip_store=1,
            advance_accumulator=1, scratchpad_only=1,
        )
        counts = packed(i=16, j=16, k=16)

        LOOP_WS = Command(
            8, description="Launch a weight-stationary matrix or residual loop.",
            rs1=options + SCRATCHPAD_IDS,
            rs2=(*control, bits("c_scratchpad_address", 63, 32)),
        )
        LOOP_WS_CONFIG_BOUNDS = Command(
            9, registers(pad=counts, max=counts), port="bounds", description="Set matrix tile counts and padding.",
        )
        LOOP_WS_CONFIG_ADDRS_AB   = Command.pair(10, "a_address", "b_address", port="operands")
        LOOP_WS_CONFIG_ADDRS_DC   = Command.pair(11, "d_address", "c_address", port="result")
        LOOP_WS_CONFIG_STRIDES_AB = Command.pair(12, "a_stride", "b_stride", port="operand_strides")
        LOOP_WS_CONFIG_STRIDES_DC = Command.pair(13, "d_stride", "c_stride", port="result_stride")

        first_bits = max(1, cfg.scratchpad.address_bits)
        end_bits = cfg.scratchpad.rows.bit_length()
        LOOP_WS_CONFIG_SPAD_AB = Command(
            24, description="Set local A start and exclusive B end.",
            rs1=(bits("a_start", 0, width=first_bits, unit="scratchpad_row"),),
            rs2=(bits("b_end", 0, width=end_bits, unit="scratchpad_row"),),
        )
        LOOP_WS_CONFIG_SPAD_C = Command(
            25, SourceRegisters(), description="Consume the selector.",
            reserved="This selector has no payload or configuration update.",
        )

    class ConvolutionLoop:
        """Word 1 describes the whole image. Words 2 through 4 bound the current tile."""

        transforms = packed(
            no_bias=1, rotate_weights=1, transpose_output_1203=1, transpose_weight_1203=1,
            transpose_weight_0132=1, transpose_input_3120=1, depthwise=1,
        )
        LOOP_CONV_WS = Command(
            15, description="Launch a weight-stationary convolution.",
            rs1=(*transforms, bits("max_pixels_per_row", 15, 8), *SCRATCHPAD_IDS),
            rs2=packed(no_pool=1, downsample=1, input_dilated=1, activation=2),
        )
        LOOP_CONV_WS_CONFIG_1 = Command(
            16, port="image", description="Set tensor geometry.",
            rs1=packed(batch=16, input_rows=16, input_channels=16, output_channels=16),
            rs2=packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8),
        )
        LOOP_CONV_WS_CONFIG_2 = Command(
            17, port="tile", description="Set pooling geometry and loop bounds.",
            rs1=packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
            rs2=packed(channels=16, columns=16, rows=16, batches=16),
        )
        LOOP_CONV_WS_CONFIG_3 = Command(
            18, port="kernel", description="Set kernel bounds and input padding.",
            rs1=packed(left_padding=16, kernel_channels=16, kernel_columns=16, kernel_rows=16),
            rs2=packed(input_columns=16, pool_left_padding=8, down_padding=8, up_padding=16, right_padding=16),
        )
        LOOP_CONV_WS_CONFIG_4 = Command(
            19, port="strides", description="Set bounds, dilation and tensor strides.",
            rs1=packed(
                kernel_dilation=10, pool_down_padding=11, pool_up_padding=11,
                pool_right_padding=16, output_rows=16,
            ),
            rs2=packed(output_columns=16, output_stride=16, weight_stride=16, input_stride=16),
        )
        LOOP_CONV_WS_CONFIG_5 = Command.pair(20, "weight_address", "output_address", port="outputs")
        LOOP_CONV_WS_CONFIG_6 = Command.pair(21, "bias_address", "input_address", port="inputs")

    FLUSH      = Command(7, rs1=(bits("skip", 0),), rtl="FLUSH_CMD")
    CLKGATE_EN = Command(22, rs1=(bits("enable", 0),))
    COUNTER_OP = Command(126, rs1=(
        *packed(reset_counters=1, reset_snapshot=1, snapshot=1, configure=1),
        bits("index", 6, 4), bits("event", 17, 12), bits("external", 31),
    ))
