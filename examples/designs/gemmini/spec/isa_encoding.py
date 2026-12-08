"""Gemmini custom-3 instruction word and RV64 operand layouts."""

from functools import partial

from lib.protocols.rocc import ROCC_WORD, WORD_OPERANDS
from spec.dsl.intent.formats import OperandField, OperandLayout
from spec.dsl.intent.isa import InstructionForm, RegisterPayloadFormat, SelectedPayload

XLEN = 64
COMPUTE_PRELOADED, COMPUTE_ACCUMULATE, PRELOAD = 4, 5, 6

bits = OperandField.slices                         # inclusive (high, low)
packed = OperandField.packed                       # fields in low-to-high order
flags = partial(packed, width=1)
halfwords = partial(packed, width=16)
words = partial(packed, width=32)
scratchpad_ids = packed("b_scratchpad", "a_scratchpad", width=2, offset=16)


class GemminiEncoding:
    rocc_word = InstructionForm(ROCC_WORD, WORD_OPERANDS, fixed={"opcode": 0x7B})
    host_registers = RegisterPayloadFormat(XLEN)

    def __init__(self, tile_extent, scratchpad_rows, accumulator_rows):
        if min(tile_extent, scratchpad_rows, accumulator_rows) < 1:
            raise ValueError("tile extent and logical row counts must be positive")
        row_bits = max(1, (max(scratchpad_rows, accumulator_rows) - 1).bit_length())
        count_bits = tile_extent.bit_length()
        self.config = self.Config(row_bits, count_bits)
        self.tiles = self.Tiles(tile_extent, row_bits, count_bits)
        self.matrix = self.MatrixLoop(scratchpad_rows)

    @staticmethod
    def host_register_pair(rs1_field, rs2_field):
        return dict(rs1=packed(rs1_field, width=XLEN), rs2=packed(rs2_field, width=XLEN))

    class Config:
        config_type = SelectedPayload(XLEN, "rs1", OperandField.bits("config_type", 1, 0)).mapping
        execute = config_type("execute", 0,
            rs1=bits(dataflow=2, activation=(4, 3), strides_only=7, transpose_a=8, transpose_b=9,
                     a_stride=(31, 16), accumulator_scale_bits=(63, 32)),
            rs2=packed(input_shift=32, relu6_shift=16, c_stride=16))

        def __init__(self, row_bits, count_bits):
            state = OperandField.bits("state", 4, 3, maximum=2)
            repeats = OperandField("pixel_repeats", 8, count_bits)
            stride = OperandField("block_stride", 16, row_bits)
            self.load = self.config_type("load", 1,
                rs1=bits(shrink=2) + (state, repeats, stride) + bits(scale_bits=(63, 32)),
                rs2=bits(host_stride_bytes=(63, 0)))

        pool = packed("activation", "pool_stride", "pool_size", "upper_padding", "left_padding", width=2, offset=2)
        shape = packed("pool_out_dim", "pool_out_rows", "pool_out_columns", "out_rows", "out_columns", width=8, offset=24)
        store = config_type("store", 2, rs1=pool + shape, rs2=words("host_stride_bytes", "accumulator_scale_bits"))

        normalization = config_type("normalization", 3,
            rs1=bits(statistics_id=(15, 8), activation_msb=16, statistics_id_only=17, constant_type=18, constant=(63, 32)),
            rs2=words("qb", "qc"))

    class Tiles:
        def __init__(self, tile_extent, row_bits, count_bits):
            address = bits(row=(row_bits - 1, 0), garbage=row_bits, norm_command=(28, 26),
                           read_full=29, accumulate=30, is_accumulator=31)

            # Moves have seven column bits. Mesh dimensions are bounded by the tile.
            move_shape = bits(columns=(38, 32)) + packed(rows=count_bits, offset=48)
            move = OperandLayout(address + move_shape)
            columns = OperandField("columns", 32, count_bits, maximum=tile_extent)
            rows = OperandField("rows", 48, count_bits, maximum=tile_extent)
            mesh = OperandLayout(address + (columns, rows))

            host = bits(host_address=(63, 0))
            source = move.prefixed("source")
            self.move_in = dict(rs1=host, rs2=move.prefixed("destination"))
            self.move_out = dict(rs1=host, rs2=source)
            stride = OperandField.bits("stride", 63, 32, unit="scratchpad_row")
            self.store_scratchpad = dict(rs1=OperandLayout(address).prefixed("destination") + (stride,), rs2=source)
            self.compute = dict(rs1=mesh.prefixed("a"), rs2=mesh.prefixed("b"))
            self.preload = dict(rs1=mesh.prefixed("preload"), rs2=mesh.prefixed("destination"))

    class MatrixLoop:
        options = flags("accumulate", "full_c", "low_d") + bits(activation=(10, 8))
        control = flags("transpose_a", "transpose_b", "residual_add", "skip_load_a", "skip_load_b",
                        "skip_load_d", "skip_execute", "skip_store", "advance_accumulator", "scratchpad_only")
        launch = dict(rs1=options + scratchpad_ids, rs2=control + bits(c_scratchpad_address=(63, 32)))
        bounds = dict(rs1=halfwords("pad_i", "pad_j", "pad_k"), rs2=halfwords("max_i", "max_j", "max_k"))

        def __init__(self, scratchpad_rows):
            # A names a row. B's exclusive end may equal scratchpad_rows.
            first = OperandField("a_start", 0, max(1, (scratchpad_rows - 1).bit_length()), unit="scratchpad_row")
            end = OperandField("b_end", 0, scratchpad_rows.bit_length(), unit="scratchpad_row")
            self.scratchpad_bounds = dict(rs1=(first,), rs2=(end,))

    class ConvolutionLoop:
        transforms = flags("no_bias", "rotate_weights", "transpose_output_1203", "transpose_weight_1203",
                           "transpose_weight_0132", "transpose_input_3120", "depthwise")
        launch = dict(rs1=transforms + bits(max_pixels_per_row=(15, 8)) + scratchpad_ids,
                      rs2=flags("no_pool", "downsample", "input_dilated") + bits(activation=(4, 3)))

        tensor_shape = dict(rs1=halfwords("batch", "input_rows", "input_channels", "output_channels"),
                            rs2=packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8))
        pool_bounds = dict(rs1=packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
                           rs2=halfwords("channels", "columns", "rows", "batches"))
        kernel_bounds = dict(rs1=halfwords("left_padding", "kernel_channels", "kernel_columns", "kernel_rows"),
                             rs2=packed(input_columns=16, pool_left_padding=8, down_padding=8, up_padding=16, right_padding=16))
        tensor_strides = dict(rs1=packed(kernel_dilation=10, pool_down_padding=11, pool_up_padding=11,
                                         pool_right_padding=16, output_rows=16),
                              rs2=halfwords("output_columns", "output_stride", "weight_stride", "input_stride"))

    class Control:
        flush = dict(rs1=bits(skip=0))
        clock_gate = dict(rs1=bits(enable=0))
        counter = dict(rs1=flags("reset_counters", "reset_snapshot", "snapshot", "configure")
                           + bits(index=(6, 4), event=(17, 12), external=31))
