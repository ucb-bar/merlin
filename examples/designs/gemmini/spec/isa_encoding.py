"""Gemmini instruction layouts grouped by the commands that use them."""

from merlin.contracts.isa import rocc
from merlin.contracts.isa.rocc import OperandField, SourceRegisters, bits, flags, halfwords, packed, prefixed, whole, words

from .config import POOL_BITS, ROCC_OPCODE

scratchpad_ids = packed("b_scratchpad", "a_scratchpad", width=2, offset=16)
config_type = bits("config_type", 1, 0)


class GemminiEncoding:
    rocc = rocc.word(ROCC_OPCODE)
    none = SourceRegisters()

    def __init__(self, tile_extent, scratchpad_rows, accumulator_rows):
        if min(tile_extent, scratchpad_rows, accumulator_rows) < 1:
            raise ValueError("tile extent and logical row counts must be positive")
        row_bits = max(1, (max(scratchpad_rows, accumulator_rows) - 1).bit_length())
        count_bits = tile_extent.bit_length()
        self.config = self.Config(row_bits, count_bits)
        self.tiles = self.Tiles(tile_extent, row_bits, count_bits)
        self.matrix = self.MatrixLoop(scratchpad_rows)

    @staticmethod
    def host_pair(rs1, rs2):
        """A whole host register in each of rs1 and rs2."""
        return SourceRegisters(whole(rs1), whole(rs2))

    class Config:
        """CONFIG forms, selected by the low two bits of rs1."""
        execute = SourceRegisters.selected(config_type, 0,
            rs1=(bits("dataflow", 2), bits("activation", 4, 3), bits("strides_only", 7), bits("transpose_a", 8),
                 bits("transpose_b", 9), bits("a_stride", 31, 16), bits("accumulator_scale_bits", 63, 32)),
            rs2=packed(input_shift=32, relu6_shift=16, c_stride=16))
        pool = packed("activation", "pool_stride", "pool_size", "upper_padding", "left_padding",
                      width=POOL_BITS, offset=2)
        shape = packed("pool_out_dim", "pool_out_rows", "pool_out_columns", "out_rows", "out_columns",
                       width=8, offset=24)
        store = SourceRegisters.selected(config_type, 2, rs1=pool + shape,
                                         rs2=words("host_stride_bytes", "accumulator_scale_bits"))
        normalization = SourceRegisters.selected(config_type, 3,
            rs1=(bits("statistics_id", 15, 8), bits("activation_msb", 16), bits("statistics_id_only", 17),
                 bits("constant_type", 18), bits("constant", 63, 32)),
            rs2=words("qb", "qc"))

        def __init__(self, row_bits, count_bits):
            self.load = SourceRegisters.selected(config_type, 1,
                rs1=(bits("shrink", 2), OperandField("state", 3, 2, maximum=2),
                     OperandField("pixel_repeats", 8, count_bits), OperandField("block_stride", 16, row_bits),
                     bits("scale_bits", 63, 32)),
                rs2=(bits("host_stride_bytes", 63, 0),))

    class Tiles:
        def __init__(self, tile_extent, row_bits, count_bits):
            address = (bits("row", row_bits - 1, 0), bits("garbage", row_bits), bits("norm_command", 28, 26),
                       bits("read_full", 29), bits("accumulate", 30), bits("is_accumulator", 31))

            # Moves have seven column bits. Their rows, and both mesh dimensions, are bounded by the tile.
            move = (*address, bits("columns", 38, 32), OperandField("rows", 48, count_bits, maximum=tile_extent))
            mesh = (*address, OperandField("columns", 32, count_bits, maximum=tile_extent),
                    OperandField("rows", 48, count_bits, maximum=tile_extent))

            host = (bits("host_address", 63, 0),)
            source = prefixed("source", move)
            self.move_in = SourceRegisters(host, prefixed("destination", move))
            self.move_out = SourceRegisters(host, source)
            stride = OperandField("stride", 32, 32, unit="scratchpad_row")
            self.store_scratchpad = SourceRegisters((*prefixed("destination", address), stride), source)
            self.compute = SourceRegisters(prefixed("a", mesh), prefixed("b", mesh))
            self.preload = SourceRegisters(prefixed("preload", mesh), prefixed("destination", mesh))

    class MatrixLoop:
        options = (*flags("accumulate", "full_c", "low_d"), bits("activation", 10, 8))
        control = flags("transpose_a", "transpose_b", "residual_add", "skip_load_a", "skip_load_b",
                        "skip_load_d", "skip_execute", "skip_store", "advance_accumulator", "scratchpad_only")
        launch = SourceRegisters(options + scratchpad_ids, (*control, bits("c_scratchpad_address", 63, 32)))
        bounds = SourceRegisters(halfwords("pad_i", "pad_j", "pad_k"), halfwords("max_i", "max_j", "max_k"))

        def __init__(self, scratchpad_rows):
            # A names a row. B's exclusive end may equal scratchpad_rows.
            first = OperandField("a_start", 0, max(1, (scratchpad_rows - 1).bit_length()), unit="scratchpad_row")
            end = OperandField("b_end", 0, scratchpad_rows.bit_length(), unit="scratchpad_row")
            self.scratchpad_bounds = SourceRegisters((first,), (end,))

    class ConvolutionLoop:
        transforms = flags("no_bias", "rotate_weights", "transpose_output_1203", "transpose_weight_1203",
                           "transpose_weight_0132", "transpose_input_3120", "depthwise")
        launch = SourceRegisters((*transforms, bits("max_pixels_per_row", 15, 8), *scratchpad_ids),
                                 (*flags("no_pool", "downsample", "input_dilated"), bits("activation", 4, 3)))

        tensor_shape = SourceRegisters(
            halfwords("batch", "input_rows", "input_channels", "output_channels"),
            packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8))
        pool_bounds = SourceRegisters(
            packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
            halfwords("channels", "columns", "rows", "batches"))
        kernel_bounds = SourceRegisters(
            halfwords("left_padding", "kernel_channels", "kernel_columns", "kernel_rows"),
            packed(input_columns=16, pool_left_padding=8, down_padding=8, up_padding=16, right_padding=16))
        tensor_strides = SourceRegisters(
            packed(kernel_dilation=10, pool_down_padding=11, pool_up_padding=11, pool_right_padding=16,
                   output_rows=16),
            halfwords("output_columns", "output_stride", "weight_stride", "input_stride"))

    class Control:
        flush = SourceRegisters((bits("skip", 0),))
        clock_gate = SourceRegisters((bits("enable", 0),))
        counter = SourceRegisters((*flags("reset_counters", "reset_snapshot", "snapshot", "configure"),
                                   bits("index", 6, 4), bits("event", 17, 12), bits("external", 31)))
