"""RoCC register payload layouts for MX-Gemmini."""

from functools import partial

from merlin.contracts import fields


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

XLEN = 64
BOUNDS = (("i", 0, 16), ("j", 16, 16), ("k", 32, 16))


def whole(field):
    return ((field, 0, XLEN),)


def packed(*names, width, offset=0):
    """Lay out equal-width fields from low to high bits."""
    return tuple((name, offset + index * width, width) for index, name in enumerate(names))


def prefixed(prefix, layout):
    return tuple((f"{prefix}_{name}", *rest) for name, *rest in layout)


def payload(name, effect, *, registers, selector=None, availability=None, requirement=None):
    """One rs1/rs2 interpretation of a RoCC command."""
    result = {
        "name": name,
        "effect": effect,
        "registers": [{"register": register, "fields": fields(layout), "width": XLEN}
                      for register, layout in registers.items()],
        "selector": dict(selector) if selector is not None else None,
        "requirement": requirement,
    }
    if availability:
        result["availability"] = availability
    return result


def config_payload(name, config_type, *, rs1, rs2):
    """A CONFIG form selected by the low two bits of rs1."""
    selector = {"register": "rs1", "field": "config_type", "value": config_type}
    return partial(payload, name, registers={"rs1": (("config_type", 0, 2),) + rs1, "rs2": rs2},
                   selector=selector)


class MxGemminiEncoding:
    funct_shift = 25
    word_operands = fields([("rd", 7, 5), ("xs2", 12, 1), ("xs1", 13, 1), ("xd", 14, 1),
                            ("rs1", 15, 5), ("rs2", 20, 5)])

    def __init__(self, row_bits, opcode):
        if row_bits not in (14, 15) or opcode not in (0x7B, 0x5B):
            raise ValueError("unsupported MX row-address width or RoCC opcode")
        self.opcode = opcode
        self.tiles = self.Tiles(row_bits)
        self.vector = self.Vector(row_bits)

    def instruction(self, mnemonic, funct, forms, priority):
        """Combine the RoCC instruction word with host register payloads."""
        operands = [dict(part) for part in self.word_operands]
        word = {part["name"]: part for part in operands}
        registers = [
            {"field": name, "register_file": "host_gpr", "offset": word[name]["offset"],
             "width": word[name]["width"], "access": access, "span": 1, "hardwired_zero": True,
             "wait_for_readers": True, "enable": {"field": flag, "offset": word[flag]["offset"]}}
            for name, flag, access in (("rd", "xd", "write"), ("rs1", "xs1", "read"), ("rs2", "xs2", "read"))
        ]
        return {
            "id": mnemonic, "encoding": "word", "width": 32,
            "mask": (0x7F << self.funct_shift) | 0x7F, "match": (funct << self.funct_shift) | self.opcode,
            "operands": operands, "operand_domains": [], "priority": priority,
            "register_operands": registers, "payloads": list(forms),
        }

    @staticmethod
    def host_register_pair(rs1_field, rs2_field):
        return dict(rs1=whole(rs1_field), rs2=whole(rs2_field))

    class Config:
        execute = config_payload(
            "execute", 0,
            rs1=(("ws", 2, 1), ("activation", 3, 2), ("lut", 5, 1), ("alt_format", 6, 1),
                 ("strides_only", 7, 1), ("transpose_a", 8, 1), ("transpose_b", 9, 1),
                 ("a_format", 10, FORMAT_SELECTOR_BITS), ("b_format", 12, FORMAT_SELECTOR_BITS),
                 ("out_format", 14, FORMAT_SELECTOR_BITS), ("a_stride", 16, 15),
                 ("weight_alt_xor", 31, 1), ("scale", 32, 32)),
            rs2=(("shift", 0, 32), ("relu6_shift", 32, 16), ("c_stride", 48, 16)),
        )
        load = config_payload(
            "load", 1,
            rs1=(("shrunk", 2, 1), ("stream", 3, 2), ("pixel_repeats", 8, 8),
                 ("block_stride", 16, 16), ("scale", 32, 32)),
            rs2=(("byte_stride", 0, 64),),
        )
        store = config_payload(
            "store", 2,
            rs1=(("activation", 2, 2), ("pool_stride", 4, 2), ("pool_size", 6, 2), ("up_pad", 8, 2),
                 ("left_pad", 10, 2), ("pool_out_dim", 24, 8), ("pool_rows", 32, 8),
                 ("pool_cols", 40, 8), ("out_rows", 48, 8), ("out_cols", 56, 8)),
            rs2=(("byte_stride", 0, 32), ("scale", 32, 32)),
        )
        normalization = config_payload(
            "norm", 3,
            rs1=(("stat_id", 8, 8), ("act_msb", 16, 1), ("stat_id_only", 17, 1),
                 ("q_const_type", 18, 1), ("q_const", 32, 32)),
            rs2=(("qb", 0, 32), ("qc", 32, 32)),
        )

    class Tiles:
        # A local address names a row, then the garbage, normalization, read-full,
        # accumulate and accumulator bits of the selected RTL (LocalAddr.scala).
        def __init__(self, row_bits):
            address = (("row", 0, row_bits), ("garbage", row_bits, 1), ("norm_command", 26, 3),
                       ("read_full", 29, 1), ("accumulate", 30, 1), ("is_accumulator", 31, 1))
            # Moves carry seven column and six row bits; the mesh takes five of each.
            move = address + (("columns", 32, 7), ("rows", 48, 6))
            mesh = address + (("columns", 32, 5), ("rows", 48, 5))
            # A store names its MX output chunk and whether the tile is reused.
            source = prefixed("source", move) + (("mx_chunk_id", 54, 3), ("reuse_tiled", 57, 1))

            host = whole("host_address")
            self.move_in = dict(rs1=host, rs2=prefixed("destination", move))
            self.move_out = dict(rs1=host, rs2=source)
            self.compute = dict(rs1=prefixed("a", mesh), rs2=prefixed("b", mesh))
            self.preload = dict(rs1=prefixed("preload", mesh), rs2=prefixed("destination", mesh))
            self.store_scratchpad = dict(
                rs1=prefixed("destination", address) + (("stride", 32, 32),),
                rs2=source,
            )

    class MatrixLoop:
        launch = dict(
            rs1=(("accumulate", 0, 1), ("full_c", 1, 1), ("low_d", 2, 1), ("activation", 8, 3),
                 ("b_half", 16, 2), ("a_half", 18, 2)),
            rs2=(("transpose_a", 0, 1), ("transpose_b", 1, 1), ("resadd", 2, 1), ("skip_stages", 3, 5),
                 ("inc_acc_address", 8, 1), ("spad_only", 9, 1), ("reuse_tiled", 10, 1),
                 ("lut_per_k_block", 12, 1), ("c_spad_row", 32, 32)),
        )
        bounds = dict(rs1=prefixed("pad", BOUNDS), rs2=BOUNDS)

    class ConvolutionLoop:
        launch = dict(
            rs1=(("no_bias", 0, 1), ("rotate_weights", 1, 1), ("transpose_output", 2, 1),
                 ("transpose_weights_1203", 3, 1), ("transpose_weights_0132", 4, 1), ("transpose_input", 5, 1),
                 ("depthwise", 6, 1), ("pixels_per_row", 8, 8), ("b_half", 16, 2), ("a_half", 18, 2)),
            rs2=(("no_pool", 0, 1), ("downsample", 1, 1), ("input_dilated", 2, 1), ("activation", 3, 2)),
        )
        tensor_shape = dict(
            rs1=packed("batch", "input_rows", "input_channels", "output_channels", width=16),
            rs2=(*packed("output_rows", "pool_output_rows", "output_columns", width=16),
                 ("stride", 48, 8), ("padding", 56, 8)),
        )
        pool_bounds = dict(
            rs1=(("pool_padding", 0, 8), ("pool_stride", 8, 8), ("pool_size", 16, 16),
                 ("pool_output_columns", 32, 16), ("kernel_size", 48, 16)),
            rs2=packed("channels", "columns", "rows", "batches", width=16),
        )
        kernel_bounds = dict(
            rs1=packed("left_pad", "kernel_channels", "kernel_cols", "kernel_rows", width=16),
            rs2=(("input_cols", 0, 16), ("pool_left_pad", 16, 8), ("down_pad", 24, 8),
                 ("up_pad", 32, 16), ("right_pad", 48, 16)),
        )
        tensor_strides = dict(
            rs1=(("kernel_dilation", 0, 10), ("pool_down_pad", 10, 11), ("pool_up_pad", 21, 11),
                 ("pool_right_pad", 32, 16), ("output_rows", 48, 16)),
            rs2=packed("output_cols", "output_stride", "weight_stride", "input_stride", width=16),
        )

    class Control:
        flush = dict(rs1=(("skip", 0, 1),))
        clock_gate = dict(rs1=(("enable", 0, 1),))
        counter = dict(
            rs1=(("reset_counters", 0, 1), ("reset_snapshot", 1, 1), ("snapshot", 2, 1), ("configure", 3, 1),
                 ("counter", 4, 3), ("event", 12, 6), ("external", 31, 1)),
        )

    class ScaleMemory:
        configure = dict(
            rs1=(("dram", 0, 33), ("i", 33, 9), ("j", 42, 9), ("k", 51, 9), ("act_half", 60, 1),
                 ("weight_half", 61, 1), ("counter_reset", 62, 1), ("resident", 63, 1)),
            rs2=(("lut_log2_rows", 0, 16), ("wait", 16, 1), ("managed", 17, 1), ("act_in_place", 18, 1)),
        )
        load_scales = dict(
            rs1=(("dram", 0, 40), ("pitch", 40, 24)),
            rs2=(("row_bytes", 0, 32), ("select", 32, 1),
                 ("destination", 33, 13), ("rows", 46, 8), ("gated", 54, 1)),
        )
        read_bf16 = dict(
            rs1=whole("dram"),
            rs2=(("bf16_offset", 0, 32), ("bf16_count", 32, 32)),
        )
        load_lut = dict(
            rs1=whole("dram"),
            rs2=(("books", 0, 32), ("bank", 32, 2), ("entry_bits", 34, 6)),
        )
        format = dict(
            rs1=(("a", 0, 3), ("b", 3, 3), ("output", 6, 3)),
            rs2=(("a_base", 0, 8), ("b_base", 8, 8), ("output_base", 16, 8)),
        )

    class MixedPrecisionLoop:
        select_b = dict(
            rs1=whole("b"),
            rs2=(("stride", 0, 62), ("alt", 62, 1), ("direct_fp6", 63, 1)),
        )
        select_a = dict(
            rs1=whole("a"),
            rs2=(("alt", 62, 1), ("direct_fp6", 63, 1)),
        )

    class Vector:
        def __init__(self, row_bits):
            f = row_bits
            self.execute = dict(
                rs1=(("src1", 0, f), ("src2", f, f), ("dst", 2 * f, f), ("rows", 3 * f, VECTOR_ROWS_BITS)),
                rs2=(("op", 0, VPU_SELECTOR_BITS), ("broadcast", 4, 1),
                     ("row_length", 5, VECTOR_ROW_LENGTH_BITS), ("immediate", 16, BF16_BITS)),
            )
            self.requantize = dict(
                rs1=(("src", 0, f), ("dst", f, f), ("tiled", 2 * f, 1), ("resident", 2 * f + 1, 1),
                     ("scale_dram", 2 * f + 2, min(33, 62 - 2 * f))),
                rs2=(("m", 0, 16), ("n", 16, 16), ("fp4", 32, 1), ("lut", 33, 1),
                     ("fp6", 34, 1), ("alt", 35, 1), ("lut_log2_rows", 36, 5)),
            )
