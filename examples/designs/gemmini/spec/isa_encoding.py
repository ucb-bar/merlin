"""Gemmini custom-3 instruction word and RV64 operand layouts."""

from functools import partial

XLEN = 64
COMPUTE_PRELOADED, COMPUTE_ACCUMULATE, PRELOAD = 4, 5, 6


def field(name, offset, width, **constraints):
    return {"name": name, "offset": offset, "width": width, "step": 1, **constraints}


def bits(**slices):
    """Build fields from inclusive high and low bits."""
    result = []
    for name, region in slices.items():
        high, low = (region, region) if isinstance(region, int) else region
        result.append(field(name, low, high - low + 1))
    return tuple(result)


def packed(*names, width=None, offset=0, **widths):
    """Lay out adjacent fields from low to high bits."""
    result = []
    for name, size in [*((name, width) for name in names), *widths.items()]:
        result.append(field(name, offset, size))
        offset += size
    return tuple(result)


def prefixed(prefix, layout):
    return tuple({**part, "name": f"{prefix}_{part['name']}"} for part in layout)


def payload(name, effect, *, registers, selector=None, availability=None, requirement=None):
    result = {
        "name": name,
        "effect": effect,
        "registers": [
            {"register": register, "fields": [part.copy() for part in layout], "width": XLEN}
            for register, layout in registers.items()
        ],
        "selector": selector.copy() if selector is not None else None,
        "requirement": requirement,
    }
    if availability:
        result["availability"] = availability
    return result


def config_payload(name, config_type, *, rs1, rs2):
    selector = {"register": "rs1", "field": "config_type", "value": config_type}
    return partial(payload, name, registers={"rs1": bits(config_type=(1, 0)) + rs1, "rs2": rs2},
                   selector=selector)


flags = partial(packed, width=1)
halfwords = partial(packed, width=16)
words = partial(packed, width=32)
scratchpad_ids = packed("b_scratchpad", "a_scratchpad", width=2, offset=16)


class GemminiEncoding:
    custom_3 = 0x7B
    funct_shift = 25
    word_mask = (0x7F << funct_shift) | 0x7F
    word_operands = bits(rd=(11, 7), xs2=12, xs1=13, xd=14, rs1=(19, 15), rs2=(24, 20))

    @classmethod
    def instruction(cls, mnemonic, funct, forms, priority):
        """Combine the custom-3 instruction word with host register payloads."""
        operands = [part.copy() for part in cls.word_operands]
        word_fields = {part["name"]: part for part in operands}
        registers = []
        for name, flag, access in (("rd", "xd", "write"), ("rs1", "xs1", "read"), ("rs2", "xs2", "read")):
            part = word_fields[name]
            registers.append({
                "field": name, "register_file": "host_gpr", "offset": part["offset"], "width": part["width"],
                "access": access, "span": 1, "hardwired_zero": True, "wait_for_readers": True,
                "enable": {"field": flag, "offset": word_fields[flag]["offset"]},
            })
        return {
            "id": mnemonic, "encoding": "word", "width": 32,
            "mask": cls.word_mask, "match": (funct << cls.funct_shift) | cls.custom_3,
            "operands": operands, "operand_domains": [], "priority": priority,
            "register_operands": registers, "payloads": list(forms),
        }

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
        execute = config_payload("execute", 0,
            rs1=bits(dataflow=2, activation=(4, 3), strides_only=7, transpose_a=8, transpose_b=9,
                     a_stride=(31, 16), accumulator_scale_bits=(63, 32)),
            rs2=packed(input_shift=32, relu6_shift=16, c_stride=16))

        def __init__(self, row_bits, count_bits):
            state = field("state", 3, 2, maximum=2)
            repeats = field("pixel_repeats", 8, count_bits)
            stride = field("block_stride", 16, row_bits)
            self.load = config_payload("load", 1,
                rs1=bits(shrink=2) + (state, repeats, stride) + bits(scale_bits=(63, 32)),
                rs2=bits(host_stride_bytes=(63, 0)))

        pool = packed("activation", "pool_stride", "pool_size", "upper_padding", "left_padding", width=2, offset=2)
        shape = packed("pool_out_dim", "pool_out_rows", "pool_out_columns", "out_rows", "out_columns", width=8, offset=24)
        store = config_payload("store", 2, rs1=pool + shape, rs2=words("host_stride_bytes", "accumulator_scale_bits"))

        normalization = config_payload("normalization", 3,
            rs1=bits(statistics_id=(15, 8), activation_msb=16, statistics_id_only=17, constant_type=18, constant=(63, 32)),
            rs2=words("qb", "qc"))

    class Tiles:
        def __init__(self, tile_extent, row_bits, count_bits):
            address = bits(row=(row_bits - 1, 0), garbage=row_bits, norm_command=(28, 26),
                           read_full=29, accumulate=30, is_accumulator=31)

            # Moves have seven column bits. Mesh dimensions are bounded by the tile.
            move_shape = bits(columns=(38, 32)) + packed(rows=count_bits, offset=48)
            move = address + move_shape
            columns = field("columns", 32, count_bits, maximum=tile_extent)
            rows = field("rows", 48, count_bits, maximum=tile_extent)
            mesh = address + (columns, rows)

            host = bits(host_address=(63, 0))
            source = prefixed("source", move)
            self.move_in = dict(rs1=host, rs2=prefixed("destination", move))
            self.move_out = dict(rs1=host, rs2=source)
            stride = field("stride", 32, 32, unit="scratchpad_row")
            self.store_scratchpad = dict(rs1=prefixed("destination", address) + (stride,), rs2=source)
            self.compute = dict(rs1=prefixed("a", mesh), rs2=prefixed("b", mesh))
            self.preload = dict(rs1=prefixed("preload", mesh), rs2=prefixed("destination", mesh))

    class MatrixLoop:
        options = flags("accumulate", "full_c", "low_d") + bits(activation=(10, 8))
        control = flags("transpose_a", "transpose_b", "residual_add", "skip_load_a", "skip_load_b",
                        "skip_load_d", "skip_execute", "skip_store", "advance_accumulator", "scratchpad_only")
        launch = dict(rs1=options + scratchpad_ids, rs2=control + bits(c_scratchpad_address=(63, 32)))
        bounds = dict(rs1=halfwords("pad_i", "pad_j", "pad_k"), rs2=halfwords("max_i", "max_j", "max_k"))

        def __init__(self, scratchpad_rows):
            # A names a row. B's exclusive end may equal scratchpad_rows.
            first = field("a_start", 0, max(1, (scratchpad_rows - 1).bit_length()), unit="scratchpad_row")
            end = field("b_end", 0, scratchpad_rows.bit_length(), unit="scratchpad_row")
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
