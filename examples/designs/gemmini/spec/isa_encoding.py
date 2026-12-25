"""Gemmini instruction layouts grouped by the commands that use them."""

from dataclasses import dataclass, replace

from .config import POOL_BITS, ROCC_OPCODE, XLEN

RELU = 1  # activation selectors above it (layer norm, iGELU, softmax) need a normalizer, which this design lacks


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of the instruction word or a source register."""
    name: str
    offset: int
    width: int
    unit: str | None = None
    maximum: int | None = None

    @classmethod
    def bits(cls, name, high, low=None, *, unit=None, maximum=None):
        """Inclusive (high, low) bits. A single bit omits low."""
        low = high if low is None else low
        return cls(name, low, high - low + 1, unit, maximum)

    def renamed(self, name):
        return replace(self, name=name)

    def record(self):
        extra = {key: value for key, value in (("unit", self.unit), ("maximum", self.maximum)) if value is not None}
        return {"name": self.name, "offset": self.offset, "width": self.width, "step": 1, **extra}


bits = OperandField.bits


def packed(*names, width=None, offset=0, **widths):
    """Adjacent fields from low to high bits: equal-width names, then named widths."""
    fields = []
    for name, size in [*((name, width) for name in names), *widths.items()]:
        fields.append(OperandField(name, offset, size))
        offset += size
    return tuple(fields)


def bounded(layout, **maxima):
    """Limit the named fields to the largest value the hardware accepts."""
    if missing := maxima.keys() - {field.name for field in layout}:
        raise ValueError(f"no field to bound: {sorted(missing)}")
    return tuple(replace(field, maximum=maxima.get(field.name, field.maximum)) for field in layout)


def prefixed(prefix, layout):
    return tuple(field.renamed(f"{prefix}_{field.name}") for field in layout)


def whole(name):
    """A field spanning the whole source register."""
    return (OperandField(name, 0, XLEN),)


@dataclass(frozen=True)
class SourceRegisters:
    """The fields a command reads from rs1 and rs2. A register left as None is not read.

    A command with several forms tells them apart by a `selector` field of rs1.
    """
    rs1: tuple | None = None
    rs2: tuple | None = None
    selector: tuple | None = None

    @classmethod
    def selected(cls, field, value, *, rs1, rs2):
        return cls((field, *rs1), rs2, (field.name, value))

    def records(self):
        return [{"register": name, "fields": [field.record() for field in layout], "width": XLEN}
                for name, layout in (("rs1", self.rs1), ("rs2", self.rs2)) if layout is not None]

    def selector_record(self):
        return None if self.selector is None else {"register": "rs1", "field": self.selector[0],
                                                   "value": self.selector[1]}


@dataclass(frozen=True)
class HostRegister:
    """A host register named by the word, read or written when its enable bit is set."""
    field: OperandField
    access: str
    enable: OperandField

    def record(self):
        return {"field": self.field.name, "register_file": "host_gpr", "offset": self.field.offset,
                "width": self.field.width, "access": self.access, "span": 1, "hardwired_zero": True,
                "wait_for_readers": True, "enable": {"field": self.enable.name, "offset": self.enable.offset}}


@dataclass(frozen=True)
class InstructionForm:
    """A RoCC word: the opcode, the funct selector, and the host registers it names."""
    opcode: int
    selector: OperandField
    registers: tuple

    def operands(self):
        fields = [field for register in self.registers for field in (register.field, register.enable)]
        return sorted(fields, key=lambda field: field.offset)

    def word(self, funct):
        """Mask and match for one funct value."""
        field = self.selector
        if not 0 <= funct < 1 << field.width:
            raise ValueError(f"funct {funct} does not fit its field")
        return ((1 << field.width) - 1) << field.offset | 0x7F, funct << field.offset | self.opcode


def flags(*names):
    return packed(*names, width=1)


def halfwords(*names):
    return packed(*names, width=16)


def words(*names):
    return packed(*names, width=32)


scratchpad_ids = packed("b_scratchpad", "a_scratchpad", width=2, offset=16)
config_type = bits("config_type", 1, 0)


class GemminiEncoding:
    rocc = InstructionForm(ROCC_OPCODE, bits("funct", 31, 25), (
        HostRegister(bits("rd", 11, 7), "write", bits("xd", 14)),
        HostRegister(bits("rs1", 19, 15), "read", bits("xs1", 13)),
        HostRegister(bits("rs2", 24, 20), "read", bits("xs2", 12)),
    ))
    none = SourceRegisters()

    def __init__(self, tile_extent, scratchpad_rows, accumulator_rows, *, move_columns, accumulator_bits):
        if min(tile_extent, scratchpad_rows, accumulator_rows) < 1:
            raise ValueError("tile extent and logical row counts must be positive")
        row_bits = max(1, (max(scratchpad_rows, accumulator_rows) - 1).bit_length())
        count_bits = tile_extent.bit_length()
        self.config = self.Config(row_bits, count_bits, accumulator_bits)
        self.tiles = self.Tiles(tile_extent, row_bits, count_bits, move_columns)
        self.matrix = self.MatrixLoop(scratchpad_rows)

    @staticmethod
    def host_pair(rs1, rs2):
        """A whole host register in each of rs1 and rs2."""
        return SourceRegisters(whole(rs1), whole(rs2))

    class Config:
        """CONFIG forms, selected by the low two bits of rs1."""
        pool = bounded(packed("activation", "pool_stride", "pool_size", "upper_padding", "left_padding",
                              width=POOL_BITS, offset=2), activation=RELU)
        shape = packed("pool_out_dim", "pool_out_rows", "pool_out_columns", "out_rows", "out_columns",
                       width=8, offset=24)
        store = SourceRegisters.selected(config_type, 2, rs1=pool + shape,
                                         rs2=words("host_stride_bytes", "accumulator_scale_bits"))
        normalization = SourceRegisters.selected(config_type, 3,
            rs1=(bits("statistics_id", 15, 8), bits("activation_msb", 16), bits("statistics_id_only", 17),
                 bits("constant_type", 18), bits("constant", 63, 32)),
            rs2=words("qb", "qc"))

        def __init__(self, row_bits, count_bits, accumulator_bits):
            # The shift register holds log2(accumulator width) bits. A larger shift would lose its high bits.
            shift = (1 << (accumulator_bits - 1).bit_length()) - 1
            self.execute = SourceRegisters.selected(config_type, 0,
                rs1=(bits("dataflow", 2), bits("activation", 4, 3, maximum=RELU), bits("strides_only", 7),
                     bits("transpose_a", 8), bits("transpose_b", 9), bits("a_stride", 31, 16),
                     bits("accumulator_scale_bits", 63, 32)),
                rs2=bounded(packed(input_shift=32, relu6_shift=16, c_stride=16), input_shift=shift))
            self.load = SourceRegisters.selected(config_type, 1,
                rs1=(bits("shrink", 2), OperandField("state", 3, 2, maximum=2),
                     OperandField("pixel_repeats", 8, count_bits), OperandField("block_stride", 16, row_bits),
                     bits("scale_bits", 63, 32)),
                rs2=(bits("host_stride_bytes", 63, 0),))

    class Tiles:
        def __init__(self, tile_extent, row_bits, count_bits, move_columns):
            address = (bits("row", row_bits - 1, 0), bits("garbage", row_bits), bits("norm_command", 28, 26),
                       bits("read_full", 29), bits("accumulate", 30), bits("is_accumulator", 31))

            # A move covers at most one tile of rows, and one DMA request of operand bytes in a row.
            # Mesh dimensions are bounded by the tile.
            move = (*address, OperandField("columns", 32, move_columns.bit_length(), maximum=move_columns),
                    OperandField("rows", 48, count_bits, maximum=tile_extent))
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
        options = (*flags("accumulate", "full_c", "low_d"), bits("activation", 10, 8, maximum=RELU))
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
                                 (*flags("no_pool", "downsample", "input_dilated"),
                                  bits("activation", 4, 3, maximum=RELU)))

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
