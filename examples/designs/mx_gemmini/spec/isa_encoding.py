"""MX-Gemmini instruction layouts grouped by the commands that use them."""

from dataclasses import dataclass, replace

from .config import ROCC_OPCODE, VECTOR_GROUP_ROWS, XLEN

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
VECTOR_ROW_LENGTH_BITS = (VECTOR_GROUP_ROWS - 1).bit_length()  # the largest group is written as 0
BF16_BITS = 16

# CONFIG.execute operand and result format field.
MX_FP8, MX_FP6, MX_FP4, FULL_PRECISION = range(4)
FORMAT_SELECTOR_BITS = FULL_PRECISION.bit_length()


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of the instruction word or a source register."""
    name: str
    offset: int
    width: int
    unit: str | None = None
    maximum: int | None = None
    minimum: int | None = None
    step: int = 1

    @classmethod
    def bits(cls, name, high, low=None, *, unit=None, maximum=None, minimum=None):
        """Inclusive (high, low) bits. A single bit omits low."""
        low = high if low is None else low
        return cls(name, low, high - low + 1, unit, maximum, minimum)

    def renamed(self, name):
        return replace(self, name=name)

    def record(self):
        extra = {key: value for key, value in (("unit", self.unit), ("minimum", self.minimum),
                                               ("maximum", self.maximum)) if value is not None}
        return {"name": self.name, "offset": self.offset, "width": self.width, "step": self.step, **extra}


bits = OperandField.bits


def packed(*names, width=None, offset=0, **widths):
    """Adjacent fields from low to high bits: equal-width names, then named widths."""
    fields = []
    for name, size in [*((name, width) for name in names), *widths.items()]:
        fields.append(OperandField(name, offset, size))
        offset += size
    return tuple(fields)


def prefixed(prefix, layout):
    return tuple(field.renamed(f"{prefix}_{field.name}") for field in layout)


def limit(layout, *names, **bound):
    """The layout with a minimum, a maximum or a step on the named fields."""
    if missing := set(names) - {field.name for field in layout}:
        raise ValueError(f"no field named {sorted(missing)}")
    return tuple(replace(field, **bound) if field.name in names else field for field in layout)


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


# Activation selectors: the selected build has no nonlinear activations, so each must be 0.
NO_ACTIVATION = 0
# Scale rows and their addresses are counted in eight-byte words.
SCALE_WORD_BYTES = 8
# What MX_LOAD_SCALES carries. A loop that loads its scales by itself issues this command.
SCALE_ADDRESS_BITS, SCALE_PITCH_BITS = 40, 24

config_type = bits("config_type", 1, 0)
loop_bounds = halfwords("i", "j", "k")
loop_halves = (bits("b_half", 17, 16), bits("a_half", 19, 18))


class MxGemminiEncoding:
    none = SourceRegisters()

    def __init__(self, row_bits, scratchpad_rows, codebook_tables, opcode=ROCC_OPCODE):
        if row_bits not in (14, 15) or opcode not in (0x7B, 0x5B):
            raise ValueError("unsupported MX row-address width or RoCC opcode")
        self.rocc = InstructionForm(opcode, bits("funct", 31, 25), (
            HostRegister(bits("rd", 11, 7), "write", bits("xd", 14)),
            HostRegister(bits("rs1", 19, 15), "read", bits("xs1", 13)),
            HostRegister(bits("rs2", 24, 20), "read", bits("xs2", 12)),
        ))
        self.tiles = self.Tiles(row_bits)
        self.vector = self.Vector(row_bits)
        self.matrix_loop = self.MatrixLoop(scratchpad_rows)
        self.scale_memory = self.ScaleMemory(codebook_tables)
        # rs1 is A's first row. rs2 is B's exclusive end row: the loop derives B's start from it.
        self.scratchpad_bounds = SourceRegisters(
            (OperandField("a", 0, XLEN, maximum=scratchpad_rows - 1),),
            (OperandField("b", 0, XLEN, maximum=scratchpad_rows),))

    @staticmethod
    def host_pair(rs1, rs2, **bound):
        """A whole host register in each of rs1 and rs2."""
        return SourceRegisters(limit(whole(rs1), rs1, **bound), limit(whole(rs2), rs2, **bound))

    class Config:
        """CONFIG forms, selected by the low two bits of rs1."""
        execute = SourceRegisters.selected(config_type, 0,
            # Weight-stationary only, with an A stride of one and a six-bit shift.
            rs1=(bits("ws", 2, minimum=1), bits("activation", 4, 3, maximum=NO_ACTIVATION), bits("lut", 5),
                 bits("alt_format", 6), bits("strides_only", 7), bits("transpose_a", 8), bits("transpose_b", 9),
                 *packed("a_format", "b_format", "out_format", width=FORMAT_SELECTOR_BITS, offset=10),
                 bits("a_stride", 30, 16, minimum=1, maximum=1), bits("weight_alt_xor", 31), bits("scale", 63, 32)),
            rs2=(bits("shift", 31, 0, maximum=63), *packed(relu6_shift=16, c_stride=16, offset=32)))
        load = SourceRegisters.selected(config_type, 1,
            # The load controller keeps five bits of pixel_repeats and fourteen of block_stride.
            rs1=(bits("shrunk", 2), bits("stream", 4, 3, maximum=2), bits("pixel_repeats", 12, 8),
                 bits("block_stride", 29, 16),
                 bits("scale", 63, 32)),
            rs2=(bits("byte_stride", 63, 0),))
        store = SourceRegisters.selected(config_type, 2,
            # No max-pool is built, so there is no pool stride.
            rs1=(bits("activation", 3, 2, maximum=NO_ACTIVATION), bits("pool_stride", 5, 4, maximum=0),
                 *packed("pool_size", "up_pad", "left_pad", width=2, offset=6),
                 *packed("pool_out_dim", "pool_rows", "pool_cols", "out_rows", "out_cols", width=8, offset=24)),
            rs2=words("byte_stride", "scale"))
        normalization = SourceRegisters.selected(config_type, 3,
            rs1=(bits("stat_id", 15, 8), bits("act_msb", 16), bits("stat_id_only", 17), bits("q_const_type", 18),
                 bits("q_const", 63, 32)),
            rs2=words("qb", "qc"))

    class Tiles:
        # A local address names a row, then the garbage, normalization, read-full,
        # accumulate and accumulator bits of the selected RTL (LocalAddr.scala).
        def __init__(self, row_bits):
            address = (OperandField("row", 0, row_bits), OperandField("garbage", row_bits, 1),
                       bits("norm_command", 28, 26), bits("read_full", 29), bits("accumulate", 30),
                       bits("is_accumulator", 31))

            # Use the field widths here. Legal transfer extents depend on the configured stream;
            # for example, a zero-stride load reads one row and repeats it in local memory.
            move = (*address, bits("columns", 38, 32), bits("rows", 53, 48))
            mesh = (*address, bits("columns", 36, 32), bits("rows", 52, 48))
            # A store names its MX output chunk and whether the tile is reused.
            source = (*prefixed("source", move), bits("mx_chunk_id", 56, 54), bits("reuse_tiled", 57))
            # The block-scale lookup reads the tile position from a preload: a flat program that leaves
            # these zero uses tile (0, 0, 0)'s scales for every tile.
            tile_k, tile_j, tile_i = bits("tile_k", 63, 55), bits("tile_j", 47, 39), bits("tile_i", 63, 55)
            preloaded = (*mesh, tile_k)
            destination = (*mesh[:-1], tile_j, mesh[-1], tile_i)

            host = whole("host_address")
            self.move_in = SourceRegisters(host, prefixed("destination", move))
            self.move_out = SourceRegisters(host, source)
            self.compute = SourceRegisters(prefixed("a", mesh), prefixed("b", mesh))
            self.preload = SourceRegisters(prefixed("preload", preloaded), prefixed("destination", destination))
            # Bit 63 of rs2 marks a BF16 store. The destination is a scratchpad row, never the accumulator.
            scratchpad = limit(prefixed("destination", address), "destination_is_accumulator", maximum=0)
            self.store_scratchpad = SourceRegisters((*scratchpad, bits("stride", 63, 32)),
                                                    (*source, bits("source_bf16", 63)))

    class MatrixLoop:
        def __init__(self, scratchpad_rows):
            # The half selects stop at 2, and a scratchpad result names a scratchpad row.
            self.launch = SourceRegisters(
                (*flags("accumulate", "full_c", "low_d"), bits("activation", 10, 8, maximum=NO_ACTIVATION),
                 *limit(loop_halves, "a_half", "b_half", maximum=2)),
                (*flags("transpose_a", "transpose_b", "resadd"), bits("skip_stages", 7, 3),
                 bits("inc_acc_address", 8), bits("spad_only", 9), bits("reuse_tiled", 10),
                 bits("lut_per_k_block", 12), bits("c_spad_row", 63, 32, maximum=scratchpad_rows - 1)))
            self.bounds = SourceRegisters(prefixed("pad", loop_bounds), loop_bounds)

    class ConvolutionLoop:
        # The selected build forces weight rotation, the transposes, pooling and input dilation off.
        launch = SourceRegisters(
            (*limit(flags("no_bias", "rotate_weights", "transpose_output", "transpose_weights_1203",
                          "transpose_weights_0132", "transpose_input", "depthwise"),
                    "rotate_weights", "transpose_output", "transpose_weights_1203", "transpose_weights_0132",
                    "transpose_input", maximum=0),
             bits("pixels_per_row", 15, 8), *loop_halves),
            (bits("no_pool", 0, minimum=1), bits("downsample", 1), bits("input_dilated", 2, maximum=0),
             bits("activation", 4, 3, maximum=NO_ACTIVATION)))
        tensor_shape = SourceRegisters(
            halfwords("batch", "input_rows", "input_channels", "output_channels"),
            packed(output_rows=16, pool_output_rows=16, output_columns=16, stride=8, padding=8))
        pool_bounds = SourceRegisters(
            packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_size=16),
            halfwords("channels", "columns", "rows", "batches"))
        kernel_bounds = SourceRegisters(
            halfwords("left_pad", "kernel_channels", "kernel_cols", "kernel_rows"),
            packed(input_cols=16, pool_left_pad=8, down_pad=8, up_pad=16, right_pad=16))
        tensor_strides = SourceRegisters(
            packed(kernel_dilation=10, pool_down_pad=11, pool_up_pad=11, pool_right_pad=16, output_rows=16),
            halfwords("output_cols", "output_stride", "weight_stride", "input_stride"))

    class Control:
        flush = SourceRegisters((bits("skip", 0),))
        clock_gate = SourceRegisters((bits("enable", 0),))
        counter = SourceRegisters((*flags("reset_counters", "reset_snapshot", "snapshot", "configure"),
                                   bits("counter", 6, 4), bits("event", 17, 12), bits("external", 31)))

    class ScaleMemory:
        read_bf16 = SourceRegisters(whole("dram"), words("bf16_offset", "bf16_count"))
        format = SourceRegisters(packed("a", "b", "output", width=3),
                                 packed("a_base", "b_base", "output_base", width=8))

        def __init__(self, codebook_tables):
            # Bits 19 to 24 of rs2 are the layouts a LOOP_WS selects in the configuration it issues. The loop keeps the
            # low five bits of lut_log2_rows.
            self.configure = SourceRegisters(
                packed(dram=33, i=9, j=9, k=9, act_half=1, weight_half=1, counter_reset=1, resident=1),
                limit(packed(lut_log2_rows=16, wait=1, managed=1, act_in_place=1, shared_accumulator=1,
                             act_codebooks_in_half=1, weight_codebooks_in_half=1, weight_codebooks_per_k_block=1,
                             weight_mixed_k=1, act_mixed_k=1), "lut_log2_rows", maximum=31))
            self.load_scales = SourceRegisters(
                limit(packed(dram=SCALE_ADDRESS_BITS, pitch=SCALE_PITCH_BITS), "dram", "pitch", step=SCALE_WORD_BYTES),
                limit(packed(row_bytes=32, select=1, destination=13, rows=8, gated=1),
                      "row_bytes", "destination", step=SCALE_WORD_BYTES))
            # Bank 0 holds weight codebooks, 1 activation input and 2 activation output. Entries are six bits.
            self.load_lut = SourceRegisters(whole("dram"), (
                OperandField("books", 0, 32, maximum=codebook_tables), OperandField("bank", 32, 2, maximum=2),
                OperandField("entry_bits", 34, 6, maximum=6, minimum=6),
                *packed("half_mode", "half", "gated", width=1, offset=40)))

    class MixedPrecisionLoop:
        select_b = SourceRegisters(whole("b"), packed(stride=62, alt=1, direct_fp6=1))
        select_a = SourceRegisters(whole("a"), (bits("alt", 62), bits("direct_fp6", 63)))

    class Vector:
        def __init__(self, row_bits):
            self.execute = SourceRegisters(
                packed(src1=row_bits, src2=row_bits, dst=row_bits, rows=VECTOR_ROWS_BITS),
                (OperandField("op", 0, VPU_SELECTOR_BITS, maximum=len(VPU_OPS) - 1), bits("broadcast", 4),
                 OperandField("row_length", 5, VECTOR_ROW_LENGTH_BITS), OperandField("immediate", 16, BF16_BITS)))
            self.requantize = SourceRegisters(
                packed(src=row_bits, dst=row_bits, tiled=1, resident=1, scale_dram=min(33, 62 - 2 * row_bits)),
                # M counts in eights and N in scale blocks of 32.
                limit(limit(packed(m=16, n=16, fp4=1, lut=1, fp6=1, alt=1, lut_log2_rows=5), "m", step=8),
                      "n", step=32))
