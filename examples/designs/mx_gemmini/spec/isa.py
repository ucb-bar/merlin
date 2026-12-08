"""RV64 RoCC word selectors and register payloads of the mixed-precision branch."""

from functools import lru_cache

from spec import BF16, Bool, Record, UInt

from lib.protocols.rocc import ROCC_WORD, WORD_OPERANDS
from spec.intent.formats import OperandField
from spec.intent.isa import (
    InstructionForm,
    InstructionRow,
    InstructionSet,
    RegisterPayloadFormat,
    SelectedPayload,
)

# region 1. Host configuration and command layouts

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
VpuSelector = UInt((len(VPU_OPS) - 1).bit_length())

VectorRows = UInt(16)
VectorRowLength = UInt(10)


@lru_cache
def vector_command(address_bits):
    """Decoded VPU_EXEC payload after narrowing the host addresses to scratchpad rows."""
    address = UInt(address_bits)
    return Record("mx.vector.command", op=VpuSelector, src1=address, src2=address, dst=address,
                  rows=VectorRows, rlen=VectorRowLength, bcast=Bool, imm=BF16)


# CONFIG.execute operand and result format field.
MX_FP8, MX_FP6, MX_FP4, FULL_PRECISION = range(4)
FormatSelector = UInt(FULL_PRECISION.bit_length())

PAYLOAD = RegisterPayloadFormat(64)
CONFIG = SelectedPayload(64, "rs1", OperandField("config_type", 0, 2))
CONFIG_FORMS = (
    CONFIG("execute", "Configure the mesh dataflow, operand formats and strides.", 0, registers={
        "rs1": (("ws", 2, 1), ("activation", 3, 2), ("lut", 5, 1), ("alt_format", 6, 1),
                ("strides_only", 7, 1), ("transpose_a", 8, 1), ("transpose_b", 9, 1),
                ("a_format", 10, FormatSelector.bits), ("b_format", 12, FormatSelector.bits),
                ("out_format", 14, FormatSelector.bits), ("a_stride", 16, 15),
                ("weight_alt_xor", 31, 1), ("scale", 32, 32)),
        "rs2": (("shift", 0, 32), ("relu6_shift", 32, 16), ("c_stride", 48, 16))}),
    CONFIG("load", "Configure one load stream.", 1, registers={
        "rs1": (("shrunk", 2, 1), ("stream", 3, 2), ("pixel_repeats", 8, 8),
                ("block_stride", 16, 16), ("scale", 32, 32)), "rs2": (("byte_stride", 0, 64),)}),
    CONFIG("store", "Configure output layout, pooling and scale.", 2, registers={
        "rs1": (("activation", 2, 2), ("pool_stride", 4, 2), ("pool_size", 6, 2), ("up_pad", 8, 2),
                ("left_pad", 10, 2), ("pool_out_dim", 24, 8), ("pool_rows", 32, 8),
                ("pool_cols", 40, 8), ("out_rows", 48, 8), ("out_cols", 56, 8)),
        "rs2": (("byte_stride", 0, 32), ("scale", 32, 32))}),
    CONFIG("norm", "Configure normalization statistics.", 3, registers={
        "rs1": (("stat_id", 8, 8), ("act_msb", 16, 1), ("stat_id_only", 17, 1),
                ("q_const_type", 18, 1), ("q_const", 32, 32)),
        "rs2": (("qb", 0, 32), ("qc", 32, 32))}),
)


def whole(field):
    return ((field, 0, 64),)


def row(name, selector, meaning, first=(), second=(), **properties):
    registers = {key: value for key, value in (("rs1", first), ("rs2", second)) if value}
    return InstructionRow(name, selector, payloads=PAYLOAD(name.lower(), meaning, registers=registers, **properties))


TILE = (("local_address", 0, 32), ("columns", 32, 16), ("rows", 48, 16))
BOUNDS = (("i", 0, 16), ("j", 16, 16), ("k", 32, 16))
COMMON = (
    InstructionRow("CONFIG", 0, payloads=CONFIG_FORMS),
    *(row(name, index, "Transfer a tile using the configured load or store stream.", whole("host_address"), TILE)
      for name, index in (("MVIN2", 1), ("MVIN", 2), ("MVOUT", 3), ("MVIN3", 14))),
    *(row(name, index, meaning, TILE, TILE) for name, index, meaning in (
        ("COMPUTE_PRELOADED", 4, "Compute with newly preloaded operands."),
        ("COMPUTE_ACCUMULATE", 5, "Compute with the resident operands."),
        ("PRELOAD", 6, "Preload mesh operands and select output."))),
    row("FLUSH", 7, "Flush translation state.", (("skip", 0, 1),)),
    row("LOOP_WS", 8, "Launch the configured weight-stationary loop.",
        (("accumulate", 0, 1), ("full_c", 1, 1), ("low_d", 2, 1), ("activation", 8, 3),
         ("b_half", 16, 2), ("a_half", 18, 2)),
        (("transpose_a", 0, 1), ("transpose_b", 1, 1), ("resadd", 2, 1), ("skip_stages", 3, 5),
         ("inc_acc_address", 8, 1), ("spad_only", 9, 1), ("reuse_tiled", 10, 1),
         ("lut_per_k_block", 12, 1), ("c_spad_row", 32, 32))),
    row("LOOP_WS_CONFIG_BOUNDS", 9, "Set loop padding and tile counts.", BOUNDS, BOUNDS),
    *(row("LOOP_WS_CONFIG_" + suffix, index, meaning, whole(a), whole(b)) for suffix, index, meaning, a, b in (
        ("ADDRS_AB", 10, "Set operand base addresses.", "a", "b"),
        ("ADDRS_DC", 11, "Set bias and result addresses.", "d", "c"),
        ("STRIDES_AB", 12, "Set operand row pitches.", "a_stride", "b_stride"),
        ("STRIDES_DC", 13, "Set bias and result row pitches.", "d_stride", "c_stride"))),
    row("LOOP_CONV_WS", 15, "Launch the configured convolution.",
        (("no_bias", 0, 1), ("rotate_weights", 1, 1), ("transpose_output", 2, 1),
         ("transpose_weights_1203", 3, 1), ("transpose_weights_0132", 4, 1), ("transpose_input", 5, 1),
         ("depthwise", 6, 1), ("pixels_per_row", 8, 8), ("b_half", 16, 2), ("a_half", 18, 2)),
        (("no_pool", 0, 1), ("downsample", 1, 1), ("input_dilated", 2, 1), ("activation", 3, 2))),
    row("LOOP_CONV_WS_CONFIG_1", 16, "Set input and output geometry.",
        OperandField.packed("batch", "input_rows", "input_channels", "output_channels", width=16),
        (*OperandField.packed("output_rows", "pool_output_rows", "output_columns", width=16),
         ("stride", 48, 8), ("padding", 56, 8))),
    row("LOOP_CONV_WS_CONFIG_2", 17, "Set pooling, kernel and output tile extents.",
        (("pool_padding", 0, 8), ("pool_stride", 8, 8), ("pool_size", 16, 16),
         ("pool_output_columns", 32, 16), ("kernel_size", 48, 16)),
        OperandField.packed("channels", "columns", "rows", "batches", width=16)),
    row("LOOP_CONV_WS_CONFIG_3", 18, "Set kernel tile extents and padding.",
        OperandField.packed("left_pad", "kernel_channels", "kernel_cols", "kernel_rows", width=16),
        (("input_cols", 0, 16), ("pool_left_pad", 16, 8), ("down_pad", 24, 8),
         ("up_pad", 32, 16), ("right_pad", 48, 16))),
    row("LOOP_CONV_WS_CONFIG_4", 19, "Set output bounds, kernel dilation and strides.",
        (("kernel_dilation", 0, 10), ("pool_down_pad", 10, 11), ("pool_up_pad", 21, 11),
         ("pool_right_pad", 32, 16), ("output_rows", 48, 16)),
        OperandField.packed("output_cols", "output_stride", "weight_stride", "input_stride", width=16)),
    row("LOOP_CONV_WS_CONFIG_5", 20, "Set weights and output addresses.", whole("weights"), whole("output")),
    row("LOOP_CONV_WS_CONFIG_6", 21, "Set bias and input addresses.", whole("bias"), whole("input")),
    row("CLKGATE_EN", 22, "Select clock gating.", (("enable", 0, 1),)),
    row("STORE_SPAD", 23, "Store to scratchpad.", (("destination", 0, 32), ("stride", 32, 32)), TILE),
    row("LOOP_WS_CONFIG_SPAD_AB", 24, "Set local operand addresses.", whole("a"), whole("b")),
    InstructionRow("LOOP_WS_CONFIG_SPAD_C", 25, payloads=PAYLOAD("loop_ws_config_spad_c",
        "Consume the selector without updating the loop configuration.", availability="reserved",
        requirement="The selected loop controller has no payload for this selector.")),
)

# endregion

# region 2. Scale memory, codebooks, vector and mixed-K commands

SCALES = (
    row("CONFIG_SCALE_MEM", 26, "Select scale windows, tile bounds and LUT granularity.",
        (("dram", 0, 33), ("i", 33, 9), ("j", 42, 9), ("k", 51, 9), ("act_half", 60, 1),
         ("weight_half", 61, 1), ("counter_reset", 62, 1), ("resident", 63, 1)),
        (("lut_log2_rows", 0, 16), ("wait", 16, 1), ("managed", 17, 1), ("act_in_place", 18, 1))),
    row("MX_LOAD_SCALES", 27, "DMA scale rows into the selected scale window.",
        (("dram", 0, 40), ("pitch", 40, 24)), (("row_bytes", 0, 32), ("select", 32, 1),
         ("destination", 33, 13), ("rows", 46, 8), ("gated", 54, 1))),
    row("MX_READ_SMEM", 28, "Drain BF16 values to host memory.", whole("dram"),
        (("bf16_offset", 0, 32), ("bf16_count", 32, 32))),
    row("MX_LOAD_LUT", 29, "Load little-endian packed 16-entry codebooks.", whole("dram"),
        (("books", 0, 32), ("bank", 32, 2), ("entry_bits", 34, 6))),
    row("MX_LUT_DISABLE", 30, "Disable runtime LUT use."),
    row("LOOP_WS_CONFIG_SCALES", 31, "Bind scale planes to the loop.", whole("a"), whole("b")),
    row("LOOP_WS_CONFIG_SCALE_STRIDES", 32, "Bind scale byte pitches.", whole("a_stride"), whole("b_stride")),
    row("LOOP_WS_CONFIG_LUTS", 35, "Bind activation and weight codebooks.", whole("a"), whole("b")),
    row("LOOP_WS_CONFIG_KMIX", 36, "Select alternate B and direct FP6 subformat.", whole("b"),
        (("stride", 0, 62), ("alt", 62, 1), ("direct_fp6", 63, 1)),
        requirement="Mixed-K execution needs DIM >= 16, supported operand formats and at most 16 low-precision K blocks."),
    row("LOOP_WS_CONFIG_KMASK", 37, "Select low precision per 32-element K block.", whole("low64"), whole("high64")),
    row("MX_SCALE_FMT", 38, "Select scale codecs and signed exponent-base byte patterns.",
        (("a", 0, 3), ("b", 3, 3), ("output", 6, 3)), (("a_base", 0, 8), ("b_base", 8, 8), ("output_base", 16, 8)),
        availability="disabled", requirement="The four decoder mesh profiles use fixed E8M0 scale decoding."),
    row("LOOP_WS_CONFIG_KMIX_A", 39, "Select alternate A using the primary row stride.", whole("a"),
        (("alt", 62, 1), ("direct_fp6", 63, 1)),
        requirement="Mixed-K execution needs DIM >= 16, loop-managed activation scales, no A transpose and no row padding."),
    row("QUEUE_FREE", 125, "Return free raw command queue entries in rd."),
    row("COUNTER_OP", 126, "Read the selected live or snapshotted counter in rd and apply requested updates.",
        (("reset_counters", 0, 1), ("reset_snapshot", 1, 1), ("snapshot", 2, 1), ("configure", 3, 1),
         ("counter", 4, 3), ("event", 12, 6), ("external", 31, 1))),
)



@lru_cache
def instruction_set(row_bits=14, opcode=0x7B):
    if row_bits not in (14, 15) or opcode not in (0x7B, 0x5B):
        raise ValueError("unsupported MX row-address width or RoCC opcode")
    f = row_bits
    vector = row("VPU_EXEC", 33, "Operate on BF16 scratchpad rows.",
                 (("src1", 0, f), ("src2", f, f), ("dst", 2*f, f), ("rows", 3*f, VectorRows.bits)),
                 (("op", 0, VpuSelector.bits), ("broadcast", 4, 1), ("row_length", 5, VectorRowLength.bits), ("immediate", 16, BF16.bits)))
    requant = row("SPAD_REQUANT", 34, "Convert BF16 rows to packed operands and block scales.",
                  (("src", 0, f), ("dst", f, f), ("tiled", 2*f, 1), ("resident", 2*f+1, 1),
                   ("scale_dram", 2*f+2, min(33, 62-2*f))),
                  (("m", 0, 16), ("n", 16, 16), ("fp4", 32, 1), ("lut", 33, 1),
                   ("fp6", 34, 1), ("alt", 35, 1), ("lut_log2_rows", 36, 5)))
    words = InstructionForm(ROCC_WORD, WORD_OPERANDS, fixed={"opcode": opcode})
    return InstructionSet(words.table("funct", *COMMON, *SCALES, vector, requant))


def architecture_spec(catalog):
    """Assemble the architectural view for this instruction catalog."""
    from .arch import architecture_spec as assemble
    return assemble(catalog)


ISA = instruction_set()


# endregion
