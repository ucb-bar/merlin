"""RoCC words and register payloads for the selected INT8 Gemmini.

Instruction families share the RoCC word and host register fields. Each row binds
the function selector to its register payloads. CONFIG selects a payload from rs1.
The receiving block declares the effects of each form with @instruction.
"""

from spec import Bool, SInt, UInt, functional, interface
from spec.core.captured_values import CapturedFunction
from spec.intent.formats import (
    InstructionFormat,
    LoopStorage,
    LoopStore,
    OperandField,
    OperandLayout,
)
from spec.intent.isa import (
    RegisterOperand,
    InstructionForm,
    InstructionSet,
    RegisterPayloadFormat,
    SelectedPayload,
)
from spec.intent.isa import InstructionRow as Row

from . import config, nums
from .block import mxu
from .block.control import ACCUMULATOR_BYTES, LOOP_CONTEXTS
from .block.control import convolution_geometry as convolution, matmul_geometry as matrix
from .block.memory import transfers
from .block.memory.transfers import tile_source_row
from .config import ACCUMULATOR_ROWS, COUNTERS, DMA_MAX_BYTES, MESH_DIM, SCRATCHPAD_ROWS, XLEN
from .nums import positive_finite_scale, raw_readout, scaled_readout


Status = UInt(105)


@interface.record(name="gemmini.host.command")
class RoCCCommand:
    inst: UInt(32)
    rs1: UInt(XLEN)
    rs2: UInt(XLEN)
    status: Status


# region 1. RoCC word fields

# Rocket custom-3 encoding. The three use flags describe the CPU operands.
ROCC_WORD = InstructionFormat(
    32, (OperandField("opcode", 0, 7), OperandField("funct", 25, 7))
)
CONFIG_FUNCT = 0
MVIN2_FUNCT, MVIN_FUNCT, MVIN3_FUNCT = 1, 2, 14
MVOUT_FUNCT = 3
COMPUTE_PRELOADED_FUNCT = 4
COMPUTE_ACCUMULATE_FUNCT = 5
PRELOAD_FUNCT = 6
STORE_SPAD_FUNCT = 23
FLUSH_FUNCT, CLOCK_GATE_FUNCT, COUNTER_FUNCT = 7, 22, 126
CONFIG_STORE = 2
CONV_RUN_FUNCT, CONV_CONFIG_FIRST, CONV_CONFIG_LAST = 15, 16, 21
MATMUL_RUN_FUNCT = 8
MATMUL_BOUNDS, MATMUL_ADDRS_AB, MATMUL_ADDRS_DC = 9, 10, 11
MATMUL_STRIDES_AB, MATMUL_STRIDES_DC = 12, 13
MATMUL_SPAD_AB, MATMUL_SPAD_C = 24, 25
CONVOLUTION_LOOP = "LOOP_CONV_WS"

XS2 = OperandField("xs2", 12, 1)
XS1 = OperandField("xs1", 13, 1)
XD = OperandField("xd", 14, 1)
WORD_OPERANDS = (
    RegisterOperand("rd", 7, 5, register_file="host_gpr", access="write", enable=XD, hardwired_zero=True),
    XS2, XS1, XD,
    RegisterOperand("rs1", 15, 5, register_file="host_gpr", access="read", enable=XS1, hardwired_zero=True),
    RegisterOperand("rs2", 20, 5, register_file="host_gpr", access="read", enable=XS2, hardwired_zero=True),
)

ROCC = InstructionForm(ROCC_WORD, WORD_OPERANDS, fixed={"opcode": config.ROCC_OPCODE})
ROCC_PAYLOAD = RegisterPayloadFormat(config.XLEN)

# endregion

# region 2. Register payload layouts and configuration

ADDRESS_BITS = max(config.SCRATCHPAD_ADDRESS_BITS, config.ACCUMULATOR_ADDRESS_BITS)
ROW_COUNT_BITS = config.MESH_DIM.bit_length()
COLUMN_COUNT_BITS = max(config.DMA_MAX_BYTES, config.MESH_DIM).bit_length()
GARBAGE_ADDRESS = 0xFFFFFFFF
GARBAGE_MASK = (7 << 29) | ((1 << (ADDRESS_BITS + 1)) - 1)


LOCAL_ADDRESS = OperandLayout(
    (
        OperandField("row", 0, ADDRESS_BITS),
        OperandField("garbage", ADDRESS_BITS, 1),
        OperandField("norm_command", 26, 3),
        OperandField("read_full", 29, 1),
        OperandField("accumulate", 30, 1),
        OperandField("is_accumulator", 31, 1),
    )
)

MOVE_TILE = OperandLayout(
    (
        *LOCAL_ADDRESS.fields,
        OperandField("columns", 32, COLUMN_COUNT_BITS),
        OperandField("rows", 48, ROW_COUNT_BITS),
    )
)

MESH_TILE = OperandLayout(
    (
        *LOCAL_ADDRESS.fields,
        OperandField("columns", 32, ROW_COUNT_BITS, maximum=MESH_DIM),
        OperandField("rows", 48, ROW_COUNT_BITS, maximum=MESH_DIM),
    )
)


CONFIG_PAYLOAD = SelectedPayload(config.XLEN, "rs1", OperandField("config_type", 0, 2))


STORE_RETAINS_SCALE = transfers.STORE_RETAINS_SCALE

STORE_CONFIG = CONFIG_PAYLOAD(
    "store",
    "Set the host row stride, activation, window size and pool stride for subsequent stores. "
    "Replace the accumulator readout scale unless all scale bits are ones. "
    "A nonzero pool stride updates the pooling geometry and pads. A zero pool stride "
    "with a nonzero window size updates the spatial extent and grid pitch for "
    "one-dimensional move-out. A zero pool stride and window size preserve "
    "the existing extent, pitch and padding.",
    CONFIG_STORE,
    registers={
        "rs1": (
            ("activation", 2, 2),
            ("pool_stride", 4, config.POOL_PARAMETER_BITS),
            ("pool_size", 6, config.POOL_PARAMETER_BITS),
            ("upper_padding", 8, config.POOL_PARAMETER_BITS),
            ("left_padding", 10, config.POOL_PARAMETER_BITS),
            ("pool_out_dim", 24, 8),
            ("pool_out_rows", 32, 8),
            ("pool_out_columns", 40, 8),
            ("out_rows", 48, 8),
            ("out_columns", 56, 8),
        ),
        "rs2": (("host_stride_bytes", 0, 32), ("accumulator_scale_bits", 32, 32)),
    },
    equations=(transfers.STORE_CONFIGURATION, STORE_RETAINS_SCALE),
)


EXECUTE_CONFIG = CONFIG_PAYLOAD(
    "execute",
    "Update A and C row strides. With strides_only clear, also update input shift, "
    "transpose flags, scale and the available dataflow and activation controls.",
    0,
    registers={
        "rs1": (
            ("dataflow", 2, 1),
            ("activation", 3, 2),
            ("strides_only", 7, 1),
            ("transpose_a", 8, 1),
            ("transpose_b", 9, 1),
            ("a_stride", 16, 16),
            ("accumulator_scale_bits", 32, 32),
        ),
        "rs2": (("input_shift", 0, 32), ("relu6_shift", 32, 16), ("c_stride", 48, 16)),
    },
    equations=mxu.CONFIGURATION_VALUES,
)

LOAD_CONFIG = CONFIG_PAYLOAD(
    "load",
    "Update the selected move-in state (0, 1 or 2) with the host stride, scale, "
    "shrink, block stride and pixel repeats. Preserve the other load states. "
    "A zero pixel repeat count selects one.",
    1,
    registers={
        "rs1": (
            ("shrink", 2, 1),
            ("state", 3, 2, 1, None, transfers.LOAD_STATES - 1),
            ("pixel_repeats", 8, ROW_COUNT_BITS),
            ("block_stride", 16, ADDRESS_BITS),
            ("scale_bits", 32, 32),
        ),
        "rs2": OperandField.packed("host_stride_bytes", width=config.XLEN),
    },
    equations=transfers.CONFIGURATION_VALUES,
)

NORMALIZATION_CONFIG = CONFIG_PAYLOAD(
    "normalization",
    "Set normalization constants and statistics selection.",
    3,
    registers={
        "rs1": (
            ("statistics_id", 8, 8),
            ("activation_msb", 16, 1),
            ("statistics_id_only", 17, 1),
            ("constant_type", 18, 1),
            ("constant", 32, 32),
        ),
        "rs2": (("qb", 0, 32), ("qc", 32, 32)),
    },
    requirement="The selected elaboration has no normalization hardware.",
    availability="disabled",
)

CONFIGURATION = (EXECUTE_CONFIG, LOAD_CONFIG, STORE_CONFIG, NORMALIZATION_CONFIG)

# endregion

# region 3. Architectural equations

@functional
def move_in_state(funct: UInt(7)) -> transfers.LoadState:
    """Select the load configuration used by a move-in selector."""
    if funct == MVIN2_FUNCT:
        return 1
    return 2 if funct == MVIN3_FUNCT else 0


@functional
def tile_move_out_fits(
    source_row: UInt(ADDRESS_BITS),
    source_rows: UInt(ROW_COUNT_BITS),
    source_columns: UInt(COLUMN_COUNT_BITS),
    source_is_accumulator: Bool,
    source_read_full: Bool,
) -> Bool:
    """Check a nonempty ordinary tile store for local address wrap and block limits."""
    capacity = ACCUMULATOR_ROWS if source_is_accumulator else SCRATCHPAD_ROWS
    return (
        0 < source_rows <= MESH_DIM
        and 0 < source_columns <= DMA_MAX_BYTES
        and (not source_read_full or source_columns <= MESH_DIM)
        and source_row + tile_source_row(source_rows - 1, source_columns - 1) < capacity
    )


@functional
def accumulator_move_out_lane(
    accumulator: SInt(32), source_read_full: Bool, scale_bits: UInt(32), relu: Bool
) -> SInt(32):
    """Select the raw INT32 or the signed INT8 value at a positive finite scale."""
    if source_read_full:
        return raw_readout(accumulator)
    return scaled_readout(accumulator, scale_bits, relu)


@functional
def is_garbage_address(address: UInt(32)) -> Bool:
    """Recognize the local-address sentinel using the bits checked by hardware."""
    return (address & GARBAGE_MASK) == GARBAGE_MASK


@functional
def zero_seed_address() -> UInt(32):
    """Encode the zero-seed operand used by the software and functional model."""
    return GARBAGE_ADDRESS


@functional
def refreshes_stationary_weights(funct: UInt(7)) -> Bool:
    """Select replacement of the weights for a weight-stationary compute command."""
    return funct == COMPUTE_PRELOADED_FUNCT


MOVE_IN_STATE = CapturedFunction("gemmini.mvin.load_state", move_in_state)

MOVE_OUT_VALUES = (
    CapturedFunction("gemmini.mvout.tile_fits", tile_move_out_fits),
    CapturedFunction("gemmini.mvout.positive_finite_scale", positive_finite_scale),
    CapturedFunction("gemmini.mvout.accumulator_lane", accumulator_move_out_lane),
)

GARBAGE_PREDICATE = CapturedFunction("gemmini.local_address.is_garbage", is_garbage_address)
ZERO_SEED_ADDRESS = CapturedFunction("gemmini.compute.zero_seed_address", zero_seed_address)
WEIGHT_REFRESH = CapturedFunction("gemmini.compute.refreshes_weights", refreshes_stationary_weights)
COMPUTE_EQUATIONS = (
    GARBAGE_PREDICATE, ZERO_SEED_ADDRESS, WEIGHT_REFRESH, *mxu.TILE_VALUES, *nums.COMPUTE_VALUES
)

# endregion

# region 4. Configuration and data movement commands

HOST_ADDRESS = OperandField.packed("host_address", width=config.XLEN)
MOVE_IN_PAYLOAD = ROCC_PAYLOAD(
    "move_in",
    "Move the host tile into scratchpad or accumulator using the selected load state. A nonzero "
    "address with zero stride repeats the same host row. Address zero supplies zeros. Accumulator "
    "destinations read INT32 unless shrink selects INT8. The accumulate flag adds to existing "
    "accumulator data.",
    registers={
        "rs1": HOST_ADDRESS,
        "rs2": MOVE_TILE.prefixed("destination"),
    },
    equations=(MOVE_IN_STATE, *transfers.MOVE_IN_VALUES),
)

CONFIG_COMMAND = ROCC.table("funct", Row("CONFIG", CONFIG_FUNCT, payloads=CONFIGURATION))

MEMORY_TRANSFERS = ROCC.table(
    "funct",
    Row("MVIN2", MVIN2_FUNCT, payloads=MOVE_IN_PAYLOAD),
    Row("MVIN", MVIN_FUNCT, payloads=MOVE_IN_PAYLOAD),
    Row("MVOUT", MVOUT_FUNCT, payloads=ROCC_PAYLOAD(
        "mvout",
        "Transfer local data to the host using the configured byte stride. Ordinary tile stores use "
        "source_rows and source_columns. One-dimensional move-out walks the configured out_rows by "
        "out_columns grid and uses pool_out_dim as the host grid pitch. Scratchpad stores copy INT8 "
        "lanes. Ordinary accumulator stores write INT32 when source_read_full is set, or apply the "
        "configured readout to produce INT8. Full-width, spatial and pooled stores are limited to one "
        "mesh-width column block. Narrowed pooling takes the signed maximum across the window, with "
        "zero for out-of-bounds positions.",
        registers={
            "rs1": HOST_ADDRESS,
            "rs2": MOVE_TILE.prefixed("source"),
        },
        equations=(
            *MOVE_OUT_VALUES,
            *transfers.SCALAR_VALUES,
            *transfers.HOST_STORE_VALUES,
            transfers.STORE_DESTINATION,
        ),
    )),
)

THIRD_MOVE_IN = ROCC.table("funct", Row("MVIN3", MVIN3_FUNCT, payloads=MOVE_IN_PAYLOAD))

SCRATCHPAD_STORE = ROCC.table(
    "funct",
    Row("STORE_SPAD", STORE_SPAD_FUNCT, payloads=ROCC_PAYLOAD(
        "store_spad",
        "Request a local-result store with the destination row and row stride in rs1 and the source "
        "tile in rs2. The store controller emits scratchpad-directed requests and retires the source "
        "reads. Only the external scratchpad writer can write the destination tile.",
        registers={
            "rs1": (*LOCAL_ADDRESS.prefixed("destination"), ("stride", 32, 32, 1, None, None, "scratchpad_row")),
            "rs2": MOVE_TILE.prefixed("source"),
        },
        requirement="A STORE_SPAD destination write requires the external scratchpad writer.",
        equations=(transfers.SCRATCHPAD_DESTINATION, transfers.STORE_DESTINATION),
        availability="enabled" if config.HAS_EXTERNAL_SCRATCHPAD_WRITER else "disabled",
    )),
)

# The store configuration selects tile or spatial addressing.
MOVE_OUT_ADDRESSING = {
    "tile_store_configuration": {
        "pool_stride": transfers.TILE_STORE_POOL_STRIDE,
        "pool_size": transfers.TILE_STORE_POOL_SIZE,
    },
    "spatial_moveout": {
        "pool_stride": 0,
        "requires_nonzero_pool_size": True,
        "extent": ("out_rows", "out_columns"),
        "local_row_pitch": "out_columns",
        "host_row_pitch": "pool_out_dim",
        "lanes": "source_columns",
    },
}

# endregion

# region 5. Mesh commands

COMPUTE_REGISTERS = {
    "rs1": MESH_TILE.prefixed("a"),
    "rs2": MESH_TILE.prefixed("b"),
}

MESH_COMMANDS = ROCC.table(
    "funct",
    Row("COMPUTE_PRELOADED", COMPUTE_PRELOADED_FUNCT, payloads=ROCC_PAYLOAD(
        "compute",
        "Multiply using the newly preloaded stationary state. In weight-stationary mode, the second "
        "compute operand seeds the dot product, with zero for a garbage address. Write the destination "
        "window selected by PRELOAD.",
        registers=COMPUTE_REGISTERS,
        equations=COMPUTE_EQUATIONS,
    )),
    Row("COMPUTE_ACCUMULATE", COMPUTE_ACCUMULATE_FUNCT, payloads=ROCC_PAYLOAD(
        "compute_accumulate",
        "Multiply while retaining the current stationary state. PRELOAD supplies the destination "
        "window. Its accumulate flag selects addition to the existing accumulator.",
        registers=COMPUTE_REGISTERS,
        equations=COMPUTE_EQUATIONS,
    )),
    Row("PRELOAD", PRELOAD_FUNCT, payloads=ROCC_PAYLOAD(
        "preload",
        "Select the preloaded tile and the destination of the mesh result. In weight-stationary mode "
        "the source supplies weights when the compute refreshes stationary state. For an accumulator "
        "destination, destination_accumulate selects addition to the existing value instead of "
        "replacement.",
        registers={
            "rs1": MESH_TILE.prefixed("preload"),
            "rs2": MESH_TILE.prefixed("destination"),
        },
        equations=(GARBAGE_PREDICATE, *mxu.TILE_VALUES),
    )),
)

# endregion

# region 6. Matrix loop commands

def loop_operand_pair(name, funct, rs1, rs2, equation, description):
    """A loop setup word supplies one host address or stride in each RoCC operand."""
    return Row(name, funct, payloads=ROCC_PAYLOAD(
        name.lower(), description,
        registers={"rs1": OperandField.packed(rs1, width=XLEN), "rs2": OperandField.packed(rs2, width=XLEN)},
        equations=(equation,),
    ))


LOOP_WS_STORAGE = LoopStorage(
    partitions=LOOP_CONTEXTS,
    operand=LoopStore(
        "scratchpad", config.SCRATCHPAD_BANKS, config.SCRATCHPAD_BANK_ROWS, MESH_DIM,
    ),
    accumulator=LoopStore(
        "accumulator", config.ACCUMULATOR_BANKS, config.ACCUMULATOR_BANK_ROWS,
        MESH_DIM * ACCUMULATOR_BYTES,
    ),
    scope="Host-backed matrix multiplication using the default local windows and active stages.",
)

MATRIX_LOOP_COMMANDS = ROCC.table(
    "funct",
    Row("LOOP_WS", MATMUL_RUN_FUNCT, payloads=ROCC_PAYLOAD(
        "loop_ws",
        "Launch a weight-stationary matrix or residual loop and mark its configuration slot busy. Skip "
        "flags mark stages started and completed. The residual flag affects both loop slots. With "
        "scratchpad_only set, an enabled store stage selects STORE_SPAD and needs the external "
        "scratchpad writer to make C visible.",
        registers={
            "rs1": (
                ("accumulate", 0, 1),
                ("full_c", 1, 1),
                ("low_d", 2, 1),
                ("activation", 8, 3),
                ("b_scratchpad", 16, 2),
                ("a_scratchpad", 18, 2),
            ),
            "rs2": (
                ("transpose_a", 0, 1),
                ("transpose_b", 1, 1),
                ("residual_add", 2, 1),
                ("skip_load_a", 3, 1),
                ("skip_load_b", 4, 1),
                ("skip_load_d", 5, 1),
                ("skip_execute", 6, 1),
                ("skip_store", 7, 1),
                ("advance_accumulator", 8, 1),
                ("scratchpad_only", 9, 1),
                ("c_scratchpad_address", 32, 32),
            ),
        },
        equations=matrix.VALUES,
        loop_storage=LOOP_WS_STORAGE,
    )),
    Row("LOOP_WS_CONFIG_BOUNDS", MATMUL_BOUNDS, payloads=ROCC_PAYLOAD(
        "loop_ws_config_bounds",
        "Set matrix tile counts and trailing padding. Tile requests use the low four bits of each "
        "padding.",
        registers={
            "rs1": OperandField.packed("pad_i", "pad_j", "pad_k", width=16),
            "rs2": OperandField.packed("max_i", "max_j", "max_k", width=16),
        },
        equations=(matrix.TILE_ROWS, matrix.TRANSFER_COLUMNS),
    )),
    loop_operand_pair(
        "LOOP_WS_CONFIG_ADDRS_AB", MATMUL_ADDRS_AB, "a_address", "b_address", matrix.HOST_OPERAND,
        "Set the host addresses of matrix operands A and B and clear scratchpad-only mode.",
    ),
    loop_operand_pair(
        "LOOP_WS_CONFIG_ADDRS_DC", MATMUL_ADDRS_DC, "d_address", "c_address", matrix.HOST_OPERAND,
        "Set the host addresses of seed D and result C and clear scratchpad-only mode.",
    ),
    loop_operand_pair(
        "LOOP_WS_CONFIG_STRIDES_AB", MATMUL_STRIDES_AB, "a_stride", "b_stride", matrix.HOST_OPERAND,
        "Set row strides in elements for matrix operands A and B.",
    ),
    loop_operand_pair(
        "LOOP_WS_CONFIG_STRIDES_DC", MATMUL_STRIDES_DC, "d_stride", "c_stride", matrix.HOST_OPERAND,
        "Set row strides in elements for seed D and result C.",
    ),
)

LOCAL_LOOP_COMMANDS = ROCC.table(
    "funct",
    Row("LOOP_WS_CONFIG_SPAD_AB", MATMUL_SPAD_AB, payloads=ROCC_PAYLOAD(
        "loop_ws_config_spad_ab",
        "Set the local A start row and exclusive B end row.",
        registers={
            "rs1": (
                ("a_start", 0, config.SCRATCHPAD_ADDRESS_BITS, 1, None, None, "scratchpad_row"),
            ),
            "rs2": (
                ("b_end", 0, config.SCRATCHPAD_ROWS.bit_length(), 1, None, None, "scratchpad_row"),
            ),
        },
        equations=(matrix.LOCAL_TILE, matrix.WEIGHT_START),
    )),
    Row("LOOP_WS_CONFIG_SPAD_C", MATMUL_SPAD_C, payloads=ROCC_PAYLOAD(
        "loop_ws_config_spad_c",
        "The loop controller consumes the selector when a configuration slot is free. It does not "
        "update the loop configuration.",
        requirement="The pinned loop decoder defines no payload or state update for this selector.",
        availability="reserved",
    )),
)

# endregion

# region 7. Convolution loop commands

CONVOLUTION_COMMANDS = ROCC.table(
    "funct",
    Row(CONVOLUTION_LOOP, CONV_RUN_FUNCT, payloads=ROCC_PAYLOAD(
        CONVOLUTION_LOOP.lower(),
        "Launch a weight-stationary convolution and mark its configuration slot busy. A zero pixel "
        "repeat count selects one. The bias stage skips a zero pointer or uses a zero-fill command when "
        "no_bias is set with a nonzero pointer.",
        registers={
            "rs1": (
                ("no_bias", 0, 1),
                ("rotate_weights", 1, 1),
                ("transpose_output_1203", 2, 1),
                ("transpose_weight_1203", 3, 1),
                ("transpose_weight_0132", 4, 1),
                ("transpose_input_3120", 5, 1),
                ("depthwise", 6, 1),
                ("max_pixels_per_row", 8, 8),
                ("b_scratchpad", 16, 2),
                ("a_scratchpad", 18, 2),
            ),
            "rs2": (
                ("no_pool", 0, 1),
                ("downsample", 1, 1),
                ("input_dilated", 2, 1),
                ("activation", 3, 2),
            ),
        },
        equations=convolution.VALUES,
    )),
    Row("LOOP_CONV_WS_CONFIG_1", CONV_CONFIG_FIRST, payloads=ROCC_PAYLOAD(
        "loop_conv_ws_config_1",
        "Set convolution tensor shape, stride and padding.",
        registers={
            "rs1": OperandField.packed("batch", "input_rows", "input_channels", "output_channels", width=16),
            "rs2": (
                *OperandField.packed("output_rows", "pool_output_rows", "output_columns", width=16),
                ("stride", 48, 8),
                ("padding", 56, 8),
            ),
        },
        equations=(convolution.INPUT_EXTENT, convolution.UNPADDED_EXTENT, convolution.INPUT_POSITION),
    )),
    Row("LOOP_CONV_WS_CONFIG_2", 17, payloads=ROCC_PAYLOAD(
        "loop_conv_ws_config_2",
        "Set pooling geometry and the batch and output loop bounds.",
        registers={
            "rs1": (
                ("pool_padding", 0, 8),
                ("pool_stride", 8, 8),
                ("pool_size", 16, 16),
                ("pool_output_columns", 32, 16),
                ("kernel_dim", 48, 16),
            ),
            "rs2": OperandField.packed("channels", "columns", "rows", "batches", width=16),
        },
        equations=(convolution.POOLED_HOST, convolution.TILE_SIZE),
    )),
    Row("LOOP_CONV_WS_CONFIG_3", 18, payloads=ROCC_PAYLOAD(
        "loop_conv_ws_config_3",
        "Set inner kernel limits and input padding.",
        registers={
            "rs1": OperandField.packed(
                "left_padding", "kernel_channels", "kernel_columns", "kernel_rows",
                width=16,
            ),
            "rs2": (
                ("input_columns", 0, 16),
                ("pool_left_padding", 16, 8),
                ("down_padding", 24, 8),
                ("up_padding", 32, 16),
                ("right_padding", 48, 16),
            ),
        },
        equations=(
            convolution.INPUT_EXTENT, convolution.UNPADDED_EXTENT,
            convolution.WEIGHT_START, convolution.WEIGHT_ROW,
        ),
    )),
    Row("LOOP_CONV_WS_CONFIG_4", 19, payloads=ROCC_PAYLOAD(
        "loop_conv_ws_config_4",
        "Set output bounds, kernel dilation and tensor strides.",
        registers={
            "rs1": (
                ("kernel_dilation", 0, 10),
                ("pool_down_padding", 10, 11),
                ("pool_up_padding", 21, 11),
                ("pool_right_padding", 32, 16),
                ("output_rows", 48, 16),
            ),
            "rs2": OperandField.packed(
                "output_columns", "output_stride", "weight_stride", "input_stride",
                width=16,
            ),
        },
        equations=(
            convolution.INPUT_POSITION, convolution.PLANES_STRIDE,
            convolution.INPUT_HOST, convolution.WEIGHT_HOST,
            convolution.OUTPUT_HOST, convolution.POOLED_HOST,
        ),
    )),
    loop_operand_pair(
        "LOOP_CONV_WS_CONFIG_5", 20, "weight_address", "output_address", convolution.HOST_OPERAND,
        "Set convolution weights and output addresses.",
    ),
    loop_operand_pair(
        "LOOP_CONV_WS_CONFIG_6", CONV_CONFIG_LAST, "bias_address", "input_address", convolution.HOST_OPERAND,
        "Set convolution seed and input addresses.",
    ),
)

# endregion

# region 8. Translation, clock, and counter commands

INTERNAL_EVENTS = 45
EXTERNAL_EVENTS = 8
LOAD_DMA_WAIT_CYCLE = 8
LOAD_ACTIVE_CYCLE = 9
LOAD_SCRATCHPAD_WAIT_CYCLE = 10
STORE_DMA_WAIT_CYCLE = 11
STORE_ACTIVE_CYCLE = 12
STORE_POOLING_CYCLE = 13
STORE_SCRATCHPAD_WAIT_CYCLE = 14
RESERVATION_FULL_CYCLE = 41
RESERVATION_ACTIVE_CYCLE = 42
EVENT_BITS = (INTERNAL_EVENTS - 1).bit_length()
INDEX_BITS = (COUNTERS - 1).bit_length()
EXTERNAL_EVENT_MASK = EXTERNAL_EVENTS - 1
COUNT_MASK = (1 << XLEN) - 1

Count = UInt(XLEN)
Event = UInt(EVENT_BITS)
CounterIndex = UInt(INDEX_BITS)
Register = UInt(5)


STORE_ACTIVE_CYCLE_EVENT = STORE_ACTIVE_CYCLE

TRANSLATION_CONTROL = ROCC.table(
    "funct",
    Row("FLUSH", FLUSH_FUNCT, payloads=ROCC_PAYLOAD(
        "flush",
        "Consume the queued command and send either the skip or the retry request. Both requests "
        "invalidate cached frontend translations and request a full TLB fence. Command consumption is "
        "independent of fence acceptance. An accepted fence clears a pending translation interrupt.",
        registers={
            "rs1": (("skip", 0, 1),),
        },
    )),
)

CLOCK_CONTROL = ROCC.table(
    "funct",
    Row("CLKGATE_EN", CLOCK_GATE_FUNCT, payloads=ROCC_PAYLOAD(
        "clkgate_en",
        "Set accelerator clock enable while idle.",
        registers={
            "rs1": (("enable", 0, 1),),
        },
        requirement="The selected elaboration has no clock gate.",
        availability="disabled",
    )),
)

PERFORMANCE_COUNTERS = ROCC.table(
    "funct",
    Row("COUNTER_OP", COUNTER_FUNCT, payloads=ROCC_PAYLOAD(
        "counter_op",
        "Return the selected live or snapshotted counter in rd. Read the value before applying the "
        "requested updates. Configuration sets the selected counter's event and source and clears its "
        "local count. Configure a counter before relying on its source flag. Taking a snapshot samples "
        "every counter with the currently selected counter's source kind and each counter's own event "
        "number. The snapshot freezes readback while live counts continue. Clearing it takes priority "
        "over snapshot capture. Global reset clears counts and the snapshot, and requests external "
        "counter reset. Event selections persist unless this command also configures the selected "
        "counter.",
        registers={
            "rs1": (
                ("reset_counters", 0, 1),
                ("reset_snapshot", 1, 1),
                ("snapshot", 2, 1),
                ("configure", 3, 1),
                ("index", 4, INDEX_BITS),
                ("event", 12, EVENT_BITS),
                ("external", 31, 1),
            ),
        },
    )),
)

# endregion

# region 9. Decoder and compiler catalog

def _effect_owners():
    from .block import host, lsu
    from .block.control import convolution, counter, matmul
    from .block.memory import translation
    from .block.mxu import issue
    return (lsu, issue, matmul, convolution, translation, host, counter)


ISA = InstructionSet(
    CONFIG_COMMAND, MEMORY_TRANSFERS, MESH_COMMANDS, TRANSLATION_CONTROL,
    MATRIX_LOOP_COMMANDS, THIRD_MOVE_IN, CONVOLUTION_COMMANDS, CLOCK_CONTROL,
    SCRATCHPAD_STORE, LOCAL_LOOP_COMMANDS, PERFORMANCE_COUNTERS,
    effect_owners=_effect_owners,
)
# endregion
