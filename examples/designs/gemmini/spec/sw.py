"""Gemmini's RoCC programming model, local row layouts and weight-stationary mapping."""

from spec import software
from spec.intent.programming import ValueImplementation, ValueStep
from spec.intent.abi import TensorABI
from spec.intent.programming import BankAccess, MatmulMapping, ProgrammingModel, TileLayout, TileSelector, bind_tile_fields
from spec.intent.software import HostAccess, OperandAccess, SoftwareInterface, SoftwareOperation, UnitSoftware

from . import app, arch, isa, nums
from .arch import BANKS, MESH, RESERVATION, ROWS, STORE
from .config import MESH_DIM
from .block import mxu
from .block.memory import transfers

# region 1. RoCC submission and tagged completion

ISA = isa.ISA
ABI = (arch.HOST_MEMORY, arch.SCRATCHPAD_ROWS, arch.ACCUMULATOR_ROWS)

PROGRAMMING = ProgrammingModel(
    target="gemmini",
    ingress="rocc_ready_valid", issue_order="dependency_ready_per_queue",
    hazard_policy="hardware_reservation_station", wait_instructions=(),
    retirement="reservation_tag_completion",
)
ROCC_ACCESS = HostAccess(submit=isa.ROCC, buffers=TensorABI(completion="platform_host_visibility"),
                         result_ready=arch.HOST_STORE_COMPLETION)

# endregion

# region 2. Tensor layouts, operands and scheduling

SCRATCHPAD_LAYOUT = TileLayout(nums.Operand, MESH_DIM, MESH_DIM, MESH_DIM)
ACCUMULATOR_LAYOUT = TileLayout(nums.Accumulator, MESH_DIM, MESH_DIM, MESH_DIM)
SCRATCHPAD = BANKS.resources.scratchpad
ACCUMULATOR = BANKS.resources.accumulator
CONFIGURATION = STORE.resources.config

WEIGHTS = OperandAccess("stationary_weights", arch.RESIDENT_WEIGHTS)
DESTINATION = OperandAccess("destination_row", arch.OUTPUT_TAGS)
ACCUMULATE = OperandAccess("destination_accumulate", arch.OUTPUT_TAGS)
LOAD_ROW = OperandAccess("destination_row", ACCUMULATOR, mapping=transfers.local_row_offset)
STORE_ROW = OperandAccess("source_row", ACCUMULATOR, mapping=transfers.tile_source_row)
HOST_OUTPUT = OperandAccess("host_address", arch.HOST_MEMORY, mapping=transfers.host_byte_offset)

# endregion

# region 3. Mesh, move-in and readout mappings

PRELOAD = ISA["PRELOAD"]
COMPUTE = ISA["COMPUTE_PRELOADED"]
MVIN = ISA["MVIN"]
MVOUT = ISA["MVOUT"]

def zero_seed_controls():
    """Drive the address fields tested by the ISA's zero-seed predicate."""
    seed = next(reg for reg in COMPUTE.payloads[0].registers if reg.register == "rs2")
    values = {}
    for field in seed.fields:
        bits = (1 << field.width) - 1
        if (isa.GARBAGE_MASK >> field.offset) & bits:
            values[field.name] = (isa.GARBAGE_ADDRESS >> field.offset) & bits
    return bind_tile_fields(COMPUTE, register=seed.register, **values)


def accumulator_readout(full):
    return bind_tile_fields(MVOUT, register="rs2", source_is_accumulator=1, source_read_full=int(full))


MATMUL = MatmulMapping(
    app.MATMUL, MESH, (MESH_DIM, MESH_DIM, MESH_DIM), PRELOAD, COMPUTE, COMPUTE, MVOUT,
    controls=(
        *bind_tile_fields(PRELOAD, register="rs2", destination_accumulate=TileSelector.ACCUMULATE,
                          destination_is_accumulator=1),
        *zero_seed_controls(),
        *accumulator_readout(full=True),
    ),
    readout_dtype=nums.Accumulator, numerics=nums.WEIGHT_STATIONARY,
)


def fields(command):
    return {field.name: field for register in command.payloads[0].registers for field in register.fields}


LOAD = fields(MVIN)
COMPUTATION = UnitSoftware("mesh", (
    SoftwareOperation(PRELOAD, mxu.scratchpad_lane, (OperandAccess("preload_row", SCRATCHPAD),),
                      (WEIGHTS, DESTINATION, ACCUMULATE), mxu.execute_retired),
    SoftwareOperation(COMPUTE, nums.RAW_DOT,
                      (OperandAccess("a_row", SCRATCHPAD), WEIGHTS, DESTINATION, ACCUMULATE),
                      (OperandAccess("preloaded_destination", ACCUMULATOR),), mxu.execute_retired,
                      requires=(isa.is_garbage_address, nums.replaces_accumulator), tiling=arch.RAW_DOT_TILING),
))
MOVE_IN = UnitSoftware("accumulator", (
    SoftwareOperation(MVIN, transfers.move_in_lane,
                      (OperandAccess("host_address", arch.HOST_MEMORY, mapping=transfers.host_element_address), LOAD_ROW),
                      (LOAD_ROW,), transfers.load_retired, requires=(transfers.ordinary_tile_fits,),
                      when=((LOAD["destination_is_accumulator"], 1), (LOAD["destination_accumulate"], 1))),
), implementation=arch.BANKS)


def readout(computes, *, full, settings=(), requires=()):
    return SoftwareOperation(
        MVOUT, computes, (STORE_ROW, *settings), (HOST_OUTPUT,), ROCC_ACCESS.result_ready,
        requires=(transfers.ordinary_tile_store, isa.tile_move_out_fits, *requires),
        when=tuple((control.field, control.value) for control in accumulator_readout(full)),
    )


READOUT = UnitSoftware("readout", (
    readout(nums.raw_readout, full=True),
    readout(nums.scaled_readout, full=False, requires=(nums.positive_finite_scale,),
            settings=(OperandAccess("scale_bits", CONFIGURATION, mapping=transfers.configured_scale),
                      OperandAccess("relu", CONFIGURATION, mapping=transfers.configured_relu))),
))
INTERFACE = SoftwareInterface(ABI, ISA, ROCC_ACCESS, (COMPUTATION, MOVE_IN, READOUT))

# endregion


@software
class GemminiSoftware:
    value_implementations = (ValueImplementation(nums.ACCUMULATE, (ValueStep(nums.accumulator_add, BANKS),)),)
    programming = PROGRAMMING
    address_spaces = ABI
    instruction_set = ISA
    layouts = (SCRATCHPAD_LAYOUT, ACCUMULATOR_LAYOUT)
    host = ROCC_ACCESS
    interface = INTERFACE
    scratchpad_ports = BankAccess(SCRATCHPAD, ROWS.equations.scratchpad_bank)
    accumulator_ports = BankAccess(ACCUMULATOR, ROWS.equations.accumulator_bank)
    dependencies = RESERVATION.equations.dependencies_at_allocation
    issue = RESERVATION.equations.ready_entries
    completion = RESERVATION.equations.report_completions
    matmul = MATMUL
