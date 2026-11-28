"""Atlas programming model, tensor layouts, legal issue and matrix mappings."""

from spec import BF16, FP8, Unresolved, software
from spec.intent.programming import ValueImplementation, ValueStep
from spec.intent.abi import TensorABI
from spec.intent.programming import (
    BankAccess, MatmulMapping, ProgrammingModel, RegisterScheduling, TileLayout,
    TileSelector, bind_tile_fields,
)
from spec.intent.software import (
    HostAccess, OperandAccess, RegisterStatus, RegisterWrite, SoftwareInterface, SoftwareOperation, UnitSoftware,
)

from . import app, arch, isa, nums
from .arch import DMA, HOST, MREG, MXU0, MXU1, SEQUENCER, VPU, WORD_BYTES, WORDS_PER_LINE
from .config import BF16_LANES_PER_MREG_ROW, ByteAddress, DMA_BEAT_BYTES, DMA_MAX_BYTES, TILE, VMEM_BYTES, WEIGHT_SLOTS

# region 1. Program submission and runtime completion

ISA = isa.ISA
ABI = arch.ADDRESS_SPACES

PROGRAMMING = ProgrammingModel(
    target="atlas",
    ingress="host_run_csr", issue_order=arch.AtlasArchitecture.issue_order,
    hazard_policy="software_scheduled", wait_instructions=(ISA["DELAY"], ISA["DMA_WAIT_ANY"]),
    retirement="scalar_issue_with_asynchronous_engine_completion",
)

PROGRAM_ACCESS = HostAccess(
    submit=RegisterWrite(arch.CSR_EXECUTION_OFFSET, 1, HOST.equations.advance_run_control),
    buffers=TensorABI(completion="tagged_dma_retirement"),
    scalar_halt=RegisterStatus(arch.CSR_STATUS_OFFSET, 1, HOST.equations.csr_read),
    result_ready=DMA.equations.dma_complete,
    visibility=arch.PLATFORM_MEMORY_CONTRACT,
)

MERLIN = Unresolved(
    "merlin_adapter", "Qualify Merlin-generated schedules against the exported Atlas caller obligations.",
)

# endregion

# region 2. Data layout and legal transfers

FP8_LAYOUT = TileLayout(FP8, TILE, TILE, TILE)
BF16_LAYOUT = TileLayout(BF16, TILE, TILE, BF16_LANES_PER_MREG_ROW)
FP8_TILE = nums.Fp8Tile
BF16_TILE = BF16[TILE, TILE]
HOST_ADDRESS_LIMIT = 1 << ByteAddress.width


@software.rule
def dma_addresses(host_bytes, vmem_words, size_bytes):
    assert 0 < size_bytes <= DMA_MAX_BYTES
    assert size_bytes % DMA_BEAT_BYTES == 0
    assert 0 <= host_bytes and host_bytes + size_bytes <= HOST_ADDRESS_LIMIT
    assert host_bytes % DMA_BEAT_BYTES == 0
    assert vmem_words >= 0
    assert vmem_words % WORDS_PER_LINE == 0
    assert vmem_words * WORD_BYTES + size_bytes <= VMEM_BYTES

# endregion

# region 3. Scheduling and completion

MREG_SCHEDULING = (SEQUENCER.equations.read_hazard, SEQUENCER.equations.write_hazard,
                   MREG.equations.mreg_bank, MREG.equations.select_mreg_bank_requests)
MREG_PORTS = BankAccess(MREG.resources.banks, MREG.equations.mreg_bank)


@software.rule
def program_obligations(observed):
    assert observed.scheduled_hazards == 0
    assert observed.pending_scalar_load_writeback_collisions == 0
    # Channel completion samples the selected DMA channel. Whole-system
    # completion also needs idle engines and retired responses and writes.
    if observed.claims_dma_complete:
        assert not observed.channel_busy
    if observed.claims_all_work_complete:
        assert observed.engines_idle
        assert observed.memory_responses_retired
        assert observed.pending_writes == 0


@software.rule
def dma_submission(current: DMA.edge.current, ports: DMA.edge.ports):
    # Sample a valid command with the pre-edge enqueue index and channel
    # state. A command can overrun an occupied slot even on an idle channel.
    if ports.command.valid:
        command = ports.command.bits
        assert not current.active[current.enqueue]
        assert not current.channel_busy[command.channel]
        assert 0 < command.size <= DMA_MAX_BYTES
        assert command.size % DMA_BEAT_BYTES == 0
        assert command.address % DMA_BEAT_BYTES == 0


@software.rule
def dma_store_prefetch_safety(current: DMA.edge.current, ports: DMA.edge.ports):
    # At each granted store read, its issuing slot must still own dispatch.
    if ports.vmem_read.valid and ports.vmem_read_grant:
        assert not current.dispatched[current.request_slot]

# endregion

# region 4. Compiler mappings

def matrix_mapping(target, dot, complete, push, multiply, accumulate, pop):
    activation = OperandAccess("activation", MREG.resources.banks, FP8_TILE)
    weights = OperandAccess("weight_slot", target.resources.weights, FP8_TILE)
    accumulator = OperandAccess("accumulator", target.resources.accumulators, BF16_TILE)
    source = OperandAccess("source", MREG.resources.banks, FP8_TILE)
    destination = OperandAccess("destination", MREG.resources.banks, BF16_TILE,
                                mapping=target.equations.bf16_pair_register)
    return UnitSoftware(target.name, (
        SoftwareOperation(push, target.equations.fp8_row, (source,), (weights,), complete),
        SoftwareOperation(multiply, dot, (activation, weights), (accumulator,), complete,
                          effect=target.effect(multiply)),
        SoftwareOperation(accumulate, dot, (activation, weights, accumulator), (accumulator,), complete,
                          effect=target.effect(accumulate)),
        SoftwareOperation(pop, target.equations.bf16_accumulator_half, (accumulator,), (destination,), complete),
    ), scheduling=(*MREG_SCHEDULING, target.equations.choose_stream_handoff))


def matrix_instructions(target):
    return tuple(ISA[f"{op}_{target.name.upper()}"]
                 for op in ("VMATPUSH_W", "VMATMUL", "VMATMUL_ACC", "VMATPOP_BF16"))


def paired_tile(name):
    return OperandAccess(name, MREG.resources.banks, BF16_TILE, mapping=MXU0.equations.bf16_pair_register)


VECTOR = UnitSoftware("vpu", (
    SoftwareOperation(ISA[isa.RESIDUAL_ADD], nums.add_bf16, (paired_tile("lhs"), paired_tile("rhs")),
                      (paired_tile("destination"),), VPU.equations.vector_complete),
    SoftwareOperation(ISA[isa.RELU], VPU.equations.relu_bf16, (paired_tile("source"),),
                      (paired_tile("destination"),), VPU.equations.vector_complete),
), scheduling=(*MREG_SCHEDULING, VPU.equations.assert_vector_pairs, VPU.equations.vector_accepts))

def tile_mapping(target, numerics):
    push, first, accumulate, pop = matrix_instructions(target)
    def compute_controls(command):
        return bind_tile_fields(command, weight_slot=TileSelector.WEIGHT_SLOT,
                                accumulator=TileSelector.ACCUMULATOR)

    controls = (
        *bind_tile_fields(push, weight_slot=TileSelector.WEIGHT_SLOT),
        *compute_controls(first), *compute_controls(accumulate),
        *bind_tile_fields(pop, accumulator=TileSelector.ACCUMULATOR),
    )
    return MatmulMapping(app.MATMUL, target, (TILE, TILE, TILE), push, first, accumulate, pop,
                         transpose_weights=True, weight_slots=WEIGHT_SLOTS, controls=controls,
                         readout_dtype=BF16, result_conversion=nums.widen_bf16, numerics=numerics)


MATMUL = (tile_mapping(MXU0, nums.SYSTOLIC), tile_mapping(MXU1, nums.ANCHORED))

INTERFACE = SoftwareInterface(ABI, ISA, PROGRAM_ACCESS, (
    matrix_mapping(MXU0, MXU0.equations.systolic_accumulator_lane, MXU0.equations.mxu0_complete, *matrix_instructions(MXU0)),
    matrix_mapping(MXU1, MXU1.equations.mxu1_anchor_dot, MXU1.equations.mxu1_complete, *matrix_instructions(MXU1)),
    VECTOR,
))

# endregion


@software
class AtlasSoftware:
    value_implementations = tuple(ValueImplementation(nums.DECODE_SCALE, (ValueStep(nums.scale_exponent, target),))
                                 for target in (MXU0, MXU1, VPU))
    activation_quantizers = (
        ValueImplementation(nums.QUANTIZE_ACTIVATION, (ValueStep(nums.quantize),)),
        ValueImplementation(nums.QUANTIZE_ACTIVATION, (ValueStep(nums.quantize, VPU),), ISA["VFP8PACK"]),
    )
    programming = PROGRAMMING
    address_spaces = ABI
    instruction_set = ISA
    layouts = (FP8_LAYOUT, BF16_LAYOUT)
    host = PROGRAM_ACCESS
    interface = INTERFACE
    scheduling = program_obligations
    matrix_dependencies = RegisterScheduling(ISA, "mreg")
    mreg_ports = MREG_PORTS
    issue_constraints = (SEQUENCER.equations.read_hazard, SEQUENCER.equations.write_hazard,
                        SEQUENCER.equations.assert_sequencer_resources)
    dma_addressing = dma_addresses
    submit_dma = dma_submission
    prefetch = dma_store_prefetch_safety
    matmul = MATMUL
