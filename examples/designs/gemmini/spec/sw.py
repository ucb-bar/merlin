"""Bind matrix products, DMA, readout and completion to Gemmini instructions."""

from merlin.contracts.programming import (
    PRODUCT_INDEXING,
    MatrixCapability,
    MatrixOperands,
    Memory,
    Mover,
    RegisterFile,
    RowTransfer,
    SoftwareTarget,
    Step,
    TransferLimit,
    reservation_station,
    signed_result,
)

from .config import TARGET
from .nums import ACCUMULATOR_BITS


def memories(cfg):
    sp, acc = cfg.scratchpad, cfg.accumulator
    return (
        Memory("scratchpad", sp.size, sp.row_bytes, cfg.mesh_dim, "operand", sp.banks,
               bank_mapping="contiguous_rows"),
        Memory("accumulator", acc.size, acc.row_bytes, cfg.mesh_dim, "accumulator", acc.banks),
    )


def matrix_unit(cfg, isa, scratchpad, accumulator):
    """PRELOAD selects the weights and output. The product uses no second input tile."""
    weights = RegisterFile("mesh", isa.mesh)
    preload = Step(
        isa["PRELOAD"], "preload",
        destination_accumulate="accumulate_destination",
        destination_is_accumulator=1,
    )
    product = Step(
        isa["COMPUTE_PRELOADED"], "compute",
        b_row=cfg.scratchpad.rows - 1,
        b_garbage=1, b_read_full=1, b_accumulate=1, b_is_accumulator=1,
    )
    return MatrixCapability(
        name="matmul",
        tile=(cfg.mesh_dim,) * 3,
        operands=MatrixOperands(scratchpad, weights, accumulator),
        equation="raw_i8",
        result=signed_result(ACCUMULATOR_BITS),
        load_weights=preload,
        first_product=product,
        next_product=product,
        readout=Step(isa["MVOUT"], "mvout", source_is_accumulator=1, source_read_full=1),
        retained=("rhs",),
        indexing=PRODUCT_INDEXING,
    )


def dma(cfg, *memories):
    """One command must fit at least one local row. Overlapping host accesses need a fence."""
    width = max(cfg.dma.max_bytes, *(memory.row_bytes for memory in memories))
    limit = TransferLimit(width, cfg.dma.aligned_to, cfg.dma.aligned_to)
    return Mover("dma", limit, limit, unordered=("load", "store"))


def readouts(cfg, isa, unit):
    """Raw i32 and scaled i8 share the store instruction and differ in one control bit."""
    bias = Step(isa["MVIN"], "move_in", destination_is_accumulator=1)
    narrow = Step(isa["MVOUT"], "mvout", source_read_full=0)
    store = Step(isa["CONFIG"], "store", activation=1, accumulator_scale_bits="scale")
    return dict(
        raw=dict(
            bias_preload=bias.binding("destination_is_accumulator"),
            control=unit.readout.binding("source_read_full"),
        ),
        scaled=dict(
            control=narrow.binding("source_read_full"),
            scale=store.binding("accumulator_scale_bits"),
            scale_columns=cfg.mesh_dim,
            relu_after_narrow=store.binding("activation"),
        ),
    )


def programming(isa):
    """A store retires at dispatch. Host visibility requires a separate synchronization rule."""
    load = Step(isa["CONFIG"], "load")
    execute = Step(isa["CONFIG"], "execute")
    store = Step(isa["CONFIG"], "store")
    rows = RowTransfer(
        flush=isa["FLUSH"].name,
        host_pitch=load.field("host_stride_bytes", store),
        input_pitch=execute.field("a_stride"),
        output_pitch=execute.field("c_stride"),
        gain=execute.field("accumulator_scale_bits", store),
        repeat=load.field("pixel_repeats"),
        unused_operand="b",
    )
    return reservation_station(
        rows=rows,
        ingress="rocc_ready_valid",
        load_ready="local rows written",
        store_ready="local rows dispatched",
        host_visibility="Bind the final host memory write and its visibility to the software completion event.",
    )


def target(cfg, isa):
    scratchpad, accumulator = memories(cfg)
    unit = matrix_unit(cfg, isa, scratchpad, accumulator)
    lanes = ("byte_sum", "byte_pool")
    return SoftwareTarget(
        name=TARGET,
        isa=isa,
        memories=(scratchpad, accumulator),
        dot=(unit,),
        movers=(dma(cfg, scratchpad, accumulator),),
        programming=programming(isa),
        unresolved=("Bind the platform host-memory visibility event before claiming completed device execution.",),
        extra=dict(
            readout_bindings={unit.name: readouts(cfg, isa, unit)},
            elementwise_mappings={op: dict(semantics=op, storage=accumulator.name) for op in lanes},
            host=dict(extensions=["zba", "zbb", "zbs"]),
        ),
    )
