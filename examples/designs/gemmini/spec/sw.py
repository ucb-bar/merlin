"""Gemmini software interface.

target() binds the matrix unit to RoCC commands, local memories and the completion events a host can
observe. The reservation station orders dependent commands, so the unit has no issue timing.
"""

from merlin.contracts.programming import (
    PRODUCT_INDEXING, MatrixCapability, MatrixOperands, Memory, Mover, RegisterFile, SoftwareTarget, Step,
    TransferLimit,
)

from .config import DMA_ALIGNED_TO
from .nums import ACCUMULATOR_BITS, OPERAND_BITS

RESULT = {"readout": {"dtype": "sint", "bits": ACCUMULATOR_BITS},
          "application": {"dtype": "sint", "bits": ACCUMULATOR_BITS}}


def memories(cfg):
    scratchpad = Memory("scratchpad", cfg.scratchpad_bytes, cfg.mesh_dim * OPERAND_BITS // 8, cfg.mesh_dim,
                        "operand", cfg.scratchpad_banks)
    accumulator = Memory("accumulator", cfg.accumulator_bytes, cfg.mesh_dim * ACCUMULATOR_BITS // 8, cfg.mesh_dim,
                         "accumulator", cfg.accumulator_banks)
    return scratchpad, accumulator


def matrix_unit(cfg, isa, scratchpad, accumulator):
    # The product names no B tile: the partial sums come from the accumulator.
    product = Step(isa["COMPUTE_PRELOADED"], "compute", b_row=cfg.scratchpad_rows - 1, b_garbage=1, b_read_full=1,
                   b_accumulate=1, b_is_accumulator=1)
    return MatrixCapability(
        "matmul", (cfg.mesh_dim,) * 3, MatrixOperands(scratchpad, RegisterFile("mesh", isa.mesh), accumulator),
        "raw_i8", RESULT,
        load_weights=Step(isa["PRELOAD"], "preload", destination_accumulate="accumulate_destination",
                          destination_is_accumulator=1),
        first_product=product, next_product=product,
        readout=Step(isa["MVOUT"], "mvout", source_is_accumulator=1, source_read_full=1),
        retained=("rhs",), indexing=PRODUCT_INDEXING,
    )


def dma(cfg, *rows):
    # One command row: LoadController.scala takes the larger of dma_maxbytes and one mesh-wide local row;
    # StoreController.scala moves at least one block.
    limit = TransferLimit(max(cfg.dma_max_bytes, *rows), DMA_ALIGNED_TO, DMA_ALIGNED_TO)
    # ReservationStation.scala holds a load only until the loads before it have issued, not finished, so two
    # loads into the same rows may land in either order. A fence, or a command that uses the rows, orders them.
    # It compares local rows only, and a store is done once dispatched, so host bytes need a fence between a store
    # and a later load, and between a load and a later store that does not use the loaded rows.
    return Mover("dma", limit, limit, unordered=("load", "store"))


def readouts(cfg, isa, unit):
    """How a bias enters the accumulator and how its sums leave, raw or scaled to the operand type."""
    bias = Step(isa["MVIN"], "move_in", destination_is_accumulator=1)
    narrow = Step(isa["MVOUT"], "mvout", source_read_full=0)
    store = Step(isa["CONFIG"], "store", activation=1, accumulator_scale_bits="scale")
    return {"raw": {"bias_preload": bias.binding("destination_is_accumulator"),
                    "control": unit.readout.binding("source_read_full")},
            "scaled": {"relu_after_narrow": store.binding("activation"),
                       "control": narrow.binding("source_read_full"),
                       "scale": store.binding("accumulator_scale_bits"), "scale_columns": cfg.mesh_dim}}


PROGRAMMING = {
    "ingress": "rocc_ready_valid", "issue_order": "dependency_ready_per_queue",
    "hazard_policy": "hardware_reservation_station", "retirement": "reservation_tag_completion",
    "wait_instructions": [],
    "completion": {
        "buffers": "platform_host_visibility",
        "result_ready": {"unresolved": {
            "subject": "machine_binding",
            "reason": "Bind the final host memory write and its visibility to the software completion event."}},
        "engine": {"region": "issue.retire", "load": "local rows written", "store": "local rows dispatched"},
    },
}


def target(cfg, isa):
    scratchpad, accumulator = memories(cfg)
    unit = matrix_unit(cfg, isa, scratchpad, accumulator)
    return SoftwareTarget(
        "gemmini", isa, (scratchpad, accumulator), (unit,), (dma(cfg, scratchpad.row_bytes, accumulator.row_bytes),),
        PROGRAMMING, ("Bind the platform host-memory visibility event before claiming completed device execution.",),
        extra={"readout_bindings": {unit.name: readouts(cfg, isa, unit)},
               # Loads widen bytes and can add to a row; the scaled readout saturates the sum.
               "elementwise_mappings": {"byte_sum": {"semantics": "byte_sum", "storage": accumulator.name},
                                        "byte_pool": {"semantics": "byte_pool", "storage": accumulator.name}},  # its store can pool
               "host": {"extensions": ["zba", "zbb", "zbs"]}},  # beyond RV64GC, from the SoC's device tree
    )
