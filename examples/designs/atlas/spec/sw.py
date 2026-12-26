"""Atlas software interface.

target() binds each matrix unit to its instructions, registers and issue timing. Products read matrix
registers and weight slots and keep their sums in the unit's own accumulators. VLOAD and VSTORE move
registers to VMEM, and DMA moves VMEM to the host. Software places every wait.
"""

from merlin.contracts.programming import (
    IssueTiming, MatrixCapability, MatrixOperands, Memory, Mover, RegisterFile, SoftwareTarget, Step, TransferLimit,
)

from .config import PLATFORM
from .isa_encoding import AtlasEncoding, MReg

RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16},
          "application": {"dtype": "fp32.raw", "bits": 32}, "conversion": "widen_bf16"}

# A product spends one cycle in the command register and one reading its activation row.
PRODUCT_START_CYCLES = 2
# A VLOAD or VSTORE adds its command register, the memory read and the response register.
VECTOR_TRANSFER_OVERHEAD_CYCLES = 3


def register_file(bank):
    return RegisterFile(bank.register_file, bank.holds)


def systolic_timing(cfg):
    """MXU0. Activations travel across the columns while sums travel down the PE stages."""
    last_stage = (cfg.tile - 1) // cfg.pe_rows_per_stage
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + last_stage + cfg.tile - 1,
                       weight_read_cycles=cfg.tile + last_stage, tracker_depth=cfg.systolic_trackers,
                       serialize_weight_fill=False, serialize_accumulator_fill=False, read_ports=2)


def inner_product_timing(cfg):
    """MXU1. Each cut of the adder tree adds one pipeline stage."""
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + 1 + len(cfg.inner_product_cuts),
                       weight_read_cycles=cfg.tile, tracker_depth=cfg.inner_product_trackers,
                       serialize_weight_fill=True, serialize_accumulator_fill=True, read_ports=2)


def matrix_unit(cfg, isa, unit, equation, timing, *, seeded):
    weights, sums = register_file(AtlasEncoding.MXU.weights), register_file(AtlasEncoding.MXU.accumulators)

    def step(name):
        return Step.selecting(isa[f"{name}_{unit}"], weights, sums)

    return MatrixCapability(
        f"{unit.lower()}_matmul", (cfg.tile,) * 3, MatrixOperands(register_file(MReg.bank), weights, sums),
        equation, RESULT, load_weights=step("VMATPUSH_W"), load_seed=step("VMATPUSH_ABF16") if seeded else None,
        first_product=step("VMATMUL"), next_product=step("VMATMUL_ACC"), readout=step("VMATPOP_BF16"),
        tracker=timing, transpose_weights=True,
    )


def vector_mapping(cfg, name, instruction):
    return {"semantics": name, "columns": cfg.tile, "max_rows": cfg.tile, "instruction": {"id": instruction.name}}


def programming(isa):
    return {
        "ingress": "host_run_csr", "issue_order": "in_order", "hazard_policy": "software_scheduled",
        "retirement": "scalar_issue_with_asynchronous_engine_completion",
        # DELAY advances scalar time without completing any DMA. Only the selected channel retires.
        "wait_instructions": [isa["DMA_WAIT_ANY"].name],
        "completion": {
            "buffers": "tagged_dma_retirement",
            "result_ready": {"region": "dma.transfer"},
            "scalar_halt": {"byte_offset": 8, "mask": 1, "read": "host.csr_read"},
            "visibility": {"unresolved": {
                "subject": "platform_memory_contract",
                "reason": "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
                          "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
                          "on the reset edge."}},
        },
    }


def target(cfg, isa):
    vmem = Memory("vmem", cfg.vmem_bytes, cfg.vmem_line_bytes, cfg.vmem_line_bytes, "operand", cfg.vmem_banks,
                  unit="word", unit_bytes=4)
    # One DMA command moves at most dma_max_bytes (DmaParams.scala maxTransferBytes); its host address
    # and size are whole system-bus beats (DMA_ALIGN). DMA.scala sizes the store data queue for exactly
    # that many bytes and overflows past it. Its beat counter would let a longer load through, but the
    # documented maximum covers both directions.
    beat = PLATFORM["system_bytes"]
    limit = TransferLimit(cfg.dma_max_bytes, size_multiple=beat, address_multiple=beat)
    vector = {"relu": isa["VRELU"], "pack_fp8": isa["VFP8PACK"]}
    return SoftwareTarget(
        "atlas", isa, (vmem,),
        (matrix_unit(cfg, isa, "MXU0", "fp8_bf16_systolic", systolic_timing(cfg), seeded=False),  # rounds at every PE
         matrix_unit(cfg, isa, "MXU1", "anchored_dot", inner_product_timing(cfg), seeded=True)),  # rounds once per product
        (Mover("dma", limit, limit, channels=cfg.dma_channels),), programming(isa),
        ("Merlin's allocation check does not place matrix registers or pair them for BF16 results. Its schedule "
         "checker covers VMEM transfers and matrix commands, not DMA, vector or scalar ones.",
         "VMATPUSH_ABF16_MXU0 loads a saved sum, but no RTL test or numerical reference covers it, so "
         "mxu0_matmul declares no load_seed.",
         "Bind platform memory visibility before claiming completed device execution."),
        address_spaces={"instruction": {"unit": "word", "bytes_per_unit": 4},
                        "scalar": {"unit": "byte", "bytes_per_unit": 1},
                        "vmem_word": {"unit": vmem.unit, "bytes_per_unit": vmem.address_unit},
                        "vector": {"unit": "line", "bytes_per_unit": vmem.row_bytes}},
        issue_period=1,
        transfer_cycles={isa[name].name: cfg.tile + VECTOR_TRANSFER_OVERHEAD_CYCLES for name in ("VLOAD", "VSTORE")},
        extra={"elementwise_mappings": {name: vector_mapping(cfg, name, op) for name, op in vector.items()}},
    )
