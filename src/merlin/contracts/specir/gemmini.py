"""Bind Gemmini's authored RoCC and integer declarations to Merlin."""

from merlin.contracts.authored import check_selected, matrix_case, scalar_equation
from merlin.contracts.numerics.arithmetic import signed


def bind_profile(record, source):
    config = source.config
    nums = source.nums
    cfg = config.GemminiConfig()
    check_selected(
        record["config"], MESH_DIM=cfg.mesh_dim, SCRATCHPAD_BYTES=cfg.scratchpad_bytes,
        ACCUMULATOR_BYTES=cfg.accumulator_bytes, SCRATCHPAD_BANKS=cfg.scratchpad_banks,
        ACCUMULATOR_BANKS=cfg.accumulator_banks, SCRATCHPAD_ROWS=cfg.scratchpad_rows,
        ACCUMULATOR_ROWS=cfg.accumulator_rows, DMA_MAX_BYTES=cfg.dma_max_bytes,
        DMA_ADDRESS_BITS=cfg.dma_address_bits, DMA_BEAT_BYTES=config.DMA_BEAT_BYTES,
        **{f"{engine.upper()}_QUEUE_DEPTH": count for engine, count in cfg.queue_depths.items()},
        **{f"{engine.upper()}_RESERVATION_ENTRIES": count for engine, count in cfg.reservations.items()},
    )
    numeric_view = record["nums"]
    for name, dtype in (("operand", nums.Operand), ("partial_sum", nums.PartialSum),
                        ("accumulator", nums.Accumulator), ("result", nums.Accumulator)):
        if numeric_view["formats"][name] != signed(dtype.bits):
            raise ValueError(f"{name}: authored arithmetic differs from the selected INT8 profile")
    math = nums.GemminiNumerics
    for name, body in (("mac", math.mac), ("add", math.accumulator_add), ("readout", math.full_readout)):
        numeric_view["functions"][name] = scalar_equation(name, body)
    matrix_case(record["app"], source.app.GemminiApplication.matmul, "declared_workload",
                operand=nums.Operand, result=nums.Accumulator, generate_inputs=True)
    return source.isa.catalog(tile_extent=cfg.mesh_dim, scratchpad_rows=cfg.scratchpad_rows,
                              accumulator_rows=cfg.accumulator_rows)
