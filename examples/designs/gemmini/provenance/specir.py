"""Compare the selected INT8 compiler contract with the authored assembly."""

import importlib


def configuration(prefix, system):
    config = system.config
    constants = {
        "DMA_MAX_BYTES": config.dma_max_bytes, "DMA_ADDRESS_BITS": config.dma_address_bits,
        "DMA_BEAT_BYTES": importlib.import_module(prefix + ".config").DMA_BEAT_BYTES,
        "MESH_DIM": config.mesh_dim, "SCRATCHPAD_BYTES": config.scratchpad_bytes,
        "ACCUMULATOR_BYTES": config.accumulator_bytes, "SCRATCHPAD_BANKS": config.scratchpad_banks,
        "ACCUMULATOR_BANKS": config.accumulator_banks, "SCRATCHPAD_ROWS": config.scratchpad_rows,
        "ACCUMULATOR_ROWS": config.accumulator_rows,
    }
    for engine in ("load", "execute", "store"):
        constants[f"{engine.upper()}_QUEUE_DEPTH"] = config.queue_depths[engine]
        constants[f"{engine.upper()}_RESERVATION_ENTRIES"] = config.reservations[engine]
    parameters = {"mesh_dim": config.mesh_dim, "scratchpad_banks": config.scratchpad_banks,
                  "accumulator_banks": config.accumulator_banks}
    domains = {"mesh_dim": {"role": "architectural", "values": [8, 16]}}
    return constants, domains, parameters, None


def check_views(design, prefix, system):
    constraints = system.sw.constraints
    for space in ("scratchpad", "accumulator"):
        memory = design.memory(space)
        assert memory["rows"] == constraints[f"{space}_rows"]
        assert memory["row_bytes"] == constraints[f"{space}_row_bytes"]
    for stage in ("load", "store"):
        engine = design.software["programming"]["completion"]["engine"]
        assert engine[stage] == constraints[f"{stage}_completion"]

    nums = importlib.import_module(prefix + ".nums")
    for port, native in zip(("operand", "partial_sum", "accumulator"),
                            (nums.Operand, nums.PartialSum, nums.Accumulator), strict=True):
        assert design.numerics["formats"][port]["bits"] == native.width
    workloads = {work["id"]: work for work in design.application["workloads"]}
    for model in importlib.import_module(prefix + ".app").GemminiApplication.models:
        native = model.workload
        public = workloads[native.id]
        assert public["phases"] == list(native.phases)
        assert public.get("dependencies", []) == [list(edge) for edge in native.dependencies]
        for observed, phase in zip(public["observed_phases"], native.observed_phases, strict=True):
            assert observed["id"] == phase.id and observed["invocations"] == phase.invocations
            for ports in ("inputs", "outputs"):
                assert observed[ports] == [
                    {"name": tensor.name, "dtype": tensor.dtype, "shape": list(tensor.shape)}
                    for tensor in getattr(phase, ports)
                ]
    return ["local memory geometry", "retirement boundaries", "numerical widths", "model tensor ABIs"]
