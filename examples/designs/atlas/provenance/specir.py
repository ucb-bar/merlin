"""Compare the selected Atlas compiler contract with the authored assembly."""

import importlib


def configuration(prefix, system):
    config = system.config
    constants = {
        "TILE": config.tile, "MREGS": config.matrix_registers, "MREG_BANKS": config.mreg_banks,
        "MREG_BANK_ROWS": config.mreg_bank_rows, "IMEM_BYTES": config.imem_bytes,
        "VMEM_BANKS": config.vmem_banks, "VMEM_BANK_BYTES": config.vmem_bank_bytes,
        "VMEM_LINE_BYTES": config.vmem_line_bytes, "VMEM_LINES_PER_BANK": config.vmem_lines_per_bank,
        "DMA_INFLIGHT": config.dma_outstanding, "PE_ROWS_PER_STAGE": config.pe_rows_per_stage,
    }
    domains = {
        "tile": {"role": "architectural", "values": [16, 32]},
        "mreg_banks": {"role": "microarchitectural", "values": [32, 64]},
        "vmem_line_bytes": {"role": "derived", "values": []},
    }
    return constants, domains, {
        "tile": config.tile, "mreg_banks": config.mreg_banks, "pe_rows_per_stage": config.pe_rows_per_stage,
        "dma_inflight": config.dma_outstanding,
    }, None


def decorate_source(system, source):
    scheduling = system.sw.mreg_scheduling
    bypass = {instruction.name for instruction in scheduling.bypass_pending_readers}
    for row in source["instructions"]:
        for operand in row.get("register_operands", ()):
            if row["id"] in bypass and operand["register_file"] == scheduling.register_file:
                operand["wait_for_readers"] = False


def check_views(design, prefix, system):
    target = system.sw
    assert design.software["programming"]["wait_instructions"][-1] == target.wait_channel.name
    for name, dot in zip(("mxu0_matmul", "mxu1_matmul"), target.dot, strict=True):
        mapping = design.software["mappings"][name]
        assert mapping["tile"] == list(target.tile)
        assert mapping["weight_slots"] == dot.weight_slots
        assert mapping["transpose_weights"] == (target.weight_layout[0] == "output_column")
        stages = {stage["role"]: stage["instruction"] for stage in mapping["stages"]}
        for role in ("load_weights", "first_product", "next_product", "readout"):
            native = getattr(dot, "readout_bf16" if role == "readout" else role)
            assert stages[role] == native.name
    app = importlib.import_module(prefix + ".app").AtlasApplication
    fanout = next(work for work in design.application["workloads"] if work["id"] == app.dot_relu_add.id)
    observed = fanout["observed_phases"][0]
    phase = app.dot_relu_add.observed_phases[0]
    assert observed["id"] == phase.id and observed["invocations"] == phase.invocations
    for ports in ("inputs", "outputs"):
        assert observed[ports] == [
            {"name": tensor.name, "dtype": tensor.dtype, "shape": list(tensor.shape)}
            for tensor in getattr(phase, ports)
        ]
    _check_conversions(design, system.nums)
    return ["matrix mappings", "MREG scheduling", "fanout tensor ABI", "compiler conversion rules"]


def _check_conversions(design, numerics):
    from spec.dsl.semantics.captured_values import CapturedFunction, evaluate

    contract = design.numerics["policy"]["conversion_contract"]["bf16_pack_exact"]
    pack = CapturedFunction("pack", numerics.exact_pack).record()
    scales = CapturedFunction("scales", numerics.reciprocal_scales).record()
    widen = CapturedFunction("widen", numerics.readout_fp32).record()
    for value in (0, 0x8000, 0x0080, 0x3F80, 0x3F81, 0x7F00, 0x7F80, 0xBF80):
        assert evaluate(widen, value) == value << 16
        exponent = (value >> 7) & 255
        for scale in (0, 114, 120, 126, 127, 133, 134, 254, 255):
            lower, upper = contract["packed_exponent"]
            exponent_min, exponent_max = contract["bf16_exponent"]
            fraction_mask = (1 << contract["bf16_fraction_low_zero_bits"]) - 1
            normal = (exponent_min <= exponent <= exponent_max
                      and lower <= exponent - scale <= upper and value & fraction_mask == 0)
            expected = scale <= contract["e8m0_max_finite_code"] and (
                value == 0 and contract["allow_positive_zero"] or normal
            )
            assert evaluate(pack, value, scale) == expected
    for lhs, rhs in ((0, 254), (1, 253), (127, 127), (126, 127), (255, 255)):
        expected = (max(lhs, rhs) <= contract["e8m0_max_finite_code"]
                    and lhs + rhs == contract["reciprocal_scale_code_sum"])
        assert evaluate(scales, lhs, rhs) == expected


def public_additions(public, native):
    row = next(row for row in public if row["id"] == "DMA_CONFIG_ANY")
    original = next(row for row in native if row["id"] == "DMA_CONFIG_ANY")
    channel = {"name": "channel", "offset": 12, "width": 3, "step": 1, "unit": "dma_channel"}
    if channel in row["operands"] and channel not in original["operands"]:
        if original.get("effect") != "Set the shared upper host address." or original["mask"] & (7 << 12):
            raise ValueError("Atlas DMA_CONFIG_ANY no longer has the shared-base encoding")
        row["operands"].remove(channel)
        return ["DMA_CONFIG_ANY.channel exposes ignored bits 14:12 for legacy encoding"]
    return []
