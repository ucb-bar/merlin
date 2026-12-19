"""Bind Atlas's authored declarations to the selected Merlin platform."""

from spec import E4M3_FORMAT, FP32_FORMAT

from merlin.contracts.authored import check_selected, matrix_case


def bind_profile(record, source):
    app = source.app.AtlasApplication
    cfg = source.config.AtlasConfig()
    check_selected(
        record["config"], TILE=cfg.tile, MREGS=cfg.matrix_registers,
        MREG_BANKS=cfg.mreg_banks, MREG_BANK_ROWS=cfg.mreg_bank_rows,
        IMEM_BYTES=cfg.imem_bytes, VMEM_BANKS=cfg.vmem_banks,
        VMEM_BANK_BYTES=cfg.vmem_bank_bytes, VMEM_LINE_BYTES=cfg.vmem_line_bytes,
        VMEM_LINES_PER_BANK=cfg.vmem_lines_per_bank, DMA_INFLIGHT=cfg.dma_outstanding,
        PE_ROWS_PER_STAGE=cfg.pe_rows_per_stage,
    )
    matrix_case(record["app"], app.matmul, "declared_workload",
                operand=E4M3_FORMAT.dtype, result=FP32_FORMAT.dtype)
    policy = record["nums"]["policy"]
    policy["subnormal_operand_flush"] = source.nums.MXU0_FLUSH_SUBNORMAL_OPERANDS
    policy["internal_arithmetic"]["operand_domain"] = {
        "exponent_range": list(source.nums.MXU0_RAW_OPERAND_EXPONENT_RANGE),
        "signed_zero": source.nums.MXU0_PRESERVE_SIGNED_ZERO,
    }
    # Check the portable view against the authored lane contracts before
    # replacing the portable ISA with its SpecIR projection.
    mappings = record["sw"].get("elementwise_mappings", {})
    expected = source.nums.VECTOR_COMPILER_SEMANTICS
    if set(mappings) != set(expected):
        raise ValueError("Atlas portable unary mapping inventory differs from the authored spec")
    for name, (operation, instruction) in expected.items():
        mapping = mappings[name]
        arithmetic = record["nums"]["elementwise"][mapping["semantics"]]
        if (arithmetic["operations"] != [operation] or mapping["instruction"]["id"] != instruction
                or (mapping["columns"], mapping["max_rows"]) != (cfg.tile, cfg.tile)):
            raise ValueError(f"Atlas portable unary mapping {name} differs from its spec")
    return source.isa.ISA


def bind_isa(rows, previous):
    for row in rows:
        if row["id"] == "VLOAD":
            for operand in row["register_operands"]:
                if operand["register_file"] == "mreg":
                    operand["wait_for_readers"] = False
        if row["id"] == "DMA_CONFIG_ANY" and not any(field["name"] == "channel" for field in row["operands"]):
            # The pinned Atlas emitter uses these ignored bits in its spelling.
            if row["mask"] & (7 << 12):
                raise ValueError("Atlas DMA_CONFIG_ANY changed the legacy channel encoding")
            row["operands"].insert(0, {"name": "channel", "offset": 12, "width": 3,
                                       "step": 1, "unit": "dma_channel"})
