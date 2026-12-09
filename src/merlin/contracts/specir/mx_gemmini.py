"""Bind the selected MX profile and its RTL payload refinements to Merlin."""

from dataclasses import asdict

from spec import FP32_FORMAT

from merlin.contracts.authored import check_selected, matrix_case


def bind_profile(record, source):
    selection = record["config"]["parameters"]
    cfg = source.config.MxGemminiConfig()
    check_selected(
        record["config"], MESH_DIM=cfg.dim, SCRATCHPAD_ROWS=cfg.scratchpad_rows,
        SCRATCHPAD_BYTES=cfg.scratchpad_rows * cfg.dim, SCRATCHPAD_BANKS=cfg.scratchpad_banks,
        SCRATCHPAD_BANK_BYTES=cfg.bank_bytes, SCRATCHPAD_ADDRESS_BITS=cfg.scratchpad_address_bits,
        ROW_ADDRESS_BITS=cfg.row_bits, ACCUMULATOR_ROWS=cfg.accumulator_rows,
        SCALE_BLOCK=source.nums.SCALE_BLOCK, CODEBOOK_TABLES=cfg.codebook_tables,
        CODEBOOKS_PER_HALF=cfg.codebooks_per_half, VECTOR_LANES=cfg.vector_lanes,
        MIXED_PRODUCTS=cfg.mixed_products, SIGNIFICAND_FRAGMENT_BITS=cfg.significand_fragment_bits,
    )
    isa = source.isa.catalog(cfg.row_bits)
    app = source.app.application_spec(selection["model"])
    projection = source.nums.select_projection(selection["projection"])
    math = source.nums.numerical_spec(cfg.dim, projection, app)
    software = source.sw.MxGemminiSoftware.for_profile(cfg, projection, isa, app)
    schedule = asdict(software.decoder_schedule)
    schedule["attention_key_blocks"] = list(schedule["attention_key_blocks"])
    if schedule != selection["decoder_schedule"]:
        raise ValueError("authored decoder schedule differs from the selected platform")
    for key in ("fp4_rounding", "fp6_lut_assignment", "input_scale_direction", "output_scale_direction",
                "product", "reduction", "tile_accumulation", "kernel_comparison", "quality_metric"):
        record["nums"]["policy"][key] = getattr(math, key)
    record["nums"]["policy"]["operand_scale"].update(asdict(source.nums.E8M0_SCALE))
    matrix_case(record["app"], app.query_projection, "query_projection",
                operand=FP32_FORMAT.dtype, result=FP32_FORMAT.dtype)
    return isa


# Native host packets use broad fields. CCA needs their selected RTL subfields.
_TILE_PAYLOADS = {
    "MVIN2": {"rs2": "destination"}, "MVIN": {"rs2": "destination"},
    "MVIN3": {"rs2": "destination"}, "MVOUT": {"rs2": "source"},
    "COMPUTE_PRELOADED": {"rs1": "a", "rs2": "b"},
    "COMPUTE_ACCUMULATE": {"rs1": "a", "rs2": "b"},
    "PRELOAD": {"rs1": "preload", "rs2": "destination"},
    "STORE_SPAD": {"rs1": "destination", "rs2": "source"},
    "LOOP_WS_CONFIG_BOUNDS": {"rs1": "pad"},
}


def bind_isa(rows, previous):
    for row in rows:
        command = row["id"]
        if command in _TILE_PAYLOADS:
            selected = previous[command]
            if (row["mask"], row["match"]) != (selected["mask"], selected["match"]):
                raise ValueError(f"{command}: authored word changed relative to the RTL payload refinement")
            old = selected["payloads"][0]["registers"]
            for register, rtl in zip(row["payloads"][0]["registers"], old, strict=True):
                prefix = _TILE_PAYLOADS[command].get(register["register"])
                if prefix is None:
                    continue
                _check_refinement(command, register, rtl, prefix)
                register["fields"] = rtl["fields"]
        elif command == "MX_READ_SMEM":
            selected = previous[command]
            if (row["mask"], row["match"]) != (selected["mask"], selected["match"]):
                raise ValueError(f"{command}: authored word changed relative to the pinned RTL")
            for key in ("availability", "requirement"):
                row["payloads"][0][key] = selected["payloads"][0][key]


def _check_refinement(command, register, rtl, prefix):
    if (register["register"], register["width"]) != (rtl["register"], rtl["width"]):
        raise ValueError(f"{command}: authored register changed relative to the RTL payload refinement")
    if prefix == "pad":
        compatible = register["fields"] == [
            {**part, "name": part["name"].removeprefix("pad_")} for part in rtl["fields"]
        ]
    else:
        fields = register["fields"]
        layout = (("destination", 0, 32), ("stride", 32, 32)) if (
            command == "STORE_SPAD" and prefix == "destination"
        ) else (("local_address", 0, 32), ("columns", 32, 16), ("rows", 48, 16))
        compatible = fields == [
            {"name": name, "offset": offset, "width": width, "step": 1}
            for name, offset, width in layout
        ]
    if not compatible:
        raise ValueError(f"{command}.{register['register']}: authored fields changed relative to the RTL payload refinement")
