"""Bind the selected MX profile and its RTL payload refinements to Merlin."""

from dataclasses import asdict
import hashlib

from spec import BF16, FP32_FORMAT

from merlin.common.digest import is_sha256
from merlin.contracts.authored import check_selected, matrix_case
from merlin.contracts.model import canonical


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


def bind_scalar_vpu(record, source, profile):
    """Select the DIM16 Rocket VPU ABI supported by the placed backend."""
    if (not isinstance(profile, dict) or profile.get("schema") != "mx_gemmini.target_profile.v2"
            or profile.get("transport") != "rocket_rocc"
            or profile.get("qualification") != "structural_unqualified"
            or not isinstance(profile.get("name"), str) or not profile["name"]):
        raise ValueError("expected a source-bound MX Rocket VPU profile v2")
    geometry, resources = (profile.get(name, {}) for name in ("geometry", "resources"))
    if not isinstance(geometry, dict) or not isinstance(resources, dict):
        raise ValueError("MX VPU profile requires geometry and resource records")
    cfg = source.config.MxGemminiConfig()
    expected = {"mesh_rows": cfg.dim, "mesh_columns": cfg.dim, "tile_rows": 1, "tile_columns": 1}
    if cfg.dim != 16 or geometry != expected or resources.get("vpu") is not True:
        raise ValueError("MX scalar compiler requires the DIM16 Rocket VPU geometry")
    scratchpad = record["sw"]["memories"]["scratchpad"]
    vpu = resources.get("vpu_config")
    if (not isinstance(vpu, dict) or type(vpu.get("units")) is not int or vpu["units"] < 1
            or resources.get("scratchpad_bytes") != scratchpad["bytes"]
            or resources.get("scratchpad_banks") != scratchpad["banks"]
            or resources.get("accumulator_bytes") != record["sw"]["memories"]["accumulator"]["bytes"]):
        raise ValueError("MX VPU profile and selected design disagree on storage or VPU resources")
    provenance = profile.get("source")
    if (not isinstance(provenance, dict) or not all(
        isinstance(revision := provenance.get(name), str) and len(revision) == 40
        and all(char in "0123456789abcdef" for char in revision)
        for name in ("gemmini_revision", "mxgen_revision")
    )):
        raise ValueError("MX VPU profile requires pinned Gemmini and MxGen revisions")
    hashes = provenance.get("sha256")
    if (not isinstance(hashes, dict) or any(not is_sha256(hashes.get(path)) for path in (
        "src/main/scala/gemmini/GemminiISA.scala", "src/main/scala/gemmini/vpu/Vpu.scala",
    ))):
        raise ValueError("MX VPU profile lacks pinned RTL decoder and VPU sources")

    arithmetic = source.nums.SCALAR_VPU_ARITHMETIC
    if arithmetic["format"] != BF16:
        raise ValueError("MX scalar VPU arithmetic requires BF16")
    binding = source.sw.scalar_vpu_binding()
    payload = next((form for row in record["isa"]["instructions"] if row["id"] == binding["command"]
                    for form in row.get("payloads", ()) if form["name"] == binding["payload"]), None)
    if payload is None:
        raise ValueError("MX scalar VPU binding requires the selected instruction payload")
    fields = {(reg["register"], field["name"]): field
              for reg in payload["registers"] for field in reg["fields"]}
    addr_register, _ = binding["row_count"]
    limits = [1 + _maximum(fields[addr_register, address]) for address in binding["addresses"]]
    row_bytes = cfg.vector_lanes * (BF16.bits // 8)
    if row_bytes != cfg.dim or row_bytes * cfg.scratchpad_rows != scratchpad["bytes"]:
        raise ValueError("BF16 vector lanes do not occupy exactly one selected scratchpad row")
    # A transfer covers one mesh tile or a final partial tile, starting at a
    # tile-aligned local row. Bank sizes must be integral tiles, so no DMA
    # command straddles a bank. Two disjoint tile-aligned buffers cover both
    # independent materialization and ping-pong through the grouped chain.
    capacity = min(resources["scratchpad_bytes"] // row_bytes, *limits)
    bank_rows, leftover = divmod(capacity, resources["scratchpad_banks"])
    if leftover or bank_rows % cfg.dim:
        raise ValueError("scratchpad banks do not contain whole scalar DMA tiles")
    max_rows = min(_maximum(fields[binding["row_count"]]),
                   capacity // (cfg.dim * binding["live_buffers"]) * cfg.dim)
    if max_rows < 1:
        raise ValueError("MX scalar buffers do not fit the selected scratchpad")
    record["nums"]["elementwise"] = {"scalar_bf16": {
        "format": "bf16", "rounding": arithmetic["rounding"], "operations": list(arithmetic["operations"]),
    }}
    record["sw"]["elementwise_mappings"] = {"vpu_scalar": {
        "semantics": "scalar_bf16", "columns": cfg.vector_lanes, "max_rows": max_rows,
        "instruction": {
            "id": binding["command"], "payload": binding["payload"], "register": binding["register"],
            "selector": binding["selector"], "immediate": binding["immediate"],
            "rows": list(binding["row_count"]), "opcodes": binding["opcodes"],
        },
    }}
    config = record["config"]
    config["parameters"] = {**config["parameters"], "mx_vpu_profile": {
        "name": profile["name"], "sha256": hashlib.sha256(canonical(profile) + b"\n").hexdigest(),
    }}
    record["sw"]["configuration"] = config["parameters"]
    record["isa"]["configuration_sha256"] = hashlib.sha256(
        canonical({key: config[key] for key in ("constants", "parameters", "domains")})
    ).hexdigest()


def _maximum(field):
    return field.get("maximum", (1 << field["width"]) - 1)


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
