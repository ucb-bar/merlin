"""Assemble Merlin's Gemmini contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical

_HARDWARE_LOOP = {
    "policy": "forbidden",
    "reason": "LOOP_WS and LOOP_CONV_WS hand tiling, local addressing and command order to the "
              "accelerator's own loop unrollers, which then issue MVIN, PRELOAD, COMPUTE and MVOUT "
              "commands no compiler planned or checked. A compiler for this design issues those "
              "commands itself. The loop instructions and their configuration commands stay in the ISA "
              "so programs that use them can be recognized.",
}


def build():
    from . import app, config, isa, nums, sw

    cfg = config.GemminiConfig()
    encoding = isa.GemminiEncoding
    instructions = isa.catalog(
        tile_extent=cfg.mesh_dim, scratchpad_rows=cfg.scratchpad_rows, accumulator_rows=cfg.accumulator_rows,
    )
    store = next(form for row in instructions if row["id"] == "CONFIG"
                 for form in row["payloads"] if form["name"] == "store")
    pool = next(field for register in store["registers"] if register["register"] == "rs1"
                for field in register["fields"] if field["name"] == "pool_size")
    configuration = config.configuration(cfg, xlen=isa.XLEN, opcode=encoding.custom_3, pool_bits=pool["width"])
    geometry = {key: configuration[key] for key in ("constants", "parameters", "domains")}
    pin = hashlib.sha256(canonical(geometry)).hexdigest()
    for row in instructions:
        name = row["id"]
        if any(name == loop or name.startswith(loop + "_CONFIG_") for loop in ("LOOP_WS", "LOOP_CONV_WS")):
            row["compiler_use"] = dict(_HARDWARE_LOOP)
    return {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "gemmini", "xlen": isa.XLEN,
            "configuration_sha256": pin, "instructions": instructions,
            "unresolved": ["Command lifetime and state-effect equations are not yet bound in this public format. "
                           "Encoding checks do not prove legal scheduling."],
        },
        "nums": nums.numerics(),
        "sw": sw.software(cfg, configuration["parameters"]),
        "app": app.application(),
    }
