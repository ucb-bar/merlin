"""Assemble Merlin's MX-Gemmini contract from the standalone authored views."""

from copy import deepcopy
import hashlib

from merlin.contracts.model import canonical

_HARDWARE_LOOP = {
    "policy": "allowed",
    "reason": "MX-Gemmini issues a projection as one native weight-stationary loop: the loop unrollers "
              "sequence the scale and codebook bindings with the moves and computes, and the projection "
              "mapping in sw.py is written with LOOP_WS and its configuration commands. A compiler for this "
              "design may emit the loop instructions and their configuration commands.",
}


def build(profile=None):
    """The selected design record. A parsed Rocket VPU profile adds the scalar VPU binding."""
    from . import app, config, isa, isa_encoding, nums, sw

    cfg = config.MxGemminiConfig()
    applications = app.application_spec(config.MODEL)
    projection = nums.select_projection(config.PROJECTION)
    instructions = isa.catalog(cfg.row_bits)
    software = sw.MxGemminiSoftware.for_profile(cfg, projection, instructions, applications)
    configuration = config.configuration(
        cfg, xlen=isa_encoding.XLEN, opcode=0x7B, scale_block=nums.SCALE_BLOCK,
        decoder_schedule=software.decoder_schedule.record(), native_projection=software.mapping.parameters(),
    )
    for row in instructions:
        if row["id"].startswith("LOOP_"):
            row["compiler_use"] = dict(_HARDWARE_LOOP)
    record = deepcopy({
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "mx_gemmini", "xlen": isa_encoding.XLEN,
            "instructions": instructions,
            "unresolved": ["Hardware lifecycle, command effects and optional-feature legality are not bound "
                           "to public executable equations."],
        },
        "nums": nums.numerics(cfg.dim, projection),
        "sw": sw.software(cfg, configuration["parameters"]),
        "app": app.application(applications, nums.QUALITY_METRIC),
    })
    if profile is not None:
        sw.bind_scalar_vpu(record, cfg, profile)
    selected = record["config"]
    geometry = {key: selected[key] for key in ("constants", "parameters", "domains")}
    record["isa"]["configuration_sha256"] = hashlib.sha256(canonical(geometry)).hexdigest()
    return record
