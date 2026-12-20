"""Assemble Merlin's MX-Gemmini contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def build(profile=None):
    """The selected design record. A parsed Rocket VPU profile adds the scalar VPU binding."""
    from . import app, config, isa, nums, sw

    cfg = config.MxGemminiConfig()
    applications = app.application_spec(config.MODEL)
    projection = nums.select_projection(config.PROJECTION)
    target = sw.MxGemminiTarget(cfg, projection, isa.ISA, applications)
    configuration = config.configuration(cfg, decoder_schedule=target.decoder_schedule.record(),
                                         native_projection=target.mapping.parameters())
    record = {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "mx_gemmini", "xlen": config.XLEN, "instructions": isa.ISA,
            "unresolved": ["Hardware lifecycle, command effects and optional-feature legality are not bound "
                           "to public executable equations."],
        },
        "nums": nums.numerics(cfg.dim, projection),
        "sw": target.software(configuration["parameters"]),
        "app": app.application(applications, nums.QUALITY_METRIC),
    }
    if profile is not None:
        sw.bind_scalar_vpu(record, cfg, profile)
    # The instruction layouts above were derived from this configuration.
    geometry = {key: record["config"][key] for key in ("constants", "parameters", "domains")}
    record["isa"]["configuration_sha256"] = hashlib.sha256(canonical(geometry)).hexdigest()
    return record
