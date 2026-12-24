"""Assemble Merlin's MX-Gemmini contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def build(profile=None):
    """The selected design record. A parsed Rocket VPU profile adds the scalar VPU binding."""
    from . import app, config, isa, nums, sw

    cfg = config.MxGemminiConfig()
    applications = app.application_spec(app.MODEL)
    projection = nums.select_projection(app.FORMATS["default"], cfg.dim)
    target = sw.MxGemminiTarget(cfg, projection, isa.ISA, applications)
    configuration = config.configuration(cfg, native_projection=sw.native_loop_parameters(cfg))
    record = {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "mx_gemmini", "xlen": config.XLEN, "instructions": isa.ISA,
            "csrs": isa.CSRS, "operations": isa.OPERATIONS,
            "unresolved": ["Convolution loops, products that mix formats along k, alternate element formats and "
                           "alternate scale codecs have no operation.",
                           "Only the order that registers impose is stated. Checks do not prove legal scheduling."],
        },
        "nums": nums.numerics(cfg.dim),
        "sw": target.software(configuration["parameters"]),
        "app": app.application(applications, nums.QUALITY_METRIC, projection=projection.name,
                               mapping=sw.PROJECTION_MAPPINGS[projection.name],
                               decoder_schedule=target.decoder_schedule.record()),
    }
    if profile is not None:
        sw.bind_scalar_vpu(record, cfg, profile)
    # The instruction layouts above were derived from this configuration.
    geometry = {key: record["config"][key] for key in ("constants", "parameters", "domains")}
    record["isa"]["configuration_sha256"] = hashlib.sha256(canonical(geometry)).hexdigest()
    return record
