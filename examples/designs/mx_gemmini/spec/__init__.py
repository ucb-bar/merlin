"""Assemble Merlin's MX-Gemmini contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def target():
    """The live software target: matrix units bound to instructions, storage and timing."""
    from . import config, isa, sw

    return sw.target(config.MxGemminiConfig(), isa.mx_gemmini)


def build(profile=None):
    """The selected design record. A parsed Rocket VPU profile adds the scalar VPU binding."""
    from . import app, config, isa, nums, sw

    cfg = config.MxGemminiConfig()
    applications = app.application_spec(config.MODEL)
    projection = nums.select_projection(config.PROJECTION)
    mapping = sw.NativeProjection(cfg, projection, isa.ISA)
    decoder_schedule = sw.DecoderSchedule.derive(applications.selected_decoder, cfg, projection)
    configuration = config.configuration(cfg, decoder_schedule=decoder_schedule.record(),
                                         native_projection=mapping.parameters())
    record = {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "mx_gemmini", "xlen": config.XLEN, "instructions": isa.ISA,
            "unresolved": ["Hardware lifecycle, command effects and optional-feature legality are not bound "
                           "to public executable equations."],
        },
        "nums": nums.numerics(cfg.dim, projection),
        "sw": target().software(configuration["parameters"]),
        "app": app.application(applications, nums.QUALITY_METRIC),
    }
    if profile is not None:
        sw.bind_scalar_vpu(record, cfg, profile)
    # The instruction layouts above were derived from this configuration.
    geometry = {key: record["config"][key] for key in ("constants", "parameters", "domains")}
    record["isa"]["configuration_sha256"] = hashlib.sha256(canonical(geometry)).hexdigest()
    return record


def command_binding():
    from .controller import command_binding

    return command_binding()
