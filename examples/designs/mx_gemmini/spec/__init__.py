"""Assemble Merlin's MX-Gemmini contract from the standalone authored views."""

from merlin.contracts.model import assemble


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
    record = assemble(
        config=configuration,
        instructions=isa.ISA,
        numerics=nums.numerics(cfg.dim, projection),
        software=target(),
        application=app.application(applications, nums.QUALITY_METRIC),
        unresolved=(("Hardware lifecycle, command effects and optional-feature legality are not bound "
                     "to public executable equations."),),
    )
    if profile is not None:
        sw.bind_scalar_vpu(record, cfg, profile)
    return record


def command_binding():
    from . import isa, sw

    return sw.command_binding(isa)
