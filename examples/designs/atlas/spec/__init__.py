"""Assemble Merlin's Atlas contract from the standalone authored views."""

from merlin.contracts.model import assemble


def target():
    """The live software target: matrix units bound to instructions, storage and timing."""
    from . import config, isa, sw

    return sw.target(config.AtlasConfig(), isa.atlas)


def build():
    from . import app, config, isa, nums

    cfg = config.AtlasConfig()
    configuration = config.configuration(cfg)
    return assemble(
        config=configuration,
        instructions=isa.ISA,
        xlen=isa.XLEN,
        stream=isa.STREAM,
        state=isa.STATE,
        numerics=nums.numerics(cfg.tile),
        software=target(),
        application=app.application(),
        unresolved=(("Command lifetime and state-effect equations are not yet bound in this public format. "
                     "Encoding checks do not prove legal scheduling."),),
    )


def command_binding():
    from . import isa, sw

    return sw.command_binding(isa)
