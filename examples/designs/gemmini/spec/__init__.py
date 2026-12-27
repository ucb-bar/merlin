"""Assemble the six authored views for one selected configuration."""

from merlin.contracts.model import assemble

from . import app, config, isa, nums, sw


def target():
    return sw.target(config.CONFIG, isa.gemmini)


def command_binding():
    return isa.command_binding(target())


def build():
    return assemble(
        config=config.configuration(config.CONFIG),
        instructions=isa.ISA,
        state=isa.STATE,
        numerics=nums.numerics(config.TARGET),
        software=target(),
        application=app.application(),
        unresolved=(("Command lifetime and state-effect equations are not yet bound in this public format. "
                    "Encoding checks do not prove legal scheduling."),),
    )
