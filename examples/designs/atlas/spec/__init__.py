"""Assemble Merlin's Atlas contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def target():
    """The live software target: matrix units bound to instructions, storage and timing."""
    from . import config, isa, sw

    return sw.target(config.AtlasConfig(), isa.atlas)


def build():
    from . import app, config, isa, nums

    cfg = config.AtlasConfig()
    configuration = config.configuration(cfg)
    record = {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "atlas", "xlen": isa.XLEN, "instructions": isa.ISA,
            "stream": isa.STREAM,
            "state": isa.STATE,
            "unresolved": ["Command lifetime and state-effect equations are not yet bound in this public format. "
                           "Encoding checks do not prove legal scheduling."],
        },
        "nums": nums.numerics(cfg.tile),
        "sw": target().software(configuration["parameters"]),
        "app": app.application(),
    }
    # The instruction layouts above were derived from this configuration.
    geometry = {key: configuration[key] for key in ("constants", "parameters", "domains")}
    record["isa"]["configuration_sha256"] = hashlib.sha256(canonical(geometry)).hexdigest()
    return record


def command_binding():
    from .controller import command_binding

    return command_binding()
