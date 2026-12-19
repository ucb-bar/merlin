"""Assemble Merlin's Atlas contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def build():
    from . import app, config, isa, nums, sw

    cfg = config.AtlasConfig()
    configuration = config.configuration(cfg)
    geometry = {key: configuration[key] for key in ("constants", "parameters", "domains")}
    return {
        "config": configuration,
        "isa": {
            # The instruction layouts below were derived from this configuration.
            "configuration_sha256": hashlib.sha256(canonical(geometry)).hexdigest(),
            "schema": "merlin.design.isa", "target": "atlas", "xlen": isa.XLEN,
            "stream": isa.STREAM, "instructions": isa.ISA,
            "unresolved": ["Command lifetime and state-effect equations are not yet bound in this public format. "
                           "Encoding checks do not prove legal scheduling."],
        },
        "nums": nums.numerics(cfg.tile),
        "sw": sw.AtlasTarget(cfg).software(configuration["parameters"]),
        "app": app.application(),
    }
