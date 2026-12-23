"""Assemble Merlin's Atlas contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def build():
    from . import app, config, isa, nums, sw

    cfg = config.AtlasConfig()
    configuration = config.configuration(cfg)
    record = {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "atlas", "xlen": isa.XLEN, "instructions": isa.ISA,
            "stream": isa.STREAM, "csrs": isa.CSRS, "operations": isa.OPERATIONS,
            "unresolved": ["Only the order that registers impose is stated. Latencies and the lifetime of commands are "
                           "not, so checks do not prove legal scheduling."],
        },
        "nums": nums.numerics(cfg.tile),
        "sw": sw.AtlasTarget(cfg).software(configuration["parameters"]),
        "app": app.application(),
    }
    # The instruction layouts above were derived from this configuration.
    geometry = {key: configuration[key] for key in ("constants", "parameters", "domains")}
    record["isa"]["configuration_sha256"] = hashlib.sha256(canonical(geometry)).hexdigest()
    return record
