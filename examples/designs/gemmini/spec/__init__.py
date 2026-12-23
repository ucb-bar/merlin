"""Assemble Merlin's Gemmini contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def build():
    from . import app, config, isa, nums, sw

    cfg = config.GemminiConfig()
    configuration = config.configuration(cfg)
    record = {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "gemmini", "xlen": config.XLEN, "instructions": isa.ISA,
            "csrs": isa.CSRS, "operations": isa.OPERATIONS,
            "unresolved": ["Output-stationary products and loop results that stay in the scratchpad have no operation.",
                           "Only the order that registers impose is stated. Checks do not prove legal scheduling."],
        },
        "nums": nums.numerics(),
        "sw": sw.GemminiTarget(cfg).software(configuration["parameters"]),
        "app": app.application(),
    }
    # The instruction layouts above were derived from this configuration.
    geometry = {key: configuration[key] for key in ("constants", "parameters", "domains")}
    record["isa"]["configuration_sha256"] = hashlib.sha256(canonical(geometry)).hexdigest()
    return record
