"""Assemble Merlin's NVDLA contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def build():
    from . import app, config, isa, nums, sw

    cfg = config.NvdlaConfig()
    configuration = config.configuration(cfg)
    # The register fields were derived from this configuration.
    geometry = {key: configuration[key] for key in ("constants", "parameters", "domains")}
    return {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "nvdla", "xlen": config.XLEN, "instructions": isa.ISA,
            "configuration_sha256": hashlib.sha256(canonical(geometry)).hexdigest(),
            "unresolved": ["This is a first, partial ISA: unpadded INT8 convolution with stride 1. Bias, padding, "
                           "stride, pooling and the other SDP stages have no instructions yet."],
        },
        "nums": nums.numerics(),
        "sw": sw.software(cfg, configuration["parameters"]),
        "app": app.application(),
    }
