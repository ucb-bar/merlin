"""Assemble Merlin's NVDLA contract from the standalone authored views."""

import hashlib

from merlin.contracts.model import canonical


def build():
    from . import app, config, isa, isa_operations, nums, sw

    cfg = config.NvdlaConfig()
    configuration = config.configuration(cfg)
    geometry = {key: configuration[key] for key in ("constants", "parameters", "domains")}
    return {
        "config": configuration,
        "isa": {
            "schema": "merlin.design.isa", "target": "nvdla", "xlen": config.XLEN, "instructions": isa.ISA, "csrs": isa.CSRS,
            "operations": isa_operations.operations(),
            "configuration_sha256": hashlib.sha256(canonical(geometry)).hexdigest(),
            "unresolved": [
                "CDP has registers and no operation: computations.py has no local response normalisation, and none for a lookup table.",
                "Convolutions of pixel images, with their mean and scale, have registers and no operation.",
                "PDP can split an image wider than its line buffer into parts (split_num). No operation does this yet.",
                "SDP can hand its output to PDP without going through memory. No operation does this yet.",
                "Features and weights can stay in the CBUF for the next layer (data_reuse, weight_reuse). No operation does this yet.",
                "A factor for each kernel (BS multiplier) rounds the sum before the output conversion does. No operation does this yet.",
                "An operation needs its register group to be idle, which no CSR says. A program waits for the interrupt bit of the "
                "group's last layer.",
            ],
        },
        "nums": nums.numerics(),
        "sw": sw.software(cfg, configuration["parameters"]),
        "app": app.application(),
    }
