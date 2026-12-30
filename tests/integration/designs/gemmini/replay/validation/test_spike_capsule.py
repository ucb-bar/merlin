from copy import deepcopy
from pathlib import Path

import pytest
from spike_capsule import check_readout

from merlin.contracts import load_design
from tests.assertions import raises


def test_retired_scaled_exit_requires_the_observed_activation_scale_and_control():
    design = load_design(Path(__file__).resolve().parents[6] / "examples/designs/gemmini/spec")
    mapping, = design.software["mappings"]
    name, binding = next((name, b) for name, b in design.software["readout_bindings"][mapping].items()
                         if "scale" in b and "relu_after_narrow" in b)
    region = {"fields": binding, "exit": name, "parameters": {"scale": 0.5, "relu": True}}
    set_scale, configure, scale_reg, scale_field = binding["scale"]
    _, _, act_reg, act_field, activation = binding["relu_after_narrow"]
    move, store, reg, field, control = binding["control"]
    trace = [{"instruction": set_scale, "form": configure,
              "payload": {act_reg: {act_field: activation}, scale_reg: {scale_field: 0x3f000000}}},
             {"instruction": move, "form": store, "payload": {reg: {field: control}}}]
    assert check_readout(trace, region)["stores"] == 1
    for index, register, slot in ((0, scale_reg, scale_field), (0, act_reg, act_field), (1, reg, field)):
        wrong = deepcopy(trace)
        wrong[index]["payload"][register][slot] ^= 1
        with pytest.raises(ValueError):
            check_readout(wrong, region)


def test_calibrated_readout_binds_frozen_bias_address_and_binary32(tmp_path):
    import json

    import numpy as np
    from spike_capsule import check_calibrated_exit, digest

    params = {"bias_argument": 2, "preload": ["MVIN", "move_in", "rs2", "destination_is_accumulator", 1]}
    receipt = {"schema": "merlin.capsule.calibrated_exit.v1", "region": {"parameters": params},
               "scales": {"multiplier_binary32_hex": "0x3b03665e"}, "files": {}}
    for name in ("program.mlir", "program.pt2", "tensors.npz", "interface.mlir"):
        (tmp_path / name).write_bytes(name.encode())
        receipt["files"][name] = digest(tmp_path / name)
    (tmp_path / "calibration.json").write_text(json.dumps(receipt))
    trace = [{"instruction": "MVIN", "form": "move_in",
              "payload": {"rs1": {"host_address": 256}, "rs2": {"destination_is_accumulator": 1}}}]
    args = [None, None, np.zeros(16, np.int32)]
    region = {"parameters": params}
    readout = {"scale_bits": 0x3b03665e}
    assert check_calibrated_exit(tmp_path, trace, region, readout, "00000100 d arg2", args)["bias_preloads"] == 1
    with raises(ValueError, contains="bias"):
        check_calibrated_exit(tmp_path, trace, region, readout, "00000200 d arg2", args)
    with raises(ValueError, contains="binary32"):
        check_calibrated_exit(tmp_path, trace, region, {"scale_bits": 0}, "00000100 d arg2", args)
