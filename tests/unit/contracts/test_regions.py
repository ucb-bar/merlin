from copy import deepcopy
from dataclasses import replace

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.policy import instruction_uses

GEMMINI = load_design("examples/designs/gemmini/spec")


def changed(name, **fields):
    software = deepcopy(GEMMINI.software)
    software["region_mappings"][name].update(fields)
    return replace(GEMMINI, software=software)


def test_gemmini_declares_paths_that_use_its_memories_and_mesh():
    assert set(instruction_uses(GEMMINI, "transfer")) == {"MVIN", "MVOUT"}
    assert not {"PRELOAD", "COMPUTE_PRELOADED"} & set(instruction_uses(GEMMINI, "accumulate"))
    assert {"PRELOAD", "COMPUTE_PRELOADED"} <= set(instruction_uses(GEMMINI, "weighted"))


@pytest.mark.parametrize("name,fields,message", [
    ("transfer", {"terms": 2}, "copies at most one"),
    ("transfer", {"inputs": ["operand"]}, "copies at most one"),
    ("accumulate", {"terms": 0}, "positive bound"),
    ("accumulate", {"weights": [2, 1]}, "ordered integer interval"),
    ("accumulate", {"inputs": []}, "signed integer"),
    ("accumulate", {"inputs": ["missing"]}, "signed integer"),
    ("accumulate", {"result": "operand"}, "missing arithmetic"),
    ("weighted", {"stages": []}, "hardware stages"),
    ("weighted", {"operator": "add"}, "fields or name"),
    ("weighted", {"products": "missing"}, "matrix mapping"),
])
def test_an_inconsistent_region_is_refused(name, fields, message):
    with pytest.raises(ValueError, match=message):
        changed(name, **fields)


def test_region_stages_must_name_declared_isa_fields():
    stages = deepcopy(GEMMINI.software["region_mappings"]["transfer"]["stages"])
    stages[0]["controls"][0]["field"] = "missing"
    with pytest.raises(ValueError, match="unknown instruction field"):
        changed("transfer", stages=stages)


@pytest.mark.parametrize("exit", ["wrapped", "rectified"])
def test_an_integer_exit_takes_no_scale(exit):
    software = deepcopy(GEMMINI.software)
    software["readout_bindings"]["weighted_wide"][exit]["scale"] = software["readout_bindings"]["weighted"]["scaled"]["scale"]
    with pytest.raises(ValueError, match="unknown physical readout binding"):
        replace(GEMMINI, software=software)


def test_a_summed_region_needs_a_readout():
    software = deepcopy(GEMMINI.software)
    del software["readout_bindings"]["accumulate"]
    with pytest.raises(ValueError, match="readout binding"):
        replace(GEMMINI, software=software)
