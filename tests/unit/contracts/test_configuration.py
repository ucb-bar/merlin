"""Selected configurations remain standalone and reject stale catalog layouts."""

from copy import deepcopy
import hashlib
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design, write_design
from merlin.contracts.model import Design, canonical

ROOT = Path(__file__).resolve().parents[3]
DESIGNS = ROOT / "examples/designs"


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_configuration_owns_selected_parameters_and_survives_export(target, tmp_path):
    design = load_design(DESIGNS / target / "spec")
    cfg = design.configuration
    assert cfg["parameters"] == design.software["configuration"]
    assert "config.py" in design.source_hashes
    assert design.isa["configuration_sha256"] == hashlib.sha256(
        canonical({key: cfg[key] for key in ("constants", "parameters", "domains")})).hexdigest()
    exported = write_design(design, tmp_path / "spec")
    assert len(list(exported.glob("*.py"))) == 5
    assert load_design(exported).record() == design.record()


def test_old_four_file_descriptions_still_work(tmp_path):
    original = load_design(DESIGNS / "gemmini/spec")
    # Operations need config.py for their limits, and a choice of formats needs operations. Old descriptions have neither.
    isa = {key: value for key, value in original.isa.items() if key not in ("configuration_sha256", "operations")}
    application = {key: value for key, value in original.application.items() if key != "formats"}
    legacy = Design(original.software, original.numerics, isa, application, {})
    path = write_design(legacy, tmp_path / "spec")
    assert len(list(path.glob("*.py"))) == 4
    assert load_design(path).configuration is None
    assert load_design(path).record() == legacy.record()


@pytest.mark.parametrize("field", ["constants", "parameters", "domains"])
def test_configuration_edits_cannot_reuse_a_frozen_isa(field):
    design = deepcopy(load_design(DESIGNS / "gemmini/spec"))
    if field == "constants":
        design.configuration[field]["DMA_MAX_BYTES"] = 128
    elif field == "parameters":
        design.configuration[field]["mesh_dim"] = 8
    else:
        design.configuration[field]["mesh_dim"]["values"] = [16]
    with raises(ValueError, contains="ISA snapshot"):
        design.validate()


def test_out_of_domain_selection_is_rejected():
    design = load_design(DESIGNS / "gemmini/spec")
    design.configuration["parameters"]["mesh_dim"] = 32
    with raises(ValueError, contains="outside its declared domain"):
        design.validate()


def test_derived_configuration_assertions_run_in_the_reader(tmp_path):
    path = write_design(load_design(DESIGNS / "atlas/spec"), tmp_path / "spec")
    config = path / "config.py"
    derived = "VMEM_BANK_BYTES = 262143\nassert VMEM_BANK_BYTES & (VMEM_BANK_BYTES - 1) == 0\n"
    config.write_text(derived + config.read_text())
    with raises(ValueError, contains="configuration assertion failed"):
        load_design(path)


def test_removed_configuration_cannot_leave_bound_views(tmp_path):
    design = load_design(DESIGNS / "gemmini/spec")
    path = write_design(design, tmp_path / "spec")
    (path / "config.py").unlink()
    with raises(ValueError, contains="requires config.py"):
        load_design(path)


@pytest.mark.parametrize("source", [
    'import os\nos.system("touch SENTINEL")',
    'CONFIG = __import__("os").system("touch SENTINEL")',
    'CONFIG = (1).__class__',
    'CONFIG = max(1 << 129, 0)',
])
def test_configuration_does_not_execute_arbitrary_python(source, tmp_path):
    path = write_design(load_design(DESIGNS / "gemmini/spec"), tmp_path / "spec")
    (path / "config.py").write_text(source)
    with pytest.raises(ValueError):
        load_design(path)
    assert not (tmp_path / "SENTINEL").exists()
