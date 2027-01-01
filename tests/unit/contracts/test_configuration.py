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


def test_decoder_evaluation_is_separate_from_the_machine():
    design = load_design(DESIGNS / "mx_gemmini/spec")
    machine = deepcopy(design.implementation())
    assert "model" not in design.software["configuration"]
    assert "MODEL" not in design.configuration["constants"]
    study = design.evaluation
    assert study["moe_fp4_weight_scale"]["exponent_shift"] == 2
    assert study.keys().isdisjoint(design.numerics["policy"])
    legacy = deepcopy(design)
    legacy.numerics["policy"].update(legacy.application.pop("evaluation"))
    legacy.validate()
    assert legacy.evaluation == study
    for target, record in ((design, study), (legacy, legacy.numerics["policy"])):
        for field, invalid in (("quality_metric", " "), ("quality_bound", None)):
            saved, record[field] = record[field], invalid
            with raises(ValueError, contains="unresolved bound"):
                target.validate()
            record[field] = saved

    study["moe_fp4_weight_scale"]["exponent_shift"] = 1
    design.validate()
    assert design.implementation() == machine
    study["moe_fp4_weight_scale"]["elements"] += 1
    with raises(ValueError, contains="expert scale"):
        design.validate()


def test_a_description_without_configuration_has_four_files(tmp_path):
    original = load_design(DESIGNS / "gemmini/spec")
    isa = {key: value for key, value in original.isa.items() if key != "configuration_sha256"}
    plain = Design(original.software, original.numerics, isa, original.application, {})
    path = write_design(plain, tmp_path / "spec")
    assert len(list(path.glob("*.py"))) == 4
    assert load_design(path).configuration is None
    assert load_design(path).record() == plain.record()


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


@pytest.mark.parametrize("parameters,options,error", [
    ({"lanes": 16, "LANES": 8}, {}, "collide"),
    ({"count": 8}, {"count": 9}, "conflicting"),
    ({"banks": True}, {"domains": {"banks": (1, 2)}}, "outside"),
    ({"lanes": 1}, {"domains": {"lanes": (1, 1)}}, "duplicate"),
    ({"tile_rows": 512}, {}, "conflicting"),
    ({"tile_banks": 2}, {}, "conflicting"),
    ({"tile_bank_rows": 64}, {"domains": {"tile_bank_rows": (64, 128)}}, "conflicting"),
    ({"port_queue_depth": 1}, {}, "conflicting"),
    ({"dma_beat_bytes": True}, {}, "conflicting"),
])
def test_configuration_must_not_shadow_geometry(parameters, options, error):
    from merlin.contracts.hardware.configuration import DMA, BankedMemory, Queue, configuration_record

    with pytest.raises(ValueError, match=error):
        configuration_record(
            "example", parameters=parameters, unresolved=(), **options,
            dma=DMA(64, 32, 1, 1), queues={"port": Queue(2, 4)},
            memories={"tile": BankedMemory(4096, 4, 16, "storage.Example.mem")},
        )


@pytest.mark.parametrize("path", sorted(DESIGNS.glob("*/spec/config.py")), ids=lambda p: p.parent.parent.name)
def test_isa_must_preserve_selected_word_width(path):
    design = load_design(path.parent)
    design.isa["xlen"] = 32 if design.isa["xlen"] == 64 else 64
    with pytest.raises(ValueError, match="XLEN"):
        design.validate()
