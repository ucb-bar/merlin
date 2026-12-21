"""Selected configurations remain standalone and reject stale catalog layouts."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import shutil

import pytest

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
    isa = {key: value for key, value in original.isa.items() if key != "configuration_sha256"}
    legacy = Design(original.software, original.numerics, isa, original.application, {})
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
    with pytest.raises(ValueError, match="ISA snapshot"):
        design.validate()


def test_out_of_domain_selection_is_rejected():
    design = load_design(DESIGNS / "gemmini/spec")
    design.configuration["parameters"]["mesh_dim"] = 32
    with pytest.raises(ValueError, match="outside its declared domain"):
        design.validate()


def test_derived_configuration_assertions_run_in_the_reader(tmp_path):
    path = write_design(load_design(DESIGNS / "atlas/spec"), tmp_path / "spec")
    config = path / "config.py"
    derived = "VMEM_BANK_BYTES = 262143\nassert VMEM_BANK_BYTES & (VMEM_BANK_BYTES - 1) == 0\n"
    config.write_text(derived + config.read_text())
    with pytest.raises(ValueError, match="configuration assertion failed"):
        load_design(path)


def test_atlas_authored_geometry_and_workload_reach_the_export(tmp_path):
    from merlin.contracts.authored import _load_bundled
    from merlin.contracts.numerics.recipes import bf16_vector_recipes, floating_recipe

    spec = tmp_path / "spec"
    shutil.copytree(DESIGNS / "atlas/spec", spec)
    cfg = spec / "config.py"
    cfg.write_text(cfg.read_text().replace("tile: int = 32", "tile: int = 16"))
    app = spec / "app.py"
    app.write_text(app.read_text().replace("m=64, n=64, k=128", "m=17, n=19, k=18").replace("seed=1", "seed=7"))

    # Only the bundled loader can execute the trusted test copy.
    with pytest.raises(ValueError):
        load_design(spec)
    changed = _load_bundled(spec)
    design = load_design(write_design(changed, tmp_path / "snapshot"))
    case, = design.application["matmuls"]
    assert (case["m"], case["k"], case["n"], case["seed"]) == (17, 18, 19, 7)
    assert floating_recipe(design, case["mapping"])["tile_mnk"] == [16, 16, 16]
    assert design.reduction_policy("mxu1_matmul")["accumulation"]["instruction_k"] == 16
    bias = bf16_vector_recipes(design, case["mapping"])["bias_relu"]
    assert bias["tile"] == [16, 16] and bias["columns_per_register"] == 8

    cfg.write_text(cfg.read_text().replace("vmem_bank_bytes: ClassVar[int] = 256 * 1024",
                                           "vmem_bank_bytes: ClassVar[int] = 262143"))
    with pytest.raises(ValueError, match="power-of-two"):
        _load_bundled(spec)


def test_removed_configuration_cannot_leave_bound_views(tmp_path):
    design = load_design(DESIGNS / "gemmini/spec")
    path = write_design(design, tmp_path / "spec")
    (path / "config.py").unlink()
    with pytest.raises(ValueError, match="requires config.py"):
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


def test_source_comparison_rejects_real_drift_without_needing_specir():
    module = importlib.util.spec_from_file_location("source_check", ROOT / "tests/integration/contracts/check_source.py")
    checker = importlib.util.module_from_spec(module)
    module.loader.exec_module(checker)
    design = load_design(DESIGNS / "gemmini/spec")
    source = {key: deepcopy(design.configuration[key]) for key in ("constants", "parameters", "domains")}
    # The authored source declares no compiler_use: that is Merlin's annotation, reported, not compared.
    native = [{k: v for k, v in row.items() if k != "compiler_use"} for row in deepcopy(design.isa["instructions"])]
    source.update(instructions=native, policy=design.numerics["policy"], omitted=[], source_hashes={})
    report = checker.compare(design, source)
    assert report["checked"]["instructions"] == 27
    assert len(report["uncompared_merlin_annotations"]) == 15
    assert "LOOP_WS.compiler_use" in report["uncompared_merlin_annotations"]
    loop = next(row for row in design.isa["instructions"] if row["id"] == "LOOP_WS")
    assert loop["compiler_use"]["policy"] == "forbidden"
    source["instructions"][0]["payloads"][0]["registers"][0]["fields"][0]["width"] += 1
    with pytest.raises(ValueError, match="CONFIG differs"):
        checker.compare(design, source)
