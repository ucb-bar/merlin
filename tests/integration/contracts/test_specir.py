"""Run SpecIR's existing consumers on precisely the same four public files."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from copy import deepcopy

import pytest

ROOT = Path(__file__).resolve().parents[3]


def run_specir(tmp_path, target, script, *args):
    source = os.environ.get("SPECIR_MX_SOURCE" if target == "mx_gemmini" else "SPECIR_SOURCE")
    if not source:
        pytest.skip("set SPECIR_SOURCE or SPECIR_MX_SOURCE for the private conformance check")
    source = Path(source).resolve()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(source / "src"), str(source)])}
    subprocess.run([os.environ.get("SPECIR_PYTHON", sys.executable), "-B", "-P", str(script), *map(str, args)],
                   check=True, cwd=tmp_path, env=env)


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_specir_reads_the_same_instruction_and_scalar_records(target, tmp_path):
    run_specir(tmp_path, target, Path(__file__).with_name("check_shared.py"), ROOT / "examples/designs" / target / "spec",
               "--specir")


@pytest.mark.parametrize(("target", "check"), [
    ("gemmini", "check_integer_equations.py"),
    ("mx_gemmini", "check_projection_packets.py"),
])
def test_native_behavior_matches_authored_source(target, check, tmp_path):
    design = ROOT / "examples/designs" / target
    run_specir(tmp_path, target, design / "provenance" / check, design / "spec")


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_public_configuration_and_catalog_match_authored_source(target, tmp_path):
    design = ROOT / "examples/designs" / target
    adapter = design / "provenance/specir.py"
    run_specir(tmp_path, target, Path(__file__).with_name("check_source.py"), design / "spec",
               *(["--adapter", adapter] if adapter.is_file() else []))


@pytest.mark.parametrize("target", ["atlas", "gemmini", "mx_gemmini"])
def test_generate_from_authored_catalog(target, tmp_path):
    from merlin.contracts import load_design
    from merlin.contracts.authored import load_for_generation
    from merlin.contracts.cli import main
    from merlin.contracts.dialects.machine import isa_digest

    source = os.environ.get("SPECIR_SOURCE")
    if not source:
        pytest.skip("set SPECIR_SOURCE to the current SpecIR checkout")
    spec = ROOT / "examples/designs" / target / "spec"
    native = load_for_generation(spec, source)
    portable = load_design(spec)
    assert isa_digest(native) == isa_digest(portable)
    assert native.numerics == portable.numerics
    out = tmp_path / "machine"
    assert main(["machine", str(spec), "--specir-source", source, "--out", str(out)]) == 0
    catalog = json.loads((out / "dialect/isa/machine.json").read_text())
    assert catalog["design_sha256"] == native.sha256
    assert catalog["instructions"] == native.isa["instructions"]


def test_mx_authored_scalar_vpu_profile(tmp_path):
    from merlin.common.digest import sha256_file
    from merlin.compiler.interface import InterfaceError
    from merlin.compiler.interface.elementwise import witness
    from merlin.contracts import load_design
    from merlin.contracts.authored import load_for_generation
    from merlin.contracts.cli import main

    specir = os.environ.get("SPECIR_SOURCE")
    profile = os.environ.get("MX_VPU_PROFILE")
    if not specir or not profile:
        pytest.skip("set SPECIR_SOURCE and MX_VPU_PROFILE for the authored MX compiler profile")
    profile = Path(profile)
    spec = ROOT / "examples/designs/mx_gemmini/spec"
    base = load_for_generation(spec, specir)
    selected = load_for_generation(spec, specir, mx_vpu_profile=profile)
    assert "elementwise_mappings" not in load_design(spec).software
    assert "elementwise_mappings" not in base.software
    assert selected.software["mappings"] == base.software["mappings"]
    assert selected.isa["instructions"] == base.isa["instructions"]
    mapping = selected.software["elementwise_mappings"]["vpu_scalar"]
    assert mapping["instruction"]["opcodes"] == {"add": 3, "multiply": 4}
    assert mapping["columns"] == 8
    assert mapping["max_rows"] == 8192
    for rows in (mapping["max_rows"] - 1, mapping["max_rows"]):
        witness(selected, "vpu_scalar", "multiply", rows)
    with pytest.raises(InterfaceError, match="shape or numerical limits"):
        witness(selected, "vpu_scalar", "multiply", mapping["max_rows"] + 1)
    assert selected.source_hashes["vpu-profile.json"] == sha256_file(profile)
    out = tmp_path / "contract"
    assert main(["export", str(spec), "--specir-source", specir, "--mx-vpu-profile", str(profile),
                 "--out", str(out)]) == 0
    assert load_design(out).sha256 == selected.sha256

    altered = deepcopy(json.loads(profile.read_text()))
    altered["resources"]["scratchpad_banks"] //= 2
    changed = tmp_path / "changed-profile.json"
    changed.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="disagree on storage"):
        load_for_generation(spec, specir, mx_vpu_profile=changed)


def test_mx_catalog_and_software_preserve_native_projection_packets(tmp_path):
    run_specir(tmp_path, "gemmini", "-c", """
import hashlib
from pathlib import Path
import sys
from merlin.contracts.authored import load_package

package = load_package(Path(sys.argv[1]))
from _merlin_specir.app import Applications
from _merlin_specir.config import MxGemminiConfig
from _merlin_specir.isa import catalog, MxGemminiISA
from _merlin_specir.nums import FP8_SINGLE
from _merlin_specir.sw import Buffers, MxGemminiSoftware
from spec.dsl.intent.isa import InstructionCatalog

assert issubclass(MxGemminiISA, InstructionCatalog)
config = MxGemminiConfig()
software = MxGemminiSoftware.for_profile(config, FP8_SINGLE, catalog(config.row_bits), Applications)
buffers = Buffers(0x100000, 0x200000, 0x300000, 0x400000, 0x500000)
commands = software.mapping.lower(Applications.query_projection, buffers, first_loop=1)
trace = "".join(f"{c.instruction.mask_match[1] >> 25} {c.rs1} {c.rs2}\\n" for c in commands)
assert hashlib.sha256(trace.encode()).hexdigest() == "d75e1a30ddf015a204ec61dfcedb21208c22ff027e59111fa3b9fd2f4fd6d036"
""", ROOT / "examples/designs/mx_gemmini/spec")


def test_authored_workload_and_instruction_changes_reach_generators(tmp_path):
    from merlin.contracts import write_design
    from merlin.contracts.authored import _load_gemmini
    from merlin.contracts.cli import main

    source = os.environ.get("SPECIR_SOURCE")
    if not source:
        pytest.skip("set SPECIR_SOURCE to the current SpecIR checkout")
    spec = tmp_path / "spec"
    shutil.copytree(ROOT / "examples/designs/gemmini/spec", spec, ignore=shutil.ignore_patterns("__pycache__"))
    app = spec / "app.py"
    app.write_text(app.read_text().replace("m=64, n=64, k=128", "m=3, n=5, k=17").replace(
        "GeneratedInputs(seed=1)", "GeneratedInputs(seed=7)"
    ))
    isa = spec / "isa.py"
    isa.write_text(isa.read_text().replace('"Invalidate frontend translations."', '"Invalidate translations for the example."'))
    design = _load_gemmini(spec)
    snapshot = write_design(design, tmp_path / "snapshot")
    test = tmp_path / "test"
    assert main(["generate", str(snapshot), "--case", "declared_workload", "--out", str(test)]) == 0
    receipt = json.loads((test / "test.json").read_text())
    case = receipt["case"]
    assert (case["m"], case["n"], case["k"], case["seed"]) == (3, 5, 17, 7)
    assert receipt["generator"]["algorithm"] == "shake256-small-integers-v1"
    assert "app.py" in receipt["source_hashes"] and "app.py" in design.source_hashes
    assert receipt["checks"]["reference_matches_mathematical_product"]
    run_specir(tmp_path, "gemmini", "-c", """
import json
import sys
from pathlib import Path
from spec import SInt
from spec.dsl.intent.workloads import GeneratedInputs, TensorInput

test = json.loads(Path(sys.argv[1]).read_text())
case = test["case"]
generator = GeneratedInputs(seed=case["seed"])
for key, name, shape in zip(("lhs", "rhs"), test["generator"]["inputs"],
                            ((case["m"], case["k"]), (case["k"], case["n"])), strict=True):
    tensor = TensorInput(name, SInt(8), shape)
    assert [list(row) for row in generator.matrix(tensor)] == test["inputs"][key]
""", test / "test.json")
    out = tmp_path / "machine"
    assert main(["machine", str(snapshot), "--out", str(out)]) == 0
    catalog = json.loads((out / "dialect/isa/machine.json").read_text())
    assert catalog["design_sha256"] == receipt["design_sha256"]
    modes = {item["id"]: item for item in catalog["instructions"]}
    assert modes["FLUSH"]["payloads"][0]["effect"] == "Invalidate translations for the example."
    assert modes["LOOP_WS"]["compiler_use"]["policy"] == "forbidden"

    cfg = spec / "config.py"
    cfg.write_text(cfg.read_text().replace("mesh_dim: int = 16", "mesh_dim: int = 8"))
    resized = _load_gemmini(spec)
    assert resized.configuration["parameters"]["mesh_dim"] == 8
    assert resized.software["mappings"]["matmul"]["tile"] == [8, 8, 8]
    assert resized.isa["configuration_sha256"] != design.isa["configuration_sha256"]
