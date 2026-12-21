"""MX-Gemmini's standalone spec: the Rocket VPU profile binding and native loop packets."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import _load_bundled
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.model import canonical

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini/spec"

PROFILE = {
    "schema": "mx_gemmini.target_profile.v2", "name": "MxE4M3VpuGemminiRocketConfig",
    "transport": "rocket_rocc", "qualification": "structural_unqualified",
    "geometry": {"mesh_rows": 16, "mesh_columns": 16, "tile_rows": 1, "tile_columns": 1},
    "resources": {"vpu": True, "vpu_config": {"units": 2}, "scratchpad_bytes": 262144,
                  "scratchpad_banks": 4, "accumulator_bytes": 65536},
    "source": {"gemmini_revision": "a" * 40, "mxgen_revision": "b" * 40,
               "sha256": {"src/main/scala/gemmini/GemminiISA.scala": "c" * 64,
                          "src/main/scala/gemmini/vpu/Vpu.scala": "d" * 64}},
}


def test_rocket_vpu_profile_binds_the_scalar_vpu_mapping():
    base = load_design(SPEC)
    selected = _load_bundled(SPEC, profile=deepcopy(PROFILE))
    selected.validate()
    assert "elementwise_mappings" not in base.software
    assert selected.software["mappings"] == base.software["mappings"]
    assert selected.isa["instructions"] == base.isa["instructions"]
    mapping = selected.software["elementwise_mappings"]["vpu_scalar"]
    assert mapping["instruction"]["opcodes"] == {"add": 3, "multiply": 4}
    assert (mapping["columns"], mapping["max_rows"]) == (8, 8192)
    assert selected.numerics["elementwise"]["scalar_bf16"]["operations"] == ["add", "multiply"]
    assert selected.configuration["parameters"]["mx_vpu_profile"] == {
        "name": PROFILE["name"], "sha256": hashlib.sha256(canonical(PROFILE) + b"\n").hexdigest()}
    assert selected.software["configuration"] == selected.configuration["parameters"]


@pytest.mark.parametrize(("path", "value", "message"), [
    (("resources", "scratchpad_banks"), 2, "disagree on storage"),
    (("geometry", "mesh_rows"), 8, "DIM16 Rocket VPU geometry"),
    (("source", "gemmini_revision"), "main", "pinned Gemmini and MxGen"),
    (("schema",), "mx_gemmini.target_profile.v1", "profile v2"),
])
def test_rocket_vpu_profile_rejects_mismatches(path, value, message):
    profile = deepcopy(PROFILE)
    target = profile
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        _load_bundled(SPEC, profile=profile)


def test_the_format_preset_selects_a_mapping_and_leaves_the_hardware_alone(tmp_path):
    base = load_design(SPEC)
    spec = tmp_path / "spec"
    shutil.copytree(SPEC, spec, ignore=shutil.ignore_patterns("__pycache__"))
    text = (spec / "app.py").read_text()
    (spec / "app.py").write_text(text.replace('PROJECTION = "fp8"', 'PROJECTION = "fp4"', 1))
    changed = _load_bundled(spec)
    assert (base.application["matmuls"][0]["mapping"], changed.application["matmuls"][0]["mapping"]) == (
        "projection", "matmul_fp4")
    for view in ("software", "numerics", "isa", "configuration"):
        assert getattr(changed, view) == getattr(base, view)
    assert virtual_tile_signatures(changed).keys() >= {"projection", "matmul_fp8", "matmul_fp4"}


def test_native_projection_packets_are_unchanged():
    spec = importlib.util.spec_from_file_location("_mx_gemmini_spec", SPEC / "__init__.py",
                                                  submodule_search_locations=[str(SPEC)])
    sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(sys.modules[spec.name])
        from _mx_gemmini_spec.app import Applications
        from _mx_gemmini_spec.config import MxGemminiConfig
        from _mx_gemmini_spec.isa import ISA
        from _mx_gemmini_spec.nums import FP8_SINGLE
        from _mx_gemmini_spec.sw import Buffers, MxGemminiTarget

        config = MxGemminiConfig()
        software = MxGemminiTarget(config, FP8_SINGLE, ISA, Applications)
        buffers = Buffers(0x100000, 0x200000, 0x300000, 0x400000, 0x500000)
        commands = software.mapping.lower(Applications.query_projection, buffers, first_loop=1)
    finally:
        for name in [name for name in sys.modules if name.startswith(spec.name)]:
            del sys.modules[name]
    trace = "".join(f"{c.instruction['match'] >> 25} {c.rs1} {c.rs2}\n" for c in commands)
    assert hashlib.sha256(trace.encode()).hexdigest() == "d75e1a30ddf015a204ec61dfcedb21208c22ff027e59111fa3b9fd2f4fd6d036"
