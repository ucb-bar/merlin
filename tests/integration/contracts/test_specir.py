"""Run SpecIR's existing consumers on precisely the same four public files."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]


def run_specir(tmp_path, target, script, *args):
    source = os.environ.get("SPECIR_MX_SOURCE" if target == "mx_gemmini" else "SPECIR_SOURCE")
    if not source:
        pytest.skip("set SPECIR_SOURCE or SPECIR_MX_SOURCE for the private conformance check")
    source = Path(source).resolve()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(source / "src"), str(source)])}
    subprocess.run([os.environ.get("SPECIR_PYTHON", sys.executable), "-B", script, *args],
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
