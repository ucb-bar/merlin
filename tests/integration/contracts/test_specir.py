"""Run SpecIR's existing consumers on precisely the same four public files."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("target", ["gemmini", "atlas"])
def test_specir_reads_the_same_instruction_and_scalar_records(target, tmp_path):
    source = os.environ.get("SPECIR_SOURCE")
    if not source:
        pytest.skip("set SPECIR_SOURCE and optionally SPECIR_PYTHON for the private conformance check")
    source = Path(source)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(source / "src"), str(source)])}
    subprocess.run([os.environ.get("SPECIR_PYTHON", sys.executable), "-B",
                    str(ROOT / "examples/designs/check_shared.py"),
                    str(ROOT / "examples/designs" / target / "spec"), "--specir"],
                   check=True, cwd=tmp_path, env=env)


def test_public_integer_equations_match_original_specification(tmp_path):
    source = os.environ.get("SPECIR_SOURCE")
    if not source:
        pytest.skip("requires the private SpecIR source for the original-equation comparison")
    source = Path(source)
    script = '''
import random, sys
from merlin.contracts import evaluate_scalar, load_design
from spec.core.captured_values import CapturedFunction, evaluate
from examples.designs.gemmini.spec import nums

design = load_design(sys.argv[1])
rng = random.Random(19)
originals = {"mac": nums.internal_mac, "add": nums.accumulator_add, "readout": nums.raw_readout}
checked = 0
for name, body in originals.items():
    public = design.numerics["functions"][name]
    captured = CapturedFunction(name, body).record()
    edges = [-(1 << (width - 1)) for _, width, _ in public["arguments"]]
    for iteration in range(260):
        args = edges if iteration == 0 else [(1 << (width - 1)) - 1 for _, width, _ in public["arguments"]] if iteration == 1 else [rng.randrange(-(1 << (width - 1)), 1 << (width - 1)) for _, width, _ in public["arguments"]]
        assert evaluate(captured, *args) == evaluate_scalar(public, *args), (name, args)
        checked += 1
print(f"{checked} edge and random cases match the original captured hardware arithmetic")
'''
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(source / "src"), str(source)])}
    subprocess.run([os.environ.get("SPECIR_PYTHON", sys.executable), "-B", "-c", script,
                    str(ROOT / "examples/designs/gemmini/spec")],
                   check=True, cwd=tmp_path, env=env)
