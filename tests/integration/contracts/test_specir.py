"""Run SpecIR's existing consumers on precisely the same four public files."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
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


def test_mx_catalog_and_projection_packets_match_original_source(tmp_path):
    source = os.environ.get("SPECIR_SOURCE")
    if not source:
        pytest.skip("requires the private MX source for the native host-ABI comparison")
    source = Path(source)
    script = '''
import hashlib, sys
from merlin.contracts import load_design
from merlin.contracts.isa import decode_payload, encode_payload
from examples.designs.mx_gemmini.spec.sys import build
from examples.designs.mx_gemmini.spec.sw import Buffers

description = load_design(sys.argv[1])
applications, numerics, architecture, software = build().specifications
assert description.memory("accumulator")["rows"] == software.mapping.mesh.accumulator_rows
assert description.memory("accumulator")["row_elements"] == 4 * software.mapping.mesh.dim
assert description.memory("accumulator")["row_bytes"] == 8 * software.mapping.mesh.dim
native = architecture.instruction_set.instructions
public = description.isa["instructions"]
assert len(native) == len(public) == 42
for original, mode in zip(native, public):
    assert original.name == mode["id"]
    assert original.mask_match == (mode["mask"], mode["match"])
    assert [(f.name, f.offset, f.width) for f in original.operands] == [(f["name"], f["offset"], f["width"]) for f in mode["operands"]]

buffers = Buffers(a=0x100000, b=0x200000, c=0x300000, a_scale=0x400000, b_scale=0x500000)
commands = software.mapping.lower(applications.query_projection, buffers, first_loop=1)
trace = "".join(f"{command.instruction.mask_match[1] >> 25} {command.rs1} {command.rs2}\\n" for command in commands).encode()
# Native-C helper trace pinned by the source's MX qualification test.
assert hashlib.sha256(trace).hexdigest() == "d75e1a30ddf015a204ec61dfcedb21208c22ff027e59111fa3b9fd2f4fd6d036"
modes = {m["id"]: m for m in public}
for command in commands:
    mode = modes[command.mnemonic]
    form, fields = decode_payload(mode, {"rs1": command.rs1, "rs2": command.rs2})
    repacked = encode_payload(mode, form, fields)
    assert repacked.get("rs1", 0) == command.rs1 and repacked.get("rs2", 0) == command.rs2
print(f"{len(commands)} native projection packets preserve the pinned host trace and public payload interpretation")
'''
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(source / "src"), str(source)])}
    subprocess.run([os.environ.get("SPECIR_PYTHON", sys.executable), "-B", "-c", script,
                    str(ROOT / "examples/designs/mx_gemmini/spec")],
                   check=True, cwd=tmp_path, env=env)


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_public_configuration_and_catalog_match_authored_source(target, tmp_path):
    source = os.environ.get("SPECIR_SOURCE")
    if not source:
        pytest.skip("requires the authored SpecIR source for the agreement check")
    source = Path(source)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(source / "src"), str(source)])}
    subprocess.run([os.environ.get("SPECIR_PYTHON", sys.executable), "-B",
                    str(ROOT / "examples/designs/check_source.py"),
                    str(ROOT / "examples/designs" / target / "spec")],
                   check=True, cwd=tmp_path, env=env)
