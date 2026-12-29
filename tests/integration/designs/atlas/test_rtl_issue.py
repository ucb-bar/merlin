"""Observe AtlasCore boundaries in issued words, with assertions and a guarded DRAM frame."""

import os
import struct
import subprocess
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.testgen.qualification.dependencies import matrix_chains
from merlin.testgen.qualification.native import issue_cases

pytestmark = pytest.mark.skipif(not os.getenv("MERLIN_ATLAS_CORE"), reason="needs an assertion-enabled AtlasCore")


@pytest.fixture(scope="module")
def design():
    runner = Path(os.environ["MERLIN_ATLAS_CORE"])
    assert sha256_file(runner) == os.environ["MERLIN_ATLAS_CORE_SHA256"]
    return load_design("examples/designs/atlas/spec")


def run(tmp_path, code, inputs, result, error=None):
    guard = bytes([0x5a]) * 32
    frame = guard + inputs
    (tmp_path / "initial.bin").write_bytes(frame + bytes([0x5a]) * len(result) + guard)
    (tmp_path / "expected.bin").write_bytes(frame + result + guard)
    (tmp_path / "program.bin").write_bytes(code)
    runner = Path(os.environ["MERLIN_ATLAS_CORE"]).resolve()
    p = subprocess.run([runner, "program.bin"], cwd=tmp_path, text=True, capture_output=True, timeout=60, check=False)
    if error:
        assert p.returncode and error in p.stdout + p.stderr, p.stdout + p.stderr
    else:
        assert p.returncode == 0 and " mismatches=0\n" in p.stdout, p.stdout + p.stderr


def golden(op):
    # x @ identity. Keep both the signed BF16 product and the lane result.
    inputs = bytes((0x38, 0xb8, 0x40, 0xc0)[(r + c // 3) % 4] for r in range(32) for c in range(32))
    identity = bytes(0x38 if i % 33 == 0 else 0 for i in range(1024))
    product = [(0x3f80, 0xbf80, 0x4000, 0xc000)[(r + c // 3) % 4]
               for half in (0, 16) for r in range(32) for c in range(half, half + 16)]
    # The four inputs are ±1 and ±2. Adding doubles them and multiplication squares them.
    result = {
        "VRELU": [0 if v & 0x8000 else v for v in product],
        "VADD_BF16": [v + 0x80 for v in product],
        "VSUB_BF16": [0] * len(product),
        "VMUL_BF16": [0x3f80 if v & 0x7fff == 0x3f80 else 0x4080 for v in product],
    }
    output = struct.pack("<2048H", *product, *result[op])
    return inputs + identity, output


@pytest.mark.parametrize("high", [False, True])
def test_matrix_to_vector(tmp_path, design, high):
    checked = set()
    for mapping, lane, steps in matrix_chains(design, 0x90000000, high=high):
        op = design.software["elementwise_mappings"][lane]["instruction"]["id"]
        inputs, output = golden(op)
        stages = {s["role"]: s["instruction"] for s in design.software["mappings"][mapping]["stages"]}
        push, multiply, pop = (stages[role] for role in ("load_weights", "first_product", "readout"))
        errors = {
            ("VLOAD", "VLOAD"): "VLOAD path is busy",
            ("VLOAD", push): "MREG RAW hazard",
            (multiply, pop): "row-0 writeback",
            (pop, op): "MREG RAW hazard",
            (op, "VSTORE"): "MREG RAW hazard",
            ("VSTORE", "VSTORE"): "VSTORE path is busy",
        }
        if mapping == "mxu1_matmul":
            errors[push, multiply] = "wslot currently being written"
        observed = set()
        for edge, offset, code in issue_cases(design, steps):
            run(tmp_path, code, inputs, output, errors[edge] if offset < 0 else None)
            observed.add((edge, offset))
        assert observed == {(None, 0)} | {(e, o) for e in errors for o in (-1, 1)}
        checked.add((mapping, op))
    assert checked == {(m, op) for m in ("mxu0_matmul", "mxu1_matmul")
                       for op in ("VRELU", "VADD_BF16", "VSUB_BF16", "VMUL_BF16")}


def test_consumer_needs_the_dma_wait(tmp_path, design):
    inputs, output = golden("VRELU")
    _, _, steps = next(row for row in matrix_chains(design, 0x90000000) if row[1] == "relu")
    (_, _, early), = issue_cases(design, steps, omit_wait="DMA_LOAD_ANY")
    run(tmp_path, early, inputs, output, "mismatches=2304")
