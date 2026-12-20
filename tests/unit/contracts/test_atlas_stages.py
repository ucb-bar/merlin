"""Independent type, state and arithmetic witnesses for the generated Atlas stages."""

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest
from xdsl.context import Context
from xdsl.dialects.builtin import Builtin
from xdsl.parser import Parser
from xdsl.utils.exceptions import VerifyException

from merlin.contracts import load_design
from merlin.contracts.machine import generate_machine
from merlin.contracts.tile_runner import run
from merlin.contracts.virtual import virtual_files

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"


@pytest.fixture
def generated(tmp_path):
    root = tmp_path / "oot"
    generate_machine(load_design(SPEC), root)
    return root


def test_checked_stream(generated):
    spec = importlib.util.spec_from_file_location("machine", generated / "dialect/isa/machine.py")
    machine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(machine)
    ctx = Context()
    for dialect in (Builtin, machine.Machine):
        ctx.load_dialect(dialect)
    program = (generated / "tests/machine/stream.mlir").read_text()
    lines = program.splitlines()
    variants = [
        (program, True),
        ("\n".join(lines[:3] + ["}"]), False),  # redirect at end
        (program.replace("(%s1)", "(%s0)"), False),  # stale state
        (program.replace(lines[3], lines[2].replace("%s1 =", "%s2 =").replace("(%s0)", "(%s1)")), False),
    ]
    for source, legal in variants:
        module = Parser(ctx, source).parse_module()
        if legal:
            machine.verify_stream(module, machine.catalog)
        else:
            with pytest.raises(VerifyException):
                machine.verify_stream(module, machine.catalog)


def test_numeric_witnesses_and_typed_ssa(generated):
    from merlin.compiler.dialects.xdsl_context import make_context

    make_context()  # Merlin's frontend and the OOT must share the builtin FP8 type.
    path = generated / "tests/tile/mxu0_matmul.mlir"
    a, w = bytearray(1024), bytearray(1024)
    a[:3] = w[:3] = bytes([0x38, 0x18, 0x18])  # 1, 1/16, 1/16
    a[32 + 5], w[2 * 32 + 5] = 0xb8, 0x40  # asymmetric location, -1 * 2
    a[64], w[3 * 32] = 7, 0x38  # subnormal activation flushes
    actual = run(generated, path, "mxu0_matmul", bytes(a), bytes(w))
    expected = bytearray(2048)
    expected[0:2] = (0x3f80).to_bytes(2, "little")  # per-step ties-to-even
    expected[6:8] = (0x3f80).to_bytes(2, "little")
    expected[68:70] = (0xc000).to_bytes(2, "little")
    assert actual == expected
    a[15] = 0x78
    with pytest.raises(ValueError, match="exponent 15"):
        run(generated, path, "mxu0_matmul", bytes(a), bytes(w))
    source = path.read_text()
    for old, new in [("x32xf8", "x31xf8"), ("f8E4M3FN", "bf16"), ("32xbf16", "32xf32")]:
        path.write_text(source.replace(old, new))
        with pytest.raises(VerifyException):
            run(generated, path, "mxu0_matmul", bytes(a), bytes(w))


def test_seeded_dot_rounds_once_per_instruction(generated, tmp_path):
    # Per-MAC rounding would lose both 1/256 terms. The anchored dot retains the sum.
    tile = generated / "tests/tile/mxu1_matmul.mlir"
    row = bytes([0x38, 0x18, 0x18]) + bytes(29)
    actual = run(generated, tile, "mxu1_matmul", row * 32, row * 32)
    assert actual == (0x3f81).to_bytes(2, "little") * 1024
    source = tile.read_text()
    body = next(line for line in source.splitlines() if "atlas_tile.mxu1_matmul" in line)
    continuation = body.replace("%v =", "%next =").replace("(%a, %w)", "(%a, %w, %v)")
    continuation = continuation.replace(") ->", ", tensor<32x32xbf16>) ->")
    path = tmp_path / "continued.mlir"
    path.write_text(source.replace("    func.return %v", continuation + "\n    func.return %next"))
    assert run(generated, path, "mxu1_matmul", row * 32, row * 32) == (0x4001).to_bytes(2, "little") * 1024


def test_virtual_derivation_requires_the_numeric_contract():
    design = deepcopy(load_design(SPEC))
    design.numerics["policy"]["reduction_cadence"] = "end"
    files = virtual_files(design)
    assert "tests/tile/mxu0_matmul.mlir" not in files
    assert "tests/tile/mxu1_matmul.mlir" in files
    design.reduction_policy("mxu1_matmul")["reduction_cadence"] = "end"
    assert not virtual_files(design)
