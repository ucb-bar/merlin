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
    a[15], w[15] = 0x78, 0x38  # 256 * 1 in exponent field 15
    expected[0:2] = (0x4380).to_bytes(2, "little")
    assert run(generated, path, "mxu0_matmul", bytes(a), bytes(w)) == expected
    a[15] = 0x7f
    with pytest.raises(ValueError, match="NaN"):
        run(generated, path, "mxu0_matmul", bytes(a), bytes(w))
    source = path.read_text()
    for old, new in [("x32xf8", "x31xf8"), ("f8E4M3FN", "bf16"), ("32xbf16", "32xf32")]:
        path.write_text(source.replace(old, new))
        with pytest.raises(VerifyException):
            run(generated, path, "mxu0_matmul", bytes(a), bytes(w))


def test_virtual_derivation_requires_the_numeric_contract():
    design = deepcopy(load_design(SPEC))
    design.numerics["policy"]["reduction_cadence"] = "end"
    assert "tests/tile/mxu0_matmul.mlir" not in virtual_files(design)
    assert "tests/tile/mxu1_matmul.mlir" in virtual_files(design)
    design.numerics["reductions"]["anchored_dot"]["policy"]["accumulation"]["alignment"] = "rne"
    assert not virtual_files(design)


def test_seeded_mxu0_tile_rounds_each_step_from_the_seed():
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile

    design = load_design(SPEC)
    a, w, seed = bytearray(1024), bytearray(1024), bytearray(2048)
    a[:2] = w[:2] = bytes([0x38, 0x38])  # 1 + 1 after the seed
    seed[:2] = (0x4380).to_bytes(2, "little")  # 256
    mxu0 = evaluate_virtual_tile(design, "mxu0_matmul", bytes(a), bytes(w), bytes(seed))
    mxu1 = evaluate_virtual_tile(design, "mxu1_matmul", bytes(a), bytes(w), bytes(seed))
    assert mxu0 == bytes([0x80, 0x43]) + bytes(2046)  # 257 and 257 each round to 256
    assert mxu1 == bytes([0x81, 0x43]) + bytes(2046)  # 258, rounded once
    assert evaluate_virtual_tile(design, "mxu0_matmul", bytes(a), bytes(w)) == bytes([0x00, 0x40]) + bytes(2046)


def test_typed_seed_preserves_signed_zero_until_a_nonzero_product(generated):
    from merlin.contracts.dialects.tile_runner import run_program

    path = generated / "tests/tile/mxu0_matmul.mlir"
    fp8, bf16 = "tensor<32x32xf8E4M3FN>", "tensor<32x32xbf16>"
    path.write_text(f"""module {{
      func.func @mxu0_matmul(%a: {fp8}, %w: {fp8}, %seed: {bf16}) -> {bf16} {{
        %v = "atlas_tile.mxu0_matmul"(%a, %w, %seed) : ({fp8}, {fp8}, {bf16}) -> {bf16}
        func.return %v : {bf16}
      }}
    }}""")

    def evaluate(word):
        a, w = bytearray(1024), bytearray(1024)
        a[:2] = w[:2] = bytes([0x38, 0x38])
        w[32:34] = bytes([0x38, 0xb8])
        seed = word.to_bytes(2, "little") * 1024
        output, = run_program(generated, path, "mxu0_matmul", (bytes(a), bytes(w), seed))
        return output

    assert evaluate(0x8000) == bytes.fromhex("0040 0000") + bytes.fromhex("0080") * 1022
    for word in (0, 0x0080, 0x8080, 0x7f7f, 0xff7f):
        assert evaluate(word)[4:] == word.to_bytes(2, "little") * 1022
    for word in (1, 0x8001, 0x7f80, 0xff80, 0x7fc0, 0xffc0):
        with pytest.raises(ValueError, match="BF16 seed"):
            evaluate(word)


def test_legacy_operand_domain_keeps_its_unseeded_limit(tmp_path):
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile
    from merlin.contracts.numerics.recipes import floating_recipe

    design = load_design(SPEC)
    mapping = "mxu0_matmul"
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = [1, 14]
    stages = design.software["mappings"][mapping]["stages"]
    stages[:] = [stage for stage in stages if stage["role"] != "load_seed"]
    assert floating_recipe(design, mapping)["max_magnitude"] == 240
    root = tmp_path / "legacy"
    generate_machine(design, root)
    path = root / "tests/tile/mxu0_matmul.mlir"
    a, w = bytes([0x77]) + bytes(1023), bytes([0x38]) + bytes(1023)
    for evaluate in (lambda x: evaluate_virtual_tile(design, mapping, x, w),
                     lambda x: run(root, path, mapping, x, w)):
        assert evaluate(a) == bytes.fromhex("7043") + bytes(2046)
        with pytest.raises(ValueError, match="exponent 15"):
            evaluate(bytes([0x78]) + bytes(1023))
