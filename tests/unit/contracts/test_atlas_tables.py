"""Named instructions are bound to every input encoding in the selected reference."""

from pathlib import Path

import numpy as np
import pytest

from merlin.verification.row_programs import RowPrograms
from xdsl.dialects import arith, builtin

from merlin.compiler.frontend import ir
from merlin.compiler.interface.elementwise import witness
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa.policy import instruction_uses
from merlin.contracts.numerics.elementwise import reference_table
from merlin.verification.reference import evaluate, storage_dtype


SPEC = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"


@pytest.mark.parametrize("instruction, words", [
    ("VADD_BF16", [(0x3f7f, 0x3f80, 0x3fff), (0xa9cb, 0x29cb, 0x0000), (0x8000, 0x8000, 0x8000)]),
    ("VSUB_BF16", [(0x271a, 0x240a, 0x2717), (0x19da, 0x18d5, 0x19a4)]),
    ("VMUL_BF16", [(0xc5a2, 0x8007, 0x048e), (0x8072, 0x3f3e, 0x8055), (0xf6f7, 0x4967, 0xff80),
                    (0x0000, 0x7f80, 0x7fc0), (0x0000, 0x8000, 0x8000)]),
])
def test_arithmetic_matches_vector_engine_readbacks(instruction, words):
    """atlas-torchao@eea3fae src/scripts/rtl/data/vpu_stored.json, banks 0/2 and 1/3 to 4/5."""
    left, right, expected = np.array(words, np.uint16).T
    program = {"inputs": ["x", "y"], "stages": [["out", instruction, "x", "y"]]}
    result = RowPrograms(load_design(SPEC)).evaluate(program, left, y=right)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("name,instruction", [
    ("tanh", "VTANH"), ("sin", "VSIN"), ("cos", "VCOS"),
    ("exp", "VEXP"), ("reciprocal", "VRECIP_BF16"), ("square", "VSQUARE_BF16"), ("sqrt", "VSQRT"),
])
def test_named_unary(name, instruction):
    design = load_design(SPEC)
    assert design.software["elementwise_mappings"][name]["instruction"] == {"id": instruction}
    row = design.numerics["elementwise"][name]
    words = reference_table(row)
    module = ir.parse(witness(design, name, name, 32))
    outlined.verify(module, [design])
    dispatch, = outlined.dispatches(module)
    assert dispatch.elementwise().sha256 == row["sha256"]
    inputs = np.arange(65536, dtype=np.uint16).view(storage_dtype("bf16")).reshape(-1, 32, 32)
    actual = np.stack([evaluate(module, [x])[0] for x in inputs])
    np.testing.assert_array_equal(actual.view(np.uint16).ravel(), np.frombuffer(words, dtype="<u2"))

    # The source body and the design are independently checked.
    corrupt = words[:-1] + bytes([words[-1] ^ 1])
    constant = next(op for op in dispatch.block.walk() if isinstance(op, arith.ConstantOp))
    constant.properties["value"] = builtin.DenseIntOrFPElementsAttr(constant.value.type, builtin.BytesAttr(corrupt))
    with pytest.raises(ValueError, match="numerical limits"):
        outlined.verify(module, [design])
    with pytest.raises(ValueError, match="invalid unary reference digest"):
        row["sha256"] = "bad"
        design.validate()


def test_design_names_its_unary_table():
    design = load_design(SPEC)
    row = design.numerics["elementwise"]["exp"]
    row["operations"] = ["exponential"]
    design.validate()
    module = ir.parse(witness(design, "exp", "exponential", 32))
    dispatch, = outlined.dispatches(module)
    assert dispatch.elementwise().operation == "exponential"
    for invalid in ("add", "row_max_total_broadcast", "bad name"):
        row["operations"] = [invalid]
        with pytest.raises(ValueError, match="unary table operation"):
            design.validate()


def test_row_program_binds_instructions_and_operands():
    design = load_design(SPEC)
    stages = design.software["row_programs"]["softmax"]["stages"]
    assert instruction_uses(design, "softmax")["VEXP"] == ["software.row_programs.softmax.stages[3]"]
    assert stages[2:4] == [["clamped", "VMAX_BF16", "shifted", 0xc300], ["exp", "VEXP", "clamped"]]
    stages[2], stages[3] = stages[3], stages[2]
    with pytest.raises(ValueError, match="undefined operand"):
        design.validate()
    stages[2], stages[3] = stages[3], stages[2]
    stages[1][1] = "missing"
    with pytest.raises(ValueError, match="invalid row stage"):
        design.validate()


def test_row_program_declares_its_own_operands_and_result():
    design = load_design(SPEC)
    program = {"inputs": ["source"], "stages": [["probability", "VEXP", "source"]]}
    design.software["row_programs"]["example"] = program
    design.validate()
    program["inputs"] = ["other"]
    with pytest.raises(ValueError, match="undefined operand"):
        design.validate()
    program["inputs"] = ["source", "source"]
    with pytest.raises(ValueError, match="invalid row inputs"):
        design.validate()


def test_clamp_precedes_exp_and_preserves_ordered_special_values():
    evaluate_row = RowPrograms(load_design(SPEC)).evaluate

    # Penguin rtl-math 6184baa. -1000 wraps through VEXP without the floor.
    x = np.array([[0, 0x8000, 0xc47a, 0xff80], [0xff80] * 4, [0xff7f] * 4,
                  [0x7fc1, 0, 0, 0], [0xffc1, 0, 0, 0], [0x3f80, 0x4000, 0x4040, 0xff80]],
                 dtype=np.uint16)
    words = evaluate_row("softmax", x)
    assert words.tolist() == [[0x3f00, 0x3f00, 0, 0], [0x7fc0] * 4, [0x3e80] * 4,
                              [0x7fc0] * 4, [0x7fc0, 0, 0, 0], [0x3db9, 0x3e7a, 0x3f2a, 0]]


def test_norms_match_independent_reference_words():
    evaluate_row = RowPrograms(load_design(SPEC)).evaluate

    # Penguin rtl-math 6184baa uses centered products for LayerNorm and VSQUARE for RMSNorm.
    words = [0x3a80, 0xba80, 0, 0x3b00, 0x3a00, 0xb980, 0x3a80, 0xba80]
    x = np.array([words * 64], dtype=np.uint16)
    layer = [0x3f02, 0xbf68, 0xbe4c, 0x3f9c, 0x3e1e, 0xbec0, 0x3f02, 0xbf68]
    rms = [0x3e97, 0xbe97, 0, 0x3f17, 0x3e17, 0xbd97, 0x3e97, 0xbe97]
    assert evaluate_row("layer_norm", x, epsilon=1e-6).tolist() == [layer * 64]
    assert evaluate_row("layer_norm", x, epsilon=1e-5).tolist() != [layer * 64]
    assert evaluate_row("rms_norm", x, epsilon=1e-5).tolist() == [rms * 64]


def test_sigmoid_and_silu_follow_the_exp_floor_sequence():
    evaluate_row = RowPrograms(load_design(SPEC)).evaluate

    # Penguin 6184baa. Only -88.5 overflows among finite BF16 inputs.
    x = np.array([3.25, -87.5, -88, -88.5, -89, -1000, 1000, -0.], dtype=np.float32)
    assert evaluate_row("sigmoid", x).tolist() == [0x3f78, 0x5a, 4, 0x7f80, 0, 0, 0x3f80, 0x3f00]
    assert evaluate_row("silu", x).tolist() == [0x404a, 0x8376, 0x8130, 0xff80, 0x8000, 0x8000, 0x447a, 0x8000]
    words = np.arange(65536, dtype=np.uint16)
    for name in ("sigmoid", "silu"):
        result = evaluate_row(name, words)
        overflow = ((words & 0x7fff) < 0x7f80) & ((result & 0x7fff) >= 0x7f80)
        assert words[overflow].tolist() == [0xc2b1]
        assert np.all(result[(words & 0x7fff) > 0x7f80] == (0 if name == "sigmoid" else 0x7fc0))
    live = np.array([5.0159077644348145], dtype=np.float32)
    assert evaluate_row("silu", live).tolist() == [0x40a1]


def test_gelu_uses_rounded_products_and_the_tanh_gate():
    evaluate_row = RowPrograms(load_design(SPEC)).evaluate

    x = np.array([2.078125, 2.09375, -3.0625, -0., np.inf, -np.inf], dtype=np.float32)
    assert evaluate_row("gelu_tanh", x).tolist() == [0x4002, 0x4003, 0x8000, 0x8000, 0x7f80, 0x7fc0]


def test_live_phase_rounds_before_both_trig_instructions():
    evaluate_row = RowPrograms(load_design(SPEC)).evaluate

    steps = np.array([[97], [80]], dtype=np.float32)
    freq = np.array([[0.7481966614723206, 0.8649836182594299, 0.6471778154373169]], dtype=np.float32)
    angle = evaluate_row("phase", steps, frequencies=freq)
    assert angle[0, :2].tolist() == [0x4292, 0x42a7]  # 73, 83.5
    assert angle[1, 2] == 0x4250  # 52
    assert evaluate_row("sin", angle)[0, 0] == 0xbf2f
    assert evaluate_row("cos", angle)[0, 1] == 0xbe83
    assert evaluate_row("cos", angle)[1, 2] == 0xbe2f
    assert evaluate_row("sin", steps * freq)[0, 0] != 0xbf2f
    np.testing.assert_array_equal(evaluate_row("phase", steps.T, frequencies=freq.T), angle.T)
    with pytest.raises(ValueError, match="expects inputs"):
        evaluate_row("phase", steps)


def test_large_angles_use_penguin_words():
    evaluate_row = RowPrograms(load_design(SPEC)).evaluate

    x = np.array([65536.], dtype=np.float32)
    assert evaluate_row("sin", x).tolist() == [0x8000]
    assert evaluate_row("cos", x).tolist() == [0xbf80]
