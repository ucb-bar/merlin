"""Replay a separately authored spec through the public snapshot boundary."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts.io import load_design, write_design
from merlin.contracts.numerics.arithmetic import evaluate_scalar, unsigned, word_equation
from merlin.contracts.numerics.declarations import BinaryFloat, sequential_reduction
from merlin.oot import spec_test
from merlin.testgen.qualification import suite
from merlin.verification.command_stream import Abstained
from merlin.verification.design_reference import matmul


@pytest.mark.parametrize("fraction,kept", [(6, 3), (5, 2), (4, 3), (3, 0)])
def test_normal_rounding_on_words_and_equations(fraction, kept):
    source = BinaryFloat("wide", 4, fraction, 7)
    target = BinaryFloat("small", 3, kept, 3)

    @word_equation
    def rounded(word: unsigned(source.bits)) -> unsigned(kept + 2):
        return source.round_significand(word, target, rounding="rne")

    divisor = 1 << (fraction - kept)
    for f in range(1 << fraction):
        word = (25 << fraction) | f
        assert source.exponent(word) == 9 and source.fraction(word) == f
        q, r = divmod((1 << fraction) + f, divisor)
        expected = q + (2 * r > divisor or (2 * r == divisor and q % 2))
        assert source.round_significand(word, target, rounding="truncate") == q
        assert source.round_significand(word, target, rounding="rne") == expected
        assert evaluate_scalar(rounded, word) == expected
    with pytest.raises(ValueError):
        target.round_significand(1, source, rounding="rne")
    with pytest.raises(ValueError):
        source.round_significand(1, target, rounding="unknown")


def test_reduction_cadence_is_explicit():
    for cadence in ("per_instruction", "per_step"):
        assert sequential_reduction(cadence=cadence) == {
            "reduction_order": "index_sequential", "reduction_cadence": cadence}
    with pytest.raises(ValueError):
        sequential_reduction(cadence="automatic")


@pytest.fixture
def design(tmp_path):
    fixture = Path(__file__).parents[1] / "fixtures/designs/finch5/spec/__init__.py"
    authored = runpy.run_path(str(fixture))["build"]()
    return load_design(write_design(authored, tmp_path / "snapshot"))


def test_bounded_application_without_compiler_signature(design, tmp_path):
    out = tmp_path / "suite"
    report = suite.generate(design, out, command_programs=True)
    assert report["applications"] == {"evaluated": 1}
    row, = report["cases"]
    assert row["status"] == "blocked" and "tile contract" in row["reason"]
    directory, = row["application_references"]
    with np.load(out / directory / "words.npz") as data:
        assert data["expected"].dtype == np.dtype("<i2")
        assert data["expected"].tolist() == [[-51]]
    assert "tensor<1x1xi16>" in (out / directory / "interface.mlir").read_text()
    assert report["commands"]["predictions"] == {"complete": 3}
    assert report["commands"]["execution"] == {"unmeasured": 3}
    for case in json.loads((out / "commands/streams.json").read_text())["cases"]:
        probe = case["attempts"][case["selected"]]
        assert probe["unknown_bytes"] == 0 and probe["distinguishing_bytes"] > 0


@pytest.mark.parametrize("a,b,results", [
    ([3, -4, 0, 1, 2], [2, 5, 7, -3, -1], [-19, -38]),
    ([-128, -128, 0, 0, 0], [-64, -64, 0, 0, 0], [-16384, -32768]),
])
def test_mapped_commands_wrap_before_widening(design, a, b, results):
    gen = spec_test.generator(design, seed=0)
    gen.inputs = bytes(v & 255 for v in a + b)
    gen.input_cursor = 0
    readout = next(k for k, form in gen.isa.forms.items() if form["cases"][0]["writes"][0]["memory"] == "host")
    program = gen.case(readout)
    assert gen.input_cursor == len(gen.inputs)
    for panels, expected in enumerate(results, 1):
        steps = program.steps[:2 + panels] + program.steps[-1:]
        assert gen.predict(steps) == dict(enumerate(expected.to_bytes(2, "little", signed=True)))
        assert matmul(design, "matmul", [a * panels], [[v] for v in b * panels]) == [[expected]]
    with pytest.raises(Abstained, match="unknown data"):
        gen.predict(program.steps[1:])


def test_register_producer_and_address_domain(tmp_path):
    from merlin.contracts.isa.encoding import decode, encode
    from merlin.testgen.qualification import streams

    fixture = Path(__file__).parents[1] / "fixtures/designs/linnet/spec/__init__.py"
    design = load_design(write_design(runpy.run_path(str(fixture))["build"](), tmp_path / "spec"))
    out = tmp_path / "run"
    report = suite.generate(design, out, command_programs=True)
    assert report["counts"] == report["applications"] == {"evaluated": 1}
    assert report["commands"]["predictions"] == {"complete": 5}
    assert report["commands"]["execution"] == {"unmeasured": 5}
    probes = json.loads((out / "commands/streams.json").read_text())
    assert 0 < probes["inputs_base"] < probes["outputs_base"] < 1 << 17
    modes = design.isa["instructions"]
    for row in probes["cases"]:
        assert row["attempts"][row["selected"]]["distinguishing_bytes"]
        program = json.loads((out / "commands" / row["program"]).read_text())
        for group in program["steps"]:
            for key, fields in group:
                assert decode(modes, encode(modes, key, fields)) == (key, fields)
    # An actual runner with a fixed, high host ABI cannot use these short fields.
    gen = spec_test.generator(design, seed=0)
    key = next(iter(gen.isa.forms))
    with pytest.raises(ValueError, match="bounds"):
        streams._draw(design, gen, key, 0, gen.isa.forms[key]["cases"][0])
