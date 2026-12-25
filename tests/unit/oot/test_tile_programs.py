"""Programs of several tiles: what they compute, and how a verdict rates their cycles."""

from pathlib import Path

import numpy as np

from merlin.contracts import load_design
from merlin.oot.engines import Outcome
from merlin.oot.grading import run as execution
from merlin.oot.grading import tile_programs
from merlin.verification import reference

DESIGN = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"


def test_a_program_computes_the_expected_results_with_a_shared_operand():
    design = load_design(DESIGN)
    text, calls, count = tile_programs.program_text(design, ["matmul"] * 3, True)
    assert count == 4 and len({rhs for _, _, rhs in calls}) == 1
    arguments, expected = tile_programs._data(design, calls, count, np.random.default_rng(0), True)
    for got, want in zip(reference.evaluate(reference.parse(text), arguments), expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_a_product_of_several_tiles_computes_the_expected_result():
    design = load_design(DESIGN)
    text, calls, count = tile_programs.product_text(design, "matmul", 3, 2)
    data = tile_programs._data(design, calls, count, np.random.default_rng(0), False)
    arguments, (expected,) = tile_programs._joined(design, "matmul", data, 3, 2)
    assert expected.shape == (48, 32)
    np.testing.assert_array_equal(expected, arguments[0].astype(np.int32) @ arguments[1])
    np.testing.assert_array_equal(reference.evaluate(reference.parse(text), arguments)[0], expected)


def test_the_mesh_utilization_needs_a_simulator_with_timing():
    def verdict(fidelity):
        rows = [Outcome("one", "", {}, True, cycles=512), Outcome("two", "", {}, True, cycles=128),
                Outcome("bad", "", {}, False, cycles=9), Outcome("product", "", {}, True, cycles=700)]
        report = execution.RunReport("sim", 0, results=rows, fidelity=fidelity)
        return tile_programs.verdict(report, dict.fromkeys(("one", "two", "bad"), 128.0))["metrics"]

    timed = verdict("cycle-approx")
    assert timed["utilization_by_program"] == {"one": 0.25, "two": 1.0} and timed["utilization"] == 0.5
    assert "utilization" not in verdict("functional")
