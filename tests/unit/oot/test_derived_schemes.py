from copy import deepcopy
from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.numerics.proof import floating_recipe
from merlin.contracts.numerics.readout import recipe
from merlin.oot.repository.hooks import admit_recipe
from merlin.oot.repository.scheme_contracts import design_schemes, validate

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def test_derived_recipe_admission():
    gemmini = load_design(DESIGNS / "gemmini/spec")
    atlas = load_design(DESIGNS / "atlas/spec")
    integer = recipe(gemmini, "matmul", quant_format="W4A4", calibration_count=17)
    floating = {**floating_recipe(atlas, "mxu0_matmul"), "mapping": "mxu0_matmul", "design_sha256": atlas.sha256}
    gs, ats = design_schemes(gemmini), design_schemes(atlas)
    assert validate(gs) == validate(ats) == []
    assert not admit_recipe(gs, integer) and not admit_recipe(ats, floating)
    assert admit_recipe(gs, floating) and admit_recipe(ats, integer)
    for mutate in (
        lambda r: r["activation"].update(quant_min=-128),  # Mixed grid boundaries.
        lambda r: r["epilogue"]["order"].reverse(),
        lambda r: r["framework_capture_policy"].update(calibration_count=True),
    ):
        wrong = deepcopy(integer)
        mutate(wrong)
        assert admit_recipe(gs, wrong)
    assert admit_recipe(ats, {**floating, "rounding": "rtz"})
    assert admit_recipe(ats, {**floating, "scale": True})
    assert admit_recipe(ats, {"operand_dtype": "f8E4M3FN"})
    assert not admit_recipe(gs, recipe(gemmini, "matmul", workload="tiny_llama", calibration_count=2))
    interlayer = recipe(gemmini, "matmul", calibration_count=1024, integer_interlayer=True)
    assert not admit_recipe(gs, interlayer)
    # A network whose padded windows read a stored sum keeps rectified values unshifted.
    assert not admit_recipe(gs, recipe(gemmini, "matmul", calibration_count=1024, integer_interlayer=True, rectified_zero=0))
    wrong_interlayer = deepcopy(interlayer)
    wrong_interlayer["interlayer"]["rectified_zero"] = -64
    assert admit_recipe(gs, wrong_interlayer)
