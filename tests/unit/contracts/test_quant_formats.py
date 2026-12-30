from copy import deepcopy
from pathlib import Path

from tests.assertions import raises

from merlin.contracts import load_design, scalar, signed
from merlin.contracts.numerics.formats import mapping_formats, quant_formats
from merlin.contracts.numerics.readout import recipe

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def test_logical_grids_and_adapter_are_derived_independently():
    design = load_design(DESIGNS / "gemmini/spec")
    result = mapping_formats(design, "matmul")
    grids = {g["format"]: g for g in result["integer_grids"]}
    assert len(grids) == 49
    assert grids["W4A8"]["weight_range"] == [-7, 7]
    assert grids["W4A8"]["activation_range"] == [-128, 127]
    assert grids["W4A8"]["max_abs_tile_sum"] == result["tile_k"] * 7 * 128
    assert grids["W4A8"]["max_reduction_k"] == (2**31 - 1) // (7 * 128)
    assert result["readouts"]["shift_rne"]["binding"] is None
    raw = deepcopy(design)
    del raw.software["readout_bindings"]["matmul"]["scaled"]
    changed = mapping_formats(raw, "matmul")
    assert changed["integer_grids"] == result["integer_grids"]
    assert changed["static_int8_adapter"]["limitation"]
    for bad in ("W9A8", "W1A8"):
        with raises(ValueError, contains="outside the inferred"):
            recipe(design, "matmul", quant_format=bad, calibration_count=8)


def test_grid_selection_checks_accumulator_exit_and_workload_policy():
    design = load_design(DESIGNS / "gemmini/spec")
    with raises(ValueError, contains="static-head"):
        recipe(design, "matmul", workload="tiny_llama", quant_format="W4A4")
    assert recipe(design, "matmul", workload="tiny_llama", quant_format="W4A8")[
        "dynamic"
    ]
    del design.software["readout_bindings"]["matmul"]["raw"]
    formats = mapping_formats(design, "matmul")
    assert len(formats["integer_grids"]) == 49
    assert len(formats["static_int8_adapter"]["formats"]) == 7
    with raises(ValueError, contains="accumulator exit"):
        recipe(design, "matmul", calibration_count=1, quant_format="W4A4")


def test_new_operand_widths_partial_sum_bound_and_equation_change_the_menu():
    design = load_design(DESIGNS / "gemmini/spec")
    nums = design.numerics
    nums["formats"]["carrier"] = signed(8)
    design.software["memories"]["scratchpad"]["format"] = "carrier"
    nums["formats"]["operand"] = signed(4)
    nums["formats"]["partial_sum"] = signed(8)
    nums["functions"]["mac"] = scalar(
        "mac", [("a", 4, True), ("b", 4, True), ("c", 8, True)], [8, True], "c + a * b"
    )
    design.validate()
    opts = mapping_formats(design, "matmul")
    safe = {r["format"] for r in opts["integer_grids"]}
    assert "W2A2" in safe and "W2A4" not in safe and "W8A8" not in safe
    assert opts["static_int8_adapter"]["limitation"]
    nums["functions"]["mac"]["expression"] = ["const", 0]
    assert not mapping_formats(design, "matmul")["integer_grids"]


def test_float_encodings_and_block_scaled_storage():
    atlas = quant_formats(load_design(DESIGNS / "atlas/spec"))["mappings"][
        "mxu0_matmul"
    ]
    assert atlas["roles"]["operand"]["name"] == "fp8.e4m3.raw"
    mx = quant_formats(load_design(DESIGNS / "mx_gemmini/spec"))["mappings"][
        "projection"
    ]
    assert (
        mx["operand_scale"]["codec"] == "E8M0" and mx["operand_scale"]["elements"] == 32
    )
    assert [p["name"] for p in mx["projections"] if p["selected"]] == ["fp8"]
    fp6 = next(p for p in mx["projections"] if p["name"] == "fp6")
    assert fp6["operand"]["bits"] == 6 and fp6["stored_bits_per_element"] == 4
    assert not mx["integer_grids"] and atlas["static_int8_adapter"]["limitation"]


def test_quantization_declaration_controls_capture_testgen_and_compiler():
    from merlin.oot.repository.hooks import admit_recipe
    from merlin.oot.repository.scheme_contracts import design_schemes
    from merlin.testgen.workload.study_precision import integer_recipe_pairs

    design = load_design(DESIGNS / "gemmini/spec")
    original = recipe(design, "matmul", calibration_count=4)
    assert original["activation"]["observer"] == "histogram"
    assert original["weight"]["channels_per_scale"] == 16
    policy = design.numerics["policy"]["quantization"]
    policy["activation"]["observers"] = ["minmax"]
    policy["weight"]["groups"] = ["channel"]
    design.validate()
    changed = recipe(design, "matmul", calibration_count=4)
    assert changed["activation"]["observer"] == "minmax"
    assert changed["weight"]["channels_per_scale"] == 1
    trials = integer_recipe_pairs(design, "matmul", 4)
    assert trials
    schemes = design_schemes(design)
    assert admit_recipe(schemes, original)
    for trial in trials.values():
        assert trial["parameters"]["observer"] == "minmax"
        assert trial["parameters"]["weight_scale_columns"] == 1
        assert not admit_recipe(schemes, trial["recipe"])
    with raises(ValueError, contains="observer"):
        recipe(design, "matmul", observer="histogram", calibration_count=4)
    with raises(ValueError, contains="group width"):
        recipe(design, "matmul", weight_scale_columns=16, calibration_count=4)


def test_signed_quantization_validation_and_missing_policy():
    design = load_design(DESIGNS / "gemmini/spec")
    for change in (dict(zero_point=1), dict(rounding="truncate"), dict(zero_point=False)):
        bad = deepcopy(design)
        bad.numerics["policy"]["quantization"].update(change)
        with raises(ValueError, contains="signed quantization"):
            bad.validate()
    del design.numerics["policy"]["quantization"]
    assert mapping_formats(design, "matmul")["integer_grids"]
    with raises(ValueError, contains="No static signed quantizer"):
        recipe(design, "matmul", calibration_count=4)
