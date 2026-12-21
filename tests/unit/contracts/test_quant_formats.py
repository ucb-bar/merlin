from copy import deepcopy
from pathlib import Path

import pytest

from merlin.contracts import load_design, scalar, signed
from merlin.contracts.quant_formats import mapping_formats, quant_formats
from merlin.contracts.readout import recipe

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def test_vector_paths_require_the_bound_lane_and_register_transfers():
    from merlin.contracts.numerics.recipes import bf16_vector_recipes

    design = load_design(DESIGNS / "atlas/spec")
    lane = next(b for b in design.software["vector_bindings"] if b["operation"] == "relu")
    modes = {op["id"]: op for op in design.isa["instructions"]}
    assert bf16_vector_recipes(design, "mxu0_matmul")["relu"]["dispatches"] == ["fused", "separate"]
    modes[lane["load"]]["compiler_use"] = {"policy": "forbidden", "reason": "load unavailable"}
    assert not bf16_vector_recipes(design)
    assert bf16_vector_recipes(design, "mxu0_matmul")["relu"]["dispatches"] == ["fused"]
    lane["clear_if_set"] = 0
    assert not bf16_vector_recipes(design, "mxu0_matmul")
    lane["instruction"] = "missing"
    with pytest.raises(ValueError, match="vector binding"):
        design.validate()


def test_bf16_add_needs_two_aligned_inputs_and_truncating_readout():
    from merlin.contracts.numerics.recipes import bf16_vector_recipes

    design = load_design(DESIGNS / "atlas/spec")
    add = next(b for b in design.software["vector_bindings"] if b["operation"] == "add")
    instruction = next(op for op in design.isa["instructions"] if op["id"] == add["instruction"])
    rhs = next(r for r in instruction["register_operands"] if r["field"] == "rhs")
    field = next(f for f in instruction["operands"] if f["name"] == rhs["field"])
    other = {"relu", "scale", "subtract"}
    assert set(bf16_vector_recipes(design, "mxu0_matmul")) == other | {"bias", "bias_relu"}
    for record, key, bad in ((add, "readout", "rne"), (add, "register_count", 2),
                             (add, "columns_per_register", 8), (rhs, "span", 1), (rhs, "field", "lhs"),
                             (field, "step", 1), (field, "width", 1)):
        original = record[key]
        record[key] = bad
        assert set(bf16_vector_recipes(design, "mxu0_matmul")) == other
        record[key] = original

    # The three instructions use the same encoding, but each exported record owns its fields.
    for key in ("step", "width"):
        changed = deepcopy(design)
        for op in changed.isa["instructions"]:
            if op["id"] in ("VADD_BF16", "VSUB_BF16", "VMUL_BF16"):
                next(f for f in op["operands"] if f["name"] == "rhs")[key] = 1
        assert set(bf16_vector_recipes(changed, "mxu0_matmul")) == {"relu"}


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
        with pytest.raises(ValueError, match="outside the inferred"):
            recipe(design, "matmul", quant_format=bad, calibration_count=8)


def test_grid_selection_checks_accumulator_exit_and_workload_policy():
    design = load_design(DESIGNS / "gemmini/spec")
    with pytest.raises(ValueError, match="static-head"):
        recipe(design, "matmul", workload="tiny_llama", quant_format="W4A4")
    assert recipe(design, "matmul", workload="tiny_llama", quant_format="W4A8")[
        "dynamic"
    ]
    del design.software["readout_bindings"]["matmul"]["raw"]
    formats = mapping_formats(design, "matmul")
    assert len(formats["integer_grids"]) == 49
    assert len(formats["static_int8_adapter"]["formats"]) == 7
    with pytest.raises(ValueError, match="accumulator exit"):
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
