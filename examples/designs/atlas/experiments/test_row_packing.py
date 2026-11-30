from pathlib import Path

from merlin.contracts import load_design
from merlin.testgen.eqsat import generate


def test_row_pack_guards_on_input_program(tmp_path):
    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    baseline = generate(design, tmp_path / "baseline")
    assert baseline["alternatives"] == [2, 1]
    source = (tmp_path / "baseline/source.mlir").read_text()
    path = tmp_path / "supplied.mlir"
    for i, (value, replacement, status) in enumerate((
        ("%3[16, 0]", "%3[5, 0]", "matched"),
        ("%1, %2)", "%1, %0)", "no_matching_region"),
        ("%3[16, 0]", "%3[17, 0]", "no_matching_region"),
        ("%3[16, 0] [16, 32] [1, 1]", "%3[16, 0] [16, 32] [2, 1]", "no_matching_region"),
    )):
        assert value in source
        path.write_text(source.replace(value, replacement))
        result = generate(design, tmp_path / str(i), program=path)
        assert result["status"] == status
        if status == "matched":
            assert result["row_ranges"] == [[(5,16), (0,16)]]


def test_target_name_is_irrelevant_to_row_identity(tmp_path):
    from copy import deepcopy

    design = deepcopy(load_design(Path(__file__).resolve().parents[1] / "spec"))
    for view in (design.numerics, design.software, design.isa, design.application):
        view["target"] = "renamed_unit"
    design.configuration["target"] = "renamed_unit"
    design.validate()
    result = generate(design, tmp_path / "renamed")
    assert result["alternatives"] == [2, 1]
    assert "renamed_unit_tile." in (tmp_path / "renamed" / "row-packed.mlir").read_text()
