from pathlib import Path

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.testgen.eqsat import generate


def _tile_mapping(design):
    # Atlas declares two matrix mappings; only the one with a generated virtual tile packs rows.
    mapping, = virtual_tile_signatures(design)
    return mapping


def test_row_pack_guards_on_input_program(tmp_path):
    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    baseline = generate(design, tmp_path / "baseline", mapping=_tile_mapping(design))
    assert baseline["alternatives"] == [2, 1]
    source = (tmp_path / "baseline/source.mlir").read_text()
    module = ir.parse(source)
    before = ir.print_generic(module)
    assert discover(design, module)["rewrite_candidates"] == [
        {"rule": "tile-rows", "root": 4, "mapping": "mxu0_matmul",
         "row_ranges": [[16, 16], [0, 16]], "tile_mnk": [32, 32, 32]}
    ]
    assert ir.print_generic(module) == before
    for malformed in (source.replace("xf8E4M3FN>", "xi8>"),
                      source.replace("xbf16>", "xf32>"),
                      source.replace('(%0, %2) :', '(%0, %2) {mode = "other"} :')):
        assert malformed != source
        parsed = ir.parse(malformed)
        parsed.verify()
        assert "rewrite_candidates" not in discover(design, parsed)
    path = tmp_path / "supplied.mlir"
    for i, (value, replacement, status) in enumerate((
        ("%3[16, 0]", "%3[5, 0]", "matched"),
        ("%1, %2)", "%1, %0)", "no_matching_region"),
        ("%3[16, 0]", "%3[17, 0]", "no_matching_region"),
        ("%3[16, 0] [16, 32] [1, 1]", "%3[16, 0] [16, 32] [2, 1]", "no_matching_region"),
    )):
        assert value in source
        path.write_text(source.replace(value, replacement))
        assert bool(discover(design, path.read_text()).get("rewrite_candidates")) == (status == "matched")
        result = generate(design, tmp_path / str(i), program=path, mapping=_tile_mapping(design))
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
    result = generate(design, tmp_path / "renamed", mapping=_tile_mapping(design))
    assert result["alternatives"] == [2, 1]
    assert "renamed_unit_tile." in (tmp_path / "renamed" / "row-packed.mlir").read_text()
