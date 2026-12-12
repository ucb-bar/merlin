import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from xdsl.dialects import tensor
from xdsl.parser import Parser

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.dialects.tile_runner import load_tile_dialect
from merlin.contracts.dialects.virtual import virtual_files
from merlin.testgen.eqsat.rows import evaluate_rows
from merlin.testgen.quantization.row_tiles import capture_row_tiles, read_row_tiles


@pytest.fixture(scope="module")
def projection(tmp_path_factory):
    pytest.importorskip("m2m")
    pytest.importorskip("torchao.float8.float8_utils")
    pytest.importorskip("ml_dtypes")
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    directory = tmp_path_factory.mktemp("projection") / "case"
    capture_row_tiles(design, "mxu0_matmul", directory, seed=73, rows=64)
    return design, directory


@pytest.mark.parametrize(
    ("tile_rows", "live_ranges", "input_starts"),
    [
        (32, [[0, 32], [32, 32]], [0, 32]),
        (24, [[0, 24], [24, 24], [48, 16]], [0, 24, 40]),
    ],
)
def test_retile_the_same_source_when_the_mapping_changes(
    projection, tmp_path, tile_rows, live_ranges, input_starts
):
    original, directory = projection
    sw = deepcopy(original.software)
    sw["mappings"]["mxu0_matmul"]["tile"][0] = tile_rows
    design = replace(original, software=sw)
    report = discover(design, (directory / "program.mlir").read_text())
    assert not report.get("conditional_candidates")
    (plan,) = report["conditional_row_tiles"]
    assert plan["row_ranges"] == live_ranges
    assert plan["input_row_starts"] == input_starts
    assert plan["source_arguments"] == [0, 1]
    tile_file = tmp_path / "tile.py"
    tile_file.write_text(virtual_files(design)["dialect/tile/tile.py"])
    tile, ctx = load_tile_dialect(tile_file, (tensor.Tensor,))
    program = Parser(ctx, plan["tile_program"]).parse_module()
    program.verify()
    assert sum(isinstance(op, tile.Tile_mxu0_matmul) for op in program.walk()) == len(
        live_ranges
    )
    recipe = json.loads((directory / "recipe.json").read_text())
    _, operands, expected = read_row_tiles(directory, recipe)
    assert expected[:32].tobytes() != expected[32:].tobytes()
    assert (
        evaluate_rows(
            program, tuple(v.tobytes() for v in operands), tile.TileFunctions()
        )
        == expected.astype("<u2").tobytes()
    )


def test_refuse_row_tiling_when_the_last_term_reuses_an_earlier_activation(projection):
    design, directory = projection
    module = ir.parse((directory / "program.mlir").read_text())
    columns = {
        op.static_offsets.get_values()[1]: op
        for op in module.walk()
        if isinstance(op, tensor.ExtractSliceOp)
        and op.result.type.get_shape() == (64, 1)
    }
    columns[31].properties["static_offsets"] = columns[30].static_offsets
    module.verify()
    assert not discover(design, module).get("conditional_row_tiles")


def test_supplied_source_gets_a_portable_capsule_with_its_actual_argument_bindings(
    projection, tmp_path
):
    from merlin.testgen.quantization.row_tiles import freeze_row_tiles, replay_row_tiles

    design, source = projection
    module = ir.parse((source / "program.mlir").read_text())
    func = ir.entry_function(module)
    block = func.body.block
    weights = block.args[1]
    weights.replace_all_uses_with(block.insert_arg(weights.type, 0))
    block.erase_arg(weights)
    func.update_function_type()
    (plan,) = discover(design, module)["conditional_row_tiles"]
    assert plan["source_arguments"] == [1, 0]
    (tmp_path / "program.mlir").write_text(ir.print_generic(module))
    assert freeze_row_tiles(design, module, plan, tmp_path) == {
        "status": "replayed",
        "checked_words": 2048,
    }
    assert replay_row_tiles(tmp_path) == 2048
