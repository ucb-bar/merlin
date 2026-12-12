import json
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import func
from xdsl.rewriter import Rewriter

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.testgen.capsules.floating import capture_finite_cases
from merlin.testgen.quantization.row_pair import capture_rows, replay_rows


@pytest.fixture(scope="module")
def design():
    pytest.importorskip("m2m")
    pytest.importorskip("torchao.float8.float8_utils")
    pytest.importorskip("ml_dtypes")
    return load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )


@pytest.fixture(scope="module")
def row_cases(design, tmp_path_factory):
    root = tmp_path_factory.mktemp("rows")
    cases = {True: root / "shared", False: root / "distinct"}
    for shared, directory in cases.items():
        capture_rows(
            design, "mxu0_matmul", directory, shared_weights=shared, seed=47, split=7
        )
    return cases


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "distinct"])
def test_dispatch_choices_follow_captured_weight_identity(row_cases, design, shared):
    directory = row_cases[shared]
    report = json.loads((directory / "candidates.json").read_text())
    dots = report["conditional_candidates"]
    (plan,) = report["conditional_row_plans"]
    assert len(dots) == 2
    assert plan["status"] == "conditional" and plan["requirements"]
    assert plan["source_roots"] == [dot["root"] for dot in dots]
    assert plan["row_ranges"] == [[25, 7], [0, 25]]
    assert (dots[0]["operand_ops"][1] == dots[1]["operand_ops"][1]) == shared
    assert plan["alternatives"] == (["source", "pack"] if shared else ["source"])
    assert plan["source_arguments"] == ([0, 2, 1] if shared else [0, 2, 1, 3])
    with np.load(directory / "tensors.npz", allow_pickle=False) as data:
        # Row seven is the first selected row of the second product, with weights +1 or -1.
        assert data["result_bf16"][7, 0] == (0x3F80 if shared else 0xBF80)
    # Reparse the emitted tiles through normal discovery, including the singleton-weight guard.
    projected = discover(design, (directory / "tiles.mlir").read_text())
    assert bool(projected.get("rewrite_candidates")) == shared
    choices = directory / "choices"
    alternatives = json.loads((choices / "report.json").read_text())
    if shared:
        assert alternatives["alternatives"] == [2, 1]
        assert alternatives["proof"]["status"] == "emitted"
        assert alternatives["row_ranges"] == [plan["row_ranges"]]
    else:
        assert alternatives["status"] == "no_matching_region"
        assert not (choices / "row-packed.mlir").exists()
    replay_rows(directory)


def test_grade_rejects_stale_quantization_outside_selected_rows(
    row_cases, tmp_path, monkeypatch
):
    from merlin.oot.grading.atlas_capsule import grade

    directory = shutil.copytree(row_cases[True], tmp_path / "case")
    path = directory / "tensors.npz"
    with np.load(path, allow_pickle=False) as data:
        tensors = dict(data)
    # None of the selected output rows depend on this activation byte.
    tensors["fp8_0"][0, 0] ^= 1
    np.savez(path, **tensors)
    manifest = directory / "rows.json"
    case = json.loads(manifest.read_text())
    case["files"][path.name] = sha256_file(path)
    write_pretty_json(manifest, case)
    monkeypatch.setenv(
        "MERLIN_OOT_DESIGN",
        str(Path(__file__).resolve().parents[3] / "examples/designs/atlas"),
    )
    with pytest.raises(ValueError, match="row operand 0.*FP8"):
        grade(tmp_path, directory, tmp_path / "grade", sandbox=False)
    assert not (tmp_path / "grade").exists()


def test_additional_public_result_keeps_dots_but_prevents_single_result_plan(
    row_cases, design
):
    directory = row_cases[True]
    module = ir.parse((directory / "program.mlir").read_text())
    function = ir.entry_function(module)
    ret = function.body.block.last_op
    first_slice = ret.arguments[0].owner.inputs[0].owner
    Rewriter.replace_op(ret, func.ReturnOp(ret.arguments[0], first_slice.source))
    function.update_function_type()
    report = discover(design, module)
    assert len(report["conditional_candidates"]) == 2
    assert "conditional_row_plans" not in report


def test_finite_family_tracks_rectangular_geometry_and_applicability(design, tmp_path):
    software = deepcopy(design.software)
    mapping = "mxu0_matmul"
    software["mappings"][mapping]["tile"] = [3, 5, 2]
    small = replace(design, software=software)
    folders = {
        name: tmp_path / name
        for name in ("basic", "tail", "rounding", "shared", "distinct")
    }
    origins = capture_finite_cases(small, mapping, folders)
    assert set(origins) == {"basic", "tail", "shared", "distinct"}
    assert origins["tail"]["logical_mnk"] == [2, 2, 1]
    assert not folders["rounding"].exists()
    for name in ("shared", "distinct"):
        metadata = json.loads((folders[name] / "rows.json").read_text())
        assert metadata["split"] == 1
        replay_rows(folders[name])
    capture_finite_cases(small, mapping, {"basic": tmp_path / "held-out"}, seed=67)
    with (
        np.load(folders["basic"] / "tensors.npz") as public,
        np.load(tmp_path / "held-out/tensors.npz") as held,
    ):
        for key in ("lhs_fp8", "rhs_fp8"):
            assert not np.array_equal(public[key], held[key])


def test_row_bindings_reject_weight_substitution_even_for_identical_bytes(row_cases):
    from xdsl.dialects import tensor
    from xdsl.parser import Parser

    from merlin.contracts.dialects.tile_runner import load_tile_dialect
    from merlin.testgen.eqsat.rows import evaluate_rows, row_bindings

    folder = row_cases[False]
    tile, ctx = load_tile_dialect(folder / "choices/tile.py", (tensor.Tensor,))
    source = Parser(ctx, (folder / "tiles.mlir").read_text()).parse_module()
    wrong = source.clone()
    product = tile.Tile_mxu0_matmul
    first, second = (op for op in wrong.walk() if isinstance(op, product))
    second.operands[1] = first.operands[1]
    wrong.verify()
    (function,) = source.ops
    args = tuple(
        np.zeros(arg.type.get_shape(), np.uint8).tobytes() for arg in function.args
    )
    assert evaluate_rows(source, args, tile.TileFunctions()) == evaluate_rows(
        wrong, args, tile.TileFunctions()
    )
    assert row_bindings(source, product) != row_bindings(wrong, product)
