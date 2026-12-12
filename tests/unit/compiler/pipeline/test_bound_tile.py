from pathlib import Path

import pytest
from xdsl.dialects.builtin import StringAttr

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.tiles import (
    SOURCE,
    TILE,
    materialize_tiles,
    tile_program,
)
from merlin.contracts import load_design
from merlin.oot.repository.forms import forms_of


def test_only_bound_source_tiles_can_dispatch():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu1_matmul"
    source = tile_program(design, mapping, seeded=True).replace(TILE, SOURCE)
    with pytest.raises(InterfaceError, match="contract digest"):
        discover(design, source.replace(design.sha256, "0" * 64))
    module = ir.parse(source)
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    with pytest.raises(InterfaceError, match="bound numerical recipe"):
        materialize_tiles(module, [design], {**recipe, "contract_sha256": "0" * 64})
    assert materialize_tiles(module, [design], recipe)[0]["mapping"] == mapping
    assert verify(module, [design]) == {"dispatches": {"atlas": 1}, "contractions": {"atlas": 1}, "host_ops": 0}
    assert forms_of(ir.print_generic(module))[0]["form"] == "dispatch_tile"
    tile = next(op for op in module.walk() if ir.op_name(op) == TILE)
    tile.attributes["mapping"] = StringAttr("mxu0_matmul")
    with pytest.raises(InterfaceError, match="contract digest"):
        verify(module, [design])


def test_seeding_requires_an_instruction_for_loading_the_partial():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    with pytest.raises(InterfaceError, match="instruction bindings"):
        tile_program(design, "mxu0_matmul", seeded=True)


def test_reuse_needs_a_live_ssa_edge_and_an_unobserved_partial():
    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import reuse_candidates, tile_op

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, "mxu1_matmul"))
    function = ir.entry_function(module)
    block = function.body.block
    first, ret = block.ops
    second = tile_op(design, "mxu1_matmul", [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight", "retain_rounded_partial"]
    report = discover(design, ir.print_generic(module).replace(TILE, SOURCE))
    assert report["bound_tiles"] == [{"mapping": "mxu1_matmul", "seeded": seeded} for seeded in (False, True)]
    assert report["tile_reuse_candidates"] == reuse_candidates(function, [design])
    # Observing the intermediate output prevents folding its readout away.
    block.erase_op(block.last_op)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    function.update_function_type()
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight"]
    report = discover(design, ir.print_generic(module).replace(TILE, SOURCE))
    assert report["tile_reuse_candidates"] == reuse_candidates(function, [design])


def test_tile_admission_is_limited_to_verified_values(tmp_path):
    from functools import partial
    from types import SimpleNamespace

    from xdsl.dialects.tensor import EmptyOp

    from merlin.compiler.frontend import FrontendRefusal
    from merlin.compiler.frontend.bundle import Argument, Program, Result, TensorRef
    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.compiler.interface.tiles import verified_tile_values
    from merlin.infra.artifacts import file_sha256

    mapping = "test_tile"
    row = {
        "tile": (2, 2, 2), "transpose_weights": False, "reduction": "sum",
        "operand_storage": "buffer", "result_storage": "buffer",
        "stages": [{"role": role, "instruction": role} for role in ("load_weights", "first_product", "readout")],
    }
    design = SimpleNamespace(
        name="fixture", sha256="1" * 64, isa={"instructions": []},
        software={"mappings": {mapping: row}, "configuration": {}},
        numerics={
            "reductions": {"sum": {
                "operand": "word", "partial_sum": "word", "accumulator": "word", "result": "word",
                "mac": None, "add": None, "readout": None,
            }},
            "formats": {"word": {"kind": "signed_integer", "bits": 16}}, "functions": {},
        },
        memory=lambda _: {}, reduction_policy=lambda _: {},
    )
    module = ir.parse(tile_program(design, mapping).replace(TILE, SOURCE))
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    verify_tiles = partial(verified_tile_values, designs=[design], recipe=recipe, mappings=[mapping])

    def tensor(value):
        return TensorRef(str(value.type.element_type), value.type.get_shape(), "", "")

    model = tmp_path / "model.mlir"
    arguments = tuple(Argument(i, str(i), "input", tensor(value)) for i, value in enumerate(op.operands))
    results = (Result(0, tensor(op.results[0])),)

    def make_program():
        model.write_text(ir.print_generic(module))
        return Program("forward", tmp_path, "forward", arguments, results, {
            "files": {"model.mlir": {"sha256": file_sha256(model)}}, "census": {"integer_contractions": 0},
        })

    program = make_program()
    assert prepare_program(program, "as_authored", verify_tiles=verify_tiles)
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(program, "as_authored")
    with pytest.raises(InterfaceError, match="unavailable"):
        prepare_program(program, "as_authored", verify_tiles=partial(verify_tiles, mappings=[]))
    op.parent_block().insert_op_before(EmptyOp([], op.results[0].type), op)
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(make_program(), "as_authored", verify_tiles=verify_tiles)
