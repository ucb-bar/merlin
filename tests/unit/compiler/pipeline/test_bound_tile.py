from pathlib import Path

import pytest
from xdsl.dialects.builtin import StringAttr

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
    # Observing the intermediate output prevents folding its readout away.
    block.erase_op(block.last_op)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight"]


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


def test_selected_weight_edge_needs_the_same_ssa_weight_and_dynamic_push():
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from examples.designs.atlas.experiments.compiler.grader.placed import check_pushes
    from merlin.compiler.interface.materialize import stamp
    from merlin.compiler.interface.tiles import reuse_options, select_reuse, tile_op
    from merlin.compiler.placement import PlacementError

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu0_matmul"
    tile = ir.entry_function(ir.parse(tile_program(design, mapping)))
    a, w = tile.function_type.inputs
    inputs = [a, a, w]
    block = Block(arg_types=inputs)
    left, right, weight = block.args
    tiles = [tile_op(design, mapping, [x, weight]) for x in (left, right)]
    outputs = [op.results[0] for op in tiles]
    block.add_ops([*tiles, func.ReturnOp(*outputs)])
    fn = func.FuncOp("forward", (inputs, [v.type for v in outputs]), Region(block))
    module = builtin.ModuleOp([fn])
    stamp(module, "forward", {design.name: design.sha256})
    options = reuse_options(fn, [design], "program")
    edge, = options
    key = edge["id"]
    for invalid in ([key, key], [reuse_options(fn, [design], "other")[0]["id"]]):
        with pytest.raises(PlacementError, match="unknown or duplicate"):
            select_reuse(module, options, invalid)

    names = {s["role"]: s["instruction"] for s in design.software["mappings"][mapping]["stages"]}

    def check(sequence):
        # Repeated pushes can have the same PC and slot in a loop.
        events = [{"seq": i, "pc": 4 * kind, "fields": {"weight_slot": 0},
                   "name": names["first_product" if kind else "load_weights"]}
                  for i, kind in enumerate(sequence)]
        return check_pushes(ir.parse(ir.print_generic(module)), design, events)["consumed_pushes"]

    assert check([0, 1, 0, 1]) == [0, 2]
    for invalid in ([0, 1, 1], [0, 0, 1, 1], [1, 0, 1]):
        with pytest.raises(ValueError, match="push"):
            check(invalid)
    select_reuse(module, options, [key])
    assert check([0, 1, 1]) == [0, 0]
    with pytest.raises(ValueError, match="push"):
        check([0, 1, 0, 1])
    tiles[1].operands[1] = left
    with pytest.raises(InterfaceError, match="legal residency edge"):
        verify(module, [design])


def test_seeded_contract_domain_and_ordered_probe_routing():
    from copy import deepcopy
    from types import SimpleNamespace

    from merlin.contracts.dialects.virtual import (
        evaluate_virtual_tile,
        virtual_tile_signatures,
    )
    from merlin.contracts.numerics.recipes import ordered_matrix_recipe
    from merlin.oot.grading.probe import draw

    spec = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
    design = load_design(spec)
    mapping = "mxu1_matmul"
    signatures = virtual_tile_signatures(design)
    assert signatures[mapping].seeded and not ordered_matrix_recipe(design, mapping)
    ones = bytes([0x38]) * 1024
    y = evaluate_virtual_tile(design, mapping, ones, ones)
    assert y == (0x4200).to_bytes(2, "little") * 1024  # 32
    assert evaluate_virtual_tile(design, mapping, ones, ones, y) == (0x4280).to_bytes(2, "little") * 1024
    # One extra term across a K32 boundary, remaining lanes padded with positive zero.
    tail = (bytes([0x7e]) + bytes(31)) * 32
    assert evaluate_virtual_tile(design, mapping, ones, tail, y) == (0x43f0).to_bytes(2, "little") * 1024
    for invalid in (0x01, 0x7f, 0x80, 0xff):
        with pytest.raises(ValueError, match="finite normal"):
            evaluate_virtual_tile(design, mapping, bytes([invalid]) + ones[1:], ones)
    with pytest.raises(ValueError, match="seed"):
        evaluate_virtual_tile(design, mapping, ones, ones, bytes(2))
    for field, key in (("encoding", "rounding"), ("scale", "constant_over"), ("accumulation", "normalization")):
        altered = deepcopy(design)
        reduction = altered.software["mappings"][mapping]["reduction"]
        altered.numerics["reductions"][reduction]["policy"][field][key] = "other"
        assert mapping not in virtual_tile_signatures(altered)

    manifest = SimpleNamespace(tile_mappings=tuple(signatures))
    probes = draw(8, 42, kinds=("dispatch_tile", "dispatch_ordered"), unit=design.name,
                  manifest=manifest, design=spec)
    assert any(p.shape.get("seeded") for p in probes)
    for p in probes:
        verify(ir.parse(p.text), [design])
        if p.family == "dispatch_ordered":
            assert forms_of(p.text)[0]["mapping"] == "mxu0_matmul"


def test_selected_partial_must_survive_until_the_last_product():
    from xdsl.dialects import func

    from examples.designs.atlas.experiments.compiler.grader.placed import check_chains
    from merlin.compiler.interface.tiles import reuse_options, select_reuse, tile_op

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu1_matmul"
    module = ir.parse(tile_program(design, mapping))
    fn = ir.entry_function(module)
    block = fn.body.block
    first, ret = block.ops
    second = tile_op(design, mapping, [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    options = reuse_options(fn, [design], "program")
    select_reuse(module, options, [row["id"] for row in options if row["kind"] == "retain_rounded_partial"])
    stages = {s["role"]: s["instruction"] for s in design.software["mappings"][mapping]["stages"]}

    def check(*roles, seed_register=6):
        fields = {"weight_slot": 0, "accumulator": 1, "source": seed_register, "destination": 6}
        events = [{"name": stages[role], "fields": fields} for role in roles]
        return check_chains(module, design, events)

    assert check("load_weights", "first_product", "next_product", "readout")["chains"] == [2]
    for invalid in (("first_product", "first_product"), ("first_product", "readout", "load_seed", "next_product"),
                    ("next_product",), ("first_product",)):
        with pytest.raises(ValueError):
            check("load_weights", *invalid, "readout")

    select_reuse(module, options, [])
    issued = ("load_weights", "first_product", "readout", "load_seed", "next_product", "readout")
    assert check(*issued)["retained_partials"] == 0
    with pytest.raises(ValueError):
        check(*issued, seed_register=8)
    with pytest.raises(ValueError):
        check("load_weights", "first_product", "next_product", "readout")
