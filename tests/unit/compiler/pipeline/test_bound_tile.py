from pathlib import Path

import pytest

from tests.assertions import raises
from tests.tile_programs import source_program
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, DictionaryAttr, StringAttr, i1, i64
from xdsl.dialects.func import FuncOp
from xdsl.dialects.scf import IfOp, YieldOp

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.tiles import PINS, RECIPE_SET, SOURCE, TILE, reference_recipe, tile_program
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import PlacementError, outlined
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.forms import forms_of


def test_only_bound_source_tiles_can_dispatch():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu1_matmul"
    source = source_program(design, mapping, seeded=True)
    module = ir.parse(source)
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    with raises(InterfaceError, contains="bound numerical recipe"):
        outlined.materialize_tiles(module, [design], {**recipe, "contract_sha256": "0" * 64})
    tiles = outlined.materialize_tiles(module, [design], recipe)
    assert tiles[0]["mapping"] == mapping
    outlined.stamp(module, {}, tiles)
    assert outlined.verify(module, [design]) == {"dispatches": {"atlas": 1}, "contractions": {"atlas": 1}, "host_ops": 0}
    assert forms_of(ir.print_generic(module))[0]["form"] == "dispatch_tile"
    tile, = outlined.dispatches(module)
    tile.function.attributes[outlined.PLACEMENT] = DictionaryAttr({**tile.attributes, "mapping": StringAttr("mxu0_matmul")})
    with raises(InterfaceError, contains="contract digest"):
        outlined.verify(module, [design])


def test_seeding_requires_an_instruction_for_loading_the_partial():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    assert tile_program(design, "mxu0_matmul", seeded=True)
    stages = design.software["mappings"]["mxu0_matmul"]["stages"]
    stages[:] = [stage for stage in stages if stage["role"] != "load_seed"]
    with raises(InterfaceError, contains="instruction bindings"):
        tile_program(design, "mxu0_matmul", seeded=True)


def test_seeded_source_keeps_its_authorized_mapping():
    from merlin.compiler.interface.tiles import source_tiles

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping, other = "mxu0_matmul", "mxu1_matmul"
    source = ir.parse(tile_program(design, mapping, seeded=True).replace(TILE, SOURCE))
    selected, alternative = (reference_recipe(design, name) for name in (mapping, other))
    both = {"schema": RECIPE_SET, "contracts": [alternative, selected]}
    for recipe in (None, alternative):
        with raises(InterfaceError, contains="bound numerical recipe"):
            list(source_tiles(source, [design], recipe))
    with raises(InterfaceError, contains="unavailable"):
        list(source_tiles(source, [design], both, mappings=[other]))
    for recipe in (selected, both):
        (_, _, pins), = source_tiles(source, [design], recipe, mappings=[mapping])
        assert pins["mapping"] == mapping and pins["contract_sha256"] == selected["contract_sha256"]

    def prepare(name):
        text = tile_program(design, name, seeded=True).replace(TILE, SOURCE)
        return FrontendProgram.from_prepared_ir("forward", text)

    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    lowered = lower_prepared(prepare(mapping), [design], plan, tile_recipe=both)
    assert lowered.placement["bound_tiles"][0]["mapping"] == mapping
    search = lowered.dispatch_search
    plan["placement"]["automatic"]["selections"] = {search["program_key"]: search["selected"]}
    with raises(PlacementError, contains="matching pinned program"):
        lower_prepared(prepare(other), [design], plan, tile_recipe=both)


def test_multiple_bound_tile_contracts_keep_distinct_placement_and_admission():
    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import tile_op
    from merlin.oot.repository.hooks import admit_recipe
    from merlin.oot.repository.scheme_contracts import design_schemes

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    first_mapping, second_mapping = "mxu0_matmul", "mxu1_matmul"
    module = ir.parse(tile_program(design, first_mapping))
    entry = ir.entry_function(module)
    block = entry.body.block
    first, end = block.ops
    second = tile_op(design, second_mapping, block.args)
    block.insert_op_before(second, end)
    block.erase_op(end)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    entry.update_function_type()
    first_recipe = reference_recipe(design, first_mapping)
    second_recipe = reference_recipe(design, second_mapping)
    recipe = {"schema": RECIPE_SET, "contracts": [first_recipe, second_recipe]}
    assert admit_recipe(design_schemes(design), recipe) == []
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    lowered = lower_prepared(prepared, [design], tile_recipe=recipe)
    assert [row["mapping"] for row in lowered.placement["bound_tiles"]] == [first_mapping, second_mapping]
    assert len(lowered.program_schedule.dispatch_symbols) == 2
    assert not lowered.placement["tile_reuse_candidates"]
    plan = {"schema": "merlin.plan", "placement": {"sites": {"op1": "host"}}}
    mixed = lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    assert mixed.placement["sites_by_placement"] == {"atlas": 1, "host": 1}
    with raises(InterfaceError, contains="bound numerical recipe"):
        lower_prepared(prepared, [design], tile_recipe=first_recipe)
    wrong = {**recipe, "contracts": [first_recipe, {**second_recipe, "contract_sha256": "0" * 64}]}
    assert any(second_mapping in problem for problem in admit_recipe(design_schemes(design), wrong))
    with raises(InterfaceError, contains="bound numerical recipe"):
        lower_prepared(prepared, [design], tile_recipe=wrong)
    duplicate = {**recipe, "contracts": [first_recipe, first_recipe]}
    with raises(InterfaceError, contains="cannot repeat"):
        lower_prepared(prepared, [design], tile_recipe=duplicate)


@pytest.mark.parametrize(("target", "mapping"), [
    ("gemmini", "matmul"), ("atlas", "mxu1_matmul"), ("mx_gemmini", "projection"),
])
def test_bound_tile_defaults_to_device_and_can_replay_verified_host(target, mapping):
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs" / target / "spec")
    text = tile_program(design, mapping).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    recipe = reference_recipe(design, mapping)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    site, = lowered.placement["sites"]
    assert (site["kind"], site["placed"], site["why"]) == ("bound_tile", design.name, "bound numerical recipe")
    assert [row["unit"] for row in site["alternatives"]] == ["host", design.name]
    assert lowered.placement["sites_by_placement"] == {design.name: 1}
    assert lowered.placement["dispatches"] == 1
    search = lowered.dispatch_search
    host, device = search["alternatives"]
    assert host["signature"]["contract_sha256"] == device["signature"]["contract_sha256"] == recipe["contract_sha256"]
    assert search["selected"] == search["baseline"] == [device["id"]]
    plan["placement"]["automatic"]["selections"] = {search["program_key"]: search["selected"]}
    assert lower_prepared(prepared, [design], plan, tile_recipe=recipe).text == lowered.text
    plan["placement"]["automatic"]["selections"] = {search["program_key"]: [host["id"]]}
    selected = lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    assert selected.dispatch_search["status"] == "replayed"
    assert selected.placement["sites_by_placement"] == {"host": 1}
    assert selected.placement["dispatches"] == 0
    assert selected.placement["bound_tiles"][0]["placement"] == "host"
    assert not selected.program_schedule.dispatch_symbols
    assert not forms_of(selected.text)
    with raises(PlacementError, contains="matching pinned program"):
        lower_prepared(FrontendProgram.from_prepared_ir("forward", text + "\n"), [design], plan, tile_recipe=recipe)
    del plan["placement"]["automatic"]["selections"]
    plan["placement"]["sites"] = {site["site"]: "host"}
    assert lower_prepared(prepared, [design], plan, tile_recipe=recipe).text == selected.text
    plan["placement"]["sites"] = {site["site"]: {"unit": "different_device", "variant": 0}}
    with raises(PlacementError, contains="no verified route"):
        lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    host_plan = {"schema": "merlin.plan", "placement": {"bound_tiles": "host", "units": []}}
    assert lower_prepared(prepared, [design], host_plan, tile_recipe=recipe).text == selected.text
    assert (lower_prepared(prepared, [design], tile_recipe=recipe, supports_region=lambda _: False).text
            == selected.text)


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_reuse_needs_a_live_ssa_edge_and_an_unobserved_partial(mapping):
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import reuse_candidates, tile_op

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, mapping))
    function = ir.entry_function(module)
    block = function.body.block
    first, ret = block.ops
    second = tile_op(design, mapping, [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight", "retain_rounded_partial"]
    source = ir.print_generic(module).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    lowered = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}},
                            tile_recipe=reference_recipe(design, mapping))
    search = lowered.dispatch_search
    producer, consumer = search["selected"]
    assert search["selected_edges"] == [
        {"operation": 1, "operand": 2, "value": "op:0:0", "producer": producer, "consumer": consumer},
    ]
    # Observing the intermediate output prevents folding its readout away.
    block.erase_op(block.last_op)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight"]



def test_reusable_residency_policy_uses_legal_choices_and_exposes_host_fallback():
    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import tile_op
    from merlin.oot.repository.hooks import production_plan_problem

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu1_matmul"
    module = ir.parse(tile_program(design, mapping))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    second = tile_op(design, mapping, [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    plan = {"schema": "merlin.plan", "placement": {
        "automatic": {"residency": ["retain_rounded_partial", "retain_weight"]},
    }}
    assert production_plan_problem(plan) == ""
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=reference_recipe(design, mapping))
    request, = lowered.program_schedule.record()["residency_requests"]
    assert request["kind"] == "retain_rounded_partial"
    assert request["producer_operation"] == 0 and request["consumer_operation"] == 1
    assert request["fallback"] == "host"
    lifetime = lowered.program_schedule.record()["values"][request["value"]]
    assert lifetime["producer"] == [0, 0] and lifetime["consumers"] == [[1, 2]]
    assert lifetime["return_ports"] == []
    assert lowered.dispatch_search["tile_reuse_search"]["status"] == "residency_policy"
    assert request["id"] in {row["id"] for row in lowered.dispatch_search["tile_reuse_candidates"]}



@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_mixed_bound_tile_routes_use_the_same_live_partial(mapping):
    import numpy as np
    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import tile_op
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, mapping))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    second = tile_op(design, mapping, [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    returns = func.ReturnOp(first.results[0], second.results[0])
    block.add_op(returns)
    ir.entry_function(module).update_function_type()
    source = ir.print_generic(module).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan", "placement": {"sites": {"op1": "host"},
                                                   "automatic": {"residency": ["retain_rounded_partial"]}}}
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=reference_recipe(design, mapping))
    assert lowered.placement["sites_by_placement"] == {"atlas": 1, "host": 1}
    assert lowered.placement["selected_tile_reuse"] == []
    assert len(lowered.program_schedule.dispatch_symbols) == 1
    dtype = reference.storage_dtype("f8E4M3FN")
    inputs = [np.eye(32, dtype=np.float32).astype(dtype), np.full((32, 32), -0.5, dtype=dtype)]
    expected = reference.evaluate(reference.parse(source), inputs, evaluate_bound=evaluator([design]))
    actual = reference.evaluate(reference.parse(lowered.text), inputs)
    assert all(exact_words(got, want) for got, want in zip(actual, expected, strict=True))


def test_weight_retention_checks_visibility_and_intervening_storage_clobbers():
    from dataclasses import replace

    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import tile_op
    from merlin.compiler.schedule.residency import StorageEffect, verify_retained_reads
    from merlin.compiler.semantic.allocation_types import StorageBank

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu0_matmul"
    module = ir.parse(tile_program(design, mapping))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    second = tile_op(design, mapping, block.args)
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"residency": ["retain_weight"]}}}
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    schedule = lower_prepared(prepared, [design], plan, tile_recipe=reference_recipe(design, mapping)).program_schedule
    request, = schedule.record()["residency_requests"]
    capacity = design.software["mappings"][mapping]["weight_slots"]
    window = StorageBank("weights", "weights", capacity, "slot")
    value = request["value"]
    write = StorageEffect(1, "write", 0, 1, value=value, completed_before=2)
    read_first = StorageEffect(2, "read", 0, 1, operation=0, value=value)
    other = StorageEffect(3, "write", 1, 1)
    read_second = StorageEffect(4, "read", 0, 1, operation=1, value=value)
    proof = verify_retained_reads(schedule, request["id"], window, (write, read_first, other, read_second))
    assert proof["write"] == 1 and proof["reads"] == [2, 4]
    for mutation, expected in (
        (replace(other, start=0), "simultaneously live"),
        (replace(other, start=capacity), "physical window"),
        (replace(write, completed_before=3), "visible retained value"),
    ):
        effects = (mutation, read_first, other, read_second) if mutation.issue == write.issue else (
            write, read_first, mutation, read_second,
        )
        with raises(ValueError, contains=expected):
            verify_retained_reads(schedule, request["id"], window, effects)


def test_selected_residency_is_verified_against_the_actual_ssa():
    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import reuse_options, select_reuse, tile_op
    from merlin.compiler.placement import PlacementError

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu0_matmul"
    module = ir.parse(tile_program(design, mapping))
    function = ir.entry_function(module)
    block = function.body.block
    first, ret = block.ops
    second = tile_op(design, mapping, block.args)
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))

    option, = reuse_options(function, [design], "current")
    assert option["id"] != reuse_options(function, [design], "other")[0]["id"]
    with raises(PlacementError, contains="unknown"):
        select_reuse(module, [option], ["0" * 64])
    select_reuse(module, [option], [option["id"]])
    assert verify(module, [design])["dispatches"] == {"atlas": 2}

    second.operands = (block.args[0], block.args[0])
    with raises(InterfaceError, contains="legal residency edge"):
        verify(module, [design])


def test_reference_resolves_bound_source_and_interface_tiles():
    import numpy as np

    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    text = tile_program(design, "mxu0_matmul")
    inputs = [np.zeros((32, 32), dtype=reference.storage_dtype("f8E4M3FN")) for _ in range(2)]
    inputs[0][0, 0], inputs[1][0, 0] = 1, -2
    expected = np.zeros((32, 32), dtype=reference.storage_dtype("bf16"))
    expected[0, 0] = -2
    for source in (text.replace(TILE, SOURCE), text):
        actual, = reference.evaluate(reference.parse(source), inputs, evaluate_bound=evaluator([design]))
        assert exact_words(actual, expected)
        mutated = expected.copy()
        mutated.view(np.uint16)[0, 1] = 0x8000  # Negative zero is a different BF16 word.
        assert not exact_words(actual, mutated)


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
    with raises(FrontendRefusal, contains="C06 (received)"):
        prepare_program(program, "as_authored")
    with raises(InterfaceError, contains="unavailable"):
        prepare_program(program, "as_authored", verify_tiles=partial(verify_tiles, mappings=[]))
    op.parent_block().insert_op_before(EmptyOp([], op.results[0].type), op)
    with raises(FrontendRefusal, contains="C06 (received)"):
        prepare_program(make_program(), "as_authored", verify_tiles=verify_tiles)


def two_outlined_tiles(design, mapping="mxu1_matmul", body=None):
    module = ir.parse(tile_program(design, mapping, outlined=True))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    attributes = {key: value for key, value in outlined.dispatches(module)[0].attributes.items()}
    region = outlined.tile_region(design, body or mapping, [value.type for value in block.args])
    second = outlined.insert(module, block.args, [first.results[0].type], region, attributes)
    block.insert_op_before(second, ret)
    ret.operands = second.results
    return module


def test_each_tile_is_checked_after_an_equal_one_passed():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = two_outlined_tiles(design)
    assert outlined.verify(module, [design])["dispatches"] == {"atlas": 2}
    with raises(InterfaceError, contains="body disagrees"):
        outlined.verify(two_outlined_tiles(design, body="mxu0_matmul"), [design])
    second = outlined.dispatches(module)[1]
    placement = second.function.attributes[outlined.PLACEMENT]
    for pin in ("contract_sha256", "mapping"):
        value = StringAttr("0" * 64 if pin == "contract_sha256" else "mxu0_matmul")
        second.function.attributes[outlined.PLACEMENT] = DictionaryAttr({**placement.data, pin: value})
        with raises(InterfaceError, contains="contract digest"):
            outlined.verify(module, [design])
    second.function.attributes[outlined.PLACEMENT] = placement
    callee, second.call.callee = second.call.callee, outlined.dispatches(module)[0].call.callee
    with raises(InterfaceError, contains="must have a call"):
        outlined.verify(module, [design])
    second.call.callee = callee
    module.body.block.add_op(FuncOp.external("forward", [], []))
    with raises(InterfaceError, contains="invalid standard MLIR"):
        outlined.verify(module, [design])


def test_tile_pins_follow_a_design_changed_between_passes():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = two_outlined_tiles(design)
    outlined.verify(module, [design])
    design.software["programming"]["issue_order"] = "changed"
    with raises(InterfaceError, contains="design table does not match"):
        outlined.verify(module, [design])
    module.attributes[outlined.UNITS] = DictionaryAttr({design.name: StringAttr(design.sha256)})
    with raises(InterfaceError, contains="differs from the module's unit pin"):
        outlined.verify(module, [design])
    # With every design digest renewed, the tile check itself runs, and it must expect the new pins.
    calls = outlined.dispatches(module)
    for dispatch in calls:
        placement = dispatch.function.attributes[outlined.PLACEMENT]
        dispatch.function.attributes[outlined.PLACEMENT] = DictionaryAttr(
            {**placement.data, "design_sha256": StringAttr(design.sha256)})
    assert outlined.verify(module, [design])["dispatches"] == {design.name: len(calls)}


def test_names_reserved_once_match_names_found_by_scanning():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu1_matmul"

    def placed(names):
        module = ir.parse(tile_program(design, mapping, outlined=True))
        block = ir.entry_function(module).body.block
        pins = {key: outlined.dispatches(module)[0].attributes[key] for key in PINS}
        shared = outlined.function_names(module) if names else None
        for _ in range(3):
            block.insert_op_before(outlined.insert_tile(module, design, mapping, block.args, block.first_op.results[0].type,
                                                        pins, names=shared), block.last_op)
        assert shared is None or shared == outlined.function_names(module)
        return ir.print_generic(module)

    assert placed(True) == placed(False)


def shared_tiles(design, mapping="mxu1_matmul", control=False):
    """Two source tiles in one entry, placed the way the pipeline does."""
    source = ir.parse(tile_program(design, mapping, seeded=True).replace(TILE, SOURCE))
    block = ir.entry_function(source).body.block
    tile, ret = block.ops
    again = tile.clone()
    block.insert_op_before(again, ret)
    again.operands[2] = tile.results[0]
    ret.operands = again.results
    if control:
        flag = ConstantOp.from_int_and_width(1, i1)
        block.insert_ops_before([flag, IfOp(flag, [], [YieldOp()])], ret)
    recipe = reference_recipe(design, mapping)
    tiles = outlined.materialize_tiles(source, [design], recipe, shared_tiles=True)
    outlined.stamp(source, {design.name: design.sha256}, tiles)
    source.attributes.pop("merlin_iface.units", None)
    source.attributes.pop("merlin_iface.program", None)
    return source


def definitions(module):
    return [op for op in module.ops if isinstance(op, FuncOp) and outlined.PLACEMENT in op.attributes]


def test_equal_tiles_share_a_definition_and_keep_every_call():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = shared_tiles(design)
    assert len(definitions(module)) == 1 and len(outlined.dispatches(module)) == 2
    assert outlined.verify(module, [design]) == {"dispatches": {"atlas": 2}, "contractions": {"atlas": 2}, "host_ops": 0}
    text = ir.print_generic(module)
    placed = PlacedProgram(text, design)
    assert len(placed.schedule.dispatch_symbols) == 2 and [row["index"] for row in placed.contracts()] == [0, 1]
    for selection in ({(0,): "first", (1,): "second"}, {(0, 1): "both"}):
        graph, slices, hosts = placed.image_graph(selection)
        assert not hosts and set(slices) == set(selection.values())
        for symbol, sliced in slices.items():
            members = next(len(key) for key, value in selection.items() if value == symbol)
            sliced = ir.parse(sliced)
            assert outlined.verify(sliced, [design])["dispatches"] == {"atlas": members}
            assert len(definitions(sliced)) == 1
    placed.bind(0, "first")
    assert len(definitions(placed.module)) == 1
    placed.bind(1, "second")
    assert not definitions(placed.module) and placed.host_graph()
    assert len(definitions(shared_tiles(design, control=True))) == 2


def test_shared_tiles_refuse_bad_calls_and_definitions():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    text = ir.print_generic(shared_tiles(design))

    def refuse(change, message):
        module = ir.parse(text)
        change(module, *(row.call for row in outlined.dispatches(module)), *definitions(module))
        with raises(InterfaceError, contains=message):
            outlined.verify(module, [design])

    def placement(key, value):
        def change(module, first, second, function):
            function.attributes[outlined.PLACEMENT] = DictionaryAttr(
                {**function.attributes[outlined.PLACEMENT].data, key: value})
        return change

    def unseeded(module, first, second, function):
        second.operands = second.operands[:2]

    def body(module, first, second, function):
        other = outlined.tile_region(design, "mxu0_matmul", function.function_type.inputs.data)
        function.detach_region(function.body)
        function.add_region(other)

    def nested(module, first, second, function):
        block = ir.entry_function(module).body.block
        flag = ConstantOp.from_int_and_width(1, i1)
        block.insert_ops_before([flag, IfOp(flag, [], [second.clone(), YieldOp()])], block.last_op)

    refuse(unseeded, "call signature disagrees")
    refuse(body, "body disagrees")
    refuse(nested, "one direct entry-block call site")
    refuse(placement("contract_sha256", StringAttr("0" * 64)), "contract digest")
    refuse(placement("sites", ArrayAttr([StringAttr("site")])), "one direct entry-block call site")
    refuse(placement("resident_results", DenseArrayBase.from_list(i64, [0])), "one direct entry-block call site")
    refuse(placement("kind", StringAttr("elementwise")), "one direct entry-block call site")
    refuse(placement("retain", StringAttr("weight")), "no extra schedule metadata")
    refuse(placement("schedule", StringAttr("direct_convolution")), "no extra schedule metadata")
    refuse(lambda _module, first, *_: first.attributes.update(extra=first.callee), "one direct entry-block call site")


def test_lowering_refuses_a_call_moved_to_another_live_tile(monkeypatch):
    from merlin.compiler.interface.tiles import tile_op

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, "mxu0_matmul"))
    block = ir.entry_function(module).body.block
    tile, end = block.ops
    block.insert_ops_before([tile.clone(), tile_op(design, "mxu1_matmul", block.args)], end)
    recipe = {"schema": RECIPE_SET, "contracts": [reference_recipe(design, name) for name in ("mxu0_matmul", "mxu1_matmul")]}
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    plan = {"schema": "merlin.plan", "placement": {"shared_tiles": True}}
    assert lower_prepared(prepared, [design], plan, tile_recipe=recipe).placement["dispatches"] == 3
    # Without the request each tile keeps its own definition.
    alone = ir.parse(lower_prepared(prepared, [design], tile_recipe=recipe).text)
    assert len({row.function for row in outlined.dispatches(alone)}) == 3
    place = outlined.materialize_tiles

    def moved(module, *args, **kwargs):
        tiles = place(module, *args, **kwargs)
        first, second, third = (row.call for row in outlined.dispatches(module))
        assert first.callee == second.callee != third.callee
        first.callee = third.callee
        return tiles

    monkeypatch.setattr(outlined, "materialize_tiles", moved)
    with raises(InterfaceError, contains="differ from the source tiles"):
        lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    with raises(InterfaceError, contains="differ from the source tiles"):
        outlined.verify(ir.parse(tile_program(design, "mxu0_matmul", outlined=True)), [design], tiles=[])


@pytest.mark.parametrize("key", ["retain", "schedule", "other"])
def test_a_tile_with_one_call_refuses_an_extra_key(key):
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    row, = outlined.dispatches(module)
    row.function.attributes[outlined.PLACEMENT] = DictionaryAttr({**row.attributes, key: StringAttr("weight")})
    with raises(InterfaceError, contains="no extra schedule metadata"):
        outlined.verify(module, [design])


def test_connect_checks_every_descriptor_before_it_changes_a_shared_program():
    from merlin.runtime.device_calls import connect

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    text = ir.print_generic(shared_tiles(design))
    contracts = PlacedProgram(text, design).contracts()
    for wrong in (contracts[::-1], contracts[:1]):
        module = ir.parse(text)
        with raises(ValueError, contains="lexical order"):
            connect(module, wrong, {row["index"]: f"device_{row['index']}" for row in wrong})
        assert ir.print_generic(module) == text
    module = ir.parse(text)
    connect(module, contracts, {0: "device_0", 1: "device_1"})
    assert not definitions(module)
