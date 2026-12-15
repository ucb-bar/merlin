from pathlib import Path

import pytest
from xdsl.dialects.builtin import StringAttr

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.tiles import SOURCE, TILE, materialize_tiles, reference_recipe, tile_program
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import PlacementError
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
    assert tile_program(design, "mxu0_matmul", seeded=True)
    stages = design.software["mappings"]["mxu0_matmul"]["stages"]
    stages[:] = [stage for stage in stages if stage["role"] != "load_seed"]
    with pytest.raises(InterfaceError, match="instruction bindings"):
        tile_program(design, "mxu0_matmul", seeded=True)


@pytest.mark.parametrize(("target", "mapping"), [
    ("gemmini", "matmul"), ("atlas", "mxu1_matmul"), ("mx_gemmini", "projection"),
])
def test_bound_tile_is_a_placement_site_with_only_its_verified_route(target, mapping):
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs" / target / "spec")
    text = tile_program(design, mapping).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    recipe = reference_recipe(design, mapping)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    site, = lowered.placement["sites"]
    assert (site["kind"], site["placed"], site["why"]) == ("bound_tile", design.name, "bound numerical recipe")
    assert [row["unit"] for row in site["alternatives"]] == [design.name]
    assert lowered.placement["sites_by_placement"] == {design.name: 1}
    assert lowered.placement["dispatches"] == 1
    search = lowered.dispatch_search
    alternative, = search["alternatives"]
    assert alternative["signature"]["contract_sha256"] == recipe["contract_sha256"]
    assert search["selected"] == search["baseline"] == [alternative["id"]]
    plan["placement"]["automatic"]["selections"] = {search["program_key"]: search["selected"]}
    assert lower_prepared(prepared, [design], plan, tile_recipe=recipe).text == lowered.text
    assert search["trial_queue"] == []
    plan["placement"]["sites"] = {site["site"]: "host"}
    with pytest.raises(PlacementError, match="only has its verified route"):
        lower_prepared(prepared, [design], plan, tile_recipe=recipe)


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
    source = ir.print_generic(module).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    lowered = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}},
                            tile_recipe=reference_recipe(design, "mxu1_matmul"))
    search = lowered.dispatch_search
    producer, consumer = search["selected"]
    assert search["selected_edges"] == [
        {"operation": 1, "operand": 2, "value": "op:0:0", "producer": producer, "consumer": consumer},
    ]
    # Observing the intermediate output prevents folding its readout away.
    block.erase_op(block.last_op)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight"]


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
    with pytest.raises(PlacementError, match="unknown"):
        select_reuse(module, [option], ["0" * 64])
    select_reuse(module, [option], [option["id"]])
    assert verify(module, [design])["dispatches"] == {"atlas": 2}

    second.operands = (block.args[0], block.args[0])
    with pytest.raises(InterfaceError, match="legal residency edge"):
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
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(program, "as_authored")
    with pytest.raises(InterfaceError, match="unavailable"):
        prepare_program(program, "as_authored", verify_tiles=partial(verify_tiles, mappings=[]))
    op.parent_block().insert_op_before(EmptyOp([], op.results[0].type), op)
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(make_program(), "as_authored", verify_tiles=verify_tiles)


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_chain_preserves_reuse_and_pinned_edges(mapping):
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import tile_op
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words
    import numpy as np

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, mapping))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    second = tile_op(design, mapping, [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))

    def lower(**options):
        plan = {"schema": "merlin.plan", "placement": {"automatic": options}}
        return lower_prepared(prepared, [design], plan, tile_recipe=reference_recipe(design, mapping))

    before = lower().dispatch_search
    candidates = before["tile_reuse_candidates"]
    assert [r["kind"] for r in candidates] == ["retain_weight", "retain_rounded_partial"]
    key = before["program_key"]
    reuse = {key: [r["id"] for r in candidates]}
    after = lower(fusion={"prefer": ["chain"]}, tile_reuse=reuse)
    search = after.dispatch_search
    assert after.text.count('"merlin_iface.dispatch"') == after.placement["dispatches"] == 1
    assert after.text.count('"merlin_iface.tile"') == 2 and 'schedule = "chain"' in after.text
    selected, = (row for row in search["alternatives"] if row["id"] in search["selected"])
    assert selected["members"] == before["selected"]
    broken = ir.parse(after.text)
    tile = next(op for op in broken.walk() if ir.op_name(op) == TILE)
    tile.attributes["design_sha256"] = StringAttr("0" * 64)
    with pytest.raises(InterfaceError):
        verify(broken)
    assert search["selected_edges"] == before["selected_edges"]
    assert search["selected_tile_reuse"] == search["tile_reuse_candidates"] == candidates
    assert lower(selections={key: search["selected"]}, tile_reuse=reuse).text == after.text
    data = [np.full((32, 32), 0x38, dtype=np.uint8).view(reference.storage_dtype("f8E4M3FN"))] * 2

    def run(text):
        return reference.evaluate(reference.parse(text), data, evaluate_bound=evaluator([design]))[0]
    assert exact_words(run(after.text), run(lower().text))


@pytest.fixture
def packed_product():
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region
    from merlin.compiler.interface.tiles import tile_op

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    bf = builtin.TensorType(builtin.bf16, (32, 32))
    types = [bf, builtin.TensorType(builtin.i8, (32, 32)), builtin.TensorType(builtin.i32, (32, 1)),
             builtin.TensorType(builtin.bf16, (32,))]
    block = Block(arg_types=types)
    q = tile_op(design, "vpu_quantize_static", block.args[:1], exponent=-1)
    linear = tile_op(design, "mxu1_scaled_bias", [*q.results, *block.args[1:]])
    relu = tile_op(design, "vpu_relu", linear.results)
    block.add_ops([q, linear, relu, func.ReturnOp(relu.results[0])])
    module = builtin.ModuleOp([func.FuncOp("forward", (types, [bf]), Region(block))])
    recipes = [reference_recipe(design, op.attributes["mapping"].data) for op in (q, linear, relu)]
    text = ir.print_generic(module).replace(TILE, SOURCE)
    return design, text, recipes


def test_two_result_quantizer_in_a_bound_chain(packed_product):
    import numpy as np
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design, text, recipes = packed_product
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["chain"]}}}}
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    with pytest.raises(InterfaceError, match="recipe"):
        lower_prepared(prepared, [design], plan, tile_recipe=recipes[1:])
    from types import SimpleNamespace
    from merlin.oot.repository.forms import supports_region
    manifest = SimpleNamespace(accepts=("dispatch_tile",), dispatch_schedules=("chain",),
                               tile_mappings=("mxu1_scaled_bias", "vpu_relu"))

    def compile():
        return lower_prepared(prepared, [design], plan, tile_recipe=recipes,
                              supports_region=lambda region: supports_region(manifest, region))

    assert '"merlin_iface.dispatch"' not in compile().text
    manifest.tile_mappings += ("vpu_quantize_static",)
    manifest.dispatch_schedules = ()
    assert '"merlin_iface.dispatch"' not in compile().text
    manifest.dispatch_schedules = ("chain",)
    result = compile()
    assert result.text.count('"merlin_iface.dispatch"') == 1
    assert [edge["value"] for edge in result.dispatch_search["selected_edges"]] == ["op:0:0", "op:0:1", "op:1:0"]
    dtype = reference.storage_dtype("bf16")
    data = [np.ones((32, 32), dtype), np.full((32, 32), 0x38, np.int8),
            np.zeros((32, 1), np.int32), np.full(32, -1, dtype)]
    for program in (text, result.text):
        out, = reference.evaluate(reference.parse(program), data, evaluate_bound=evaluator([design]))
        assert exact_words(out, np.full((32, 32), 31, dtype))


def test_bound_pack_and_sign_clamp_special_words():
    import numpy as np
    from merlin.contracts.numerics.tile_functions import evaluate
    from merlin.verification import reference

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    words = np.array([1, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x3f80], np.uint16)
    x = words.view(reference.storage_dtype("bf16"))
    codes, exponent = evaluate(design, "vpu_quantize_static", [x], -127)
    assert codes.view(np.uint8).tolist() == [0, 0, 126, 254, 0, 0, 126]
    assert exponent.dtype == np.int32 and exponent.item() == -127
    out, = evaluate(design, "vpu_relu", [x], None)
    assert out.view(np.uint16).tolist() == [1, 0, 0x7f80, 0, 0x7fc1, 0, 0x3f80]


def test_escaping_exponent_disallows_chain(packed_product):
    from xdsl.dialects import func
    from merlin.compiler.placement import place

    design, text, recipes = packed_product
    function = ir.entry_function(ir.parse(text))
    block = function.body.block
    pack, _, relu, ret = block.ops
    block.erase_op(ret)
    block.add_op(func.ReturnOp(relu.results[0], pack.results[1]))
    function.update_function_type()
    placement = place(ir.print_generic(function.parent_op()), [design],
                      {"automatic": {"fusion": {"prefer": ["chain"]}}}, tile_recipe=recipes)
    assert not placement.regions
    assert len(placement.search["alternatives"]) == 3


@pytest.mark.parametrize("chain", [False, True])
def test_dispatch_trials_verify_bound_tiles(packed_product, chain, monkeypatch, tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from merlin.compiler.normalize import normalize
    from merlin.compiler.pipeline import _dispatch_benchmark
    from merlin.compiler.placement import place
    from merlin.verification import reference
    from merlin.verification.tile import evaluator

    design, text, recipes = packed_product
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    normalized = normalize(prepared)
    bf = reference.storage_dtype("bf16")
    args = [np.ones((32, 32), bf), np.full((32, 32), 0x38, np.int8), np.zeros((32, 1), np.int32), np.full(32, -1, bf)]
    golden = SimpleNamespace(arguments=args, goldens=[np.full((32, 32), 31, bf)])
    monkeypatch.setattr("merlin.verification.numerical.load_program", lambda *a, **kw: golden)
    monkeypatch.setattr("merlin.compiler.normalize.check._arguments", lambda *a: args)
    runner = SimpleNamespace(budget=2, repeats=1, measure=lambda *args: args[3])
    measure, _, _ = _dispatch_benchmark(runner, SimpleNamespace(path=tmp_path), prepared, normalized,
                                        normalized.text, {}, None, designs=[design], tile_recipe=recipes,
                                        evaluate_bound=evaluator([design]))
    plan = {"automatic": {"fusion": {"prefer": ["chain"] if chain else []}}}
    candidate = place(normalized.text, [design], plan, tile_recipe=recipes)
    trial = measure(candidate)
    assert trial.count('"merlin_iface.dispatch"') == int(chain)
    assert trial.count('"merlin_iface.tile"') == 3


@pytest.mark.parametrize("columns", [32, 64])
def test_chain_can_exit_at_a_scaled_product(packed_product, columns):
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region
    from merlin.compiler.interface.tiles import tile_op
    from merlin.compiler.placement import place

    design, _, _ = packed_product
    bf = builtin.TensorType(builtin.bf16, (32, 32))
    types = [bf, builtin.TensorType(builtin.i8, (columns, 32)), builtin.TensorType(builtin.i32, (columns, 1)),
             builtin.TensorType(builtin.bf16, (columns,))]
    block = Block(arg_types=types)
    mapping = "mxu1_scaled_bias" if columns == 32 else "mxu1_scaled_bias_wide"
    pack = tile_op(design, "vpu_quantize_static", block.args[:1], exponent=-1, source=True)
    product = tile_op(design, mapping, [*pack.results, *block.args[1:]], source=True)
    block.add_ops([pack, product, func.ReturnOp(product.results[0])])
    module = builtin.ModuleOp([func.FuncOp("forward", (types, [product.results[0].type]), Region(block))])
    recipes = [reference_recipe(design, key) for key in ("vpu_quantize_static", mapping)]
    placement = place(ir.print_generic(module), [design], {"automatic": {"fusion": {"prefer": ["chain"]}}},
                      tile_recipe=recipes)
    assert len(placement.regions) == 1
    assert placement.regions[0][1]["parameters"]["chain"] == ["vpu_quantize_static", mapping]


@pytest.mark.parametrize("disconnected", [True, False])
def test_reject_edited_chain_body(packed_product, disconnected):
    from merlin.compiler.interface.tiles import tile_op

    design, text, recipes = packed_product
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["chain"]}}}}
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    module = ir.parse(lower_prepared(prepared, [design], plan, tile_recipe=recipes).text)
    dispatch, _ = ir.entry_function(module).body.block.ops
    body = dispatch.regions[0].block
    _, linear, relu, end = body.ops
    if disconnected:
        relu.operands = [body.args[0]]
        error = "disconnected tile chain"
    else:
        extra = tile_op(design, "vpu_relu", relu.results)
        body.insert_op_before(extra, end)
        end.operands = list(extra.results)
        sites = dispatch.attributes["sites"]
        dispatch.attributes["sites"] = type(sites)([*sites, StringAttr("extra")])
        error = "undeclared or disconnected tile chain"
    module.verify()
    with pytest.raises(InterfaceError, match=error):
        verify(module, [design])


@pytest.mark.parametrize("outputs", [1, 2])
def test_chain_yields_every_final_tile_result(packed_product, outputs):
    import numpy as np
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import tile_op
    from merlin.verification import reference
    from merlin.verification.tile import evaluator

    design, text, recipes = packed_product
    module = ir.parse(text)
    function = ir.entry_function(module)
    block = function.body.block
    _, _, relu, ret = block.ops
    pack = tile_op(design, "vpu_quantize_static", relu.results, source=True, exponent=-3)
    block.erase_op(ret)
    block.add_ops([pack, func.ReturnOp(*pack.results[:outputs])])
    function.update_function_type()
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["chain"]}}}}
    result = lower_prepared(prepared, [design], plan, tile_recipe=recipes)
    module = ir.parse(result.text)
    if outputs == 1:
        dispatch, separate, ret = ir.entry_function(module).body.block.ops
        assert ir.op_name(separate) == TILE and len(separate.results) == 2
        return
    dispatch, ret = ir.entry_function(module).body.block.ops
    assert len(dispatch.results) == 2 and tuple(ret.operands) == tuple(dispatch.results)
    bf = reference.storage_dtype("bf16")
    args = [np.ones((32, 32), bf), np.full((32, 32), 0x38, np.int8),
            np.zeros((32, 1), np.int32), np.full(32, -1, bf)]
    codes, exponent = reference.evaluate(reference.parse(result.text), args, evaluate_bound=evaluator([design]))
    assert np.all(codes == 0x78) and exponent.item() == -3
    end = dispatch.regions[0].block.last_op
    end.operands = [end.operands[0], dispatch.regions[0].block.first_op.results[1]]
    with pytest.raises(InterfaceError, match="final tile"):
        verify(module, [design])
