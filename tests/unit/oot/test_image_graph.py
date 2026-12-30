from dataclasses import replace
import json
from pathlib import Path

import pytest
from xdsl.dialects import arith, builtin, func, scf
from xdsl.ir import Block

from tests.assertions import raises

from merlin.common.digest import sha256_bytes
from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface.elementwise import witness
from merlin.compiler.interface.tiles import PINS, SOURCE, TILE, reference_recipe, tile_op, tile_program
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.machine import isa_digest
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_image_graph
from merlin.runtime.device_image import link_image_calls, link_runtime_calls


ATLAS = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
SELECTION = {(0, 1): "pair", (2,): "single"}


def placed_program(module=None, *, live_exit=False):
    """Extend one dispatch with relu, a host doubling, and relu: a group, a host span, and a singleton."""
    design = load_design(ATLAS)
    unary = ir.parse(witness(design, "relu", "relu", 32))
    relu = next(op for op in unary.ops if outlined.PLACEMENT in op.attributes)
    module = module or unary
    entry = ir.entry_function(module)
    block = entry.body.block
    ret = block.last_op

    def place(name, operand):
        function = relu.clone()
        function.properties["sym_name"] = builtin.StringAttr(name)
        module.body.block.add_op(function)
        call = func.CallOp(name, [operand], [operand.type])
        block.insert_op_before(call, ret)
        return call.results[0]

    first = block.first_op.results[0]
    second = place("second", first)
    host = arith.AddfOp(second, second)
    block.insert_op_before(host, ret)
    ret.operands = [place("third", host.result), *([first] if live_exit else [])]
    entry.update_function_type()
    return design, ir.print_generic(module)


@pytest.fixture
def program():
    return placed_program()


def test_group_slice_admits_a_bound_tile_member_with_a_repeated_input():
    design = load_design(ATLAS)
    text = tile_program(design, "mxu1_matmul").replace(TILE, SOURCE)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    tile = ir.parse(lower_prepared(FrontendProgram.from_prepared_ir("forward", text), [design], plan,
                                   tile_recipe=reference_recipe(design, "mxu1_matmul")).text)
    block = ir.entry_function(tile).body.block
    block.first_op.operands = [block.args[0], block.args[0]]
    _, source = placed_program(tile)
    placed = PlacedProgram(source, design)
    graph, slices, _ = placed.image_graph(SELECTION)
    pair = ir.parse(slices["pair"])
    outlined.verify(pair, [design])
    assert [row.is_tile for row in outlined.dispatches(pair)] == [True, False]
    assert len(ir.entry_function(pair).body.block.args) == 1
    group = ir.entry_function(ir.parse(graph)).body.block.first_op
    assert group.callee.root_reference.data == "pair" and list(group.operands) == [group.parent.args[0]]
    placed.bind_group((0, 1), "pair")
    block = ir.entry_function(placed.module).body.block
    bound = next(op for op in block.ops if isinstance(op, func.CallOp))
    assert bound.callee == group.callee
    assert [arg.owner.operands[0] for arg in bound.operands[:2]] == [block.args[0]] * 2
    with raises(ValueError, contains="already materialized"):
        placed.bind_group((0, 1), "pair")


@pytest.mark.parametrize(("target", "mapping"), [("gemmini", "matmul"), ("mx_gemmini", "projection")])
def test_equal_tiles_of_another_design_share_a_definition_and_an_image_slice(target, mapping):
    design = load_design(ATLAS.parents[1] / target / "spec")
    source = ir.parse(tile_program(design, mapping).replace(TILE, SOURCE))
    entry = ir.entry_function(source)
    first, ret = entry.body.block.ops
    second = first.clone()
    result = first.results[0].type
    add = arith.AddfOp if isinstance(result.element_type, builtin.AnyFloat) else arith.AddiOp
    total = add(first.results[0], second.results[0])
    entry.body.block.insert_ops_before([second, total], ret)
    ret.operands = total.results
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(source))
    recipe = reference_recipe(design, mapping)
    alone = PlacedProgram(lower_prepared(prepared, [design], tile_recipe=recipe).text, design)
    assert len({row.function for row in alone.dispatches}) == 2  # each tile keeps its definition unless a plan asks
    text = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"shared_tiles": True}}, tile_recipe=recipe).text
    placed = PlacedProgram(text, design)
    assert len(placed.dispatches) == 2 and len({row.function for row in placed.dispatches}) == 1
    assert list(placed.adjacent_images()) == [(0, 1)]
    assert list(placed.adjacent_images(split_before=[1])) == [(0,), (1,)]

    graph, slices, hosts = placed.image_graph({(0,): "first", (1,): "second"})
    calls = [op for op in ir.entry_function(ir.parse(graph)).body.block.ops if isinstance(op, func.CallOp)]
    assert [op.callee.root_reference.data for op in calls] == ["first", "second", "__merlin_host_0"]
    assert slices["first"] == slices["second"] and len(hosts) == 1
    _, together, _ = placed.image_graph({(0, 1): "pair"})
    for text, count in ((slices["first"], 1), (together["pair"], 2)):
        image = ir.parse(text)
        assert outlined.verify(image, [design])["dispatches"] == {design.name: count}
        assert len({row.function for row in outlined.dispatches(image)}) == 1


def test_native_and_typed_images_use_the_same_cuts_and_ports(program):
    design, source = program
    placed = PlacedProgram(source, design)
    selection = placed.adjacent_images()
    assert list(selection) == [(0, 1), (2,)]
    graph, slices, hosts = placed.image_graph(selection)
    module, native = placed.native_images(selection)
    assert slices == native
    assert len(hosts) == 1 and not module.attributes
    assert any(op.name == "arith.addf" for op in module.walk())
    calls = [op for op in ir.entry_function(module).body.block.ops if isinstance(op, func.CallOp)]
    assert [op.callee.root_reference.data for op in calls] == list(selection.values())
    for call, text in zip(calls, slices.values(), strict=True):
        function = ir.entry_function(ir.parse(text)).function_type
        assert [arg.type.get_shape() for arg in call.operands] == [
            typ.get_shape() for typ in (*function.inputs, *function.outputs)
        ]
    with raises(ValueError, contains="adjacent calls"):
        placed.native_images({(0, 1, 2): "too_far"})


def test_a_later_host_span_reads_an_earlier_host_span_across_an_image():
    design, source = placed_program()
    module = ir.parse(source)
    block = ir.entry_function(module).body.block
    first, ret = block.first_op, block.last_op
    early = arith.AddfOp(block.args[0], block.args[0])
    block.insert_op_before(early, first)
    first.operands = [early.result]
    late = arith.AddfOp(ret.operands[0], early.result)
    block.insert_op_before(late, ret)
    ret.operands = [late.result]
    graph, _, hosts = PlacedProgram(ir.print_generic(module), design).image_graph(SELECTION)
    calls = [op for op in ir.entry_function(ir.parse(graph)).body.block.ops if isinstance(op, func.CallOp)]
    assert [op.callee.root_reference.data for op in calls] == [
        "__merlin_host_0", "pair", "__merlin_host_1", "single", "__merlin_host_2"]
    assert list(calls[-1].operands) == [calls[-2].results[0], calls[0].results[0]]
    assert len(hosts) == 3


def test_a_result_returned_at_an_image_cut_loses_residency_eligibility():
    design = load_design(ATLAS)
    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    row, = outlined.dispatches(module)
    attributes = dict(row.attributes)
    seeded = outlined.insert_tile(module, design, "mxu1_matmul", [*block.args, first.results[0]],
                                  first.results[0].type, {key: attributes[key] for key in PINS})
    block.insert_op_before(seeded, ret)
    ret.operands = seeded.results
    attributes["resident_results"] = builtin.DenseArrayBase.from_list(builtin.i64, [0])
    row.function.attributes[outlined.PLACEMENT] = builtin.DictionaryAttr(attributes)
    placed = PlacedProgram(ir.print_generic(module), design)

    def eligible(text):
        return [list(row.attributes["resident_results"].get_values()) for row in outlined.dispatches(ir.parse(text))]

    _, together, _ = placed.image_graph({(0, 1): "together"})
    _, split, _ = placed.image_graph({(0,): "prefix", (1,): "continuation"})
    for text in (together["together"], split["prefix"], split["continuation"]):
        outlined.verify(ir.parse(text), [design])
    assert eligible(together["together"]) == [[0], []] and eligible(split["prefix"]) == [[]]


def compile_slice(root, symbol, text, design, tag):
    """Write the receipt an OOT compiler publishes for one slice."""
    directory = root / symbol
    directory.mkdir()
    (directory / "slice.mlir").write_text(text)
    code, abi = tag, b'{"entry": "forward"}'
    (directory / "program.bin").write_bytes(code)
    (directory / "abi.json").write_bytes(abi)
    (directory / "compile.json").write_text(json.dumps({
        "schema": "merlin.oot.compile", "input_sha256": sha256_bytes(text.encode()),
        "design_sha256": design.sha256, "mapping": "relu",
        "device_image": {"path": "program.bin", "abi": "abi.json", "sha256": sha256_bytes(code),
                         "abi_sha256": sha256_bytes(abi), "isa_sha256": isa_digest(design)},
    }))
    return directory / "slice.mlir", directory / "compile.json"


def test_image_graph_slices_groups_and_singletons_and_outlines_host_spans(program):
    design, source = program
    placed = PlacedProgram(source, design)
    graph, slices, hosts = placed.image_graph(SELECTION)
    calls = [op.callee.root_reference.data for op in ir.entry_function(ir.parse(graph)).body.block.ops
             if isinstance(op, func.CallOp)]
    assert calls == ["pair", "__merlin_host_0", "single"] and list(hosts) == ["__merlin_host_0"]
    for symbol, members in (("pair", 2), ("single", 1)):
        module = ir.parse(slices[symbol])
        outlined.verify(module, [design])
        assert len(outlined.dispatches(module)) == members
        assert str(ir.entry_function(module).function_type) == "(tensor<32x32xbf16>) -> tensor<32x32xbf16>"
    host = ir.entry_function(ir.parse(hosts["__merlin_host_0"]))
    assert [op.name for op in host.body.block.ops] == ["arith.addf", "func.return"]
    assert placed.image_graph(SELECTION) == (graph, slices, hosts)

    for selection, message in (
        ({(0, 1): "pair"}, "covering each dispatch once"),
        ({(0, 1): "pair", (1, 2): "single"}, "covering each dispatch once"),
        ({(0,): "same", (1,): "same", (2,): "other"}, "covering each dispatch once"),
        ({(0, 1, 2): "all"}, "adjacent calls of one unit"),
        ({(1, 0): "pair", (2,): "single"}, "covering each dispatch once"),
        ({(0, 1): "pair", (2,): "forward"}, "must be fresh"),
    ):
        with raises(ValueError, contains=message):
            placed.image_graph(selection)


@pytest.mark.parametrize("reads", [True, False])
def test_image_refuses_a_host_operation_between_its_calls(program, reads):
    """The host doubling reads the second result, so an image over it would run after its own reader."""
    design, source = program
    module = ir.parse(source)
    block = ir.entry_function(module).body.block
    second, host = list(block.ops)[1:3]
    if not reads:
        host.operands = [block.args[0]] * 2
        block.last_op.operands = [*block.last_op.operands, second.results[0]]
        ir.entry_function(module).update_function_type()
    placed = PlacedProgram(ir.print_generic(module), design)
    before = ir.print_generic(placed.module)
    with raises(ValueError, contains="adjacent calls of one unit"):
        placed.image_graph({(0,): "first", (1, 2): "over_host"})
    assert ir.print_generic(placed.module) == before


def test_image_refuses_calls_of_two_units(program):
    design, source = program
    module = ir.parse(source)
    views = ("software", "numerics", "isa", "application", "configuration")
    other = replace(design, **{view: {**getattr(design, view), "target": "other"} for view in views
                               if "target" in (getattr(design, view) or {})})
    function = outlined.dispatches(module)[1].function
    function.attributes[outlined.PLACEMENT] = builtin.DictionaryAttr(
        {**function.attributes[outlined.PLACEMENT].data, "unit": builtin.StringAttr("other")})
    outlined.stamp(module, {unit.name: unit.sha256 for unit in (design, other)})
    placed = PlacedProgram(ir.print_generic(module), [design, other])
    with raises(ValueError, contains="adjacent calls of one unit"):
        placed.image_graph(SELECTION)
    assert len(placed.image_graph({(0,): "a", (1,): "b", (2,): "c"})[1]) == 3


def test_a_module_in_memory_is_checked_as_its_text_and_copied(program):
    design, source = program
    module = ir.parse(source)
    placed = PlacedProgram(module, design)
    graph = placed.image_graph(SELECTION)
    assert graph == PlacedProgram(source, design).image_graph(SELECTION)

    # What happens to the module after the checks does not reach the program.
    block = ir.entry_function(module).body.block
    first, second, *_ = block.ops
    second.detach()
    block.insert_op_before(second, first)
    module.attributes.clear()
    assert ir.print_generic(placed.module) == source and placed.image_graph(SELECTION) == graph
    with raises(ValueError, contains="pinned design table"):
        PlacedProgram(module, design)
    outlined.stamp(module, {design.name: design.sha256})
    with raises(ValueError, contains="reads undefined slots"):
        PlacedProgram(module, design)


@pytest.mark.parametrize("shared", [True, False])
def test_independent_image_keeps_ssa_identity_and_return_order(program, shared, tmp_path):
    design, source = program
    module = ir.parse(source)
    entry = ir.entry_function(module)
    block = entry.body.block
    first, second, _, _, ret = block.ops
    arg = block.args[0]
    second.operands = [arg if shared else block.insert_arg(arg.type, 1)]
    ret.operands = [ret.operands[0], first.results[0]]
    entry.update_function_type()
    source = ir.print_generic(module)
    placed = PlacedProgram(source, design)
    with raises(ValueError, contains="connected SSA"):
        placed.bind_group((0, 1), "pair")
    with raises(ValueError, contains="adjacent calls of one unit"):
        placed.image_graph({(0, 1, 2): "all"})

    default = load_design(ATLAS)
    del default.software["programming"]["image_capacity"]
    outlined.stamp(module, {default.name: default.sha256})
    assert PlacedProgram(ir.print_generic(module), default).image_graph(SELECTION)[1].keys() == {"pair", "single"}
    graph, slices, _ = placed.image_graph(SELECTION)
    pair = ir.parse(slices["pair"])
    outlined.verify(pair, [design])
    block = ir.entry_function(pair).body.block
    a, b, end = block.ops
    assert len(block.args) == (1 if shared else 2)
    assert a.operands[0] is block.args[0] and b.operands[0] is block.args[-1]
    assert list(end.operands) == [a.results[0], b.results[0]]

    images = {name: compile_slice(tmp_path, name, text, design, b"x") for name, text in slices.items()}
    path = tmp_path / "linked.mlir"
    link_runtime_calls(ir.parse(graph), images, path, design=design)
    verify_image_graph(source, SELECTION, path, design=design, program=placed)
    # The calls and the ports of a changed host region are the same, so only the whole module tells them apart.
    changed = source.replace("arith.addf", "arith.mulf")
    graphs = [program.image_graph(SELECTION) for program in (placed, PlacedProgram(changed, design))]
    assert graphs[0][:2] == graphs[1][:2] and graphs[0][2] != graphs[1][2]
    verify_image_graph(changed, SELECTION, path, design=design)
    with raises(ValueError, contains="does not read back"):
        verify_image_graph(changed, SELECTION, path, design=design, program=placed)
    linked = ir.parse(path.read_text())
    pair, host, single, ret = ir.entry_function(linked).body.block.ops
    assert host.operands[0] is pair.results[1] and ret.operands[1] is pair.results[0]
    ret.operands = [single.results[0], pair.results[1]]
    path.write_text(ir.print_generic(linked))
    with raises(ValueError, contains="disagrees with the canonical"):
        verify_image_graph(source, SELECTION, path, design=design)


def test_image_graph_refuses_a_dispatch_inside_an_scf_scope():
    design = load_design(ATLAS)
    module = ir.parse(witness(design, "relu", "relu", 32))
    entry = ir.entry_function(module)
    block = entry.body.block
    call, end = block.ops
    source, = block.args
    flag = block.insert_arg(builtin.i1, 0)
    call.detach()
    taken = Block([call, scf.YieldOp(call.results[0])])
    conditional = scf.IfOp(flag, [source.type], [taken], [Block([scf.YieldOp(source)])])
    block.insert_op_before(conditional, end)
    end.operands = conditional.results
    entry.update_function_type()
    with raises(ValueError, contains="every dispatch in the entry block"):
        PlacedProgram(ir.print_generic(module), design).image_graph({(0,): "image"})


def test_image_graph_refuses_a_program_with_residency_requests():
    design = load_design(ATLAS)
    module = ir.parse(tile_program(design, "mxu1_matmul"))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    block.insert_op_before(tile_op(design, "mxu1_matmul", [*block.args, first.results[0]]), ret)
    ret.operands = [block.last_op.prev_op.results[0]]
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"residency": ["retain_rounded_partial"]}}}
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=reference_recipe(design, "mxu1_matmul"))
    assert lowered.program_schedule.record()["residency_requests"]
    with raises(ValueError, contains="materialized residency"):
        PlacedProgram(lowered.text, design).image_graph({(0,): "first", (1,): "second"})


def test_equal_images_share_a_slice_until_a_constant_or_an_operand_order_differs():
    design = load_design(ATLAS)
    scale, subtract = (outlined.dispatches(ir.parse(witness(design, *row, 32)))[0].function
                       for row in (("scale", "multiply"), ("subtract", "subtract")))

    def slices(factor=0x3f90, swap=False):
        """Two images of a scale and a subtraction. Names, sites, and provenance always differ between them."""
        module = ir.parse(witness(design, "scale", "multiply", 32))
        block = ir.entry_function(module).body.block
        call, ret = block.ops
        block.erase_op(call, safe_erase=False)
        module.body.block.erase_op(module.body.block.last_op)
        value = block.args[0]
        for image in range(2):
            for step in (scale, subtract):
                function = step.clone()
                function.sym_name = name = builtin.StringAttr(f"image_{image}_{'scale' if step is scale else 'subtract'}")
                function.attributes[outlined.PLACEMENT] = builtin.DictionaryAttr(
                    {**function.attributes[outlined.PLACEMENT].data, "sites": builtin.ArrayAttr([name])})
                for op in function.walk():
                    if op.name == "linalg.generic":
                        op.attributes["prov.original_sites"] = builtin.ArrayAttr([name])
                if step is scale and image:
                    literal = next(op for op in function.walk() if op.name == "arith.constant")
                    literal.value = builtin.IntegerAttr(factor, builtin.i16)
                module.body.block.add_op(function)
                operands = [value] if step is scale else [value, call.operands[0]][::-1 if swap and image else 1]
                call = func.CallOp(name.data, operands, [value.type])
                block.insert_op_before(call, ret)
                value = call.results[0]
        ret.operands = [value]
        return PlacedProgram(ir.print_generic(module), design).image_graph({(0, 1): "first", (2, 3): "second"})[1]

    equal = slices()
    assert equal["first"] == equal["second"] and "prov." not in equal["first"]
    outlined.verify(ir.parse(equal["first"]), [design])
    for planted in (slices(factor=0x3fa0), slices(swap=True)):
        assert planted["first"] == equal["first"] != planted["second"]


def test_group_slice_returns_a_live_exit_in_producer_order():
    design, source = placed_program(live_exit=True)
    graph, slices, _ = PlacedProgram(source, design).image_graph(SELECTION)
    pair = ir.entry_function(ir.parse(slices["pair"]))
    first, second, ret = pair.body.block.ops
    assert list(ret.operands) == [first.results[0], second.results[0]]
    entry = ir.entry_function(ir.parse(graph)).body.block
    group, host, single, ret = entry.ops
    assert list(host.operands) == [group.results[1]] and list(ret.operands) == [single.results[0], group.results[0]]


@pytest.fixture
def linked(program, tmp_path):
    design, source = program
    graph, slices, _ = PlacedProgram(source, design).image_graph(SELECTION)
    images = {symbol: compile_slice(tmp_path, symbol, slices[symbol], design, symbol[0].upper().encode())
              for symbol in ("pair", "single")}
    images["edited"] = compile_slice(tmp_path, "edited", slices["single"] + "\n", design, b"S")
    path = tmp_path / "linked.mlir"

    def link(**bindings):
        link_runtime_calls(ir.parse(graph), {name: images[image] for name, image in bindings.items()}, path,
                           design=design)
        return path

    return design, source, link


def edit(path, *replacements):
    text = path.read_text()
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new)
    path.write_text(text)
    return path


def test_assembly_check_accepts_the_canonical_link(linked):
    design, source, link = linked
    path = link(pair="pair", single="single")
    receipt = verify_image_graph(source, SELECTION, path, design=design)
    assert [image["symbol"] for image in receipt["images"]] == ["pair", "single"]
    assert receipt["hosts"] == ["__merlin_host_0"]
    run = link_image_calls(path, design=design, bind=lambda image, _: lambda args, _: [args[0] + image.code],
                           bind_host=lambda *_: lambda args, _: [args[0] + b"h"])
    assert run([b"x"]) == (b"xPhS",)


MUTATIONS = {
    "swapped receipts": (lambda link: link(pair="single", single="pair"),
                         "@pair links an image compiled from a different slice"),
    "swapped calls": (lambda link: edit(link(pair="pair", single="single"), ("call @pair(", "call @swap("),
                                        ("call @single(", "call @pair("), ("call @swap(", "call @single(")),
                      "disagrees with the canonical calls, symbols, or ports"),
    "rewired return": (lambda link: edit(link(pair="pair", single="single"), ("return %3 :", "return %1 :")),
                       "disagrees with the canonical calls, symbols, or ports"),
    "edited slice": (lambda link: link(pair="pair", single="edited"),
                     "@single links an image compiled from a different slice"),
    "host image": (lambda link: link(pair="pair", single="single", __merlin_host_0="single"),
                   "host region but links a device image"),
}


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_assembly_check_rejects_what_the_runtime_linker_accepts(linked, mutation):
    design, source, link = linked
    mutate, message = MUTATIONS[mutation]
    path = mutate(link)
    link_image_calls(path, design=design, bind=lambda *_: lambda *_: [b""], bind_host=lambda *_: lambda *_: [b""])
    with raises(ValueError, contains=message):
        verify_image_graph(source, SELECTION, path, design=design)


def test_program_panel_checks_intermediate_images_and_the_connected_golden(program, tmp_path):
    import ml_dtypes
    import numpy as np

    from merlin.oot.grading.image_panel import _program
    from merlin.testgen.qualification.panel import tensor_digest

    design, text = program
    inputs = np.ones((32, 32), dtype=ml_dtypes.bfloat16)
    outputs = inputs + inputs
    values = []

    def simulate(source, folder, recipe, arguments, goldens):
        values.append(arguments[0])
        src, _ = compile_slice(folder, "compiled", source, design, folder.name.encode())
        (folder / "input.mlir").write_bytes(src.read_bytes())
        return {"passed": True, "memory_exact": True, "timing_scope": "device", "cycles": 19}

    row = _program(text, design, tmp_path, {}, [inputs], [outputs], simulate)
    assert row["dispatches"] == 3 and len(row["images"]) == 2 and row["host_regions"] == 1
    assert row["cycles"] == 38 and row["timing_scope"] == "device"
    assert len(values) == 2 and np.array_equal(values[0], inputs) and np.array_equal(values[1], outputs)

    (tmp_path / "split").mkdir()
    split = _program(text, design, tmp_path / "split", {}, [inputs], [outputs], simulate, split_before=[1])
    assert split["dispatches"] == 3 and len(split["images"]) == 3 and split["host_regions"] == 1
    assert split["cycles"] == 57
    for cuts in ([0], [3], [1, 1], [True], [[1]]):
        with pytest.raises(ValueError, match="image cuts"):
            PlacedProgram(text, design).adjacent_images(split_before=cuts)

    def wrong(*args):
        return {"passed": False, "summary": "unexpected value"}

    (tmp_path / "bad").mkdir()
    (tmp_path / "wrong").mkdir()
    with pytest.raises(ValueError, match="unexpected value"):
        _program(text, design, tmp_path / "bad", {}, [inputs], [outputs], wrong)
    with pytest.raises(ValueError, match="quantized PyTorch capture"):
        _program(text, design, tmp_path / "wrong", {}, [inputs], [inputs], simulate)

    # Only the exact pair checked before compilation may cross a rounding boundary.
    rounded = outputs.copy()
    rounded[0, 0] = 2.015625
    rewrite = {"capture": tensor_digest([rounded]), "placed": tensor_digest([outputs])}
    (tmp_path / "rounded").mkdir()
    _program(text, design, tmp_path / "rounded", None, [inputs], [rounded], simulate, rewrite=rewrite)
    for invalid in (dict(rewrite, placed="0" * 64), dict(rewrite, capture="0" * 64)):
        with pytest.raises(ValueError, match="checked rewrite changed"):
            _program(text, design, tmp_path, None, [inputs], [rounded], simulate, rewrite=invalid)
    with pytest.raises(ValueError, match="checked rewrite changed"):
        _program(text, design, tmp_path, {}, [inputs], [rounded], simulate, rewrite=rewrite)
