"""Exact elementwise placement keeps BF16 round boundaries visible to the graph."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, builtin, func, scf, tensor
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import Rewriter

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.placement import outlined, place
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.elementwise import Sum, mapping, pool_witness, recognize, sum_witness, witness
from merlin.compiler.interface.functions import emit_function
from merlin.compiler.interface.unary import emit
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design, scalar
from merlin.contracts.numerics.elementwise import reference_table
from merlin.oot.grading import dispatch_commands, probe
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import dispatch_checks, forms
from merlin.oot.repository.manifest import Manifest
from merlin.verification.reference import evaluate, storage_dtype


MX = Path(__file__).resolve().parents[4] / "examples/designs/mx_gemmini/spec"
ATLAS = MX.parent.parent / "atlas/spec"
GEMMINI = MX.parent.parent / "gemmini/spec"


@pytest.fixture
def spec():
    base = load_design(MX)
    semantics = {"scalar_bf16": {"format": "bf16", "rounding": "nearest_even", "operations": ["add", "multiply"]}}
    implementation = {"vpu_scalar": {
        "semantics": "scalar_bf16", "columns": 8, "max_rows": 64,
        "instruction": {"id": "VPU_EXEC", "payload": "vpu_exec", "register": "rs2", "selector": "op",
                        "immediate": "immediate", "rows": ["rs1", "rows"], "opcodes": {"add": 3, "multiply": 4}},
    }}
    return replace(base, numerics=base.numerics | {"elementwise": semantics},
                   software=base.software | {"elementwise_mappings": implementation})


def placed_chain(spec):
    module = ir.parse(witness(spec, "vpu_scalar", "multiply", 17))
    mix = ir.parse(witness(spec, "vpu_scalar", "add", 17))
    entry = ir.entry_function(module)
    first, return_ = tuple(entry.body.block.ops)
    second = next(op for op in mix.ops if isinstance(op, func.FuncOp) and outlined.PLACEMENT in op.attributes)
    second = second.clone()
    second.properties["sym_name"] = builtin.StringAttr("second")
    module.body.block.add_op(second)
    add = func.CallOp("second", first.results, first.result_types)
    entry.body.block.insert_op_before(add, return_)
    return_.operands = add.results
    return module


def test_direct_scalar_instruction_binds_one_operation_and_a_full_tile(spec):
    row = spec.software["elementwise_mappings"]["vpu_scalar"]
    semantics = spec.numerics["elementwise"]["scalar_bf16"]

    def direct(operations, instruction):
        return replace(spec, numerics=spec.numerics | {"elementwise": {
            "scalar_bf16": semantics | {"operations": operations}}},
            software=spec.software | {"elementwise_mappings": {
                "vpu_scalar": row | {"instruction": {"id": instruction}}}})

    design = direct(["multiply"], "VPU_EXEC")
    source = witness(design, "vpu_scalar", "multiply", 64)
    assert PlacedProgram(source, design).contracts()[0]["elementwise"]["immediate_bits"] == 0x3f90
    add = direct(["add"], "VPU_EXEC")
    dispatch, = outlined.dispatches(ir.parse(witness(add, "vpu_scalar", "add", 64)))
    assert len(dispatch.block.args) == 1 and dispatch.elementwise().immediate_bits == 0x3f90
    with pytest.raises(ValueError, match="complete declared tile"):
        witness(design, "vpu_scalar", "multiply", 63)
    with pytest.raises(ValueError, match="one operation"):
        direct(["add", "multiply"], "VPU_EXEC")
    with pytest.raises(ValueError, match="explicit instruction"):
        direct(["multiply"], "missing")


@pytest.fixture
def binary_spec(spec):
    semantics = {"format": "bf16", "rounding": "truncate", "nan": 0x7fc0, "operations": ["add"]}
    mapping = {"semantics": "sum", "columns": 8, "max_rows": 2, "instruction": {"id": "VPU_EXEC"}}
    return replace(spec, numerics=spec.numerics | {"elementwise": {"sum": semantics}},
                   software=spec.software | {"elementwise_mappings": {"sum": mapping}})


@pytest.mark.parametrize("broadcast", [True, False])
def test_truncating_add_preserves_both_inputs_and_rounds_in_f32(binary_spec, broadcast):
    from merlin.compiler.interface.elementwise import emit_binary

    tile = builtin.TensorType(builtin.bf16, (2, 8))
    rhs = builtin.TensorType(builtin.bf16, (8,)) if broadcast else tile
    body = func.FuncOp("forward", ([tile, rhs], [tile]))
    empty, add = emit_binary(binary_spec.numerics["elementwise"]["sum"], *body.args)
    body.body.block.add_ops([empty, add, func.ReturnOp(*add.results)])
    source = FrontendProgram.from_prepared_ir("sum", ir.print_generic(builtin.ModuleOp([body])))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    placed = lower_prepared(source, [binary_spec], plan, outlined=True)
    module = ir.parse(placed.text)
    dispatch, = outlined.dispatches(module)
    assert tuple(dispatch.call.operand_types) == (tile, rhs)
    assert dispatch.elementwise().rounding == "truncate"

    # 1 - 2^-30 rounds back to 1 in f32. 1 + 3/512 distinguishes truncation from BF16 RNE.
    x = [0x3f80, 0x3f80, 0x8000, 0x8000, 0x7f80, 0xff80, 0xffc1, 0x0001]
    y = [0xb080, 0x3bc0, 0x8000, 0x0000, 0xff80, 0x3f80, 0x0000, 0x0001]
    expected = [0x3f80, 0x3f80, 0x8000, 0x0000, 0x7fc0, 0xff80, 0x7fc0, 0x0002]
    left = np.array([x, [0] * 8], dtype=np.uint16)
    right = np.array(y if broadcast else [y, x], dtype=np.uint16)
    inputs = [a.view(storage_dtype("bf16")) for a in (left, right)]
    actual, = evaluate(module, inputs)
    second = [0xb080, 0x3bc0, 0, 0, 0xff80, 0x3f80, 0, 1] if broadcast else [
        0x3f80, 0x3f80, 0, 0, 0x7f80, 0xff80, 0x7fc0, 1]
    np.testing.assert_array_equal(actual.view(np.uint16), [expected, second])


@pytest.mark.parametrize("operation", ["add", "multiply"])
@pytest.mark.parametrize("reuse", [False, True])
def test_plain_bf16_arithmetic_keeps_operand_identity_and_rounding(binary_spec, operation, reuse):
    tile = builtin.TensorType(builtin.bf16, (2, 8))
    entry = func.FuncOp("forward", ([tile] * (1 if reuse else 2), [tile]))
    body = Block(arg_types=[builtin.bf16] * 3)
    alu = (arith.AddfOp if operation == "add" else arith.MulfOp)(*body.args[:2])
    body.add_ops([alu, YieldOp(alu.result)])
    empty = tensor.EmptyOp([], tile)
    compute = GenericOp([entry.args[0], entry.args[-1]], [empty.tensor], Region(body),
                        [builtin.AffineMapAttr(AffineMap.identity(2))] * 3, [IteratorTypeAttr.parallel()] * 2, [tile])
    entry.body.block.add_ops([empty, compute, func.ReturnOp(*compute.results)])
    plain = builtin.ModuleOp([entry])
    source = FrontendProgram.from_prepared_ir("pointwise", ir.print_generic(plain))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    for rounding in ("truncate", "nearest_even"):
        row = binary_spec.numerics["elementwise"]["sum"] | {"operations": [operation], "rounding": rounding}
        design = replace(binary_spec, numerics=binary_spec.numerics | {"elementwise": {"sum": row}})
        module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
        if rounding == "truncate":
            assert not outlined.dispatches(module)
            continue
        dispatch, = outlined.dispatches(module)
        assert dispatch.elementwise().operation == operation and len(dispatch.call.arguments) == len(entry.args)
        inputs = [np.linspace(i - 1, i + 1, 16).reshape(2, 8).astype(storage_dtype("bf16"))
                  for i in range(len(entry.args))]
        np.testing.assert_array_equal(evaluate(module, inputs), evaluate(plain, inputs))


def test_truncating_add_checks_the_rounding_and_row(binary_spec):
    from merlin.compiler.interface.elementwise import emit_binary

    module = ir.parse(witness(binary_spec, "sum", "add", 2))
    dispatch, = outlined.dispatches(module)
    shift = next(op for op in dispatch.block.walk() if isinstance(op, arith.ShRUIOp))
    shift.rhs.owner.properties["value"] = builtin.IntegerAttr(15, builtin.i32)
    with pytest.raises(ValueError, match="declared arithmetic"):
        outlined.verify(module, [binary_spec])
    inner = next(op for op in dispatch.block.ops if isinstance(op, GenericOp)).body.block
    for op in reversed(tuple(inner.ops)):
        inner.erase_op(op)
    plain = arith.AddfOp(*inner.args[:2])
    inner.add_ops([plain, YieldOp(plain.result)])
    with pytest.raises(ValueError, match="declared arithmetic"):
        outlined.verify(module, [binary_spec])
    wrong = Block(arg_types=[dispatch.block.args[0].type, builtin.TensorType(builtin.bf16, (2,))])
    with pytest.raises(ValueError, match="matching tile or row"):
        emit_binary(binary_spec.numerics["elementwise"]["sum"], *wrong.args)

def test_the_design_chooses_the_rounding_and_the_nan_word(binary_spec):
    def design(**fields):
        row = {"format": "bf16", "operations": ["add"], **fields}
        return replace(binary_spec, numerics=binary_spec.numerics | {"elementwise": {"sum": row}})

    # 1 + 3/512 lies above the midpoint of two BF16 words.
    lanes = [np.full((2, 8), 0x3f80, np.uint16), np.array([0x3bc0, 0xffc1] * 4, np.uint16)]
    lanes = [x.view(storage_dtype("bf16")) for x in lanes]
    # Neighbors in this list differ in the rounding alone or in the word alone.
    designs = [(design(rounding="truncate", nan=0x7fc0), [0x3f80, 0x7fc0]),
               (design(rounding="nearest_even", nan=0x7fc0), [0x3f81, 0x7fc0]),
               (design(rounding="nearest_even", nan=0xffc0), [0x3f81, 0xffc0])]
    for chosen, words in designs:
        module = ir.parse(witness(chosen, "sum", "add", 2))
        actual, = evaluate(module, lanes)
        assert actual.view(np.uint16).ravel().tolist() == words * 8
        lane = outlined.dispatches(module)[0].elementwise()
        for other, _ in designs:
            if other is chosen:
                mapping(other, "sum", lane)
            else:
                with pytest.raises(ValueError, match="numerical limits"):
                    mapping(other, "sum", lane)
    for fields in ({"rounding": "truncate"}, {"rounding": "upward", "nan": 0x7fc0},
                   {"rounding": "truncate", "nan": 0x7f80}, {"rounding": "nearest_even", "nan": True}):
        with pytest.raises(ValueError, match="rounding"):
            design(**fields)


@pytest.mark.parametrize(("name", "change"), [
    ("scale", {"nan": 0x7fc1}), ("bias", {"rounding": "nearest_even"}), ("sum", {"nan": 0xffc0}),
    ("pack_scaled", {"function": "narrow"}), ("reciprocal", None),
])
def test_only_a_lane_that_the_design_declares_is_placed(name, change):
    design = load_design(ATLAS)
    rows = design.numerics["elementwise"]
    # The other design differs in one constant, rounding, or range, or has the words of another function.
    row = rows[name] | (change or {key: rows["exp"][key] for key in ("sha256",)})
    narrow = scalar("narrow", [("x", 16, False), ("exponent", 32, True)], [8, False], "min(exponent, 126) + (x & 1)")
    other = replace(design, numerics=design.numerics | {"elementwise": rows | {name: row},
                                                        "functions": design.numerics["functions"] | {"narrow": narrow}})
    operation, = row["operations"]
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    for author, unit in ((design, other), (other, design)):
        module = ir.parse(witness(author, name, operation, design.software["configuration"]["tile"]))
        function = outlined.dispatches(module)[0].function
        entry = func.FuncOp("forward", function.function_type, function.body.clone())
        source = FrontendProgram.from_prepared_ir(name, ir.print_generic(builtin.ModuleOp([entry])))
        for chosen, placed in ((author, [name]), (unit, [])):
            lowered = ir.parse(lower_prepared(source, [chosen], plan, outlined=True).text)
            assert [dispatch.mapping for dispatch in outlined.dispatches(lowered)] == placed
        # Naming the design does not make the lane one of its own.
        module.attributes[outlined.UNITS] = builtin.DictionaryAttr({unit.name: builtin.StringAttr(unit.sha256)})
        with pytest.raises(ValueError, match="does not match|numerical limits"):
            outlined.verify(module, [unit])


def _set_scale(dispatch, word):
    literal = next(op for op in dispatch.block.walk() if isinstance(op, arith.ConstantOp))
    literal.properties["value"] = builtin.IntegerAttr(word, builtin.i16)


def test_scale_and_bias_bind_distinct_full_tile_instructions():
    design = load_design(ATLAS)
    tile = design.software["configuration"]["tile"]
    for name, op, mnemonic, rounding in (("scale", "multiply", "VMUL_BF16", "nearest_even"),
                                         ("bias", "add", "VADD_BF16", "truncate")):
        assert design.software["elementwise_mappings"][name]["instruction"] == {"id": mnemonic}
        module = ir.parse(witness(design, name, op, tile))
        dispatch, = outlined.dispatches(module)
        assert dispatch.elementwise().rounding == rounding
        if name == "scale":
            _set_scale(dispatch, 0x3e00)
            outlined.verify(module, [design])
            assert dispatch.elementwise().immediate_bits == 0x3e00
        else:
            assert dispatch.block.args[1].type.get_shape() == (tile,)


def test_atlas_scale_and_bias_canonicalize_negative_nan():
    design = load_design(ATLAS)
    # Penguin 6184baa, RTL numerics. Scale by 2^-3 or add the broadcast row.
    tile = np.tile(np.array([0xffc1, 0x7f80, 0x8000, 0x0080, 0x3f80, 0x3f80, 0x000c, 0x0014], np.uint16), (32, 4))
    row = np.tile(np.array([0, 0xff80, 0x8000, 0x8080, 0xb080, 0x3bc0, 1, 1], np.uint16), 4)
    for name, op, expected in (
        ("scale", "multiply", [0x7fc0, 0x7f80, 0x8000, 0x0010, 0x3e00, 0x3e00, 2, 2]),
        ("bias", "add", [0x7fc0, 0x7fc0, 0x8000, 0, 0x3f80, 0x3f80, 0x000d, 0x0015]),
    ):
        module = ir.parse(witness(design, name, op, 32))
        inputs = [tile] if name == "scale" else [tile, row]
        if name == "scale":
            dispatch, = outlined.dispatches(module)
            _set_scale(dispatch, 0x3e00)
        outlined.verify(module, [design])
        actual, = evaluate(module, [a.view(storage_dtype("bf16")) for a in inputs])
        assert actual.view(np.uint16).ravel().tolist() == expected * 128


@pytest.mark.parametrize("widened", [False, True])
def test_a_placed_plain_scale_returns_the_nan_of_its_design(widened):
    design = load_design(ATLAS)
    factor = builtin.f32 if widened else builtin.bf16
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    entry = func.FuncOp("forward", ([tile], [tile]))
    body = Block(arg_types=[builtin.bf16, factor, builtin.bf16])
    if widened:
        x = arith.ExtFOp(body.args[0], builtin.f32)
        product = arith.MulfOp(x.result, body.args[1])
        ops = [x, product, arith.TruncFOp(product.result, builtin.bf16)]
    else:
        ops = [arith.MulfOp(*body.args[:2])]
    body.add_ops([*ops, YieldOp(ops[-1].results[0])])
    literal = arith.ConstantOp(builtin.FloatAttr(2.0, factor))
    splat = tensor.SplatOp(literal.result, [], builtin.TensorType(factor, (32, 32)))
    empty = tensor.EmptyOp([], tile)
    identity = builtin.AffineMapAttr(AffineMap.identity(2))
    scale = GenericOp([entry.args[0], splat.result], [empty.tensor], Region(body), [identity] * 3,
                      [IteratorTypeAttr.parallel()] * 2, [tile])
    scale.attributes["prov.region_id"] = builtin.StringAttr("restore")
    entry.body.block.add_ops([literal, splat, empty, scale, func.ReturnOp(*scale.results)])
    plain = builtin.ModuleOp([entry])
    source = FrontendProgram.from_prepared_ir("scale", ir.print_generic(plain))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
    dispatch, = outlined.dispatches(module)
    lane = dispatch.elementwise()
    assert (dispatch.mapping, lane.nan, lane.immediate_bits, lane.immediate_index) == ("scale", 0x7fc0, 0x4000, 1)

    words = np.resize(np.array([0xffc1, 0x7f81, 0xff80, 0x8000, 0x8001, 0x3f80, 0x7f7f, 0x007f], np.uint16), (32, 32))
    inputs = [words.view(storage_dtype("bf16"))]
    with np.errstate(over="ignore"):
        (actual,), (before,) = evaluate(module, inputs), evaluate(plain, inputs)
    actual, before = actual.view(np.uint16), before.view(np.uint16)
    assert actual[0, :8].tolist() == [0x7fc0, 0x7fc0, 0xff80, 0x8000, 0x8002, 0x4000, 0x7f80, 0x00fe]
    assert ((actual == before) | (words & 0x7fff > 0x7f80)).all()

    # The plain body itself is no longer Atlas arithmetic.
    region = dispatch.function.body
    computed = next(op for op in dispatch.block.ops if isinstance(op, GenericOp))
    assert computed.attributes["prov.region_id"] == builtin.StringAttr("restore")
    for op in reversed(tuple(region.block.ops)):
        region.block.erase_op(op)
    values = {entry.args[0]: region.block.args[0]}
    region.block.add_ops([op.clone(values) for op in entry.body.block.ops])
    with pytest.raises(ValueError, match="numerical limits"):
        outlined.verify(module, [design])


def _relu_chain(count):
    design = load_design(ATLAS)
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    entry = func.FuncOp("forward", ([tile], [tile]))
    module = builtin.ModuleOp([entry])
    value = entry.args[0]
    sites = [f"site{i}" for i in range(count)]
    for site in sites:
        empty, op = emit_function(design, "relu", value)
        op.attributes["prov.region_id"] = builtin.StringAttr(site)
        entry.body.block.add_ops([empty, op])
        value = op.results[0]
    entry.body.block.add_op(func.ReturnOp(value))

    return module, sites


def test_placement_never_silently_truncates_elementwise_matches():
    design = load_design(ATLAS)
    module, sites = _relu_chain(257)
    text = ir.print_generic(module)
    assert [s.site for s in place(text, [design], elementwise=True).sites] == sites


def test_elementwise_discovery_reports_only_omitted_matches():
    design = load_design(ATLAS)
    module, sites = _relu_chain(257)
    bounded = discover(design, module, regions_only=True)
    assert bounded["elementwise_limit_reached"] is True
    assert [row["original_sites"] for row in bounded["elementwise"]] == [[site] for site in sites[:-1]]
    exact = discover(design, module, limit=len(sites), regions_only=True)
    assert "elementwise_limit_reached" not in exact
    assert [row["original_sites"] for row in exact["elementwise"]] == [[site] for site in sites]


def test_placed_setup_does_not_name_the_sites_that_share_it():
    module, sites = _relu_chain(3)
    ops = list(ir.entry_function(module).body.block.ops)[:-1]
    for i, op in enumerate(ops):
        op.attributes["prov.original_sites"] = builtin.ArrayAttr([builtin.StringAttr(sites[i // 2])])
    plan = {"schema": "merlin.plan", "placement": {"sites": {sites[1]: "host"}, "trace_origins": True}}
    source = FrontendProgram.from_prepared_ir("chain", ir.print_generic(module))
    lowered = ir.parse(lower_prepared(source, [load_design(ATLAS)], plan, outlined=True).text)

    def named(ops):
        return [(op.name, [site.data for site in op.attributes.get("prov.original_sites", ())])
                for op in ops if op.name in ("tensor.empty", "linalg.generic")]

    assert [named(dispatch.block.ops) for dispatch in outlined.dispatches(lowered)] == [
        [("tensor.empty", []), ("linalg.generic", [site])] for site in (sites[0], sites[2])]
    assert named(ir.entry_function(lowered).body.block.ops) == [("tensor.empty", sites), ("linalg.generic", [sites[1]])]


def test_unary_dispatch_checks_the_lane_equation_and_instruction_policy():
    design = load_design(ATLAS)
    source = witness(design, "relu", "clear_negative_bf16", design.software["configuration"]["tile"])
    module = ir.parse(source)
    body = outlined.dispatches(module)[0].block
    cmp = next(op for op in body.walk() if isinstance(op, arith.CmpiOp))
    cmp.properties["predicate"] = builtin.IntegerAttr(4, builtin.i64)  # one changed signed comparison
    with pytest.raises(ValueError, match="numerical limits"):
        outlined.verify(module, [design])

    isa = {**design.isa, "instructions": [
        {**instruction, "compiler_use": {"policy": "forbidden", "reason": "disabled test profile"}}
        if instruction["id"] == "VRELU" else instruction for instruction in design.isa["instructions"]
    ]}
    with pytest.raises(ValueError, match="VRELU.*forbidden"):
        replace(design, isa=isa)


def test_elementwise_schedule_preserves_rounding_and_host_boundary(spec):
    source = ir.print_generic(placed_chain(spec))
    placed = PlacedProgram(source, spec)
    left, right = placed.schedule.record()["steps"]
    assert left["outputs"] == right["inputs"]
    assert (left["completion"], right["completion"]) == ("host", "host")
    assert not placed.schedule.record()["residency_requests"]
    implementations = placed.contracts()
    assert [r["elementwise"]["operation"] for r in implementations] == ["multiply", "add"]
    assert all(r["elementwise"]["immediate_bits"] == 0x3f90 for r in implementations)
    inputs = np.linspace(-1, 1, 136, dtype=np.float32).reshape(17, 8).astype(storage_dtype("bf16"))
    intermediate = (inputs.astype(np.float32) * 1.125).astype(inputs.dtype)
    expected = (intermediate.astype(np.float32) + 1.125).astype(inputs.dtype)
    actual, = evaluate(placed.module, [inputs])
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

    placed.bind(0, "run_multiply")
    placed.bind(1, "run_add")
    graph, symbols = placed.host_graph()
    assert symbols == {"0": "run_multiply", "1": "run_add"}
    verified = dispatch_checks.verify_program(source, graph, symbols, device_symbols=set(symbols.values()))
    assert verified["program_schedule_sha256"] == placed.schedule.sha256
    contracts = {}
    assert list(dispatch_checks.requirements(source, contracts=contracts)) == [0, 1]
    with pytest.raises(ValueError, match="qualified storage and completion verifier"):
        dispatch_commands.verify(spec, None, contracts[0], (), ())
    assert [row["form"] for row in forms.forms_of(source)] == ["dispatch_elementwise"] * 2


def test_grouped_elementwise_call_has_exact_external_abi(spec, tmp_path, monkeypatch):
    from merlin.compiler.schedule import program

    source = ir.print_generic(placed_chain(spec))
    placed = PlacedProgram(source, spec)
    group = placed.bind_group((0, 1), "vpu_chain")
    host, ordinary = placed.host_graph()
    assert ordinary == {} and group.inputs == (0,) and group.outputs == (2,) and group.omitted == (1,)
    assert group == program.group(placed.schedule, (0, 1))
    calls = [op.callee.root_reference.data for op in ir.entry_function(ir.parse(host)).body.block.ops
             if isinstance(op, func.CallOp)]
    assert calls == ["vpu_chain"]
    device = """
      module {
        llvm.func @vpu_chain(%input: !llvm.ptr, %output: !llvm.ptr) {
          llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
          llvm.return
        }
      }
    """
    groups = {(0, 1): "vpu_chain"}
    receipt = dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    assert receipt["program_schedule_sha256"] == placed.schedule.sha256
    assert receipt["groups"][0]["omitted"] == (1,)
    with pytest.raises(ValueError, match="exact bare-pointer"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace("%output: !llvm.ptr", "%output: i32"))
    with pytest.raises(ValueError, match="exact bare-pointer"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace("llvm.func @", "llvm.func private @"))
    with pytest.raises(ValueError, match="contains no device command"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace(".insn", "addi"))
    ordinary = PlacedProgram(source, spec)
    ordinary.bind(0, "multiply")
    ordinary.bind(1, "add")
    unrelated, _ = ordinary.host_graph()
    with pytest.raises(ValueError, match="host graph disagrees"):
        dispatch_checks.verify_grouped_program(source, unrelated, groups, {}, design=spec, device_ir=device)

    import json
    from merlin.common.digest import sha256_file
    from merlin.runtime.elf import trace_grouped_elf

    monkeypatch.setattr("merlin.contracts.load_design", lambda _: spec)
    payload = tmp_path / "placed.mlir"
    payload.write_text(source)
    (tmp_path / "host.mlir").write_text(host)
    (tmp_path / "device.mlir").write_text(device)
    (tmp_path / "compile.json").write_text(json.dumps({
        "schema": "merlin.oot.compile", "abi": "merlin.c", "program_bindings": {},
        "dispatch_groups": [{"indices": [0, 1], "symbol": "vpu_chain"}],
        "host_graph": "host.mlir", "stages": [{"level": "llvm", "ir": "device.mlir"}],
    }))
    (tmp_path / "program-schedule-lowering.json").write_text(json.dumps(receipt | {"groups": []}))
    executable = tmp_path / "frozen.elf"
    executable.write_bytes(b"expected ELF")
    with pytest.raises(ValueError, match="receipt differs from the current source and compile stages"):
        trace_grouped_elf(executable, payload, tmp_path, sha256=sha256_file(executable), design=MX, tools=None)


def test_grouped_device_abi_accepts_upstream_llvm_properties(spec):
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool

    try:
        llvm_tool("mlir-opt")
    except ToolNotFound:
        pytest.skip("requires upstream mlir-opt")
    source = ir.print_generic(placed_chain(spec))
    placed = PlacedProgram(source, spec)
    placed.bind_group((0, 1), "vpu_chain")
    host, _ = placed.host_graph()
    device = """
      module {
        llvm.func @vpu_chain(%input: !llvm.ptr, %output: !llvm.ptr) attributes {dso_local} {
          llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
          llvm.return
        }
      }
    """
    groups = {(0, 1): "vpu_chain"}
    assert dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    with pytest.raises(ValueError, match="mlir-opt could not read"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec,
                                               device_ir=device.replace("llvm.return", "llvm.unreachable\n llvm.return"))


def test_grouped_schedule_checks_adjacent_singleton_device_abi(spec):
    module = placed_chain(spec)
    first, second = outlined.dispatches(module)
    extra = first.function.clone()
    extra.properties["sym_name"] = builtin.StringAttr("third")
    module.body.block.add_op(extra)
    entry = ir.entry_function(module)
    ret = entry.body.block.last_op
    third = func.CallOp("third", second.call.results, second.call.result_types)
    entry.body.block.insert_op_before(third, ret)
    ret.operands = third.results
    source = ir.print_generic(module)
    placed = PlacedProgram(source, spec)
    placed.bind(0, "device_single")
    placed.bind_group((1, 2), "device_group")
    host, symbols = placed.host_graph()
    assert symbols == {"0": "device_single"}
    command = 'llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()'
    device = f"""module {{
      llvm.func @device_single(%a: !llvm.ptr, %single_result: !llvm.ptr) {{
        {command}
        llvm.return
      }}
      llvm.func @device_group(%a: !llvm.ptr, %group_result: !llvm.ptr) {{
        {command}
        llvm.return
      }}
    }}"""
    groups = {(1, 2): "device_group"}
    singles = {0: "device_single"}
    result = dispatch_checks.verify_grouped_program(source, host, groups, singles, design=spec, device_ir=device)
    assert result["bindings"] == [{"index": 0, "symbol": "device_single"}]
    assert result["groups"][0]["inputs"] == (1,)
    with pytest.raises(ValueError, match="device_single: device routine requires the exact bare-pointer ABI"):
        dispatch_checks.verify_grouped_program(
            source, host, groups, singles, design=spec, device_ir=device.replace(", %single_result: !llvm.ptr", ""),
        )


def test_grouped_elementwise_cannot_cross_host_work(spec):
    from merlin.compiler.schedule import program

    module = placed_chain(spec)
    entry = ir.entry_function(module)
    _, second, _ = tuple(entry.body.block.ops)
    module.body.block.add_op(func.FuncOp.external("host_effect", [], []))
    entry.body.block.insert_op_before(func.CallOp("host_effect", [], []), second)
    with pytest.raises(ValueError, match="cannot cross a host operation"):
        program.group(program.build(module), (0, 1))


def _conditional_chain(spec, *, taken_pair=True):
    module = placed_chain(spec)
    entry = ir.entry_function(module)
    block = entry.body.block
    first, second, end = tuple(block.ops)
    source, = block.args
    flag = block.insert_arg(builtin.i1, 0)
    first.detach()
    second.detach()
    left = Block([first, second, scf.YieldOp(second.results[0], first.results[0])])
    right = Block([scf.YieldOp(source, source)])
    conditional = scf.IfOp(flag, [source.type, source.type], [left], [right])
    if not taken_pair:
        # Keep both dispatches lexical neighbors while splitting them across
        # the region boundary. Each arm returns well-formed independent SSA.
        second.detach()
        second.operands = [source]
        left.last_op.operands = [first.results[0], source]
        right.insert_op_before(second, right.last_op)
        right.last_op.operands = [second.results[0], source]
    block.insert_op_before(conditional, end)
    end.operands = conditional.results
    entry.update_function_type()
    module.verify()
    return module


def test_conditional_group_preserves_typed_yields_and_private_values(spec):
    from xdsl.dialects import bufferization, memref

    source = ir.print_generic(_conditional_chain(spec))
    placed = PlacedProgram(source, spec)
    group = placed.bind_group((0, 1), "active_group")
    assert (group.path, group.inputs, group.outputs, group.omitted) == ((0, 0), (0,), (1, 2), ())
    host, _ = placed.host_graph()
    module = ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef))
    branch = next(op for op in ir.entry_function(module).body.block.ops if isinstance(op, scf.IfOp))
    call, = [op for op in branch.true_region.walk() if isinstance(op, func.CallOp)]
    assert not any(isinstance(op, func.CallOp) for op in branch.false_region.walk())
    early, final = call.operands[1:]
    assert all(isinstance(value.owner, memref.AllocOp) for value in (early, final))
    final_value, early_value = branch.true_region.block.last_op.operands
    assert (early_value.owner.memref, final_value.owner.memref) == (early, final)
    device = """module {
      llvm.func @active_group(%in: !llvm.ptr, %early: !llvm.ptr, %final: !llvm.ptr) {
        llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
        llvm.return
      }
    }"""
    groups = {(0, 1): "active_group"}
    proof = dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    assert proof["groups"][0]["path"] == (0, 0)
    branch.true_region.block.last_op.operands = [early_value, final_value]
    with pytest.raises(ValueError, match="host graph disagrees"):
        dispatch_checks.verify_grouped_program(
            source, ir.print_generic(module), groups, {}, design=spec, device_ir=device,
        )


def test_cli_and_broker_inspect_an_optional_program_group(spec, tmp_path, capsys):
    import json

    from merlin.agent.nodes.tools import TOOLS
    from merlin.cli import main

    source = tmp_path / "placed.mlir"
    source.write_text(ir.print_generic(_conditional_chain(spec)))
    out = tmp_path / "receipt"
    main(["schedule", "program", str(source)])
    original = json.loads(capsys.readouterr().out)
    action = next(action for action in TOOLS["schedule"].actions if action.name == "schedule_program")
    argv = action.argv({"source": str(source), "out": str(out), "group": ["0", "1"]})
    main(["schedule", *argv])
    reported = json.loads(capsys.readouterr().out)
    assert reported == json.loads((out / "program-schedule.json").read_text())
    assert reported.pop("group") == {"indices": [0, 1], "unit": "mx_gemmini", "inputs": [0],
                                      "outputs": [1, 2], "omitted": [], "path": [0, 0]}
    assert reported == original


def test_branch_outlining_removes_dead_setup_but_preserves_host_effects(spec):
    from merlin.compiler.schedule.program import group
    from xdsl.dialects.cf import AssertOp

    def lower(with_effect):
        module = _conditional_chain(spec)
        first, second = outlined.dispatches(module)
        branch = first.call.parent
        if with_effect:
            flag = ir.entry_function(module).body.block.args[0]
            branch.insert_op_before(AssertOp(flag, "observable host guard"), second.call)
        for row in (first, second):
            values = dict(zip(row.block.args, row.call.operands, strict=True))
            ops = [op.clone(value_mapper=values) for op in tuple(row.block.ops)[:-1]]
            Rewriter.replace_op(row.call, ops, [values[value] for value in row.block.last_op.operands])
            module.body.block.erase_op(row.function)
        module.attributes.pop(outlined.UNITS)
        source = FrontendProgram.from_prepared_ir("branch", ir.print_generic(module))
        return lower_prepared(source, [spec], {"schema": "merlin.plan", "placement": {"conditional": True}})

    adjacent = lower(False)
    assert group(adjacent.program_schedule, (0, 1)).outputs == (1, 2)
    effect = lower(True)
    assert any(op.name == "cf.assert" for op in ir.parse(effect.text).walk())
    with pytest.raises(ValueError, match="cannot cross a host operation"):
        group(effect.program_schedule, (0, 1))


def test_groups_refuse_cross_branch_and_support_entry_before_branch(spec):
    source = ir.print_generic(_conditional_chain(spec, taken_pair=False))
    with pytest.raises(ValueError, match="cross a lexical block"):
        PlacedProgram(source, spec).bind_group((0, 1), "refused")

    module = _conditional_chain(spec)
    entry = ir.entry_function(module).body.block
    first, second = outlined.dispatches(module)
    clone = first.function.clone()
    clone.sym_name = builtin.StringAttr("entry_first")
    module.body.block.add_op(clone)
    first_entry = func.CallOp("entry_first", [entry.args[1]], first.call.result_types)
    clone = second.function.clone()
    clone.sym_name = builtin.StringAttr("entry_second")
    module.body.block.add_op(clone)
    second_entry = func.CallOp("entry_second", first_entry.results, second.call.result_types)
    entry.insert_ops_before([first_entry, second_entry], entry.first_op)
    first.call.operands = second_entry.results
    source = ir.print_generic(module)
    placed = PlacedProgram(source, spec)
    assert placed.bind_group((0, 1), "entry_group").path == ()
    assert placed.bind_group((2, 3), "true_group").path == (2, 0)
    host, _ = placed.host_graph()
    ir.parse(host).verify()
    command = 'llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()'
    funcs = "\n".join(f"llvm.func @{name}({ports}) {{\n {command}\n llvm.return \n}}"
                      for name, ports in (("entry_group", "%a: !llvm.ptr, %out: !llvm.ptr"),
                                          ("true_group", "%a: !llvm.ptr, %b: !llvm.ptr, %out: !llvm.ptr")))
    # The verifier must order the digest-bound receipt by lexical scope even
    # when the backend lists its conditional group before the entry group.
    groups = {(2, 3): "true_group", (0, 1): "entry_group"}
    checked = dispatch_checks.verify_grouped_program(
        source, host, groups, {}, design=spec, device_ir=f"module {{\n{funcs}\n}}",
    )
    assert [row["symbol"] for row in checked["groups"]] == ["entry_group", "true_group"]


def test_dispatch_group_refuses_repeated_scope_even_with_adjacent_device_steps():
    from types import SimpleNamespace

    # Exercise the independent grouping gate. The current loop placer also
    # refuses multiple device dispatches inside one loop.
    members = [{"operation": i, "callee": name, "path": [2, 0, i]}
               for i, name in enumerate(("first", "second"))]
    schedule = SimpleNamespace(record=lambda: {"steps": [{"operation": 2, "loop": {"steps": members}}]})
    from merlin.compiler.schedule.program import group

    with pytest.raises(ValueError, match="cannot execute inside a loop"):
        group(schedule, (0, 1))


def test_grouped_elementwise_exports_live_intermediate_to_host_and_return(spec):
    from xdsl.dialects import bufferization, memref

    module = placed_chain(spec)
    entry = ir.entry_function(module)
    first, second, end = tuple(entry.body.block.ops)
    module.body.block.add_op(func.FuncOp.external("host_read", [first.results[0].type], []))
    entry.body.block.insert_op_before(func.CallOp("host_read", first.results, []), end)
    end.operands = [second.results[0], first.results[0], first.results[0]]
    entry.update_function_type()
    source = ir.print_generic(module)
    placed = PlacedProgram(source, spec)
    group = placed.bind_group((0, 1), "device")
    assert (group.inputs, group.outputs, group.omitted) == ((0,), (1, 2), ())
    host, _ = placed.host_graph()
    actual = ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef))
    actual.verify()
    block = ir.entry_function(actual).body.block
    call, read = [op for op in block.ops if isinstance(op, func.CallOp)]
    last, first, repeated = block.last_op.operands
    assert first is repeated is read.operands[0]
    assert tuple(value.owner.memref for value in (first, last)) == tuple(call.operands[1:])

    device = """
    module {
      llvm.func @device(%arg: !llvm.ptr, %early: !llvm.ptr, %final: !llvm.ptr) {
        llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
        llvm.return
      }
    }
    """
    groups = {(0, 1): "device"}
    receipt = dispatch_checks.verify_grouped_program(source, host, groups, {}, design=spec, device_ir=device)
    assert receipt["groups"][0]["outputs"] == (1, 2)
    block.last_op.operands = [first, last, first]
    with pytest.raises(ValueError, match="host graph disagrees"):
        dispatch_checks.verify_grouped_program(
            source, ir.print_generic(actual), groups, {}, design=spec, device_ir=device
        )


def atlas_program(build):
    """Place Atlas tiles and lane calls in the order ``build`` creates them."""
    from merlin.compiler.interface.tiles import reference_recipe

    design = load_design(ATLAS)
    fp8, bf16 = (builtin.TensorType(element, (32, 32)) for element in (builtin.f8E4M3FN, builtin.bf16))
    module = builtin.ModuleOp([])
    outlined.stamp(module, {design.name: design.sha256})
    entry = func.FuncOp("forward", ([fp8, fp8, fp8, bf16], []))
    module.body.block.add_op(entry)

    def add(call):
        entry.body.block.add_op(call)
        return call.results[0]

    def tile(mapping, *operands):
        pins = {"unit": design.name, "mapping": mapping, "design_sha256": design.sha256,
                "contract_sha256": reference_recipe(design, mapping)["contract_sha256"]}
        pins = {key: builtin.StringAttr(value) for key, value in pins.items()}
        return add(outlined.insert_tile(module, design, mapping, list(operands), bf16, pins))

    def lane(name, operation, value):
        body = outlined.dispatches(ir.parse(witness(design, name, operation, 32)))[0].function
        return add(outlined.insert(module, [value], list(body.function_type.outputs), body.body.clone(),
                                   dict(body.attributes[outlined.PLACEMENT].data)))

    entry.body.block.add_op(func.ReturnOp(*build(tile, lane, *entry.args)))
    entry.update_function_type()
    return design, ir.print_generic(module)


def test_bound_tiles_join_connected_groups_with_lane_calls():
    from xdsl.dialects import bufferization, memref

    from merlin.compiler.schedule import program

    def two_layers(tile, lane, x, w1, w2, seed):
        hidden = lane("relu", "clear_negative_bf16", tile("mxu1_matmul", x, w1, seed))
        return [tile("mxu0_matmul", lane("pack_fp8", "scaled_e4m3_rne", hidden), w2), hidden]

    design, source = atlas_program(two_layers)
    placed = PlacedProgram(source, design)
    group = placed.bind_group((0, 1, 2, 3), "atlas_layers")
    assert group == program.group(placed.schedule, (0, 1, 2, 3))
    # Tile operands keep their call order, and the escaping ReLU result precedes the final tile.
    assert (group.inputs, group.outputs, group.omitted) == ((0, 1, 3, 2), (5, 7), (4, 6))
    host, ordinary = placed.host_graph()
    actual = ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef))
    entry = ir.entry_function(actual)
    call, = [op for op in entry.body.block.ops if isinstance(op, func.CallOp)]
    assert ordinary == {} and [op.owner.tensor for op in call.operands[:4]] == [entry.args[i] for i in (0, 1, 3, 2)]
    device = """
    module {
      llvm.func @atlas_layers(%a: !llvm.ptr, %b: !llvm.ptr, %c: !llvm.ptr, %d: !llvm.ptr, %e: !llvm.ptr, %out: !llvm.ptr) {
        llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
        llvm.return
      }
    }
    """
    groups = {(0, 1, 2, 3): "atlas_layers"}
    receipt = dispatch_checks.verify_grouped_program(source, host, groups, {}, design=design, device_ir=device)
    assert receipt["groups"][0]["outputs"] == (5, 7)
    with pytest.raises(ValueError, match="exact bare-pointer"):
        dispatch_checks.verify_grouped_program(source, host, groups, {}, design=design,
                                               device_ir=device.replace(", %out: !llvm.ptr", ""))


def test_tile_groups_repeat_shared_weights_keep_seeds_private_and_refuse_residency():
    from merlin.compiler.interface.tiles import SOURCE, TILE, reference_recipe, tile_op, tile_program

    def continued(tile, lane, x, w1, w2, seed):
        return [tile("mxu1_matmul", w2, w1, tile("mxu1_matmul", x, w1, seed))]

    design, source = atlas_program(continued)
    group = PlacedProgram(source, design).bind_group((0, 1), "atlas_k64")
    assert (group.inputs, group.outputs, group.omitted) == ((0, 1, 3, 2, 1), (5,), (4,))

    mapping = "mxu0_matmul"
    module = ir.parse(tile_program(design, mapping))
    block = ir.entry_function(module).body.block
    first, end = block.ops
    block.insert_op_before(second := tile_op(design, mapping, block.args), end)
    block.erase_op(end)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    ir.entry_function(module).update_function_type()
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"residency": ["retain_weight"]}}}
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=reference_recipe(design, mapping))
    assert lowered.program_schedule.record()["residency_requests"][0]["kind"] == "retain_weight"
    with pytest.raises(ValueError, match="residency edge"):
        PlacedProgram(lowered.text, design).bind_group((0, 1), "retained")


def test_elementwise_declared_shapes_and_operations_drive_probes(spec, monkeypatch):
    manifest = Manifest(spec.name, "xdsl", "merlin.placed", (), (), "", (), outlined_dispatches=True)
    monkeypatch.setattr("merlin.contracts.load_design", lambda _: spec)
    arms = probe.draw(count=2, seed=14, kinds=("dispatch_elementwise",), max_dim=5,
                      unit=spec.name, manifest=manifest, design=MX)
    operators = [PlacedProgram(arm.text, spec).contracts()[0]["elementwise"]["operation"] for arm in arms]
    assert operators == ["add", "multiply"]
    assert all(arm.shape["columns"] == 8 and 1 <= arm.shape["rows"] <= 5 for arm in arms)


def _unplaced_chain(spec, rows):
    module = ir.parse(witness(spec, "vpu_scalar", "multiply", rows))
    add_module = ir.parse(witness(spec, "vpu_scalar", "add", rows))
    product = outlined.dispatches(module)[0].block
    append = outlined.dispatches(add_module)[0].block
    body = func.FuncOp("forward", ([product.args[0].type], [product.args[0].type]))
    mapper = {product.args[0]: body.args[0]}
    for op in tuple(product.ops)[:-1]:
        body.body.block.add_op(op.clone(mapper))
    mapper[append.args[0]] = mapper[product.last_op.arguments[0]]
    for op in append.ops:
        body.body.block.add_op(op.clone(mapper))
    return FrontendProgram.from_prepared_ir("chain", ir.print_generic(builtin.ModuleOp([body])))


def test_automatic_elementwise_placement_has_host_fallback(spec):
    from types import SimpleNamespace

    source = _unplaced_chain(spec, 17)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    capability = SimpleNamespace(accepts=("dispatch_elementwise",), dispatch_schedules=())
    supports = lambda region: forms.supports_region(capability, region)
    selected = lower_prepared(source, [spec], plan, outlined=True, supports_region=supports)
    steps = selected.program_schedule.record()["steps"]
    assert len(steps) == 2 and steps[0]["outputs"] == steps[1]["inputs"]
    assert all(step["completion"] == "host" and not step["eligible_results"] for step in steps)
    placement = selected.placement["sites"]
    assert all(row["kind"] == "elementwise" and row["alternatives"][0]["unit"] == "host" for row in placement)
    assert len(selected.dispatch_search["selected_edges"]) == 1

    capability.accepts = ("dispatch",)
    host = lower_prepared(source, [spec], plan, outlined=True, supports_region=supports)
    assert not host.program_schedule.dispatch_symbols
    assert [row["site"] for row in host.placement["sites"]] == [row["site"] for row in placement]
    blocked = [row for row in host.dispatch_search["refusals"] if row["code"] == "backend_capability"]
    assert {site for row in blocked for site in row["sites"]} == {row["site"] for row in placement}
    for program, admitted in ((selected, True), (host, False)):
        edge, = program.dispatch_search["source_connections"]
        assert edge["layout"] == [] and edge["consumer_input"] == 0
        for side, site in zip(("producers", "consumers"), placement, strict=True):
            route, = edge[side]
            assert route["site"] == site["site"] and route["admitted"] is admitted
    from merlin.compiler.discovery.space import analyze_dispatch

    report = analyze_dispatch(spec, ir.print_generic(source.module))
    lanes = [op for op in report["operations"] if "elementwise" in op["candidate_sections"]]
    assert lanes and all(op["placement"] == "host_by_choice" for op in lanes)
    oversized = lower_prepared(_unplaced_chain(spec, 64), [replace(spec, software=spec.software | {
        "elementwise_mappings": {"vpu_scalar": spec.software["elementwise_mappings"]["vpu_scalar"] | {"max_rows": 63}},
    })], plan, outlined=True)
    assert not oversized.program_schedule.dispatch_symbols
    pinned = {"schema": "merlin.plan", "placement": {"sites": {placement[0]["site"]: "host"}}}
    alternate = lower_prepared(source, [spec], pinned, outlined=True)
    assert len(alternate.program_schedule.dispatch_symbols) == 1
    inputs = np.linspace(-1, 1, 136, dtype=np.float32).reshape(17, 8).astype(storage_dtype("bf16"))
    expected, = evaluate(source.module, [inputs])
    for result in (selected, host, alternate):
        actual, = evaluate(ir.parse(result.text), [inputs])
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize(("operation", "immediate", "error"), [("multiply", 1.1015625, None),
    ("multiply", 0.75, "double round"), ("multiply", 1.10001, "exactly representable"),
    ("add", 1.1015625, "double round")])
def test_widened_scalar_recovers_only_proven_bf16_rounding(spec, operation, immediate, error):
    module = ir.parse(witness(spec, "vpu_scalar", operation, 17))
    region, = outlined.dispatches(module)
    block = region.block
    old_constant, old_splat, bf16_empty, pointwise, end = tuple(block.ops)
    output_type = bf16_empty.tensor.type
    wide_type = builtin.TensorType(builtin.f32, output_type.get_shape())
    immediate_op = arith.ConstantOp(builtin.FloatAttr(immediate, builtin.f32))
    wide_splat = tensor.SplatOp(immediate_op.result, [], wide_type)
    wide_empty = tensor.EmptyOp([], wide_type)
    block.insert_ops_before([immediate_op, wide_splat, wide_empty], pointwise)
    pointwise.operands = [block.args[0], wide_splat.result, wide_empty.tensor]
    inner = pointwise.body.block
    x, scalar, seed = inner.args
    x_op = arith.ExtFOp(x, builtin.f32)
    new_scalar = Rewriter.replace_value_with_new_type(scalar, builtin.f32)
    Rewriter.replace_value_with_new_type(seed, builtin.f32)
    alu, yield_ = tuple(inner.ops)
    operation_cls = arith.MulfOp if operation == "multiply" else arith.AddfOp
    new_alu = operation_cls(x_op.result, new_scalar)
    Rewriter.replace_op(alu, [x_op, new_alu])
    yield_.operands = [new_alu.result]
    wide_result = Rewriter.replace_value_with_new_type(pointwise.results[0], wide_type)
    truncation = ir.parse(f"""module {{
      func.func @round(%x : {wide_type}, %out : {output_type}) -> {output_type} {{
        %y = linalg.generic {{indexing_maps = [affine_map<(d0,d1) -> (d0,d1)>, affine_map<(d0,d1) -> (d0,d1)>],
                             iterator_types = ["parallel", "parallel"]}} ins(%x : {wide_type})
                             outs(%out : {output_type}) {{
          ^bb0(%value : f32, %unused : bf16):
            %narrow = arith.truncf %value : f32 to bf16
            linalg.yield %narrow : bf16
        }} -> {output_type}
        return %y : {output_type}
      }}
    }}""")
    fn = ir.entry_function(truncation)
    cast = fn.body.block.first_op.clone(value_mapper=dict(zip(fn.args, (wide_result, bf16_empty.tensor), strict=True)))
    block.insert_op_before(cast, end)
    end.operands = cast.results
    Rewriter.erase_op(old_splat)
    Rewriter.erase_op(old_constant)
    if error is None:
        outlined.verify(module, [spec])
        assert region.elementwise().immediate_bits == 0x3f8d
    else:
        with pytest.raises(ValueError, match=error):
            outlined.verify(module, [spec])


@pytest.mark.parametrize("wrong", ["fastmath", "indexing", "accumulator", "residency", "missing_mapping"])
def test_elementwise_rejects_unsupported_semantics_or_claims(spec, wrong):
    module = ir.parse(witness(spec, "vpu_scalar", "multiply", 17))
    region, = outlined.dispatches(module)
    arithmetic = next(op for op in region.block.walk() if isinstance(op, arith.MulfOp))
    pointwise = next(op for op in region.block.ops if isinstance(op, GenericOp))
    if wrong == "fastmath":
        arithmetic.properties["fastmath"] = arith.FastMathFlagsAttr("fast")
    elif wrong == "indexing":
        pointwise.properties["indexing_maps"] = builtin.ArrayAttr([
            builtin.AffineMapAttr(AffineMap.transpose_map()), *list(pointwise.indexing_maps)[1:],
        ])
    elif wrong == "accumulator":
        terminator = pointwise.body.block.last_op
        assert isinstance(terminator, YieldOp)
        terminator.operands = [pointwise.body.block.args[-1]]
    else:
        attrs = dict(region.attributes)
        if wrong == "residency":
            attrs["resident"] = builtin.DenseArrayBase.from_list(builtin.i64, [0])
        else:
            attrs["mapping"] = builtin.StringAttr("projection")
        region.function.attributes[outlined.PLACEMENT] = builtin.DictionaryAttr(attrs)
    with pytest.raises(ValueError, match={"fastmath": "without fastmath", "indexing": "parallel identity",
                                         "accumulator": "cannot read an accumulator", "residency": "materialized host",
                                         "missing_mapping": "declared elementwise mapping"}[wrong]):
        outlined.verify(module, [spec])


@pytest.mark.parametrize(("field", "value"), [("selector", "unknown"), ("opcodes", {"add": 16, "multiply": 4})])
def test_elementwise_mapping_rejects_unknown_isa_meanings(spec, field, value):
    row = spec.software["elementwise_mappings"]["vpu_scalar"]
    edited = row | {"instruction": row["instruction"] | {field: value}}
    with pytest.raises(ValueError, match="selector or immediate disagrees"):
        replace(spec, software=spec.software | {"elementwise_mappings": {"vpu_scalar": edited}})


def test_empty_device_module_requires_real_host_only_source_and_automatic_bindings(spec, tmp_path):
    import json

    from merlin.contracts.io import write_design
    from merlin.oot.repository import composition, driver, scaffold
    from merlin.oot.repository.hooks import load, staged_pass_names

    design = write_design(spec, tmp_path / "spec")
    repo = tmp_path / "compiler"
    scaffold.create(repo, design=design, target=spec.name, flavor="xdsl", levels=None, input="merlin.placed",
                    host_compilation="merlin", accepts=("dispatch_elementwise",))
    plan = composition.resolve(repo)
    out = tmp_path / "out"
    out.mkdir()
    (out / "empty.mlir").write_text("module {}")
    record = {"schema": driver.COMPILE_SCHEMA, "abi": "merlin.c", "device_symbols": {},
              "stages": [{"level": level, "ir": "empty.mlir"} for level in plan.levels],
              "passes": staged_pass_names(load(repo, plan.manifest))}
    identity = ir.parse("module { func.func @forward(%x: tensor<4xi8>) -> tensor<4xi8> { return %x : tensor<4xi8> } }")
    outlined.stamp(identity, {spec.name: spec.sha256})
    host = ir.print_generic(identity)

    def check(source, value):
        (out / "compile.json").write_text(json.dumps(value))
        return driver.check_compile_record(plan, out, host_only=True, interface_text=source, design=design)

    assert check(host, record) == ""
    assert "no llvm" in check(host, record | {"device_symbols": {"0": "fake"}})
    assert "one distinct defined device symbol" in check(ir.print_generic(placed_chain(spec)), record)


def test_compile_record_independently_checks_group_coverage(spec, tmp_path):
    from dataclasses import asdict
    import json

    from merlin.contracts.io import write_design
    from merlin.oot.repository import composition, driver, scaffold

    path = write_design(spec, tmp_path / "spec")
    repo = tmp_path / "compiler"
    scaffold.create(repo, design=path, target=spec.name, flavor="xdsl", levels=None, input="merlin.placed",
                    host_compilation="merlin", accepts=("dispatch_elementwise",))
    plan = composition.resolve(repo)
    source = ir.print_generic(placed_chain(spec))
    bound = PlacedProgram(source, spec)
    selected = bound.bind_group((0, 1), "scalar_region")
    host, _ = bound.host_graph()
    out = tmp_path / "out"
    out.mkdir()
    (out / "host.mlir").write_text(host)
    # The record checker reads final assembly and checks real ABI against placed source.
    (out / "device.mlir").write_text("""
      module {
        llvm.func @scalar_region(%input: !llvm.ptr, %output: !llvm.ptr) {
          llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 33, x0, x0, x0", "~{memory}" : () -> ()
          llvm.return
        }
      }
    """)
    from merlin.oot.repository.hooks import load, staged_pass_names

    stages = [{"level": level, "ir": "device.mlir" if level == "llvm" else "stub.mlir"} for level in plan.levels]
    (out / "stub.mlir").write_text("module {}")
    record = {"schema": driver.COMPILE_SCHEMA, "stages": stages, "host_graph": "host.mlir",
              "abi": "merlin.c", "dispatch_lowerings": {}, "program_bindings": {},
              "passes": staged_pass_names(load(repo, plan.manifest)),
              "dispatch_groups": [{"indices": [0, 1], "symbol": "scalar_region"}]}
    file = out / "compile.json"

    def check(value):
        file.write_text(json.dumps(value))
        return driver.check_compile_record(plan, out, host_only=True, interface_text=source, design=path)

    assert check(record) == ""
    proof = json.loads((out / "program-schedule-lowering.json").read_text())
    expected = json.loads(json.dumps(asdict(selected) | {"symbol": "scalar_region"}))
    assert expected.pop("path") == []
    assert proof["groups"] == [expected]
    private, = proof["storage_obligations"]["scalar_region"]["private_values"]
    assert private["value"] in expected["omitted"] and private["readers"]
    assert "overlapping" in check(record | {"dispatch_groups": record["dispatch_groups"] * 2})
    assert "requires consecutive" in check(record | {"dispatch_groups": [{"indices": [0, 0], "symbol": "scalar_region"}]})
    assert "invalid group members" in check(record | {"dispatch_groups": [{"indices": [False, 1], "symbol": "scalar_region"}]})
    assert "canonical singleton indices" in check(record | {"program_bindings": {"01": "scalar_region"}})
    assert "assemble the verified LLVM" in check(record | {"artifact": "forward.o"})
    assert not (out / "program-schedule-lowering.json").is_file()

    incomplete = ir.parse(source)
    entry = ir.entry_function(incomplete)
    second = outlined.dispatches(incomplete)[1].function
    extra = second.clone()
    extra.sym_name = builtin.StringAttr("third")
    incomplete.body.block.add_op(extra)
    end = entry.body.block.last_op
    tensor_type, = end.operand_types
    call = func.CallOp("third", list(end.operands), [tensor_type])
    entry.body.block.insert_op_before(call, end)
    end.operands = list(call.results)
    source = ir.print_generic(incomplete)
    assert "every placed dispatch needs a device call" in check(record)


def _byte_sum(lines):
    typ, same = "tensor<2x3xi8>", "affine_map<(d0, d1) -> (d0, d1)>"
    return ir.entry_function(ir.parse(f"""func.func @f(%a: {typ}, %b: {typ}) -> {typ} {{
      %e = tensor.empty() : {typ}
      %r = linalg.generic {{indexing_maps = [{same}, {same}, {same}], iterator_types = ["parallel", "parallel"]}}
          ins(%a, %b : {typ}, {typ}) outs(%e : {typ}) {{
        ^bb0(%x: i8, %y: i8, %o: i8):
          %lo = arith.constant -128 : i16
          %hi = arith.constant 127 : i16
          %c = arith.constant 9 : i16
          %p = arith.extsi %x : i8 to i16
          %q = arith.extsi %y : i8 to i16
          {lines}
          linalg.yield %v : i8
      }} -> {typ}
      return %r : {typ}
    }}""")).body.block


CLAMP = "%l = arith.maxsi %s, %lo : i16\n%m = arith.minsi %l, %hi : i16\n%v = arith.trunci %m : i16 to i8"


@pytest.mark.parametrize("lines, offset", [
    (f"%s = arith.addi %p, %q : i16\n{CLAMP}", 0),
    (f"%t = arith.subi %p, %c : i16\n%s = arith.addi %q, %t : i16\n{CLAMP}", -9),
    (f"%s = arith.subi %p, %q : i16\n{CLAMP}", None),
    ("%v = arith.addi %x, %y : i8", None),  # wraps
    (f"%s = arith.addi %p, %q : i16\n{CLAMP.replace('%hi :', '%c :')}", None),
    (f"%u = arith.extsi %o : i8 to i16\n%s = arith.addi %p, %u : i16\n{CLAMP}", None),
])
def test_a_saturating_sum_is_recognized_by_its_value_not_its_spelling(lines, offset):
    if offset is None:
        with pytest.raises(InterfaceError):
            recognize(_byte_sum(lines))
    else:
        assert recognize(_byte_sum(lines)) == Sum("saturating_sum", offset, (2, 3))


def test_a_sum_is_outlined_before_fusion_and_bound_in_the_layout_its_operands_share():
    """The sum's reader would absorb it, and both operands are transposed: neither may cost host work."""
    to_nchw = "linalg.transpose ins({} : tensor<1x4x5x3xi8>) outs(%e : tensor<1x3x4x5xi8>) permutation = [0, 3, 1, 2]"
    same = "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>"

    def point(inputs, out, body):
        types = ", ".join(typ for _, typ in inputs)
        return (f"linalg.generic {{indexing_maps = [{', '.join([same] * (len(inputs) + 1))}], "
                f'iterator_types = ["parallel", "parallel", "parallel", "parallel"]}} '
                f"ins({', '.join(name for name, _ in inputs)} : {types}) outs(%{out} : tensor<1x3x4x5x{out}>) "
                f"{{ {body} }} -> tensor<1x3x4x5x{out}>")

    i8, i32 = "tensor<1x3x4x5xi8>", "tensor<1x3x4x5xi32>"
    source = f"""module {{ func.func @forward(%a: tensor<1x4x5x3xi8>, %b: tensor<1x4x5x3xi8>) -> tensor<1x3x4x5xf32> {{
      %e = tensor.empty() : {i8}
      %i8 = tensor.empty() : {i8}
      %i32 = tensor.empty() : {i32}
      %f32 = tensor.empty() : tensor<1x3x4x5xf32>
      %x = {to_nchw.format("%a")}
      %y = {to_nchw.format("%b")}
      %wx = {point([("%x", i8)], "i32", "^bb0(%p: i8, %o: i32): %w = arith.extsi %p : i8 to i32 linalg.yield %w : i32")}
      %wy = {point([("%y", i8)], "i32", "^bb0(%p: i8, %o: i32): %w = arith.extsi %p : i8 to i32 linalg.yield %w : i32")}
      %s = {point([("%wx", i32), ("%wy", i32)], "i32",
                  "^bb0(%p: i32, %q: i32, %o: i32): %w = arith.addi %p, %q : i32 linalg.yield %w : i32")}
      %n = {point([("%s", i32)], "i8", "^bb0(%p: i32, %o: i8): %lo = arith.constant -128 : i32 "
                  "%hi = arith.constant 127 : i32 %l = arith.maxsi %p, %lo : i32 %m = arith.minsi %l, %hi : i32 "
                  "%w = arith.trunci %m : i32 to i8 linalg.yield %w : i8")}
      %f = {point([("%n", i8)], "f32", "^bb0(%p: i8, %o: f32): %w = arith.sitofp %p : i8 to f32 linalg.yield %w : f32")}
      return %f : tensor<1x3x4x5xf32>
    }} }}"""
    design = load_design(GEMMINI)
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [design],
                             supports_region=lambda region: True, outlined=True)
    placed = PlacedProgram(lowered.text, design)
    contract, = placed.contracts()
    assert contract["elementwise"] == {"operation": "saturating_sum", "offset": 0, "shape": (1, 3, 4, 5), "relu": False}
    inputs = [np.random.default_rng(seed).integers(-128, 128, (1, 4, 5, 3), dtype=np.int8) for seed in (0, 1)]
    want = np.clip(inputs[0].astype(int) + inputs[1], -128, 127).transpose(0, 3, 1, 2)
    np.testing.assert_array_equal(evaluate(placed.module, inputs)[0], want)

    placed.bind(0, "run")
    host = ir.entry_function(ir.parse(placed.host_graph()[0]))
    call = next(op for op in host.walk() if isinstance(op, func.CallOp))
    assert [tuple(value.type.get_shape()) for value in call.operands] == [(1, 4, 5, 3)] * 3


def test_rectified_sum_needs_a_matching_accumulator_exit():
    from copy import deepcopy

    body = "%t = arith.addi %p, %q : i16\n%s = arith.subi %t, %c : i16\n%zero = arith.constant 0 : i16\n"
    found = recognize(_byte_sum(body + CLAMP.replace("%lo", "%zero")))
    assert found == Sum("saturating_sum", -9, (2, 3), relu=True)
    design = deepcopy(load_design(GEMMINI))
    assert mapping(design, "byte_sum", found)
    for bindings in design.software["readout_bindings"].values():
        for binding in bindings.values():
            binding.pop("relu_after_narrow", None)
    with pytest.raises(InterfaceError, match="activation"):
        mapping(design, "byte_sum", found)
    assert mapping(design, "byte_sum", replace(found, relu=False))
    with pytest.raises(InterfaceError, match="saturating sum"):
        recognize(_byte_sum(body + CLAMP.replace("%lo", "%c")))


def test_a_saturating_sum_needs_room_for_the_exact_sum():
    design = load_design(GEMMINI)
    with pytest.raises(ValueError, match="holds exact signed sums"):
        replace(design, software=design.software | {
            "elementwise_mappings": {"byte_sum": {"semantics": "byte_sum", "storage": "scratchpad"}}})


@pytest.mark.parametrize("size, stride, error", [(3, 2, None), (4, 2, "cannot store"), (3, 4, "cannot store")])
def test_a_pool_is_bound_in_the_layout_the_unit_reads(size, stride, error):
    from merlin.compiler.semantic.convolution import Window2D

    design = load_design(GEMMINI)
    window = Window2D((2, 9, 8, 5), (size, size), (stride, stride), (1, 1), (1, 1, 0, 2))
    if error:
        with pytest.raises(InterfaceError, match=error):
            pool_witness(design, "byte_pool", window)
        return
    text = pool_witness(design, "byte_pool", window)
    x = np.random.default_rng(0).integers(-128, 0, window.input_shape, dtype=np.int8)
    padded = np.pad(x, ((0, 0), (1, 0), (1, 2), (0, 0)), constant_values=-128)
    want = [[padded[:, i * 2:i * 2 + 3, j * 2:j * 2 + 3].max((1, 2)) for j in range(window.output_spatial[1])]
            for i in range(window.output_spatial[0])]
    np.testing.assert_array_equal(evaluate(ir.parse(text), [x])[0], np.array(want).transpose(2, 0, 1, 3))
    placed = PlacedProgram(text, design)
    assert placed.contracts()[0]["elementwise"]["window"] == asdict(window)
    placed.bind(0, "run")
    call = next(op for op in ir.parse(placed.host_graph()[0]).walk() if isinstance(op, func.CallOp))
    assert [value.type.get_shape() for value in call.operands] == [(2, 9, 8, 5), (2, 4, 5, 5)]


@pytest.mark.parametrize("transpose", [False, True])
def test_a_pool_captured_on_widened_integers_becomes_a_dispatch(transpose):
    design = load_design(GEMMINI)
    same = "affine_map<(n, c, y, x) -> (n, c, y, x)>"
    cast = """linalg.generic {{indexing_maps = [{0}, {0}], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
        ins({1} : tensor<{2}x{3}>) outs({4} : tensor<{2}x{5}>) {{ ^bb0(%i: {3}, %o: {5}):
          %n = arith.{6} %i : {3} to {5}
          linalg.yield %n : {5} }} -> tensor<{2}x{5}>""".format
    source = f"""module {{ func.func @forward(%x: tensor<1x2x6x6xi8>) -> tensor<1x2x3x3xi8> {{
      %e0 = tensor.empty() : tensor<1x2x6x6xi32>
      %k = tensor.empty() : tensor<3x3xi32>
      %e1 = tensor.empty() : tensor<1x2x3x3xi8>
      %low = arith.constant -2147483648 : i32
      %around = tensor.splat %low : tensor<1x2x8x8xi32>
      %start = tensor.splat %low : tensor<1x2x3x3xi32>
      %w = {cast(same, "%x", "1x2x6x6", "i8", "%e0", "i32", "extsi")}
      %pad = tensor.insert_slice %w into %around[0, 0, 1, 1] [1, 2, 6, 6] [1, 1, 1, 1]
          : tensor<1x2x6x6xi32> into tensor<1x2x8x8xi32>
      %m = linalg.generic {{indexing_maps = [affine_map<(n, c, y, x, i, j) -> (n, c, y * 2 + i, x * 2 + j)>,
          affine_map<(n, c, y, x, i, j) -> (i, j)>, affine_map<(n, c, y, x, i, j) -> (n, c, y, x)>],
          iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}}
          ins(%pad, %k : tensor<1x2x8x8xi32>, tensor<3x3xi32>) outs(%start : tensor<1x2x3x3xi32>) {{
        ^bb0(%i: i32, %u: i32, %o: i32):
          %n = arith.maxsi %i, %o : i32
          linalg.yield %n : i32 }} -> tensor<1x2x3x3xi32>
      %r = {cast(same, "%m", "1x2x3x3", "i32", "%e1", "i8", "trunci")}
      return %r : tensor<1x2x3x3xi8>
    }} }}"""
    if transpose:
        source = source.replace("-> tensor<1x2x3x3xi8> {", "-> tensor<1x3x3x2xi8> {", 1).replace(
            "return %r : tensor<1x2x3x3xi8>", """
            %dest = tensor.empty() : tensor<1x3x3x2xi8>
            %out = linalg.transpose ins(%r : tensor<1x2x3x3xi8>) outs(%dest : tensor<1x3x3x2xi8>)
                permutation = [0, 2, 3, 1]
            return %out : tensor<1x3x3x2xi8>""")
    plan = {"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate"}] if transpose else []}
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [design], plan,
                             supports_region=lambda region: True, outlined=True)
    if transpose:
        decision, = lowered.record["transforms"]
        assert decision["status"] == "declined" and decision["lost_routes"] == {"max_pool": 1}
        assert decision["input_sha256"] == decision["output_sha256"]
    placed = PlacedProgram(lowered.text, design)
    assert [row["elementwise"]["operation"] for row in placed.contracts()] == ["max_pool"]
    x = np.random.default_rng(0).integers(-128, 128, (1, 2, 6, 6), dtype=np.int8)
    np.testing.assert_array_equal(evaluate(placed.module, [x])[0], evaluate(ir.parse(source), [x])[0])


def _live_pack(design):
    """One tile exponent feeding one pack, with both results returned to the host."""
    tile = design.software["configuration"]["tile"]
    source = builtin.TensorType(builtin.bf16, (tile, tile))
    results = [builtin.TensorType(builtin.Float8E4M3FNType(), (tile, tile)), builtin.TensorType(builtin.i32, (1, 1))]
    body = func.FuncOp("forward", ([source], results))
    least, peak = emit_function(design, "peak_exponent", body.args[0])
    empty, codes = emit_function(design, "pack_scaled", body.args[0], peak.results[0])
    body.body.block.add_ops([least, peak, empty, codes, func.ReturnOp(codes.results[0], peak.results[0])])
    return FrontendProgram.from_prepared_ir("pack", ir.print_generic(builtin.ModuleOp([body])))


def _literal_pack(design, tile, code):
    source = builtin.TensorType(builtin.bf16, tile.shape)
    body = func.FuncOp("forward", ([source], [builtin.TensorType(builtin.Float8E4M3FNType(), tile.shape)]))
    *setup, codes = emit_function(design, "pack_fp8", body.args[0], code)
    body.body.block.add_ops([*setup, codes, func.ReturnOp(codes.results[0])])
    return evaluate(builtin.ModuleOp([body]), [tile])[0]


def _peak_tiles(side):
    """Zero, subnormal, and nonfinite tiles, then each power of two with its lower neighbor."""
    rng = np.random.default_rng(5)
    low = rng.integers(0, 0x80, (side, side), dtype=np.uint16) | (rng.integers(0, 2, (side, side), dtype=np.uint16) << 15)
    tiles = [np.zeros((side, side), np.uint16), np.full((side, side), 0x8000, np.uint16), low,
             np.full((side, side), 0x7f80, np.uint16), np.full((side, side), 0xffc1, np.uint16)]
    mixed = low.copy()
    mixed[::3] = [0x7f80, 0xff80, 0x7fc0, 0xffff] * (side // 4)
    mixed[1, 2] = 0xc2f7
    tiles.append(mixed)
    for peak in [1, 2, 0x7f, *range(0x80, 0x7f80, 0x80), 0x7f7f]:
        for word in {peak, max(peak - 1, 1)}:
            tile = rng.integers(0, word + 1, (side, side), dtype=np.uint16)
            tile[rng.integers(side), rng.integers(side)] = word | 0x8000
            tile[0, 0] = 0xff80 if word & 1 else 0x7fc0
            tiles.append(tile)
    return tiles


def test_live_pack_alone_is_placed_counted_and_exact():
    design = load_design(ATLAS)
    side = design.software["configuration"]["tile"]
    source = _live_pack(design)
    lowered = _place(source, design)
    # Grading calls a program with no dispatch host-only.
    assert lowered.placement["dispatches"] == 2
    assert [(row["kind"], row["placed"]) for row in lowered.placement["sites"]] == [("elementwise", design.name)] * 2
    placed = ir.parse(lowered.text)
    assert [row.mapping for row in outlined.dispatches(placed)] == ["peak_exponent", "pack_scaled"]
    refused = lower_prepared(source, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}}, outlined=True,
                             supports_region=lambda region: False)
    assert refused.placement["dispatches"] == 0

    for tile in _peak_tiles(side):
        expected = _expected_peak(tile)
        tile = tile.view(storage_dtype("bf16"))
        for module in (source.module, placed):
            codes, exponent = evaluate(module, [tile])
            assert exponent.tolist() == [[expected]]
            literal = _literal_pack(design, tile, min(max(expected, -127), 127) + 127)
            assert codes.tobytes() == literal.tobytes()


def test_live_pack_lanes_come_from_the_design_in_probes(monkeypatch):
    design = load_design(ATLAS)
    manifest = Manifest(design.name, "xdsl", "merlin.placed", (), (), "", (), outlined_dispatches=True)
    lanes = [name for name, row in design.software["elementwise_mappings"].items()
             for _ in design.numerics["elementwise"][row["semantics"]]["operations"]]
    arms = probe.draw(count=len(lanes), seed=3, kinds=("dispatch_elementwise",), unit=design.name,
                      manifest=manifest, design=ATLAS)
    drawn = {}
    for arm in arms:
        row, = PlacedProgram(arm.text, design).contracts()
        drawn[row["mapping"]] = row["elementwise"]["operation"], [str(t) for t in arm_types(arm.text)]
    assert drawn["peak_exponent"] == ("finite_peak_exponent", ["tensor<32x32xbf16>", "tensor<1x1xi32>"])
    assert drawn["pack_scaled"] == ("exponent_scaled_e4m3_rne",
                                    ["tensor<32x32xbf16>", "tensor<1x1xi32>", "tensor<32x32xf8E4M3FN>"])
    assert drawn["power_of_two"] == ("power_of_two_bf16", ["tensor<1x1xi32>", "tensor<1x1xi32>", "tensor<32x32xbf16>"])
    assert drawn["transpose"] == ("transpose_e4m3", ["tensor<32x32xf8E4M3FN>"] * 2)


def arm_types(text):
    entry = ir.entry_function(ir.parse(text))
    return [*entry.function_type.inputs, *entry.function_type.outputs]


@pytest.mark.parametrize(("change", "error"), [
    ({"numerics": ("peak_exponent", {"rounding": "nearest_even"})}, "elementwise numerical semantics"),
    ({"numerics": ("peak_exponent", {"reduction": "minimum"})}, "reduces to a maximum"),
    ({"numerics": ("pack_scaled", {"reduction": "maximum"})}, "reduces to a maximum"),
    ({"numerics": ("pack_scaled", {"output": "result"})}, "words of its record's width"),
    ({"numerics": ("pack_scaled", {"output": "absent"})}, "words of its record's width"),
    ({"numerics": ("pack_scaled", {"function": "absent"})}, "reads one 16-bit lane"),
    ({"numerics": ("pack_scaled", {"operations": ["add"]})}, "one distinct unary table operation"),
    ({"software": ("peak_exponent", {"result_shape": [1, 1]})}, "mapping fields"),
    ({"software": ("pack_scaled", {"instruction": {"id": "VNONE"}})}, "one explicit instruction"),
])
def test_malformed_live_pack_lanes_fail_at_design_load(change, error):
    design = load_design(ATLAS)
    (view, (name, fields)), = change.items()
    rows = design.numerics["elementwise"] if view == "numerics" else design.software["elementwise_mappings"]
    rows = rows | {name: rows[name] | fields}
    edited = ({"numerics": design.numerics | {"elementwise": rows}} if view == "numerics"
              else {"software": design.software | {"elementwise_mappings": rows}})
    with pytest.raises(ValueError, match=error):
        replace(design, **edited)


@pytest.mark.parametrize(("mapping", "operation", "wrong"), [
    ("peak_exponent", "finite_peak_exponent", "subnormal"), ("peak_exponent", "finite_peak_exponent", "finite"),
    ("pack_scaled", "exponent_scaled_e4m3_rne", "clamp"), ("pack_scaled", "exponent_scaled_e4m3_rne", "operand"),
])
def test_reloaded_live_pack_lanes_are_checked_again(mapping, operation, wrong):
    design = load_design(ATLAS)
    text = witness(design, mapping, operation, design.software["configuration"]["tile"])
    module = ir.parse(text)
    outlined.verify(module, [design])
    region, = outlined.dispatches(module)
    constants = {op.value.value.data: op for op in region.block.walk() if isinstance(op, arith.ConstantOp)
                 and isinstance(op.value, builtin.IntegerAttr)}
    if wrong == "operand":
        generic = next(op for op in region.block.ops if isinstance(op, GenericOp))
        generic.properties["indexing_maps"] = builtin.ArrayAttr([generic.indexing_maps.data[0]] * 3)
    else:
        old = constants[{"subnormal": 64, "finite": 255, "clamp": -127}[wrong]]
        old.properties["value"] = builtin.IntegerAttr(old.value.value.data + 1, builtin.i64)
    with pytest.raises(ValueError, match="does not match|exceeds the mapping|invalid standard MLIR"):
        outlined.verify(ir.parse(ir.print_generic(module)), [design])


def test_live_pack_keeps_an_exponent_the_host_rebuilt():
    design = load_design(ATLAS)
    side = design.software["configuration"]["tile"]
    scale = builtin.TensorType(builtin.i32, (1, 1))
    body = func.FuncOp("forward", ([builtin.TensorType(builtin.bf16, (side, side)), scale],
                                   [builtin.TensorType(builtin.Float8E4M3FNType(), (side, side))]))
    zero = arith.ConstantOp.from_int_and_width(0, builtin.IndexType())
    scalar = tensor.ExtractOp(body.args[1], [zero.result, zero.result], builtin.i32)
    rebuilt = tensor.SplatOp(scalar.result, [], scale)
    empty, codes = emit_function(design, "pack_scaled", body.args[0], rebuilt.result)
    body.body.block.add_ops([zero, scalar, rebuilt, empty, codes, func.ReturnOp(codes.results[0])])
    source = FrontendProgram.from_prepared_ir("pack", ir.print_generic(builtin.ModuleOp([body])))
    lowered = _place(source, design)
    # The splat is the exponent input of the region, not setup that hides it.
    assert lowered.placement["dispatches"] == 1
    assert [row.mapping for row in outlined.dispatches(ir.parse(lowered.text))] == ["pack_scaled"]


def test_a_lane_function_takes_the_parameter_that_its_record_declares():
    from merlin.compiler.interface import InterfaceError

    design = load_design(ATLAS)
    tile, cell = builtin.TensorType(builtin.bf16, (32, 32)), builtin.TensorType(builtin.i32, (1, 1))
    source, exponent, pair = Block(arg_types=[tile, cell, builtin.TensorType(builtin.i32, (1, 2))]).args
    for name, parameter in (("relu", 127), ("relu", exponent), ("pack_fp8", None), ("pack_fp8", 256),
                            ("pack_fp8", exponent), ("pack_scaled", None), ("pack_scaled", 3), ("pack_scaled", pair),
                            ("peak_exponent", source), ("peak_exponent", pair)):
        with pytest.raises(InterfaceError, match="expected"):
            emit_function(design, name, source, parameter)
    with pytest.raises(InterfaceError, match="declared format"):
        emit_function(design, "relu", exponent)
    side = 32, 32
    for name, lane, parameter, shape in (
            ("power_of_two", source, exponent, side), ("power_of_two", pair, exponent, side),
            ("power_of_two", exponent, None, side), ("power_of_two", exponent, pair, side),
            ("power_of_two", exponent, exponent, None), ("relu", source, None, side)):
        with pytest.raises(InterfaceError, match="expected"):
            emit_function(design, name, lane, parameter, shape=shape)


@pytest.mark.parametrize(("ports", "result", "output", "expression", "error"), [
    ([("x", 16, True)], [16, False], "result", "x", "reads one 16-bit lane"),
    ([("x", 16, False), ("y", 16, False)], [16, False], "result", "x", "reads one 16-bit lane"),
    ([("x", 16, False), ("y", 32, True), ("z", 8, False)], [16, False], "result", "x", "reads one 16-bit lane"),
    ([], [16, False], "result", "1", "reads one 16-bit lane"),
    ([("x", 32, True)], [16, False], "result", "x", "reads one 16-bit lane"),
    ([("x", 32, True), ("y", 32, True)], [16, False], "result", "x", "first argument in the declared format"),
    ([("x", 16, False)], [16, True], {"kind": "signed_integer", "bits": 16}, "x", "returns BF16, E4M3, or i32"),
    ([("x", 16, False)], [16, False], {"kind": "unsigned_integer", "bits": 16}, "x", "returns BF16, E4M3, or i32"),
    ([("x", 16, False)], [16, False], "result", "+".join(f"(x ^ {n})" for n in range(43)), "at most 128 different"),
])
def test_a_record_that_no_lane_could_hold_is_refused_at_design_load(ports, result, output, expression, error):
    design = load_design(ATLAS)
    formats = design.numerics["formats"]
    if isinstance(output, dict):
        formats, output = formats | {"other": output}, "other"
    row = design.numerics["elementwise"]["relu"] | {"function": "other", "output": output}
    with pytest.raises(ValueError, match=error):
        replace(design, numerics=design.numerics | {
            "formats": formats, "elementwise": design.numerics["elementwise"] | {"relu": row},
            "functions": design.numerics["functions"] | {"other": scalar("other", ports, result, expression)}})


def test_the_largest_record_that_loads_is_placed():
    design = load_design(ATLAS)
    # A select on a number costs three operations, its own and a comparison with zero.
    text = "x"
    for n in range(63):
        text = f"({text} if x else {n + 1})"
    record = scalar("relu", [("x", 16, False)], [16, False], f"{text} + 1")
    largest = replace(design, numerics=design.numerics | {"functions": design.numerics["functions"] | {"relu": record}})
    lane, = outlined.dispatches(ir.parse(witness(largest, "relu", "clear_negative_bf16", 32)))
    assert len(list(lane.block.walk())) > 80 and lane.mapping == "relu"


def _expected_peak(tile):
    """An independent reading of the largest finite word through float32, less the headroom of 8."""
    magnitude = (tile & 0x7fff).astype(np.uint32)
    finite = magnitude[(magnitude < 0x7f80) & (magnitude > 0)]
    return int(np.frexp((finite.max() << 16).view(np.float32))[1]) - 9 if finite.size else -1 << 31


def _power(total):
    """The BF16 word of a power of two, from the layout of the format."""
    if total > 127:
        return 0x7f80
    return total + 127 << 7 if total > -127 else 1 << total + 133 if total >= -133 else 0


@pytest.mark.parametrize("ports", [2, 1])
def test_a_power_of_two_fills_a_tile_from_every_sum_of_two_exponents(ports):
    design = load_design(ATLAS)
    side = design.software["configuration"]["tile"]
    tile, cell = builtin.TensorType(builtin.bf16, (side, side)), builtin.TensorType(builtin.i32, (1, 1))
    body = func.FuncOp("forward", ([cell] * ports, [tile]))
    ops = emit_function(design, "power_of_two", body.args[0], body.args[-1], shape=(side, side))
    body.body.block.add_ops([*ops, func.ReturnOp(ops[-1].results[0])])
    source = FrontendProgram.from_prepared_ir("power", ir.print_generic(builtin.ModuleOp([body])))
    placed = ir.parse(_place(source, design).text)
    assert [row.mapping for row in outlined.dispatches(placed)] == ["power_of_two"]
    absent = -1 << 31
    pairs = [(low, low) for low in (absent, *range(-141, 140), 2 ** 30 - 1, -2 ** 30)]
    if ports == 2:  # every sum from -282 to 278, an exponent of no value on either side, and a sum that wraps to -2
        pairs = [(e // 2, e - e // 2) for e in range(-282, 279)] + [(2 ** 31 - 1, 2 ** 31 - 1)]
        pairs += [pair for e in (-141, -8, 0, 119, absent) for pair in ((absent, e), (e, absent))]
    for pair in pairs:
        cells = [np.array([[e]], np.int32) for e in pair[:ports]]
        expected = _power((sum(0 if e == absent else e for e in pair) + 2 ** 31) % 2 ** 32 - 2 ** 31)
        for module in (source.module, placed) if pair[0] % 16 == 0 else (placed,):
            result, = evaluate(module, cells)
            assert set(result.view(np.uint16).flat) == {expected}, pair


def test_a_lane_that_fills_a_tile_reads_each_of_its_cells():
    from merlin.compiler.interface import InterfaceError
    from merlin.compiler.interface.unary import match

    design = load_design(ATLAS)
    block = Block(arg_types=[builtin.TensorType(builtin.i32, (1, 1))] * 2)
    ops = emit_function(design, "power_of_two", block.args[0], block.args[0], shape=(32, 32))
    block.add_ops([*ops, func.ReturnOp(ops[-1].results[0])])
    with pytest.raises(InterfaceError, match="differ from its operands"):
        match(block, "power_of_two_bf16")
    ops[-1].operands[1] = block.args[1]
    assert match(block, "power_of_two_bf16").shape == (32, 32)


@pytest.mark.parametrize(("name", "at"), [("pack_scaled", 1), ("peak_exponent", 1), ("power_of_two", 0), ("power_of_two", 1)])
def test_a_lane_whose_operand_holds_more_than_one_cell_is_refused(name, at):
    from merlin.compiler.interface import InterfaceError
    from merlin.compiler.interface.unary import match

    design = load_design(ATLAS)
    tile, cell = builtin.TensorType(builtin.bf16, (32, 32)), builtin.TensorType(builtin.i32, (1, 1))
    filled = name == "power_of_two"
    block = Block(arg_types=[cell if filled else tile, cell])
    ops = emit_function(design, name, *block.args, shape=(32, 32) if filled else None)
    block.add_ops([*ops, func.ReturnOp(ops[-1].results[0])])
    operation, = design.numerics["elementwise"][name]["operations"]
    assert match(block, operation).shape == (32, 32)
    for value in (block.args[at], *ops[-1].results[:name == "peak_exponent"]):
        Rewriter.replace_value_with_new_type(value, builtin.TensorType(builtin.i32, (2, 2)))
    with pytest.raises(InterfaceError, match="is one cell"):
        match(block, operation)


def _peak_chain(design, count, *, seeded):
    """The exponents of `count` tiles, each seeded with the one before it, and optionally a seed for the first."""
    tile = design.software["configuration"]["tile"]
    cell = builtin.TensorType(builtin.i32, (1, 1))
    inputs = [builtin.TensorType(builtin.bf16, (tile, tile))] * count + [cell] * seeded
    body = func.FuncOp("forward", (inputs, [cell] * count))
    ops, results, last = [], [], body.args[count] if seeded else None
    for source in body.args[:count]:
        new = emit_function(design, "peak_exponent", source, last)
        ops += new
        last = new[-1].results[0]
        results.append(last)
    body.body.block.add_ops([*ops, func.ReturnOp(*results)])
    return FrontendProgram.from_prepared_ir("peaks", ir.print_generic(builtin.ModuleOp([body])))


def _place(source, design):
    from types import SimpleNamespace

    capability = SimpleNamespace(accepts=("dispatch_elementwise",), dispatch_schedules=())
    return lower_prepared(source, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}}, outlined=True,
                          supports_region=lambda region: forms.supports_region(capability, region))


def test_seeded_peak_exponents_chain_to_the_common_maximum():
    design = load_design(ATLAS)
    side = design.software["configuration"]["tile"]
    source = _peak_chain(design, 3, seeded=False)
    lowered = _place(source, design)
    assert lowered.placement["dispatches"] == 3
    placed = ir.parse(lowered.text)
    rows = outlined.dispatches(placed)
    assert [row.mapping for row in rows] == ["peak_exponent"] * 3
    # Only the first lane starts from the least i32. Each later one reads the exponent before it.
    assert [len(row.function.function_type.inputs) for row in rows] == [1, 2, 2]
    tiles = _peak_tiles(side)
    held = set()
    for n in range(len(tiles)):
        chain = [tiles[(n + step) % len(tiles)] for step in (0, 7, 3)]
        own = [_expected_peak(tile) for tile in chain]
        expected = [max(own[:k + 1]) for k in range(3)]
        held.update(zip(own, expected))
        for module in (source.module, placed):
            exponents = evaluate(module, [tile.view(storage_dtype("bf16")) for tile in chain])
            assert [e.tolist() for e in exponents] == [[[value]] for value in expected]
    # A later tile raised the maximum, kept it, and an absent tile left it alone.
    assert any(a > b for a, b in held) is False and any(a < b for a, b in held) and any(a == b for a, b in held)
    assert any(a == -1 << 31 < b for a, b in held)


def test_peak_exponent_takes_a_seed_of_either_sign_on_tiles_that_hold_every_bf16_word():
    design = load_design(ATLAS)
    side = design.software["configuration"]["tile"]
    source = _peak_chain(design, 1, seeded=True)
    lowered = _place(source, design)
    assert lowered.placement["dispatches"] == 1
    placed = ir.parse(lowered.text)
    # Every BF16 word, 1,024 to a tile, each tile holding one binade or one kind of absent word.
    words = np.arange(65536, dtype=np.uint16).reshape(-1, side, side)
    words = np.concatenate([words, np.zeros((1, side, side), np.uint16), np.full((1, side, side), 0xffc1, np.uint16)])
    seen = set()
    for index, tile in enumerate(words):
        own = _expected_peak(tile)
        seeds = [-1 << 31, own - 1, own, own + 1, (2 ** 31 - 1, -200, -1, 0, 1, 127)[index % 6]]
        for seed in (s for s in seeds if -1 << 31 <= s < 1 << 31):
            for module in (source.module, placed) if index % 8 == 0 else (placed,):
                result, = evaluate(module, [tile.view(storage_dtype("bf16")), np.array([[seed]], np.int32)])
                assert result.tolist() == [[max(seed, own)]]
            seen.add((seed < 0, seed > own, own == -1 << 31))
    assert len(seen) == 7  # an absent tile has no smaller seed


@pytest.mark.parametrize("name", ["sum", "peak", "transpose", "table", "relu"])
def test_a_lane_with_an_operand_that_it_does_not_read_is_refused(name):
    from merlin.compiler.interface import InterfaceError
    from merlin.compiler.interface.unary import match

    design = load_design(ATLAS)
    rows, side = design.numerics["elementwise"], design.software["configuration"]["tile"]
    if name == "table":
        name = next(key for key, row in rows.items() if row["rounding"] == "table")
    row = rows[name]
    operation, = row["operations"]
    tile = builtin.TensorType(builtin.Float8E4M3FNType() if name == "transpose" else builtin.bf16, (side, side))

    def body(*types):
        block = Block(arg_types=types)
        ops = (emit_function(design, name, block.args[0]) if row["rounding"] == "function" else
               emit(block.args[0], operation, nan=row.get("nan"),
                    table=reference_table(row) if row["rounding"] == "table" else None))
        block.add_ops([*ops, func.ReturnOp(ops[-1].results[0])])
        return block

    assert match(body(tile), operation).operation == operation
    for extra in (tile, builtin.TensorType(builtin.i32, (1, 1))):
        with pytest.raises(InterfaceError):
            match(body(tile, extra), operation)


@pytest.mark.parametrize("wrong", ["minimum", "bias", "no seed"])
def test_a_wrong_seeded_peak_exponent_is_refused(wrong):
    from merlin.compiler.interface import InterfaceError
    from merlin.compiler.interface.elementwise import mapping
    from merlin.compiler.interface.unary import match

    design = load_design(ATLAS)
    side = design.software["configuration"]["tile"]
    tile, cell = builtin.TensorType(builtin.bf16, (side, side)), builtin.TensorType(builtin.i32, (1, 1))

    def body():
        block = Block(arg_types=[tile, cell])
        peak, = emit_function(design, "peak_exponent", block.args[0], block.args[1])
        block.add_ops([peak, func.ReturnOp(peak.results[0])])
        return block, peak

    block, peak = body()
    declared = match(block, "finite_peak_exponent")
    assert declared.reduction == "maximum"
    values = [np.full((side, side), 0x4000, np.uint16).view(storage_dtype("bf16")), np.array([[-9]], np.int32)]
    good, = evaluate(builtin.ModuleOp([func.FuncOp("f", ([tile, cell], [cell]), Region(block))]), values)
    assert good.tolist() == [[-7]]  # 2.0 lies above the seed
    block, peak = body()
    inner = peak.body.block
    if wrong == "minimum":
        old = next(op for op in inner.ops if isinstance(op, arith.MaxSIOp))
        Rewriter.replace_op(old, arith.MinSIOp(*old.operands))
    elif wrong == "bias":
        old = next(op for op in inner.ops if isinstance(op, arith.ConstantOp) and op.value.value.data == 142)
        old.properties["value"] = builtin.IntegerAttr(141, builtin.i64)
    else:
        # The seed is an argument that the reduction no longer starts from.
        least, plain = emit_function(design, "peak_exponent", block.args[0])
        block.insert_ops_before([least, plain], peak)
        block.last_op.operands = [plain.results[0]]
        block.erase_op(peak)
    if wrong != "bias":
        with pytest.raises(InterfaceError, match="loops|integer arithmetic"):
            match(block, "finite_peak_exponent")
    else:
        # Without the design a changed function is only another function. The design refuses it.
        changed = match(block, "finite_peak_exponent")
        assert changed.sha256 != declared.sha256
        with pytest.raises(InterfaceError, match="numerical limits"):
            mapping(design, "peak_exponent", changed)
    if wrong in ("minimum", "bias"):
        # The wrong lane also computes a different exponent, so the refusal is not only about its spelling.
        bad, = evaluate(builtin.ModuleOp([func.FuncOp("f", ([tile, cell], [cell]), Region(block))]), values)
        assert bad.tolist() != good.tolist()


def _packed_transpose(shape):
    """A literal pack whose codes one transpose reads."""
    source = builtin.TensorType(builtin.bf16, shape)
    body = func.FuncOp("forward", ([source], [builtin.TensorType(builtin.Float8E4M3FNType(), shape[::-1])]))
    *setup, codes = emit_function(load_design(ATLAS), "pack_fp8", body.args[0], 127)
    turned = emit(codes.results[0], "transpose_e4m3")
    body.body.block.add_ops([*setup, codes, *turned, func.ReturnOp(turned[1].results[0])])
    return FrontendProgram.from_prepared_ir("transpose", ir.print_generic(builtin.ModuleOp([body])))


def test_tile_transpose_is_placed_apart_from_its_pack_and_moves_every_code():
    design = load_design(ATLAS)
    side = design.software["configuration"]["tile"]
    source = _packed_transpose((side, side))
    lowered = _place(source, design)
    placed = ir.parse(lowered.text)
    assert [row.mapping for row in outlined.dispatches(placed)] == ["pack_fp8", "transpose"]
    rng = np.random.default_rng(11)
    for shape, modules in (((side, side), (source.module, placed)), ((24, 40), (_packed_transpose((24, 40)).module,))):
        tile = rng.integers(0, 1 << 16, shape, dtype=np.uint16).view(storage_dtype("bf16"))
        codes = np.asarray(_literal_pack(design, tile, 127)).view(np.uint8)
        assert not np.array_equal(codes, codes.T)
        for module in modules:
            assert np.array_equal(np.asarray(evaluate(module, [tile])[0]).view(np.uint8), codes.T)


@pytest.mark.parametrize("wrong", ["identity", "twice"])
def test_reloaded_tile_transpose_is_checked_again(wrong):
    design = load_design(ATLAS)
    module = ir.parse(witness(design, "transpose", "transpose_e4m3", design.software["configuration"]["tile"]))
    outlined.verify(module, [design])
    region, = outlined.dispatches(module)
    generic = next(op for op in region.block.ops if isinstance(op, GenericOp))
    if wrong == "identity":
        generic.properties["indexing_maps"] = builtin.ArrayAttr([generic.indexing_maps.data[1]] * 2)
    else:
        again = emit(generic.results[0], "transpose_e4m3")
        region.block.insert_ops_after(again, generic)
        region.block.last_op.operands = again[1].results
    with pytest.raises(ValueError, match="does not match"):
        outlined.verify(ir.parse(ir.print_generic(module)), [design])


def test_only_a_tile_transpose_reads_e4m3_codes():
    from merlin.compiler.interface import InterfaceError

    codes, lanes = (Block(arg_types=[builtin.TensorType(element, (32, 32))]).args[0]
                    for element in (builtin.Float8E4M3FNType(), builtin.bf16))
    for source, operation in ((lanes, "transpose_e4m3"), (codes, "row_max_total_broadcast"), (codes, "square")):
        with pytest.raises(InterfaceError, match="a unary lane reads a BF16 tensor, and a transpose reads E4M3 codes"):
            emit(source, operation)
    with pytest.raises(InterfaceError, match="unexpected unary table or parameter"):
        emit(codes, "transpose_e4m3", nan=0x7fc0)
    design = load_design(ATLAS)
    for name, fmt in (("transpose", "result"), ("relu", "operand"), ("peak_exponent", "operand")):
        rows = design.numerics["elementwise"]
        with pytest.raises(ValueError, match="supported BF16 lane operations"):
            replace(design, numerics=design.numerics | {"elementwise": rows | {name: rows[name] | {"format": fmt}}})


@pytest.mark.parametrize("name", ["relu", "pack_fp8", "pack_scaled", "peak_exponent", "power_of_two"])
def test_a_lane_function_with_one_changed_constant_is_refused_with_its_design(name):
    design = load_design(ATLAS)
    row = design.numerics["elementwise"][name]
    text = witness(design, name, *row["operations"], design.software["configuration"]["tile"])
    lane, = outlined.dispatches(ir.parse(text))
    good = lane.elementwise()
    count = sum(isinstance(op, arith.ConstantOp) for op in lane.block.last_op.prev_op.body.block.ops)
    assert count > 1
    for index in range(count):
        module = ir.parse(text)
        lane, = outlined.dispatches(module)
        old = [op for op in lane.block.last_op.prev_op.body.block.ops if isinstance(op, arith.ConstantOp)][index]
        old.properties["value"] = builtin.IntegerAttr(old.value.value.data + 1, builtin.i64)
        changed = ir.print_generic(module)
        # Nothing but the design knows the function, so without it the lane is only another one.
        other, = outlined.dispatches(ir.parse(changed))
        assert other.elementwise().sha256 != good.sha256
        with pytest.raises(ValueError, match="numerical limits"):
            PlacedProgram(changed, design)


def _expected_codes(words, exponent):
    """An independent reading of the pack: divide by the scale in float64 and round to four significant bits, ties to even."""
    with np.errstate(invalid="ignore"):  # signaling NaN words
        values = (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    fraction, power = np.frexp(np.where(np.isfinite(values), np.abs(values), 1))
    size = np.where(np.isinf(values), np.inf, np.ldexp(np.rint(fraction * 16), power - 4 - exponent))
    fraction, power = np.frexp(np.minimum(size, 448))
    codes = ((power + 6) * 8 + fraction * 16 - 8).astype(np.int64) | words.astype(np.int64) >> 8 & 128
    return np.where((words & 0x7f80 == 0) | np.isnan(values) | (size < 2**-6), 0, codes)


def test_the_atlas_lane_functions_equal_an_independent_reading_of_every_word():
    design = load_design(ATLAS)
    # Without its reduction the peak exponent gives the exponent of each word.
    rows = design.numerics["elementwise"]
    alone = {key: value for key, value in rows["peak_exponent"].items() if key != "reduction"}
    design = replace(design, numerics=design.numerics | {"elementwise": rows | {"peak_exponent": alone}})
    words = np.arange(1 << 16, dtype=np.uint16).reshape(256, 256)

    def lanes(name, *parameter):
        element = builtin.TensorType(builtin.i32, (1, 1))
        body = Block(arg_types=[builtin.TensorType(builtin.bf16, words.shape), *[element] * (name == "pack_scaled")])
        ops = emit_function(design, name, body.args[0], *(body.args[1:] or parameter))
        body.add_ops([*ops, func.ReturnOp(ops[-1].results[0])])
        entry = func.FuncOp("f", (body.arg_types, ops[-1].result_types), Region(body))
        cells = [np.array([[value]], np.int32) for value in parameter] if name == "pack_scaled" else []
        return np.asarray(evaluate(builtin.ModuleOp([entry]), [words.view(storage_dtype("bf16")), *cells])[0])

    assert np.array_equal(lanes("relu").view(np.uint16), np.where(words >> 15, 0, words))
    finite = (words & 0x7f80 != 0x7f80) & (words & 0x7fff != 0)
    powers = np.frexp((words.astype(np.uint32) << 16).view(np.float32))[1] - 9
    assert np.array_equal(lanes("peak_exponent"), np.where(finite, powers, -1 << 31))
    for code in (0, 1, 100, 127, 128, 253, 254, 255):
        assert np.array_equal(lanes("pack_fp8", code).view(np.uint8), _expected_codes(words, min(code, 254) - 127)), code
    for exponent in (-1 << 31, -134, -128, -127, -126, -3, 0, 126, 127, 128, 134, (1 << 31) - 1):
        codes = _expected_codes(words, min(max(exponent, -127), 127))
        assert np.array_equal(lanes("pack_scaled", exponent).view(np.uint8), codes), exponent


def test_packs_that_share_an_empty_tensor_or_a_literal_are_all_placed():
    design = load_design(ATLAS)
    tile, codes = builtin.TensorType(builtin.bf16, (32, 32)), builtin.TensorType(builtin.Float8E4M3FNType(), (32, 32))
    body = func.FuncOp("forward", ([tile] * 3, [codes] * 3))
    lanes = [emit_function(design, "pack_fp8", x, code) for x, code in zip(body.args, (127, 123, 123))]
    # The first empty tensor precedes the later literal, and the later packs share both.
    for literal, empty, lane in lanes[1:]:
        lane.operands = [lane.inputs[0], lanes[1][0].results[0], lanes[0][1].results[0]]
    literal, empty, first = lanes[0]
    body.body.block.add_ops([literal, empty, first, lanes[1][0], lanes[1][2], lanes[2][2],
                             func.ReturnOp(*(lane[2].results[0] for lane in lanes))])
    source = FrontendProgram.from_prepared_ir("packs", ir.print_generic(builtin.ModuleOp([body])))
    placed = outlined.dispatches(ir.parse(_place(source, design).text))
    assert [(row.mapping, row.elementwise().scale_code) for row in placed] == [
        ("pack_fp8", 127), ("pack_fp8", 123), ("pack_fp8", 123)]


@pytest.mark.parametrize("wrong", ["float", "outer", "loops", "literal"])
def test_a_malformed_lane_function_is_refused_without_a_design(wrong):
    design = load_design(ATLAS)
    module = ir.parse(witness(design, "pack_fp8", "scaled_e4m3_rne", design.software["configuration"]["tile"]))
    lane, = outlined.dispatches(module)
    generic = lane.block.last_op.prev_op
    first = generic.body.block.first_op
    if wrong == "float":
        generic.body.block.insert_op_before(arith.ExtFOp(generic.body.block.args[0], builtin.f32), first)
    elif wrong == "outer":
        outside = arith.ConstantOp.from_int_and_width(3, builtin.i64)
        lane.block.insert_op_before(outside, generic)
        old = next(op for op in generic.body.block.ops if isinstance(op, arith.ConstantOp))
        old.result.replace_all_uses_with(outside.result)
        generic.body.block.erase_op(old)
    elif wrong == "loops":
        generic.properties["indexing_maps"] = builtin.ArrayAttr([generic.indexing_maps.data[0]] * 3)
    else:
        code = generic.inputs[1].owner
        pair = builtin.TensorType(builtin.i8, (1, 2))
        code.properties["value"] = builtin.DenseIntOrFPElementsAttr.from_list(pair, [127, 127])
    with pytest.raises(ValueError):
        lane.elementwise()
