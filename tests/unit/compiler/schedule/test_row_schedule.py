"""Exact row bodies survive automatic placement and verification."""

from pathlib import Path

import numpy as np
import pytest

from merlin.verification.row_programs import RowPrograms
from xdsl.dialects import arith, builtin, func
from xdsl.ir import Block

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.elementwise import mapping, recognize
from merlin.compiler.interface.unary import emit
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.verification.reference import evaluate, storage_dtype


SPEC = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"


@pytest.mark.parametrize("name", ["peak", "sum"])
def test_row_mapping(name):
    design = load_design(SPEC)
    mapping = design.software["elementwise_mappings"][name]
    assert mapping["instruction"]["id"] == {"peak": "VREDMAX_ROW_BF16", "sum": "VREDSUM_ROW_BF16"}[name]
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    f = func.FuncOp("forward", ([tile], [tile]))
    operation, = design.numerics["elementwise"][name]["operations"]
    empty, op = emit(f.args[0], operation, nan=design.numerics["elementwise"][name].get("nan"))
    f.body.block.add_ops([empty, op, func.ReturnOp(*op.results)])
    source = FrontendProgram.from_prepared_ir(name, ir.print_generic(builtin.ModuleOp([f])))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
    dispatch, = outlined.dispatches(module)
    assert dispatch.elementwise().operation == operation
    assert dispatch.call.result_types == (tile,)

    data = np.zeros((32, 32), dtype=storage_dtype("bf16"))
    # ((2^30 + 1) + (-2^30 + 1)) = 0. Left folding gives 1.
    data[0, :4] = [2**30, 1, -(2**30), 1]
    data[1, :4] = [2**30, -(2**30), 1, 1]
    data[2, :] = -0.
    data[3, 0] = -0.
    data[4, :3].view(np.uint16)[:] = [0xffc1, 0x7fc1, 0x7fc2]
    data[5, :3] = [1, 2**-8, 2**-8]
    data[6, 31] = -2
    with np.errstate(invalid="ignore"):
        actual, = evaluate(module, [data])
    expected = ([0, 0x4000, 0x8000, 0, 0x7fc0, 0x3f81, 0xc000] if name == "sum"
                else [0x4e80, 0x4e80, 0x8000, 0, 0x7fc2, 0x3f80, 0])
    np.testing.assert_array_equal(actual.view(np.uint16), np.repeat([expected + [0] * 25], 32, axis=0).T)

    if name == "sum":
        first, second, *_ = (op for op in dispatch.block.walk() if isinstance(op, arith.AddfOp))
        left, right = (first.lhs, second.lhs), (first.rhs, second.rhs)
        first.set_operands(left)
        second.set_operands(right)
        wrong, = evaluate(module, [data])
        assert wrong[0, 0] == 2
        with pytest.raises(ValueError):
            outlined.verify(module, [design])
    mapping["columns"] = 24
    with pytest.raises(ValueError, match="power-of-two width"):
        design.validate()


@pytest.mark.parametrize("name", ["peak", "sum"])
def test_row_body_has_the_width_of_its_mapping(name):
    design = load_design(SPEC)
    row = design.numerics["elementwise"][name]

    def body(width):
        block = Block(arg_types=[builtin.TensorType(builtin.bf16, (32, width))])
        empty, op = emit(block.args[0], *row["operations"], nan=row.get("nan"))
        block.add_ops([empty, op, func.ReturnOp(*op.results)])
        return recognize(block)

    mapping(design, name, body(32))
    with pytest.raises(InterfaceError, match="mapping's shape"):
        mapping(design, name, body(16))
    with pytest.raises(InterfaceError, match="power-of-two row width"):
        body(24)


def test_residual_add_places_two_independent_tiles_on_the_truncating_adder():
    evaluate_row = RowPrograms(load_design(SPEC)).evaluate
    from merlin.compiler.interface.elementwise import emit_binary

    design = load_design(SPEC)
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    f = func.FuncOp("forward", ([tile, tile], [tile]))
    empty, add = emit_binary(design.numerics["elementwise"]["bias"], *f.args)
    f.body.block.add_ops([empty, add, func.ReturnOp(*add.results)])
    source = FrontendProgram.from_prepared_ir("residual_add", ir.print_generic(builtin.ModuleOp([f])))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
    dispatch, = outlined.dispatches(module)
    assert dispatch.call.operand_types == (tile, tile)
    assert dispatch.mapping == "bias" and dispatch.elementwise().rounding == "truncate"
    assert design.software["elementwise_mappings"][dispatch.mapping]["instruction"]["id"] == "VADD_BF16"

    # Penguin 6184baa. The first sum would be 0x3f81 with nearest-even rounding.
    x = np.full((32, 32), 0x3f80, np.uint16)
    y = np.zeros_like(x)
    y[:4, 0] = [0x3bc0, 0x3f80, 0xffc1, 0xbf80]
    expected = x.copy()
    expected[:4, 0] = [0x3f80, 0x4000, 0x7fc0, 0]
    actual, = evaluate(module, [a.view(storage_dtype("bf16")) for a in (x, y)])
    np.testing.assert_array_equal(actual.view(np.uint16), expected)
    np.testing.assert_array_equal(evaluate_row("residual_add", x, residual=y), expected)
    with pytest.raises(ValueError, match="expects inputs"):
        evaluate_row("residual_add", x, other=y)


@pytest.mark.parametrize("name", ["sigmoid", "silu", "gelu_tanh", "rms_norm", "layer_norm", "softmax",
                                  "phase", "residual_add"])
def test_row_program(name):
    rows = RowPrograms(load_design(SPEC))
    from merlin.compiler.interface.rows import emit_rows

    design = load_design(SPEC)
    program = design.software["row_programs"][name]
    data = np.random.default_rng(1).normal(size=(32, 32)).astype(storage_dtype("bf16"))
    args, tensors, kwargs = [], [], {}
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    for key in program["inputs"]:
        if key in ("inv_n", "epsilon"):
            args.append(int(rows.bits(1 / 32 if key == "inv_n" else 1e-6)))
            if key == "epsilon":
                kwargs[key] = 1e-6
        else:
            if tensors:
                kwargs[key] = data.view(np.uint16)
            tensors.append(data)
            args.append(None)
    f = func.FuncOp("forward", ([tile] * len(tensors), [tile]))
    inputs = iter(f.args)
    ops = emit_rows(design, program, *(next(inputs) if x is None else x for x in args))
    f.body.block.add_ops([*ops, func.ReturnOp(*ops[-1].results)])
    source = FrontendProgram.from_prepared_ir(name, ir.print_generic(builtin.ModuleOp([f])))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
    calls = outlined.dispatches(module)
    mappings = design.software["elementwise_mappings"]
    assert [mappings[d.mapping]["instruction"]["id"] for d in calls] == [s[1] for s in program["stages"]]
    assert outlined.verify(module, [design])["host_ops"] == 0
    actual, = evaluate(module, tensors)
    np.testing.assert_array_equal(actual.view(np.uint16), rows.evaluate(name, data.view(np.uint16), **kwargs))


@pytest.mark.parametrize("name, width", [("rms_norm", 40), ("layer_norm", 72), ("softmax", 24), ("softmax", 72)])
def test_spelled_row_program_places_a_row_over_several_tiles(name, width):
    rows = RowPrograms(load_design(SPEC))
    from merlin.compiler.interface.rows import emit_rows

    design = load_design(SPEC)
    spelled = rows.span(name, width)
    count = -(-width // 32)
    scalars = {} if name == "softmax" else {"epsilon": 1e-6}
    data = np.zeros((32, 32 * count), dtype=np.uint16)
    data[:, :width] = rows.bits(np.random.default_rng(2).normal(size=(32, width)).astype(np.float32))
    data[1, :width] = 0x8000
    data[2, 3] = 0x7f80
    tiles = [data[:, 32 * i:32 * i + 32] for i in range(count)] + [rows.lanes()]
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    f = func.FuncOp("forward", ([tile] * len(tiles), [tile] * count))
    ops = emit_rows(design, spelled, *f.args, *(int(rows.bits(v)) for v in scalars.values()))
    values = {stage: op.results[0] for (stage, *_), op in zip(spelled["stages"], ops[1::2], strict=True)}
    f.body.block.add_ops([*ops, func.ReturnOp(*(values[v] for v in spelled["outputs"]))])
    source = FrontendProgram.from_prepared_ir(name, ir.print_generic(builtin.ModuleOp([f])))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
    assert len(outlined.dispatches(module)) == len(spelled["stages"])
    assert outlined.verify(module, [design])["host_ops"] == 0
    actual = evaluate(module, [t.view(storage_dtype("bf16")) for t in tiles])
    named = {f"x{i}": t for i, t in enumerate(tiles[:-1])}
    expected = rows.evaluate(spelled, named.pop("x0"), lanes=tiles[-1], **scalars, **named)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a.view(np.uint16), np.broadcast_to(b, (32, 32)))
    logical = np.concatenate([a.view(np.uint16) for a in actual], axis=1)[:, :width]
    np.testing.assert_array_equal(logical, rows.evaluate(name, data[:, :width], **scalars))


def _hard_rows(rng, width):
    rows = RowPrograms(load_design(SPEC))

    w = rows.bits(rng.normal(scale=3, size=(32, width)).astype(np.float32))
    w[1] = rng.integers(0, 65536, width)  # every encoding class
    w[2], w[3] = 0x8000, 0
    w[4] = rows.bits(np.full(width, 1e20, np.float32))  # squares overflow
    w[5], w[6], w[7] = w[0], w[0], w[0]
    w[5, width // 2], w[6, 0], w[7, -1] = 0x7f80, 0xff80, 0x7fc0
    w[8] = rows.bits(rng.normal(loc=3e19, scale=1e17, size=width).astype(np.float32))  # mean near overflow
    w[9] = rows.bits(rng.normal(scale=1e38, size=width).astype(np.float32))  # partial sums overflow
    w[10], w[10, -1] = 0x8000, 0
    w[11] = rng.integers(0x8000, 0x8100, width)  # negative subnormals and -0
    return w.astype(np.uint16)


@pytest.mark.parametrize("name, scalars", [
    ("rms_norm", {"epsilon": 1e-5}), ("layer_norm", {"epsilon": 1e-6}), ("softmax", {})])
@pytest.mark.parametrize("width", [2, 31, 33, 100, 1056])
def test_spelled_row_matches_the_logical_row_on_hard_words(name, scalars, width):
    rows = RowPrograms(load_design(SPEC))

    data = _hard_rows(np.random.default_rng(width), width)
    spelled = rows.span(name, width)
    count = -(-width // 32)
    padded = np.zeros((32, 32 * count), dtype=np.uint16)
    padded[:, :width] = data
    tiles = {f"x{i}": padded[:, 32 * i:32 * i + 32] for i in range(count)}
    if "lanes" in spelled["inputs"]:
        tiles["lanes"] = rows.lanes()
    outputs = rows.evaluate(spelled, tiles.pop("x0"), **scalars, **tiles)
    actual = np.concatenate([np.broadcast_to(o, (32, 32)) for o in outputs], axis=1)[:, :width]
    np.testing.assert_array_equal(actual, rows.evaluate(name, data, **scalars))


@pytest.mark.parametrize("name, width, reason", [
    ("layer_norm", 1, "sign of zero"), ("silu", 40, "reduces no row"), ("cumsum", 33, "one tile")])
def test_spelled_row_refuses_a_row_it_cannot_spell(name, width, reason):
    rows = RowPrograms(load_design(SPEC))

    with pytest.raises(ValueError, match=reason):
        rows.span(name, width)


@pytest.mark.parametrize("width", [1, 2, 31, 32])
def test_spelled_cumsum_adds_each_prefix_pairwise_and_rounds_once(width):
    rows = RowPrograms(load_design(SPEC))

    data = np.zeros((32, 32), dtype=np.uint16)
    data[:, :width] = rows.bits(np.random.default_rng(width).normal(scale=9, size=(32, width)).astype(np.float32))
    actual, = rows.evaluate(rows.span("cumsum", width), data, lanes=rows.lanes())
    for lane in range(width):
        total = rows.wide(np.where(np.arange(32) <= lane, data, 0))
        while total.shape[1] > 1:
            total = total[:, ::2] + total[:, 1::2]
        np.testing.assert_array_equal(actual[:, lane], rows.bits(total)[:, 0])


def test_row_program_requires_complete_tiles_and_unique_mappings():
    from merlin.compiler.interface.rows import emit_rows

    design = load_design(SPEC)
    silu = design.software["row_programs"]["silu"]
    for shape, dtype in [((16, 32), builtin.bf16), ((32, 32), builtin.f32)]:
        f = func.FuncOp("forward", ([builtin.TensorType(dtype, shape)], []))
        with pytest.raises(InterfaceError, match="complete BF16 tile"):
            emit_rows(design, silu, *f.args)
    mappings = design.software["elementwise_mappings"]
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    f = func.FuncOp("forward", ([tile], []))
    mappings["another"] = mappings["subtract"]
    with pytest.raises(InterfaceError, match="one complete tile mapping"):
        emit_rows(design, silu, *f.args)


def test_generated_row_program_is_checked_like_a_declared_one():
    from merlin.compiler.interface.rows import emit_rows

    design = load_design(SPEC)
    f = func.FuncOp("forward", ([builtin.TensorType(builtin.bf16, (32, 32))], []))
    for stage in (["out", "missing", "x"], ["out", "VEXP", "y"]):
        with pytest.raises(ValueError, match="invalid row stage or undefined operand"):
            emit_rows(design, {"inputs": ["x"], "stages": [stage]}, *f.args)
    program = {"inputs": ["x"], "stages": [["out", "VEXP", "x"]]}
    with pytest.raises(InterfaceError, match="expected 1 row inputs, got 0"):
        emit_rows(design, program)
    row, = (row for row in design.isa["instructions"] if row["id"] == "VEXP")
    row["compiler_use"] = {"policy": "forbidden", "reason": "test"}
    with pytest.raises(ValueError, match="row program uses a forbidden instruction"):
        emit_rows(design, program, *f.args)


def test_binary_lane_checks_the_graph_and_the_literal_side():
    from merlin.compiler.interface.elementwise import emit_binary, recognize

    tile = builtin.TensorType(builtin.bf16, (32, 32))
    f = func.FuncOp("forward", ([tile], [tile]))
    empty, op = emit_binary(load_design(SPEC).numerics["elementwise"]["subtract"], 0xc300, f.args[0])
    f.body.block.add_ops([empty, op, func.ReturnOp(*op.results)])
    decoded = recognize(f.body.block)
    assert (decoded.immediate_bits, decoded.immediate_index) == (0xc300, 0)
    op.properties["doc"] = builtin.StringAttr("multiply")
    with pytest.raises(InterfaceError, match="declared arithmetic"):
        recognize(f.body.block)
