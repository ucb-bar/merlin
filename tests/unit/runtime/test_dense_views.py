"""Views borrow the backing pointer of a device result or graph input through the authored call ABI."""

import shutil
import subprocess

import pytest
from xdsl.dialects.builtin import ModuleOp, StringAttr, TensorType, i32
from xdsl.dialects.tensor import CollapseShapeOp, EmptyOp, ExpandShapeOp, ExtractSliceOp

from merlin.runtime.abi import Param
from merlin.runtime.dense_views import forward_affine_views
from merlin.runtime.graph import assemble_regions, link_regions
from merlin.runtime.static import static_driver
from merlin.runtime.view_map import dense_strides


def _dense(reader, slot, base, offset, shape, strides):
    return offset == 0 and strides == dense_strides(shape)


def _dense_or_offset(reader, slot, base, offset, shape, strides):
    return strides == dense_strides(shape)


def _row(key, target, reads, writes):
    return dict(key=key, target=target, reads=reads, writes=writes, intrinsic=target == "device")


def _placed_view(*, producer="device", consumer="device", public_view=False, stride=1):
    base_type = TensorType(i32, (2, 2))
    flat_type = TensorType(i32, (4,))
    base = EmptyOp((), base_type)
    flat = CollapseShapeOp(operands=[base], result_types=[flat_type],
                           properties={"reassociation": _reassociation([0, 1])})
    flat.attributes["prov.aten"] = StringAttr("aten.flatten.using_ints")
    view = ExtractSliceOp(base if stride != 1 else flat, [0, 0] if stride != 1 else [0],
                          [2, 2] if stride != 1 else [4], [stride, 1] if stride != 1 else [1],
                          base_type if stride != 1 else flat_type)
    view.attributes["prov.aten"] = StringAttr("aten.slice.Tensor")
    other, out = EmptyOp((), flat_type), EmptyOp((), flat_type)
    ops = dict(make=base, flatten=flat, slice=view, other=other, finish=out)
    ModuleOp(ops.values()).verify()
    slots = {slot: op.results[0] for slot, op in zip(("base", "flat", "view", "other", "out"), ops.values(), strict=True)}
    commands = [
        _row("make", producer, ["input"], ["base"]),
        _row("flatten", "host", ["base"], ["flat"]),
        _row("slice", "host", ["base" if stride != 1 else "flat"], ["view"]),
        _row("other", "device", ["input"], ["other"]),
        _row("finish", consumer, ["view", "other"], ["out"]),
    ]
    returns = ["out", "view"] if public_view else ["out"]
    return forward_affine_views(commands, returns, slots, ops, _dense)


def _reassociation(*groups):
    from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, i64

    return ArrayAttr(ArrayAttr(IntegerAttr(axis, i64) for axis in group) for group in groups)


@pytest.mark.parametrize("kwargs", [
    {"producer": "host"}, {"consumer": "host"}, {"public_view": True}, {"stride": 2},
])
def test_view_requires_dense_enclosure(kwargs):
    commands, aliases = _placed_view(**kwargs)
    assert [row["key"] for row in commands] == ["make", "flatten", "slice", "other", "finish"]
    assert aliases == {}


def test_dense_alias_extends_base_lifetime_and_keeps_pointer_order(tmp_path):
    commands, aliases = _placed_view()
    dense = {"base": "base", "offset": 0, "strides": [1]}
    assert aliases == {"flat": dense, "view": dense}
    regions = assemble_regions(commands, ["out"], inputs=["input"], aliases=aliases)
    assert [row["operations"] for row in regions] == [["make"], ["other"], ["finish"]]
    graph = link_regions(regions, ["out"], lambda _: None, inputs=["input"], aliases=aliases)
    assert graph.steps[-1].inputs == ("view", "other")
    assert "base" not in graph.steps[0].release and "base" in graph.steps[-1].release
    types = {slot: Param(slot, "i32", (4,)) for slot in ("input", "view", "flat", "other", "out")}
    types["base"] = Param("base", "i32", (2, 2))
    entries = [(entry, None) for entry in ("make", "other", "finish")]

    wrong_type = types | {"view": Param("view", "f32", (4,))}
    with pytest.raises(ValueError, match="does not match the backing slot"):
        static_driver(graph, inputs=["input"], returns=["out"], types=wrong_type, entries=entries)

    driver = static_driver(graph, inputs=["input"], returns=["out"], types=types, entries=entries)
    cc = shutil.which("cc")
    assert cc, "a C compiler is required"
    source = tmp_path / "alias.c"
    source.write_text(driver.source + """
static void *backing;
int make(void *context, const void *const *inputs, void *const *outputs) {
    backing = outputs[0];
    *(int32_t *)outputs[0] = *(const int32_t *)inputs[0] + 1;
    return 0;
}
int other(void *context, const void *const *inputs, void *const *outputs) {
    *(int32_t *)outputs[0] = 100;
    return 0;
}
int finish(void *context, const void *const *inputs, void *const *outputs) {
    if (inputs[0] != backing || inputs[1] == backing || outputs[0] == backing) return 2;
    memset(outputs[0], 0, 16);
    *(int32_t *)outputs[0] = *(const int32_t *)inputs[0] + *(const int32_t *)inputs[1];
    return 0;
}
int main(void) {
    _Alignas(16) unsigned char scratch[48];
    int32_t input[4] = {7}, output[4] = {0};
    const void *inputs[] = {input};
    void *outputs[] = {output};
    if (merlin_forward(NULL, inputs, outputs, scratch, sizeof scratch) || output[0] != 108) return 1;
    ((unsigned char *)input)[0] ^= 1;
    if (merlin_forward(NULL, inputs, outputs, scratch, sizeof scratch) || output[0] != 107) return 1;
    return 0;
}
""")
    binary = tmp_path / "alias"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_graph_input_select_and_unsqueeze_borrow_the_input_pointer(tmp_path):
    source, out = EmptyOp((), TensorType(i32, (2, 3))), EmptyOp((), TensorType(i32, (1, 3)))
    row = ExtractSliceOp(source, [1, 0], [1, 3], [1, 1], TensorType(i32, (1, 3)))
    flat = CollapseShapeOp(operands=[row], result_types=[TensorType(i32, (3,))],
                           properties={"reassociation": _reassociation([0, 1])})
    view = ExpandShapeOp(flat, [], _reassociation([0, 1]), [1, 3], TensorType(i32, (1, 3)))
    for op, aten in ((row, "aten.select.int"), (flat, "aten.select.int"), (view, "aten.unsqueeze.default")):
        op.attributes["prov.aten"] = StringAttr(aten)
    ModuleOp([source, row, flat, view, out]).verify()
    nodes = dict(select=row, drop=flat, unsqueeze=view, finish=out)
    slots = dict(input=source.results[0], row=row.results[0], flat=flat.results[0], view=view.results[0],
                 out=out.results[0])
    commands = [_row("select", "host", ["input"], ["row"]), _row("drop", "host", ["row"], ["flat"]),
                _row("unsqueeze", "host", ["flat"], ["view"]), _row("finish", "device", ["view"], ["out"])]
    assert forward_affine_views(commands, ["out"], slots, nodes, lambda *_: False) == (commands, {})
    kept, aliases = forward_affine_views(commands, ["out"], slots, nodes, _dense_or_offset)
    assert [row["key"] for row in kept] == ["finish"]
    assert aliases["view"] == {"base": "input", "offset": 3, "strides": [0, 1]}
    with pytest.raises(ValueError, match="device result or graph input"):
        assemble_regions([_row("make", "host", [], ["input"]), *kept], ["out"], inputs=[], aliases=aliases)
    with pytest.raises(ValueError, match="overwrites a graph input"):
        assemble_regions([*kept, _row("clobber", "device", ["out"], ["input"])], ["out"], inputs=["input"],
                         aliases=aliases)
    regions = assemble_regions(kept, ["out"], inputs=["input"], aliases=aliases)
    graph = link_regions(regions, ["out"], lambda _: None, inputs=["input"], aliases=aliases)
    types = {slot: Param(slot, "i32", value.type.get_shape()) for slot, value in slots.items()}
    driver = static_driver(graph, inputs=["input"], returns=["out"], types=types, entries=[("finish", None)])
    assert "(const unsigned char *)(inputs[0]) + 12u" in driver.source
    cc = shutil.which("cc")
    assert cc, "a C compiler is required"
    program = tmp_path / "input_view.c"
    program.write_text(driver.source + """
int finish(void *context, const void *const *inputs, void *const *outputs) {
    memcpy(outputs[0], inputs[0], 12);
    return 0;
}
int main(void) {
    _Alignas(16) unsigned char scratch[16];
    int32_t input[6] = {1, 2, 3, 21, 22, 23}, output[3] = {0};
    const void *inputs[] = {input};
    void *outputs[] = {output};
    if (merlin_forward(NULL, inputs, outputs, scratch, sizeof scratch)) return 1;
    return output[0] != 21 || output[1] != 22 || output[2] != 23;
}
""")
    binary = tmp_path / "input_view"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", program, "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_only_same_order_identity_expand_forwards():
    from xdsl.dialects.builtin import AffineMapAttr
    from xdsl.dialects.linalg.attrs import IteratorTypeAttr
    from xdsl.dialects.linalg.ops import GenericOp, YieldOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    shape = TensorType(i32, (1, 4))
    origin, init, output = (EmptyOp((), shape) for _ in range(3))
    body = Block(arg_types=(i32, i32))
    body.add_op(YieldOp(body.args[0]))
    identity = AffineMapAttr(AffineMap.identity(2))
    singleton = AffineMapAttr(AffineMap(2, 0, (AffineExpr.constant(0), AffineExpr.dimension(1))))
    broadcast = GenericOp([origin.tensor], [init.tensor], Region(body), [singleton, identity],
                          [IteratorTypeAttr.parallel()] * 2, [shape])
    broadcast.attributes["prov.aten"] = StringAttr("aten.expand.default")
    ModuleOp([origin, init, broadcast, output]).verify()
    commands = [_row("produce", "device", [], ["source"]), _row("empty", "host", [], ["init"]),
                _row("expand", "host", ["source", "init"], ["view"]),
                _row("consume", "device", ["view"], ["out"])]
    values = dict(source=origin.tensor, init=init.tensor, view=broadcast.results[0], out=output.tensor)
    ops = dict(produce=origin, empty=init, expand=broadcast, consume=output)
    placed, aliases = forward_affine_views(commands, ["out"], values, ops, _dense)
    assert [row["key"] for row in placed] == ["produce", "consume"]
    assert aliases == {"view": {"base": "source", "offset": 0, "strides": [0, 1]}}

    # This constant index repeats actual data. A singleton-only map cannot prove it.
    repeating = AffineMapAttr(AffineMap(2, 0, (AffineExpr.constant(0), AffineExpr.constant(0))))
    from xdsl.dialects.builtin import ArrayAttr
    broadcast.properties["indexing_maps"] = ArrayAttr((repeating, identity))
    assert forward_affine_views(commands, ["out"], values, ops, _dense) == (commands, {})


def test_affine_subview_needs_all_readers_and_binds_the_first_element():
    backing_type = TensorType(i32, (2, 8))
    slice_type = TensorType(i32, (2, 4))
    backing = EmptyOp((), backing_type)
    view = ExtractSliceOp(backing, [0, 4], [2, 4], [1, 1], slice_type)
    view.attributes["prov.aten"] = StringAttr("aten.slice.Tensor")
    out = EmptyOp((), slice_type)
    ModuleOp([backing, view, out]).verify()
    nodes = dict(make=backing, slice=view, finish=out)
    slots = {slot: op.results[0] for slot, op in zip(("base", "half", "out"), nodes.values(), strict=True)}
    commands = [_row("make", "device", [], ["base"]), _row("slice", "host", ["base"], ["half"]),
                _row("finish", "device", ["half"], ["out"])]

    def accepts(reader, slot, base, offset, shape, strides):
        return (reader["key"], slot, base, offset, shape, strides) == ("finish", "half", "base", 4, (2, 4), (8, 1))

    kept, aliases = forward_affine_views(commands, ["out"], slots, nodes, accepts)
    assert aliases == {"half": {"base": "base", "offset": 4, "strides": [8, 1]}}
    assert [row["key"] for row in kept] == ["make", "finish"]
    assert forward_affine_views(commands, ["half", "out"], slots, nodes, accepts) == (commands, {})
    other = _row("another", "device", ["half"], ["elsewhere"])
    assert forward_affine_views([*commands, other], ["out"], slots, nodes, accepts) == ([*commands, other], {})

    regions = assemble_regions(kept, ["out"], inputs=[], aliases=aliases)
    graph = link_regions(regions, ["out"], lambda _: None, inputs=[], aliases=aliases)
    assert graph.steps[0].release == ()
    assert graph.steps[1].release == ("base",)
    types = {slot: Param(slot, "i32", value.type.get_shape()) for slot, value in slots.items()}
    entries = [("make", None), ("finish", None)]
    driver = static_driver(graph, inputs=[], returns=["out"], types=types, entries=entries)
    assert "(const unsigned char *)(scratch + 0u) + 16u" in driver.source
    types["base"] = Param("base", "i32", (2, 7))
    with pytest.raises(ValueError, match="backing slot"):
        static_driver(graph, inputs=[], returns=["out"], types=types, entries=entries)


@pytest.mark.parametrize(("source_shape", "results"), [((1, 4), ("zero", 1)), ((4,), (1,))])
def test_broadcast_expand_borrows_zero_strides_or_stays_materialized(source_shape, results):
    from xdsl.dialects.builtin import AffineMapAttr
    from xdsl.dialects.linalg.attrs import IteratorTypeAttr
    from xdsl.dialects.linalg.ops import GenericOp, YieldOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    wide = TensorType(i32, (2, 4))
    origin, init, output = EmptyOp((), TensorType(i32, source_shape)), EmptyOp((), wide), EmptyOp((), wide)
    body = Block(arg_types=(i32, i32))
    body.add_op(YieldOp(body.args[0]))
    exprs = tuple(AffineExpr.constant(0) if axis == "zero" else AffineExpr.dimension(axis) for axis in results)
    broadcast = GenericOp([origin.tensor], [init.tensor], Region(body),
                          [AffineMapAttr(AffineMap(2, 0, exprs)), AffineMapAttr(AffineMap.identity(2))],
                          [IteratorTypeAttr.parallel()] * 2, [wide])
    broadcast.attributes["prov.aten"] = StringAttr("aten.expand.default")
    ModuleOp([origin, init, broadcast, output]).verify()
    commands = [_row("produce", "device", [], ["source"]), _row("empty", "host", [], ["init"]),
                _row("expand", "host", ["source", "init"], ["view"]),
                _row("consume", "device", ["view"], ["out"])]
    values = dict(source=origin.tensor, init=init.tensor, view=broadcast.results[0], out=output.tensor)
    ops = dict(produce=origin, empty=init, expand=broadcast, consume=output)

    def zero_rows(reader, slot, base, offset, shape, strides):
        return (slot, base, offset, shape, strides) == ("view", "source", 0, (2, 4), (0, 1))

    placed, aliases = forward_affine_views(commands, ["out"], values, ops, zero_rows)
    assert [row["key"] for row in placed] == ["produce", "consume"]
    assert aliases == {"view": {"base": "source", "offset": 0, "strides": [0, 1]}}
    assert forward_affine_views(commands, ["out"], values, ops, _dense) == (commands, {})
