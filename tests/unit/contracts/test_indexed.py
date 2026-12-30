"""Independent source and hardware declarations must agree on the full static instance."""

import json
from dataclasses import replace

import pytest

from merlin.compiler.semantic.instruction import InstructionDescriptor
from merlin.contracts.indexed import (
    Axis,
    Equation,
    Tensor,
    max_over,
    max_zero,
    sum_over,
)


def test_independent_matrix_equations_ignore_spelling_but_pin_shapes_and_numerics() -> None:
    i, j, k = Axis("i", 3), Axis("j", 5), Axis("k", 4)
    a, b = Tensor("a", (3, 4), "i8"), Tensor("b", (4, 5), "i8")
    c = Tensor("c", (3, 5), "i32")
    source = Equation(c[i, j], sum_over(k, a[i, k] * b[k, j]), "wide", ("signed", "signed"))

    y, x, z = Axis("row", 3), Axis("col", 5), Axis("lane", 4)
    u, v = Tensor("u", (3, 4), "i8"), Tensor("v", (4, 5), "i8")
    result = Tensor("result", (3, 5), "i32")
    target = Equation(result[y, x], sum_over(z, u[y, z] * v[z, x]), "wide", ("signed", "signed"))
    instruction = target.descriptor("contract", input_storages=("A", "B"), output_storage="C", extent=15)
    assert instruction == InstructionDescriptor.from_record(instruction.record())
    node, inputs = source.node(), source.input_nodes()
    assert node.op == "sum_product" and node.id == "c" and node.inputs == ("a", "b")
    assert node.semantic_key() == target.node().semantic_key()
    assert instruction.accepts(node, inputs)
    assert not instruction.accepts(replace(source, numerical_policy="sat").node(), inputs)
    assert not instruction.accepts(node, replace(source, input_policies=("other", "signed")).input_nodes())
    bigger = Tensor("a", (3, 8), "i8")
    padded = Equation(c[i, j], sum_over(k, bigger[i, k] * b[k, j]), "wide", ("signed", "signed"))
    assert not instruction.accepts(padded.node(), padded.input_nodes())
    # Same access maps and port shapes, different reduction extent.
    small = Axis("k", 2)
    prefix = Equation(c[i, j], sum_over(small, a[i, small] * b[small, j]), "wide", ("signed", "signed"))
    assert prefix.index_maps == source.index_maps
    assert not instruction.accepts(prefix.node(), prefix.input_nodes())


def test_strided_window_preserves_reduction_order() -> None:
    y, x, r, s = Axis("y", 3), Axis("x", 4), Axis("r", 3), Axis("s", 3)
    image, weight = Tensor("image", (7, 6), "f32"), Tensor("weight", (3, 3), "f32")
    out = Tensor("out", (3, 4), "f32")
    product = image[2 * y + r, x + s] * weight[r, s]
    eq = Equation(out[y, x], sum_over((r, s), product), "f32-ordered")
    assert Equation.from_record(json.loads(json.dumps(eq.record()))) == eq
    assert eq.index_maps[0].apply((2, 3, 2, 2)) == (6, 5)
    reordered = Equation(out[y, x], sum_over((s, r), product), "f32-ordered")
    assert eq.node().semantic_key() != reordered.node().semantic_key()
    with pytest.raises(ValueError, match="out of bounds"):
        _ = image[y * 2 + r + 1, x + s]


def test_pointwise_permutation_and_reduction() -> None:
    m, n = Axis("m", 2), Axis("n", 4)
    a, b, out = (Tensor(name, (2, 4), "i16") for name in ("a", "b", "out"))
    x, y = a[m, n], b[m, n]
    row, col = Tensor("row", (2,), "i16"), Tensor("col", (4, 2), "i16")
    for op, eq in (
        ("add", Equation(out[m, n], x + y, "wrap")),
        ("mul", Equation(out[m, n], x * y, "wrap")),
        ("sub", Equation(out[m, n], x - y, "wrap")),
        ("max_zero", Equation(out[m, n], max_zero(x), "wrap")),
        ("transpose", Equation(col[n, m], x, "wrap")),
        ("sum", Equation(row[m], sum_over(n, x), "wrap")),
        ("max", Equation(row[m], max_over(n, x), "wrap")),
        ("gather", Equation(out[m, n], a[m, 3 - n], "wrap")),
        ("identity", Equation(out[m, n], a[m, n + n - n], "wrap")),
    ):
        assert eq.node().op == op
        assert Equation.from_record(eq.record()) == eq
    scalar = Equation(Tensor("total", (), "i16")[()], sum_over((m, n), x), "wrap")
    assert scalar.node().type.shape == ()
    desc = scalar.descriptor("total", input_storages=("src",), output_storage="dst")
    assert desc.ranks == (0,) and desc.index_maps[-1].apply((1, 3)) == ()
    assert InstructionDescriptor.from_record(desc.record()).accepts(scalar.node(), scalar.input_nodes())
    assert not desc.accepts(replace(scalar.node(), type=replace(scalar.node().type, shape=(1,))), scalar.input_nodes())
    with pytest.raises(ValueError, match="scalar result"):
        replace(desc, index_maps=())
    with pytest.raises(ValueError, match="scalar result"):
        replace(desc, index_maps=(desc.index_maps[0],) * 2)
    with pytest.raises(ValueError, match="scalar result"):
        replace(desc, shape_contract="equal")


def test_invalid_domains_and_tampered_records_are_rejected() -> None:
    i, k = Axis("i", 4), Axis("k", 4)
    a, out = Tensor("a", (4,), "i8"), Tensor("out", (4,), "i8")
    with pytest.raises(ValueError, match="extent"):
        Axis("x", True)
    with pytest.raises(ValueError, match="rank"):
        _ = a[i, k]
    with pytest.raises(ValueError, match="bounds"):
        _ = a[i - 1]
    with pytest.raises(ValueError, match="multiplier"):
        _ = i * True
    with pytest.raises(ValueError, match="extents"):
        Equation(out[i], a[Axis("i", 3)], "int")
    with pytest.raises(ValueError, match="conflicting"):
        Equation(out[i], a[i] + a[3 - i], "int")
    with pytest.raises(ValueError, match="distinct"):
        Equation(out[i], sum_over(i, a[i]), "int")
    with pytest.raises(ValueError, match="domain"):
        Equation(out[i], sum_over(k, a[i]), "int")
    with pytest.raises(ValueError, match="full"):
        Equation(out[3 - i], a[i], "int")
    with pytest.raises(ValueError, match="nonempty"):
        Equation(out[i], a[i], "")
    row = Equation(out[i], max_zero(a[i]), "int").record()
    for bad in ({**row, "op": "exec"}, {**row, "extra": 1}, {**row, "axes": [["i", 5]]}):
        with pytest.raises(ValueError):
            Equation.from_record(bad)
    row["ports"][0]["map"]["offsets"][0] = True
    with pytest.raises(ValueError):
        Equation.from_record(row)
