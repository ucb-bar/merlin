from itertools import permutations

from tests.assertions import raises
from xdsl.dialects import arith, builtin, equivalence

from merlin.compiler.discovery.readout_eqsat import read_orders, readout_graph


def test_guarded_closure_is_read_from_typed_ssa():
    graph, orders, edges = readout_graph(-8, 7, ("lower", "upper", "round_even"))
    assert set(orders) == set(permutations(("round_even", "lower", "upper")))
    assert {e["rule"] for e in edges} == {"ordered_clamps", "round_fixed_lower", "round_fixed_upper"}
    assert any(isinstance(op, equivalence.ClassOp) and len(op.arguments) > 1 for op in graph.walk())
    lower = next(op for op in graph.walk() if isinstance(op, arith.ConstantOp) and op.value.value.data == -8)
    lower.properties["value"] = builtin.FloatAttr(-7.5, builtin.f32)
    with raises(ValueError, contains="clamp differs"):
        read_orders(graph, -8, 7)


def test_fractional_bound_cannot_cross_round_even():
    _, orders, _ = readout_graph(1.5, 7)
    assert len(orders) == 3
    assert all(order.index("round_even") < order.index("lower") for order in orders)
    assert int(round(max(0, 1.5))) == 2 and int(max(round(0), 1.5)) == 1
    with raises(ValueError, contains="ordered"):
        readout_graph(1, -1)
