"""Independent dimensions and numerical controls for reusable application declarations."""

from dataclasses import replace
from math import exp

import pytest

from merlin.contracts.decoders import Context, DecoderLayer, RoutedExperts


def test_unequal_projection_widths_and_grouping():
    layer = DecoderLayer("example", hidden=30, intermediate=45, heads=6, kv_heads=2,
                         norm_epsilon=1e-4, rope_theta=2000, context=Context(tokens=7, past=0, head_size=5))
    assert [layer.kv_head(i) for i in range(6)] == [0, 0, 0, 1, 1, 1]
    shapes = {name: (m.m, m.k, m.n) for name in ("query", "key", "value", "output", "gate", "up", "down")
              for m in [layer.projection(name, mapping="mapping", seed=17)]}
    assert shapes == {
        "query": (7, 30, 30), "key": (7, 30, 10), "value": (7, 30, 10), "output": (7, 30, 30),
        "gate": (7, 30, 45), "up": (7, 30, 45), "down": (7, 45, 30),
    }
    with pytest.raises(ValueError, match="whole query groups"):
        replace(layer, kv_heads=4)
    with pytest.raises(ValueError, match="hidden width"):
        replace(layer, hidden=31)
    with pytest.raises(ValueError, match="cache"):
        replace(layer.context, past=-1)


def test_routing_ties_clipping_and_limits():
    experts = RoutedExperts("sample", hidden=6, intermediate=8, experts=3, top_k=2,
                            norm_epsilon=1e-4, swiglu_alpha=0.75, swiglu_clip=2.0)
    assert experts.route([1010.0] * 3) == ((0, 0.5), (1, 0.5))
    assert experts.activate(9.0, -7.0) == pytest.approx(-2.0 / (1.0 + exp(-1.5)))
    assert experts.activate(-3.0, 7.0) == pytest.approx(-9.0 / (1.0 + exp(2.25)))
    with pytest.raises(ValueError, match="finite logit"):
        experts.route([1, 2, float("nan")])
    with pytest.raises(ValueError, match="top_k"):
        replace(experts, top_k=4)
