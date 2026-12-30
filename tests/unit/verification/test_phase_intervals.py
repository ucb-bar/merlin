"""A two-head reduction between host regions with a shared-weight projection."""

from copy import deepcopy

import pytest

from merlin.verification.phase_calls import Phase, reconcile


def example():
    graph = {
        "design_sha256": "a" * 64,
        "inputs": ["query", "keys", "weights"], "bindings": {}, "returns": ["result"],
        "instructions": [], "regions": [],
    }
    for site, engine, reads, result in (
        ("prepare", "host", ["query"], "prepared"),
        ("dot", "device", ["prepared", "keys"], "scores"),
        ("norm", "host", ["scores"], "p"),
        ("projection", "device", ["p", "weights"], "result"),
    ):
        graph["instructions"].append({"key": site, "op": site, "target": engine, "reads": reads, "writes": [result]})
        graph["regions"].append({"target": engine, "operations": [site], "inputs": reads.copy(), "outputs": [result]})
    products = [
        {"node": "dot", "operation": "dot", "lhs": [2, 7, 3], "rhs_physical": [2, 9, 3], "result": [2, 7, 9]},
        {"node": "projection", "operation": "projection", "lhs": [2, 7, 9], "rhs_physical": [4, 9], "result": [2, 7, 4]},
    ]
    phase = Phase("step", graph, {"regions_executed": 4, "region_counts": {"host": 2, "device": 2}}, products)
    execution = {"design_sha256": graph["design_sha256"], "tile_abi": {"tile_m": 5, "tile_n": 4},
                 "contractions": 3, "calls": []}
    for i, (shape, launches) in enumerate((([7, 3, 9], 6), ([7, 3, 9], 6), ([14, 9, 4], 3))):
        program = {"program_sha256": "b" * 64, "abi_sha256": "c" * 64, "launches": launches}
        execution["calls"].append({"mkn": shape, "programs": [program], "operand_sha256": ["d"*64, "e"*64],
                                   "output_sha256": str(i)*64})
    return phase, execution


def test_batch_expansion_preserves_byte_order():
    phase, execution = example()
    heads, projection = reconcile([phase], execution)
    assert (heads.start, heads.stop, heads.launches) == (0, 2, 12)
    assert (projection.start, projection.stop, projection.launches) == (2, 3, 3)
    # A shape proof alone cannot reject equal-shaped swaps. Compare the ordered binding as well.
    changed = deepcopy(execution)
    changed["calls"][:2] = reversed(changed["calls"][:2])
    new_heads, new_projection = reconcile([phase], changed)
    assert new_heads.binding_sha256 != heads.binding_sha256 and new_projection == projection


@pytest.mark.parametrize(("change", "reason"), [
    (lambda g, p, c: g["regions"][1].update(outputs=[]), "ports"),
    (lambda g, p, c: g["regions"][2].update(target="device"), "placement"),
    (lambda g, p, c: g["instructions"][0].update(reads=["scores"]), "undefined"),
    (lambda g, p, c: g["instructions"][1].update(writes=["prepared"]), "second definition"),
    (lambda g, p, c: g["regions"][1].update(operations=["projection"]), "order"),
    (lambda g, p, c: p[0].update(rhs_physical=[1, 9, 3]), "batch"),
    (lambda g, p, c: p[0].update(result=[2, 7, 8]), "shapes"),
    (lambda g, p, c: c[1].update(mkn=[7, 9, 3]), "physical call"),
    (lambda g, p, c: c[0]["programs"][0].update(launches=5), "tile count"),
    (lambda g, p, c: c[1].update(output_sha256=None), "unbound tensors"),
    (lambda g, p, c: c.pop(), "missing physical calls"),
    (lambda g, p, c: c.extend(c[:1]), "inventory"),
])
def test_incomplete_witnesses(change, reason):
    phase, execution = example()
    change(phase.graph, phase.products, execution["calls"])
    with pytest.raises(ValueError, match=reason):
        reconcile([phase], execution)
