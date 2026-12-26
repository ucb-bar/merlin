"""Counterexamples to inferring a loop, packing or transformation from a prefix."""

import pytest

from merlin import library
from merlin.tools.cca import feedback, inverse, semantic
from examples.designs.atlas.spec.publication.timeline import _kanata


def test_mixed_radix_product_order_checks_every_tile():
    a = [(k, n + j) for n in (0, 64, 128) for k in range(0, 48, 16) for j in range(0, 64, 16)]
    signature = inverse.traversal(a, ["k", "n"])
    assert [r["extent"] for r in signature["outer_to_inner"]] == [3, 3, 4]
    assert signature["outer_to_inner"][0]["step"] == {"k": 0, "n": 64}
    assert inverse.traversal(sorted(a), ["k", "n"])["order_sha256"] != signature["order_sha256"]
    a[-1] = a[0]
    assert inverse.traversal(a, ["k", "n"])["status"] == "irregular"


def test_physical_packing_inverse_covers_full_permutation():
    t = {"shape": [6, 8], "dtype": "bf16", "packing": {"order": [1, 0], "tile": [2, 4]}}
    for i in range(6):
        for j in range(8):
            offset = (((j // 4) * 3 + i // 2) * 4 + j % 4) * 2 + i % 2
            assert inverse.logical_index(t, 2 * offset) == [i, j]
    for offset in [-2, 1, 96]:
        with pytest.raises(ValueError):
            inverse.logical_index(t, offset)


def test_ambiguous_mapping_requires_matching_selectors():
    mapping = {
        "stages": [{"role": "compute", "instruction": "custom", "controls": [{"field": "mode", "constant": 1}]}]
    }
    spec = {
        "semantics": {
            "reductions": {},
            "mappings": {"a": mapping, "b": mapping},
            "forms": {"custom": [{"name": None, "op": {"field": ["this", "op"], "names": ["sub", "mul"]}}]},
        }
    }
    events = [{"seq": i, "pc": 1, "name": "custom", "fields": {"op": i, "mode": 1}} for i in (0, 1)]

    def compute():
        return list(semantic.selections(spec, {}, events, {1: {"role": "compute"}}))

    assert [x["first_operation"] for x in compute()] == ["sub", "mul"]
    assert all(x["unique_compatible_mapping"] is None for x in compute())
    del spec["semantics"]["mappings"]["b"]
    events[1]["fields"]["mode"] = 0
    assert [x["unique_compatible_mapping"] for x in compute()] == ["a", None]


def test_timeline_rejects_open_stages_and_zero_duration():
    lines = b"Kanata\t0004\nC=\t0\nI\t0\t0\t0\nL\t0\t0\t0: word\nS\t0\t0\tissue\n"
    end = b"E\t0\t0\tissue\nR\t0\t0\t0\n"
    assert _kanata(lines + b"C\t1\n" + end, 1)[0] == 1
    for bad in (lines + end, lines, lines + b"C\t2\n" + end):
        with pytest.raises(ValueError):
            _kanata(bad, 1)


def test_catalog_probes_and_preserved_width_footprint():
    routes = library.observation_routes()
    assert routes["transfer_width"] == ["dense.widen_loads"]
    assert routes["tile_traversal"] == ["dense.compact"]

    def view(n, b):
        return {
            "host": {
                "read": {"by_buffer": {"lhs": {"requests": n, "footprint_bytes": b, "unique_ranges_sha256": "x"}}},
                "write": {"by_buffer": {}},
            }
        }

    a = view(4, 64)
    hint = {"family": "transfer_width", "buffer": "lhs", "candidate": a["host"]["read"]["by_buffer"]["lhs"]}
    assert feedback._mechanism(hint, a, view(1, 64))["removed_requests"] == 3
    with pytest.raises(ValueError, match="unchanged requested bytes"):
        feedback._mechanism(hint, a, view(1, 32))


def test_affine_replication_witness_refuses_nonaffine_last_iteration():
    from merlin.tools.cca.schedule import _replication

    lift = {
        "loops": [{"parent": None, "iterations": 3, "commands": 12, "id": 0, "header": 0}],
        "events": [{"seq": i, "pc": i % 4, "name": "load", "fields": {"row": 64 + i * 16}} for i in range(12)],
    }
    sites = {i: {"loops": [0]} for i in range(4)}
    (row,) = _replication(lift, sites)
    assert row["affine_fields"] == [
        {"position": 0, "field": "row", "initial": 64, "copy_step": 16, "trip_step": 64, "instances": 12}
    ]
    lift["events"][-1]["fields"]["row"] = 0
    assert next(_replication(lift, sites))["affine_fields"] == []


def test_array_residency_requires_matching_complete_tile_domains():
    def arm(count):
        return {"host": {"read": {"by_buffer": {}}, "write": {"by_buffer": {}}},
                "spatial": {"status": "complete_tile_coordinates", "tile_mkn": [16]*3,
                            "resident_weight_products": count}}

    hint = {"family": "array_residency", "candidate": 0}
    old, new = arm(0), arm(16)
    assert feedback._mechanism(hint, old, new)["added_resident_products"] == 16
    new["spatial"]["status"] = "unresolved"
    with pytest.raises(ValueError,match="complete input"):
        feedback._mechanism(hint,old,new)
