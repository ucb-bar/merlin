"""A controller projects physical rows without assuming a particular bus or product layout."""

from dataclasses import replace

import pytest

from merlin.contracts.controllers import Bytes, Rows, RowUse
from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.effect_expression import EffectError
from merlin.contracts.isa.launch_rows import BoundRows
from merlin.verification.launch_rows import covering_writes


def test_indirect_guard_and_address_are_independent():
    v = Symbols()
    port = RowUse("parameters", "read", "file", Rows(v.limit - v.n * 2), Rows(v.n * 2),
                  when=v.enable, requires=v.aligned)
    scope = {"n", "enable", "aligned", "limit"}
    read, = BoundRows.bind([port.record()], scope)
    env = {"enable": 1, "aligned": 1, "n": 4, "limit": 8}
    assert read.evaluate(env, set())["rows"] == [0, 8]
    assert read.evaluate({}, set())["status"] == "unknown_guard"
    assert read.evaluate({"enable": 0}, set())["status"] == "inactive"
    assert read.evaluate(env, {"aligned"})["status"] == "unproved_conditions"
    assert read.evaluate(env, {"limit"})["status"] == "unknown_range"
    assert read.evaluate(env | {"limit": 7}, set())["status"] == "invalid_range"
    assert read.evaluate(env | {"n": 0}, set())["status"] == "invalid_range"
    with pytest.raises(TypeError, match="in rows"):
        replace(port, start=Bytes(2))
    with pytest.raises(EffectError, match="limit"):
        BoundRows.bind([port.record()], scope - {"limit"})
    with pytest.raises(ValueError, match="distinct"):
        BoundRows.bind([port.record(), port.record()], scope)


def test_duplicate_rows_do_not_fill_holes():
    spans = [(1, range(1, 9)), (2, range(6)), (3, range(10, 12)), (4, range(12, 21))]
    assert covering_writes(range(4, 12), spans) == {"packets": 3, "missing_rows": 1, "repeated_rows": 2}


def test_capacity_is_independent_of_the_storage_base():
    v = Symbols()
    size = RowUse.capacity("partials", Rows(v.width * 2))
    demand, = BoundRows.bind([size.record()], {"width"})
    assert demand.evaluate({"width": 4}, set())["required_rows"] == 8
    assert demand.evaluate({"width": 4}, {"width"})["status"] == "unknown_range"
    with pytest.raises(ValueError, match="capacity"):
        replace(size, start=Rows(0))


def test_projection_uses_frozen_component_equations_without_source_lookup(monkeypatch):
    from pathlib import Path

    from merlin.contracts import authored
    from merlin.verification.launch_rows import project

    definitions = []
    (system,), _ = authored.load_systems(Path("examples/designs/radiance/spec"), components=definitions)
    receiver = definitions[1]
    port = system.fabric.mailbox.port
    ops = ((0, 0x1E804, 1 << 48), (9, 0, 0x800040004), (24, 1024, 4096), (8, 0, 0x20000000238))
    decoded = port.inspect(receiver, tuple((fn << 25 | 0x20B07B, a, b) for fn, a, b in ops))

    def forbidden(*args, **kwargs):
        pytest.fail("a projection must never run a second design import")

    monkeypatch.setattr(authored, "_call_bundled", forbidden)
    expected = list(project(receiver, decoded))
    assert expected[0][1]["reused_rows"][0]["rows"] == [1024, 1536]
    assert expected[0][1]["capacity"][0]["required_rows"] == 256
    source = authored.component_binding(receiver)
    views = ("software", "numerics", "isa", "application", "configuration")
    changed = replace(receiver, **{k: getattr(receiver, k) | {"target": "ExampleEngine"} for k in views})
    assert not list(project(changed, decoded))
    assert not list(project(replace(receiver, source_hashes={}), decoded))
    renamed = authored._component((changed, source), {"declared": "new"})
    source.clear()
    assert list(project(renamed, decoded)) == expected
