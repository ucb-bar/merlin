"""A setting can update a subset of fields without replacing the bank."""

from types import SimpleNamespace

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.execution import remember
from merlin.contracts.isa.operands import Value, last, partial_update, trace, update_only, updated_fields
from merlin.verification.command_stream import Machine, Unset
from merlin.verification.reorder import ReorderError
from merlin.verification.rewrite import _steps


def test_programmable_patch_uses_direct_fields_only():
    def setup(patch: Value, pitch: Value, height: Value):
        if patch:
            update_only(pitch, height)

    form = trace(setup).record()
    assert partial_update(form) == ("patch", ("pitch", "height"))
    assert updated_fields(form, {"patch": 1, "mode": 0, "pitch": 2, "height": 1}) == ("pitch", "height")
    assert updated_fields(form, {"patch": 0, "mode": 1}) == ("patch", "mode")
    with pytest.raises(TypeError, match="inside"):
        update_only(Value("this", "pitch"))

    def computed(patch: Value, pitch: Value):
        if patch:
            update_only(pitch + 1)

    def duplicate(patch: Value, pitch: Value):
        if patch:
            update_only(pitch, pitch)

    def previous(patch: Value):
        if patch:
            update_only(last.setup.pitch)

    for bad in (computed, duplicate, previous):
        with pytest.raises(ValueError, match="distinct fields"):
            trace(bad).record()

    def ambiguous(patch: Value, pitch: Value):
        if patch and pitch:
            update_only(pitch)

    with pytest.raises(ValueError, match="positive flag"):
        partial_update(trace(ambiguous).record())


def test_banks_unknown_flags_and_relative_values():
    target = SimpleNamespace(banks={"SET.f": "unit"},
                             partial_updates={"SET": {"f.patch": ("f.", frozenset({"f.pitch"}))}})
    latest, relative = {}, set()

    def issue(unit, patch, mode, pitch):
        row = {"f.unit": unit, "f.patch": patch, "f.mode": mode, "f.pitch": pitch}
        remember(target, latest, relative, "SET", row, {"f.mode"} if mode == 3 else set())

    issue(1, 0, 3, 8)
    issue(0, 0, 4, 9)
    issue(1, 1, 0, 2)
    assert latest["SET.f.unit1.pitch"] == 2
    assert latest["SET.f.unit1.mode"] == 3 and "SET.f.unit1.mode" in relative
    assert latest["SET.f.unit0.mode"] == 4 and latest["SET.f.unit0.pitch"] == 9
    issue(1, None, 0, 6)
    assert latest["SET.f.unit1.mode"] is None and latest["SET.f.unit1.pitch"] == 6
    assert latest["SET.f.unit0.mode"] == 4
    issue(0, 0, 1, 7)
    assert latest["SET.f.unit0.mode"] == 1
    uncertain = {"f.unit": 1, "f.patch": 0, "f.mode": 2, "f.pitch": 4}
    remember(target, latest, relative, "SET", uncertain, {"f.unit"})
    assert latest["SET.f.unit0.mode"] is latest["SET.f.unit1.mode"] is None


def test_full_then_partial_config_preserves_previous_modes():
    machine = Machine(load_design("examples/designs/gemmini/spec"))
    command = "CONFIG.execute"
    full = dict(dataflow=1, transpose_a=0, transpose_b=0, strides_only=0, a_stride=2, c_stride=1)
    patch = dict(dataflow=0, transpose_a=1, transpose_b=1, strides_only=1, a_stride=17, c_stride=19)
    machine.effects(command, patch)
    assert machine.value(["last", "execute", "a_stride"], {}) == 17
    with pytest.raises(Unset, match="dataflow"):
        machine.value(["last", "execute", "dataflow"], {})
    machine.effects(command, full)
    machine.effects(command, patch)
    assert machine.last["execute",] == full | {"a_stride": 17, "c_stride": 19}
    machine.effects(command, full)
    assert machine.last["execute",] == full
    with pytest.raises(ReorderError, match="partial update"):
        _steps(machine, [(command, full), (command, patch)])
