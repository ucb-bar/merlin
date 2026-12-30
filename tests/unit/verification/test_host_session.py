"""Guard against substituting a captured input or a timing measurement from another program."""

from copy import deepcopy

import numpy as np
import pytest

from merlin.tools.cca.frozen_pairs import checked_cycles
from merlin.testgen.qualification.connected_capture import connect


def test_dynamic_indices_exclude_parameters_and_preserve_recurrence_seed():
    record = {"name": "read", "arguments": [{"kind": k} for k in ("input", "weight", "input")]}
    args = [np.array([n]) for n in (2, 7, 11)]
    edge = {"from": {"program": "write", "result": 0}, "to": {"program": "read", "input": 1}}
    feedback = {"from": {"program": "read", "result": 0}, "to": {"program": "read", "input": 0}}
    live = {"write": [np.array([17])]}
    assert connect(record, args, [edge, feedback], live) == 1
    assert [int(a[0]) for a in args] == [2, 7, 17]
    updated = args.copy()
    assert connect(record, updated, [edge, feedback], {"read": [np.array([5])]}, feedback=True) == 1
    assert [int(a[0]) for a in updated] == [5, 7, 17]
    for edges, results in [([edge], {}), ([edge], {"write": [np.zeros(2)]}), ([edge, edge], live)]:
        with pytest.raises(ValueError):
            connect(record, args.copy(), edges, results)


def test_timing_requires_bound_elf_build_and_successful_completion():
    run = {"engine": "rtl", "engine_build": {"sha256": {"emulator": "build"}},
           "fidelity": "cycle-accurate", "timed_cycles": 17, "passed": True}
    receipt = {"runs": [run], "elf_sha256": "image"}
    assert checked_cycles(receipt, "image")[0] == 17
    with pytest.raises(ValueError):
        checked_cycles(receipt, "other")
    for fault in ({"timed_cycles": True}, {"fidelity": "functional"}, {"passed": False}, {"engine_build": {}}):
        changed = deepcopy(receipt)
        changed["runs"][0].update(fault)
        with pytest.raises(ValueError):
            checked_cycles(changed, "image")
