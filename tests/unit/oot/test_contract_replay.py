"""Replay decoded wire contracts against the typed placement."""

import json
from copy import deepcopy

import pytest

from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading import families
from merlin.oot.placement import PlacedProgram, _check_products


def test_window_contract_replay_is_ordered_and_type_sensitive():
    design = load_design("examples/designs/gemmini/spec")
    source = families.conv_program({"c": 16, "f": 32, "kernel": 3, "stride": 2, "h": 7, "w": 9})
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    program = PlacedProgram(lower_prepared(prepared, [design], plan, outlined=True).text, design)
    window, = program.dispatches
    rows = json.loads(json.dumps(program.contracts()))
    program.verify_contracts(rows)
    _check_products(window, rows[0])
    with pytest.raises(ValueError, match="one contract"):
        program.verify_contracts([])
    for key, value in [("operands", [False, 1]), ("operands", [1, 0]), ("bias", 0), ("relu", 0), ("scale", 1.0)]:
        changed = deepcopy(rows)
        changed[0]["projections"][0][key] = value
        with pytest.raises(ValueError, match="placed projections"):
            program.verify_contracts(changed)
        with pytest.raises(ValueError, match="placed arithmetic"):
            _check_products(window, changed[0])
    for invalid in (None, [], "not an array", [{"bias": None}]):
        with pytest.raises(ValueError, match="complete projection"):
            _check_products(window, {"projections": invalid})
    rows[0]["index"] = False
    with pytest.raises(ValueError, match="placed index"):
        program.verify_contracts(rows)
