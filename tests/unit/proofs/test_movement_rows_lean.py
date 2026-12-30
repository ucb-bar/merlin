"""Differential test: the Python row rule of ``move.split_rows`` against its proved Lean model."""

import random

from merlin.compiler.target.common.movement.rows import plan_rows, row_problem
from merlin.compiler.target.common.transfers import TransferBounds, TransferBoundsError
from test_configuration_lean import model  # noqa: F401  (model is a fixture)

SEED = 20261222


def _case(rng):
    """One random mover and row, with the planned commands, or those commands damaged in one place."""
    size, address, local = (rng.choice([1, 2, 4, 8, 16, 32]) for _ in range(3))
    bounds = TransferBounds("dma", "load", max(size, address, local) * rng.randint(1, 6), size, address)
    row = rng.randint(1, 40) * rng.choice([1, size, size, size])
    host, inside = (rng.randint(0, 4) * rng.choice([1, unit, unit, unit]) for unit in (address, local))
    try:
        commands = [list(command) for command in plan_rows(bounds, row, unit=local)]
    except TransferBoundsError:
        commands = [[0, row]]
    damage = rng.choice(["none", "none", "start", "size", "drop", "repeat", "empty"])
    at = rng.randrange(len(commands))
    if damage in ("start", "size"):
        commands[at][damage == "size"] += rng.choice([1, size])
    elif damage == "drop":
        del commands[at]
    elif damage == "repeat":
        commands.insert(at, list(commands[at]))
    elif damage == "empty":
        commands.insert(at, [commands[at][0], 0])
    return bounds, local, host, inside, row, commands


def test_the_row_rule_agrees_with_its_lean_model(model, tmp_path):  # noqa: F811
    rng = random.Random(SEED)
    cases = [_case(rng) for _ in range(4000)]
    python = [not row_problem(*case) for case in cases]
    lean = model("row_problem", [
        {"site": [b.max_row_bytes, b.size_multiple, b.address_multiple, local, host, inside],
         "row": row, "commands": commands} for b, local, host, inside, row, commands in cases], tmp_path)
    assert lean == python
    assert min(python.count(True), python.count(False)) > 400
