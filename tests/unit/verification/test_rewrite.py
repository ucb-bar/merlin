"""Only repeats and the order of independent commands may differ. What each one touches comes from the design's spec."""

from pathlib import Path

import pytest

from merlin.compiler.lower.checks import APART, issued
from merlin.compiler.target.systolic.dense.products import plan
from merlin.contracts import load_design
from merlin.contracts.isa.operands import commands
from merlin.verification.reorder import ReorderError
from merlin.verification.rewrite import check_same_commands

DESIGN = load_design(Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini" / "spec")
SCHEDULE = plan((16, 16, 48), DESIGN)
COMMANDS = [(command, fields) for _, command, fields in issued(SCHEDULE, DESIGN) if command]
BUFFERS = [(at * APART, at * APART + tensor.nbytes) for at, tensor in enumerate(SCHEDULE.args, 1)]
SETTINGS = next(i for i, (command, _) in enumerate(COMMANDS) if not command.startswith("CONFIG"))


def check(after, before=COMMANDS):
    check_same_commands(DESIGN, before, after, BUFFERS)


def positions(name):
    return [i for i, (command, _) in enumerate(COMMANDS) if command.startswith(name)]


def moved(at, to, count=1):
    rest = COMMANDS[:at] + COMMANDS[at + count:]
    return rest[:to] + COMMANDS[at:at + count] + rest[to:]


def test_independent_commands_may_change_places():
    last_load = positions("MVIN")[-1]
    check(moved(last_load, SETTINGS))
    check(COMMANDS, moved(last_load, SETTINGS))


def test_a_repeated_load_may_go():
    load = COMMANDS[SETTINGS]
    check(COMMANDS, COMMANDS[:SETTINGS + 1] + [load] + COMMANDS[SETTINGS + 1:])


@pytest.mark.parametrize("after, words", [
    (moved(positions("MVIN")[-1], len(COMMANDS) - 1), "which it may depend on"),  # after the product that reads it
    (moved(positions("MVOUT")[0], positions("PRELOAD")[0]), "which it may depend on"),
    (COMMANDS[:-1], "was dropped"),
    (moved(positions("PRELOAD")[0], SETTINGS), "not a command of the original"),  # apart from its product
])
def test_a_change_that_matters_is_refused(after, words):
    with pytest.raises(ReorderError, match=words):
        check(after)


def test_the_settings_a_command_uses_are_part_of_it():
    at = next(i for i, (command, _) in enumerate(COMMANDS) if command == "CONFIG.store")
    name, fields = COMMANDS[at]
    other = name, {**fields, "host_stride_bytes": fields["host_stride_bytes"] + 64}
    check([other, *COMMANDS])  # nothing uses it before its last value is set
    check([*COMMANDS, other])
    store = positions("MVOUT")[0]
    check([*COMMANDS[:at], *COMMANDS[at + 1:store], COMMANDS[at], *COMMANDS[store:]])
    with pytest.raises(ReorderError, match="not a command of the original"):
        check([*COMMANDS[:store], other, *COMMANDS[store:]])
    with pytest.raises(ReorderError, match="comes between PRELOAD"):
        check([*COMMANDS[:(first := positions("PRELOAD")[0] + 1)], other, *COMMANDS[first:]])


def test_a_setting_the_design_refuses_cannot_be_added():
    """A setting that no command uses is still issued, so it must be one the design allows."""
    name, fields = next(row for row in COMMANDS if row[0] == "CONFIG.load")
    form = next(form for key, _, _, form in commands(DESIGN.isa) if key == name)
    field = next(f for register in form["registers"] for f in register["fields"] if "maximum" in f)
    beyond = name, {**fields, field["name"]: field["maximum"] + 1}
    for at in (0, len(COMMANDS) // 2, len(COMMANDS)):
        with pytest.raises(ReorderError, match="more than the"):
            check([*COMMANDS[:at], beyond, *COMMANDS[at:]])


def test_every_address_is_in_a_buffer():
    with pytest.raises(ReorderError, match="outside every buffer"):
        check_same_commands(DESIGN, COMMANDS, moved(positions("MVIN")[-1], SETTINGS), BUFFERS[1:])
