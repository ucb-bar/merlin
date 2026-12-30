"""Finding the instructions a design describes for a command."""

from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.issue import Command, Data, NoCommand, issues, registers

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"
INSTRUCTIONS = load_design(DESIGNS / "gemmini" / "spec").isa["instructions"]


def test_a_load_can_use_each_of_the_loaders_with_its_own_stride_setting():
    ways = issues(INSTRUCTIONS, "move", [Data("host", 4096, 16, 64, stride=512)],
                  Data("scratchpad", 32, 16, 64, block_stride=16))
    assert sorted(way.commands[0].instruction for way in ways) == ["MVIN", "MVIN2", "MVIN3"]
    assert len({tuple(way.settings[0].fields.items()) for way in ways}) == 3


def test_a_product_places_its_result_before_it_runs_and_can_reuse_the_weights_it_holds():
    left, result = Data("scratchpad", 0, 16, 16), Data("accumulator", 0, 16, 16, accumulate=1)
    fresh = issues(INSTRUCTIONS, "matmul", [left, Data("scratchpad", 64, 16, 16)], result)[0]
    held = issues(INSTRUCTIONS, "matmul", [left, Data(None)], result)[0]
    assert [c.instruction for c in fresh.commands] == ["PRELOAD", "COMPUTE_PRELOADED"]
    assert [c.instruction for c in held.commands] == ["PRELOAD", "COMPUTE_ACCUMULATE"]
    assert fresh.settings == held.settings
    assert registers(INSTRUCTIONS, fresh.settings[0]) == registers(INSTRUCTIONS, held.settings[0])


def test_a_value_that_does_not_fit_its_field_is_refused():
    way, = [w for w in issues(INSTRUCTIONS, "move", [Data("accumulator", 0, 16, 16)],
                              Data("host", 4096, 16, 16, stride=64))]
    command = way.commands[0]
    field = next(name for name, value in command.fields.items() if value == 16)
    with pytest.raises(NoCommand):
        registers(INSTRUCTIONS, Command(command.instruction, command.form, {**command.fields, field: 1 << 20}))


def test_a_design_that_describes_no_such_command_is_refused():
    with pytest.raises(NoCommand):
        issues(load_design(DESIGNS / "mx_gemmini" / "spec").isa["instructions"], "matmul",
               [Data("scratchpad", 0, 16, 16), Data("scratchpad", 64, 16, 16)], Data("accumulator", 0, 16, 16))
