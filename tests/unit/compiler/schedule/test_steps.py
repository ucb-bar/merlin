"""Merlin makes the changes a pass asks for, and only those that leave the issued commands the same."""

from pathlib import Path

import pytest

from merlin.compiler.lower.checks import check_same_commands, check_schedules
from merlin.compiler.lower.target_pass import apply_steps, keep_checked
from merlin.compiler.schedule.commands.ir import Const, Loop
from merlin.compiler.schedule.commands.primitives import Cursor, unroll
from merlin.compiler.schedule.commands.steps import drop, hoist, move
from merlin.compiler.target.common.loops.scf_commands import map_schedules, print_schedules, read_schedules
from merlin.compiler.target.systolic.dense import passes
from merlin.compiler.target.systolic.dense.products import plan
from merlin.contracts import load_design
from merlin.verification.reorder import ReorderError

DESIGN = Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini" / "spec"
GEMMINI = load_design(DESIGN)
WIDE = print_schedules({"wide": plan((64, 64, 512), GEMMINI)})


def commands(text):
    return {symbol: row["commands"] for symbol, row in check_schedules(None, text, GEMMINI).items()}


def path(schedule):
    m, n = schedule.body[0], schedule.body[0].body[0]
    return m.var, n.var, n.body[0].var


def test_a_load_repeated_by_an_outer_loop_moves_in_front_of_it():
    def steps(schedule):
        m, n, panel = path(schedule)
        return [(unroll, Cursor((m, n, panel))), (hoist, Cursor((m, n), 0))]

    refused = {}
    text = apply_steps(WIDE, steps, DESIGN, refused)
    assert not refused and commands(text) == {"wide": commands(WIDE)["wide"] - 16}


def test_a_step_that_changes_the_result_is_skipped_and_the_others_are_kept():
    def steps(schedule):
        m, n, panel = path(schedule)
        return [(unroll, Cursor((m, n, panel))), (drop, Cursor((m, n), 0)), (move, Cursor((m, n), 2), 0),
                (hoist, Cursor((m, n), 1)), (hoist, Cursor((m, n), 0)), (drop, Cursor((m, n), 9))]

    refused = {}
    text = apply_steps(WIDE, steps, DESIGN, refused)
    assert commands(text) == {"wide": commands(WIDE)["wide"] - 16}
    lost, early, other, missing = refused["wide"]
    assert lost.startswith("drop") and early.startswith("move") and "which it may depend on" in early
    assert "unbound variables" in other and "does not exist" in missing


@pytest.mark.parametrize("name, proved", [("reuse_operands", True), ("overlap_loads", True), ("widen_loads", False)])
def test_the_rule_also_judges_whole_passes(name, proved):
    after = getattr(passes, name)(WIDE, GEMMINI)
    assert after != WIDE
    if proved:
        check_same_commands(*(read_schedules(text)["wide"] for text in (WIDE, after)), GEMMINI)
    else:  # it issues other commands: the replay of the product judges it
        with pytest.raises(ReorderError, match="not a command of the original"):
            check_same_commands(*(read_schedules(text)["wide"] for text in (WIDE, after)), GEMMINI)


def test_only_the_routine_a_pass_breaks_stays_as_it_was():
    from dataclasses import replace

    small = read_schedules(print_schedules({"small": plan((16, 16, 16), GEMMINI)}))
    before = print_schedules({**read_schedules(WIDE), **small})

    def never_add(s):
        if isinstance(s, Loop):
            return replace(s, body=tuple(map(never_add, s.body)))
        return replace(s, args=tuple((k, Const(0) if k == "accumulate" else v) for k, v in s.args))

    def bad(schedule):
        return replace(schedule, body=tuple(map(never_add, schedule.body)))

    refused = {}
    after = keep_checked(before, map_schedules(passes.widen_loads(before, GEMMINI), bad), DESIGN, refused)
    assert list(refused) == ["wide"] and "without each step of K exactly once" in refused["wide"][0]
    assert read_schedules(after)["wide"] == read_schedules(before)["wide"]

    refused = {}
    assert keep_checked(before, "not IR", DESIGN, refused) == before and "holds no schedules" in refused["every routine"][0]
