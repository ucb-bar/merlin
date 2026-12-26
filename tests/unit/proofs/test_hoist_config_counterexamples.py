"""The two kernels on which ``hoist_config`` used to break a working configuration.

Both are refuted for the old primitive in ``merlin/compiler/schedule/commands/primitives.lean``: there
``check_config`` accepts the input and rejects what the old primitive returned. The fixed primitive
refuses both.
"""

from merlin.compiler.schedule.commands.verify import check_config
from merlin.compiler.schedule.commands.ir import CommandSchedule, TensorArg, call, loop
from merlin.compiler.schedule.commands.primitives import Cursor, NotApplicable, hoist_config
from tests.assertions import raises

ARG = (TensorArg("a", (8,), "i8", "read"),)


def test_hoist_config_sees_a_setter_inside_a_nested_loop():
    k = CommandSchedule(
        "k",
        ARG,
        (
            loop(
                "i",
                2,
                call("config_a", sets={"s": 1}),
                call("mm", assumes={"s": 1}),
                loop("j", 1, call("config_b", sets={"s": 2})),
            ),
        ),
    )
    assert check_config(k).ok
    with raises(NotApplicable, contains="config_b also sets ['s']"):
        hoist_config(k, Cursor(loops=("i",), index=0))


def test_hoist_config_does_not_move_a_setter_above_an_earlier_use():
    k = CommandSchedule(
        "k",
        ARG,
        (
            call("config_0", sets={"s": 0}),
            loop("i", 1, call("mm", assumes={"s": 0}), call("config_a", sets={"s": 1})),
        ),
    )
    assert check_config(k).ok
    with raises(NotApplicable, contains="mm runs before config_a"):
        hoist_config(k, Cursor(loops=("i",), index=1))
