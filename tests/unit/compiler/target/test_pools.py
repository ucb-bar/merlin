"""Maximum pools as command schedules: on Gemmini, on units that do not exist, and with one number wrong."""

import random
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from merlin.compiler.schedule.commands.ir import Ptr, evaluate, instances
from merlin.compiler.semantic.convolution import Window2D
from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
from merlin.compiler.target.systolic.dense.products import ScheduleRefused
from merlin.compiler.target.systolic.elementwise.pools import plan_pool
from merlin.compiler.lower.checks import check_schedules
from merlin.verification.schedule import ScheduleError
from tests.unit.compiler.target.test_sums import change
from tests.unit.compiler.target.test_windows import GEMMINI

POOLS = [Window2D((1, 112, 112, 64), (3, 3), (2, 2), padding=(1, 1, 1, 1)), Window2D((2, 9, 8, 5), (3, 3), (2, 2), padding=(1, 1, 0, 2)),
         Window2D((1, 40, 7, 35), (2, 2), (2, 2)), Window2D((1, 5, 30, 16), (3, 3), (1, 1), padding=(2, 2, 2, 2)),
         Window2D((1, 6, 6, 3), (1, 1), (3, 3))]


def small(rows):
    """Gemmini with banks of ``rows`` partial sums."""
    instructions = deepcopy(GEMMINI.isa["instructions"])
    for row in instructions:
        for form in row.get("payloads") or ():
            for case in form.get("cases", ()):
                if case["op"] == "pool":
                    case["reads"][-1] = rows
    return replace(GEMMINI, isa={**GEMMINI.isa, "instructions": instructions})


def execute(schedule, x):
    """What the commands store. A row nobody has set, or reads past the image, would show as the highest byte."""
    sums, (_, out) = {}, schedule.args
    (size, _, stride, *_), result = schedule.window, np.zeros(out.nbytes, np.int64)
    for call, env in instances(schedule):
        v = {name: evaluate(value.offset if isinstance(value, Ptr) else value, env) for name, value in call.args}
        base, cols = v["accumulator_row"], v["cols"]
        if call.instr == "pool_store":
            for y, x_ in np.ndindex(v["out_rows"], v["out_columns"]):
                held = [sums.get(base + (y * stride + i) * v["columns"] + x_ * stride + j, np.full(cols, 127))[:cols]
                        for i, j in np.ndindex(size, size)]
                at = v["host"] + (y * v["line"] + x_) * v["stride"]
                result[at:at + cols] = np.max(held, 0)
            continue
        for row in range(v["rows"]):
            at = v.get("host", 0) + row * v.get("stride", 0)
            sums[base + row] = x.ravel()[at:at + cols].astype(np.int64) if call.instr == "sum_load" else np.full(cols, v["value"])
    return result.reshape(out.shape)


def pooled(window, x):
    top, left, bottom, right = window.padding
    x = np.pad(x, ((0, 0), (top, bottom), (left, right), (0, 0)), constant_values=-128)
    (size, _), (stride, _) = window.kernel, window.stride
    return np.stack([np.stack([x[:, y * stride:y * stride + size, z * stride:z * stride + size].max((1, 2))
                               for z in range(window.output_spatial[1])], 1) for y in range(window.output_spatial[0])], 1)


def draw(window):
    return np.random.default_rng(3).integers(-128, 128, window.input_shape)


@pytest.mark.parametrize("design", [GEMMINI, small(64), small(9)], ids=["gemmini", "bank64", "bank9"])
@pytest.mark.parametrize("window", POOLS, ids=lambda w: "x".join(map(str, w.input_shape)))
def test_each_pool_is_computed_from_one_bank_at_a_time(design, window):
    schedule, x = plan_pool(window, design), draw(window)
    text = print_schedules({"p": schedule})
    assert print_schedules(read_schedules(text)) == text
    assert check_schedules(text, text, design)["p"]["commands"] == sum(1 for _ in instances(schedule))
    assert np.array_equal(execute(schedule, x), pooled(window, x))


def test_a_window_larger_than_a_bank_is_refused():
    with pytest.raises(ScheduleRefused, match="no store pools a window"):
        plan_pool(POOLS[0], small(8))
    with pytest.raises(ScheduleError, match="it waits for"):
        check_schedules(None, print_schedules({"p": plan_pool(POOLS[0], GEMMINI)}), small(64))


def test_an_accepted_change_still_computes_the_pool():
    rng, window = random.Random(7), POOLS[1]
    schedule, x, accepted = plan_pool(window, GEMMINI), draw(window), 0
    want = pooled(window, x)
    for _ in range(400):
        other = replace(schedule, body=change(schedule.body, rng.randrange(len(schedule.body)), rng))
        try:
            check_schedules(None, print_schedules({"p": other}), GEMMINI)
        except (ScheduleError, ValueError):
            continue
        accepted += 1
        assert np.array_equal(execute(other, x), want)
    assert 0 < accepted < 100
