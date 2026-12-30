"""The schedule checker refuses a schedule that computes anything but its product."""

import random
from math import prod
from pathlib import Path

import pytest

from merlin.compiler.lower.checks import APART, check_schedules, issued
from merlin.compiler.target.common.loops.scf_commands import print_schedules
from merlin.compiler.target.systolic.dense.products import plan
from merlin.contracts import load_design
from merlin.verification.command_stream import check_matmul
from merlin.verification.schedule import ScheduleError, check_schedule

GEMMINI = load_design(Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini" / "spec")
TEXT = print_schedules({"p": plan((17, 20, 16), GEMMINI)})


def lines(change):
    """The schedule after ``change`` edits the list of its lines."""
    rows = TEXT.splitlines()
    change(rows)
    return "\n".join(rows)


def call(rows, name):
    return next(i for i, row in enumerate(rows) if f'instruction = "{name}"' in row)


def drop(name):
    return lines(lambda rows: rows.pop(call(rows, name)))


def repeat(name):
    return lines(lambda rows: rows.insert(call(rows, name), rows[call(rows, name)]))


def test_the_plan_is_accepted():
    assert check_schedules(TEXT, TEXT, GEMMINI) == {"p": {"commands": 4 + 2 + 2 * 4 + 2}}


@pytest.mark.parametrize("text, reason", [
    (drop("lhs_load"), "multiplies rows that hold no such inputs"),
    (drop("weight_load"), "copies a row that does not hold that much"),
    (drop("store"), "never stored"),
    (drop("preload"), "no result"),
    (drop("compute"), "the product does not follow"),
    (TEXT.replace("value = 320 : i64", "value = 300 : i64"), "stores a row of something else"),  # the wrong left row
    (TEXT.replace('host = "rhs"', 'host = "lhs"'), "pointers differ"),
    (TEXT.replace('instruction = "store"', 'instruction = "erase"'), "unsupported .* instruction: erase"),
    (TEXT.replace('sym_name = "p"', 'sym_name = "q"'), "changed which products"),
    ("not IR", "holds no schedules"),
    # 64 * 64 is 0 in i8, not 4096.
    (TEXT.replace("  %", '  %900 = "arith.constant"() <{value = 64 : i8}> : () -> i8\n  %', 1), "unsupported command index type"),
])
def test_a_changed_program_is_refused(text, reason):
    assert text != TEXT
    with pytest.raises(ScheduleError, match=reason):
        check_schedules(TEXT, text, GEMMINI)


def test_one_name_cannot_stand_for_both_inputs():
    """It would let the program compute B * B."""
    text = TEXT.replace('["lhs", "rhs", "output"]', '["a", "a", "output"]').replace('host = "lhs"', 'host = "a"')
    with pytest.raises(ScheduleError, match="differs from its named base pointers"):
        check_schedules(None, text.replace('host = "rhs"', 'host = "a"'), GEMMINI)


def test_operands_have_the_units_width():
    text = TEXT.replace('types = ["i8", "i8", "i32"]', 'types = ["i32", "i32", "i32"]')
    assert text != TEXT
    with pytest.raises(ScheduleError, match="which are no tile of it"):
        check_schedules(None, text, GEMMINI)


def test_a_repeated_store_is_harmless():
    """The output is still the product. Only a pass that asks for proven steps has to keep each command."""
    assert check_schedules(TEXT, repeat("store"), GEMMINI)["p"]["commands"] == 18


def test_the_parts_of_a_wide_load_do_not_overlap():
    """The design's own command puts them one tile height apart, so its rows may be no higher."""
    import copy

    from merlin.compiler.target.systolic.dense.passes import widen_loads

    wide = widen_loads(print_schedules({"p": plan((32, 64, 64), GEMMINI)}), GEMMINI)
    check_schedules(None, wide, GEMMINI)
    flat = copy.copy(GEMMINI)
    software = copy.deepcopy(dict(GEMMINI.software))
    for row in software["mappings"].values():
        if row["operation"] == "matmul":
            row["tile"] = [8, *row["tile"][1:]]
    object.__setattr__(flat, "software", software)
    with pytest.raises(ScheduleError, match="puts blocks of 16 rows only 8 rows apart"):
        check_schedules(None, wide, flat)


SMALL = plan((17, 20, 16), GEMMINI)
STREAM = list(issued(SMALL, GEMMINI))
TENSORS = [{"name": t.name, "address": at * APART, "shape": t.shape, "bytes": t.nbytes // prod(t.shape)}
           for at, t in enumerate(SMALL.args, 1)]


def changed(command, **fields):
    """What the check says when every ``command`` of the plan has other field values."""
    stream = [(at, name, {**given, **fields} if name == command else given) for at, name, given in STREAM]
    return check_schedule(GEMMINI, stream, *TENSORS)


def test_a_setting_that_changes_values_is_not_ignored():
    assert changed("CONFIG.load") == {"commands": 16}
    for command, fields in (("CONFIG.load", {"scale_bits": 0x40000000}), ("CONFIG.execute", {"transpose_a": 1})):
        assert next(given for _, name, given in STREAM if name == command).keys() >= fields.keys()
        with pytest.raises(ScheduleError):
            changed(command, **fields)


def test_what_it_accepts_the_check_on_numbers_accepts_too():
    """Both read the same spec, but share no rule about products. Here any bit of any command can be wrong."""
    width = {(f"{row['id']}.{form['name']}", field["name"]): field["width"] for row in GEMMINI.isa["instructions"]
             for form in row["payloads"] for register in form["registers"] for field in register["fields"]}
    rng, accepted, refused = random.Random(20261224), 0, 0
    for _ in range(250):
        stream, i = list(STREAM), rng.randrange(len(STREAM))
        at, name, given = stream[i]
        if name is None or rng.random() < 0.2:
            stream.insert(rng.randrange(len(stream)), stream.pop(i))
        else:
            field = rng.choice(list(given))
            stream[i] = at, name, {**given, field: given[field] ^ 1 << rng.randrange(width[name, field])}
        try:
            check_schedule(GEMMINI, stream, *TENSORS)
        except ScheduleError:
            refused += 1
        else:
            accepted += 1
            check_matmul(GEMMINI, stream, *TENSORS)
    assert accepted > 50 and refused > 50


def test_window_zero_fill_must_leave_all_live_taps():
    """One padded output followed by one real pixel, using the ordinary two-row dot product."""
    tensors = [
        {"name": "image", "address": APART, "shape": (1, 1, 1, 1), "bytes": 1},
        {"name": "weights", "address": 2 * APART, "shape": (1, 1, 1, 2), "bytes": 1},
        {"name": "out", "address": 3 * APART, "shape": (2, 2), "bytes": 4},
    ]
    window = (1, 1, 1, 1, 1, 1, 1, 0, 0, 0)

    def padded(addresses):
        for at, name, fields in issued(plan((2, 1, 2), GEMMINI), GEMMINI):
            if fields.get("host_address") == APART:
                for row, address in enumerate(addresses):
                    yield at, name, dict(fields, host_address=address, destination_row=row, destination_rows=1)
            else:
                yield at, name, fields

    assert check_schedule(GEMMINI, padded([0, APART]), *tensors, window=window)["commands"] == 6
    for addresses in ([0, 0], [APART, 0], [0], [0, APART + 1]):
        with pytest.raises(ScheduleError):
            check_schedule(GEMMINI, padded(addresses), *tensors, window=window)
