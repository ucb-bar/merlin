"""Two command streams give the same results, or the comparison says which result differs."""

import json
import random
from pathlib import Path

import pytest

from merlin.oot.grading import command_checks
from merlin.oot.grading.pass_checks import stream
from merlin.verification.command_stream import Abstained, Refuted, check_matmul
from merlin.verification.same_results import HostAccess, check_same_results
from tests.assertions import product_tensors, raises

TRACES = Path(__file__).resolve().parents[1] / "oot" / "data" / "rtlchecks"
DESIGN = command_checks.load("gemmini")
FENCE = (0, None, {})


def program(name="matmul_0_40x17x23"):
    trace = json.loads((TRACES / f"{name}.json").read_text())
    return list(stream(DESIGN, trace["events"])), trace["params"]


def same(before, after, params, **options):
    return check_same_results(DESIGN, (before, params), (after, params), **options)


def test_the_same_products_in_another_order_are_equal():
    commands, params = program()
    stores = [i for i, (_, command, _) in enumerate(commands) if command == "MVOUT.mvout"]
    first, second = commands[4:stores[0] + 1], commands[stores[0] + 1:stores[1] + 1]
    swapped = commands[:4] + second + first + commands[stores[1] + 1:]
    assert swapped != commands
    assert same(commands, swapped, params)["bytes"] == 40 * 23 * 4


def test_results_are_written_before_the_program_ends():
    commands, params = program()
    last = max(i for i, (_, command, _) in enumerate(commands) if command is None)
    unfenced = commands[:last] + commands[last + 1:]
    with raises(Refuted, contains="may not be written yet when the program ends: no fence follows MVOUT.mvout at event"):
        same(commands, unfenced, params)
    assert same(unfenced, commands, params)


LHS, OUT = 0x80002C80, 0x80003080
SPARE = {"destination_row": 200, "destination_rows": 1}  # rows the program does not use


@pytest.mark.parametrize("at, new, verdict, words", [
    # a PRELOAD and its product belong together
    (7, lambda c: [c[0]], Refuted, "not issued one after the other"),
    (7, lambda c: [c[6]], Refuted, "not issued one after the other"),
    (8, lambda c: [c[7]], Refuted, "not issued one after the other"),
    (7, lambda c: [c[5]], Abstained, "a move between PRELOAD and COMPUTE_PRELOADED uses rows PRELOAD names"),
    (7, lambda c: [c[4]], None, ""),  # rows only the product names
    (7, lambda c: [change(c[4], **SPARE)], None, ""),  # other rows
    # declared limits
    (4, lambda c: [change(c[4], destination_rows=17)], Refuted, "more than the 16 the command allows"),
    (4, lambda c: [change(c[4], destination_rows=0)], Refuted, "moves no rows or columns"),
    (4, lambda c: [change(c[1], block_stride=8), c[4]], Refuted, "blocks of 16 rows only 8 rows apart"),
    # loads and stores do not wait for each other in host memory, unless they share local rows
    (13, lambda c: [change(c[4], host_address=OUT, **SPARE)], Refuted, "may still be writing"),
    (13, lambda c: [FENCE, change(c[4], host_address=OUT, **SPARE)], None, ""),
    (13, lambda c: [FENCE, change(c[4], host_address=OUT, **SPARE), c[12]], Refuted, "may still be reading"),
    (13, lambda c: [FENCE, change(c[4], host_address=OUT, **SPARE), change(
        c[12], source_row=200, source_rows=1, source_is_accumulator=0, source_read_full=0)], None, ""),
    # writes outside the outputs
    (59, lambda c: [change(c[12], host_address=LHS, source_rows=1), FENCE], Refuted, "overwrites the input lhs"),
    (59, lambda c: [change(c[12], host_address=OUT + 40 * 23 * 4), FENCE], Abstained, "no array of the program"),
    # scalar code in a routine
    (0, lambda c: [host("load", LHS)], Abstained, "on which its commands may depend"),
    (59, lambda c: [host("load", OUT)], Abstained, "on which its commands may depend"),
    (59, lambda c: [host("store", LHS), host("load", LHS, in_routine=False)], Abstained, "host code reads 1 values that routines wrote, and 0"),
    (0, lambda c: [host("store", 0x1000), host("load", 0x1000)], None, ""),
])
def test_what_an_attack_on_the_check_found(at, new, verdict, words):
    """Changes that an earlier version of the check accepted, most of them wrong on the RTL, and right ones beside them."""
    commands, params = program()
    changed = commands[:at] + new(commands) + commands[at:]
    if verdict is None:
        assert same(commands, changed, params)
    else:
        with raises(verdict, contains=words):
            same(commands, changed, params)


def change(command, **fields):
    return command[0], command[1], {**command[2], **fields}


def host(kind, address, in_routine=True):
    return 0, HostAccess(kind, in_routine), {"address": address, "size": 1}


def test_it_agrees_with_the_exact_product_on_planted_mistakes():
    """Drop, repeat, swap or change one command: accepted exactly when the result is still the product."""
    commands, params = program()
    rng, seen = random.Random(3), {"same": 0, "wrong": 0}
    for i in rng.sample(range(len(commands)), 14):
        at, command, fields = commands[i]
        changed = [commands[:i] + commands[i + 1:], commands[:i + 1] + commands[i:],
                   commands[:i] + commands[i + 1:i + 2] + commands[i:i + 1] + commands[i + 2:]]
        if numbers := [name for name, value in fields.items() if type(value) is int and value]:
            name = rng.choice(numbers)
            changed.append([*commands[:i], (at, command, {**fields, name: value + 1 if (value := fields[name]) else 1}),
                            *commands[i + 1:]])
        for broken in changed:
            verdicts = []
            for check in (lambda s=broken: check_matmul(DESIGN, s, **product_tensors(params)),
                          lambda s=broken: same(commands, [*s, FENCE], params)):  # check_matmul ignores fences
                try:
                    check()
                    verdicts.append("same")
                except Refuted:
                    verdicts.append("wrong")
                except Abstained:
                    verdicts.append("undecided")
            exact, compared = verdicts
            assert compared in (exact, "undecided") or exact == "undecided", (command, verdicts)
            if compared in seen:
                seen[compared] += 1
    assert seen["wrong"] > 20 and seen["same"] > 3


def scaled(commands, bits):
    """The program with a rounded int8 readout, whose operation the spec only names."""
    out = []
    for at, command, fields in commands:
        if command == "MVOUT.mvout":
            fields = {**fields, "source_read_full": 0}
        elif command == "CONFIG.store":
            fields = {**fields, "accumulator_scale_bits": bits}
        out.append((at, command, fields))
    return out


def test_a_rounded_readout_is_equal_only_with_equal_settings_and_inputs():
    commands, params = program()
    params = [{**p, "element": "i8"} if p["output"] else p for p in params]
    for p in params:
        if p["output"]:
            p["shape"] = [40, 23 * 4]  # the stride of the recorded program
    half = scaled(commands, 0x3F000000)
    with raises(Abstained, contains="is not written without it"):  # only the bytes in between
        same(half, half, params)
    with raises(Refuted, contains="holds another value"):
        same(half, scaled(commands, 0x3E800000), params)
    load = next(i for i, (_, command, _) in enumerate(half) if command.startswith("MVIN"))
    at, command, fields = half[load]
    moved = [*half[:load], (at, command, {**fields, "host_address": fields["host_address"] + 1}), *half[load + 1:]]
    with raises(Refuted, contains="holds another value"):
        same(half, moved, params)


def test_host_code_between_routines_is_compared_by_what_it_reads():
    commands, params = program()
    output = next(p for p in params if p["output"])
    load, store = HostAccess("load", False), HostAccess("store", False)
    read = (0, load, {"address": output["address"], "size": 4})
    write = (0, store, {"address": output["address"], "size": 4})
    host = [*commands, FENCE, read, write]
    assert same(host, host, params, same_host=True)["bytes"] == 40 * 23 * 4
    with raises(Abstained, contains="scalar code in a routine"):
        same(host, host, params)  # the host code may differ
    inside = [*commands, FENCE, read, (0, HostAccess("store", True), write[2])]
    with raises(Abstained, contains="scalar code in a routine"):
        same(host, inside, params, same_host=True)

    first = next(i for i, (_, command, _) in enumerate(commands) if command.startswith("MVIN"))
    at, command, fields = commands[first]
    moved = [*commands[:first], (at, command, {**fields, "host_address": fields["host_address"] + 1}), *commands[first + 1:]]
    with raises(Refuted, contains="result 0 that host code reads holds another value"):
        same(host, [*moved, FENCE, read, write], params, same_host=True)


def test_host_code_must_wait_for_the_commands():
    commands, params = program()
    commands = [row for row in commands if row[1] is not None]
    output, source = next(p for p in params if p["output"]), params[0]
    read = (0, HostAccess("load", False), {"address": output["address"], "size": 4})
    write = (0, HostAccess("store", False), {"address": source["address"], "size": 1})
    waited = [*commands, FENCE, read, write]
    assert same(waited, waited, params, same_host=True)
    with raises(Refuted, contains="may still be writing"):
        same(waited, [*commands, read, FENCE, write], params, same_host=True)
    with raises(Refuted, contains="may still be reading"):
        same(waited, [*commands, write, FENCE, read], params, same_host=True)
    with raises(Abstained, contains="already wrong without it"):
        same([*commands, read], waited, params, same_host=True)


def test_a_result_made_from_storage_nothing_wrote_is_wrong():
    commands, params = program()
    first = next(i for i, (_, command, _) in enumerate(commands) if command.startswith("MVIN"))
    unwritten = commands[:first] + commands[first + 1:]
    with raises(Refuted, contains="depends on storage nothing wrote"):
        same(commands, unwritten, params)
    with raises(Abstained, contains="also without it"):  # nothing is learned from a program that was wrong already
        same(unwritten, unwritten, params)


def test_a_wrong_result_names_the_command_behind_it():
    commands, params = program()

    def verdict(broken):
        with pytest.raises(Refuted) as error:
            same(commands, broken, params)
        return str(error.value)

    computes = [i for i, (_, command, _) in enumerate(commands) if command and command.startswith("COMPUTE")]
    loads = [i for i, (_, command, _) in enumerate(commands) if command and command.startswith("MVIN")]
    (at, command, fields), missing = commands[loads[0]], commands[computes[-1]]
    moved = [*commands[:loads[0]], (at, command, {**fields, "host_address": fields["host_address"] + 1}), *commands[loads[0] + 1:]]
    first_user = next(commands[i] for i in computes)
    assert f"{first_user[1]} at event {first_user[0]} adds lhs[1]*rhs[0]" in verdict(moved)
    pair = computes[-1] - 1  # the command that names the result goes with its product
    assert (f"{missing[1]} at event {missing[0]} adds" in (said := verdict(commands[:pair] + commands[computes[-1] + 1:]))
            and said.endswith("only without it"))
    store = next(i for i, (_, command, _) in enumerate(commands) if command == "MVOUT.mvout")
    assert "is no longer written, as MVOUT.mvout does without it" in verdict(commands[:store] + commands[store + 1:])
