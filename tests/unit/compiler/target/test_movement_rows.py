"""Row splitting on real and invented data movers, judged by execution and by planted bugs."""

import random
from dataclasses import replace
from math import lcm
from pathlib import Path

import pytest

from hardware_fixture import invented_movement
from tests.assertions import raises

from merlin.compiler.frontend import ir
from merlin.compiler.schedule import dma
from merlin.compiler.target.common.movement import rows
from merlin.compiler.target.common.movement.rows import Movement, check_on, check_rows, plan_rows, row_problem, split_on, split_rows
from merlin.compiler.target.common.transfers import TransferBounds, TransferBoundsError
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def program(row, trips=2):
    """Load each row of the first buffer into local memory and store it to the second."""
    host, local = f"memref<{row * trips}xi8>", f"memref<{row}xi8, 1>"
    tag = "memref<1xi32>, index"
    return f"""module {{
      func.func @copy(%a: {host}, %out: {host}) {{
        %tile = memref.alloc() : {local}
        %tag = memref.alloc() : memref<1xi32>
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %trips = arith.constant {trips} : index
        %row = arith.constant {row} : index
        scf.for %i = %zero to %trips step %one {{
          %at = arith.muli %i, %row : index
          "memref.dma_start"(%a, %at, %tile, %zero, %row, %tag, %zero)
              : ({host}, index, {local}, index, index, {tag}) -> ()
          "memref.dma_wait"(%tag, %zero, %row) : ({tag}, index) -> ()
          "memref.dma_start"(%tile, %zero, %out, %at, %row, %tag, %zero)
              : ({local}, index, {host}, index, index, {tag}) -> ()
          "memref.dma_wait"(%tag, %zero, %row) : ({tag}, index) -> ()
        }}
        memref.dealloc %tag : memref<1xi32>
        memref.dealloc %tile : {local}
        return
      }}
    }}"""


@pytest.mark.parametrize("name,row,commands", [
    ("gemmini", 48, 4), pytest.param("gemmini", 112, 8, id="eight-row-transfers"), ("mx_gemmini", 112, 8), ("atlas", 4096, 4), ("atlas", 8160, 8)])
def test_every_design_gets_the_fewest_legal_rows(name, row, commands):
    design = load_design(DESIGNS / name / "spec")
    report = check_rows(program(row), split_rows(program(row), design), design)
    assert report["transfers"] == 4 and report["rows"] == commands


def test_a_row_the_mover_cannot_express_is_refused_and_channels_bound_the_rows_in_flight():
    atlas = load_design(DESIGNS / "atlas" / "spec")
    with raises(TransferBoundsError, contains="112 B is not a multiple of the dma load size unit of 32 B"):
        split_rows(program(112), atlas)
    assert check_rows(program(9 * 4096), split_rows(program(9 * 4096), atlas), atlas)["peak_pending"] == 8


def test_a_row_carries_into_the_next_row_of_a_matrix_buffer():
    text = program(96, trips=1).replace("memref<96xi8, 1>", "memref<3x32xi8, 1>").replace(
        "%tile, %zero", "%tile, %zero, %zero").replace("memref<3x32xi8, 1>, index", "memref<3x32xi8, 1>, index, index")
    bounds = {d: TransferBounds("dma", d, 40, 8, 8) for d in ("load", "store")}
    machine = Movement(**bounds, local_rows=(8,))
    assert check_on(text, split_on(text, machine), machine)["rows"] == 6


# ---- invented machines -----------------------------------------------------------------------------


def execute(bounds, local, host, inside, row, commands):
    """A mover that faults on an illegal command, run on real bytes: the destination, or None."""
    source = [(7 * i + 3) % 251 for i in range(host + row + 64)]
    destination = [None] * (inside + row + 64)
    for start, size in commands:
        if (not 0 < size <= bounds.max_row_bytes or size % bounds.size_multiple or start < 0
                or (host + start) % bounds.address_multiple or (inside + start) % local):
            return None
        for byte in range(start, min(start + size, row + 64)):
            destination[inside + byte] = source[host + byte]
    return destination == [None] * inside + source[host:host + row] + [None] * 64


def test_plans_for_invented_movers_execute_and_corrupted_ones_never_pass():
    rng, verdicts = random.Random(20261222), {}
    for _ in range(4000):
        machine = invented_movement(rng)
        bounds, local = rng.choice((machine.load, machine.store)), machine.local_rows[0]
        row = rng.randint(1, 40) * rng.choice((1, bounds.size_multiple))
        try:
            commands = list(plan_rows(bounds, row, unit=local))
        except TransferBoundsError:
            verdicts["refused"] = verdicts.get("refused", 0) + 1
            continue
        assert execute(bounds, local, 0, 0, row, commands) and not row_problem(bounds, local, 0, 0, row, commands)
        index = rng.randrange(len(commands))
        start, size = commands[index]
        match rng.randrange(4):
            case 0: commands[index] = (start + rng.choice((-1, 1)) * rng.randint(1, 8), size)
            case 1: commands[index] = (start, size + rng.choice((-1, 1)) * rng.randint(1, 16))
            case 2: del commands[index]
            case 3: commands.insert(index, commands[index])
        accepted = not row_problem(bounds, local, 0, 0, row, commands)
        correct = bool(execute(bounds, local, 0, 0, row, commands))
        assert correct or not accepted, (bounds, local, row, commands)
        verdicts[accepted, correct] = verdicts.get((accepted, correct), 0) + 1
    assert verdicts["refused"] > 500 and verdicts[False, False] > 1000


def test_programs_for_invented_movers_pass_their_checker():
    rng, split = random.Random(7), 0
    for _ in range(60):
        machine = invented_movement(rng)
        # Both trips must start on a legal address, so the row is a whole number of every unit.
        unit = lcm(*machine.local_rows, *(getattr(b, f) for b in (machine.load, machine.store)
                                          for f in ("size_multiple", "address_multiple")))
        text = program(unit * rng.randint(1, 6))
        try:
            report = check_on(text, split_on(text, machine), machine)
        except TransferBoundsError:
            continue
        split += report["rows"] > report["transfers"]
        assert machine.channels is None or report["peak_pending"] <= machine.channels
    assert split > 10


# ---- the checker -----------------------------------------------------------------------------------

def test_operations_of_a_target_dialect_keep_their_place_among_the_rows():
    use = '"npu.compute"(%tile) : (memref<112xi8, 1>) -> ()'
    wait = '"memref.dma_wait"(%tag, %zero, %row) : (memref<1xi32>, index, index) -> ()'
    text = program(112)
    first = text.index(wait) + len(wait)
    text = text[:first] + "\n" + use + text[first:]
    text = text.replace("module {", 'module {\n"npu.device"() {name = "npu"} : () -> ()', 1)
    good = split_on(text, MACHINE)
    assert check_on(text, good, MACHINE)["rows"] == 8
    module = dma.parse_native_dma(good)
    compute = next(op for op in module.walk() if ir.op_name(op) == "npu.compute")
    waits = [op for op in compute.parent.ops if ir.op_name(op) == "memref.dma_wait"]
    compute.detach()
    waits[0].parent.insert_op_before(compute, waits[1])  # one row is still arriving
    with raises(ValueError, contains="outstanding DMA transfer"):
        check_on(text, ir.print_generic(module), MACHINE)
    with raises(ValueError, contains="program around the transfers"):
        check_on(text, good.replace('name = "npu"', 'name = "gpu"'), MACHINE)


MACHINE = Movement(TransferBounds("dma", "load", 64, 1, 1), TransferBounds("dma", "store", 64, 1, 1), (16,))


@pytest.mark.parametrize("edit,reason", [
    (lambda t: program(112), "exceeds the dma bound"),
    (lambda t: t.replace("value = 48 : index", "value = 32 : index"), "row moves bytes its transfer does not"),
    (lambda t: t.replace("%tile, %z", "%tile, %one", 1), "outstanding DMA transfer"),
    (lambda t: t.replace("value = 2 : index", "value = 1 : index"), "program around the transfers"),
], ids=["unsplit", "short", "shifted", "fewer trips"])
def test_the_checker_refuses_planted_bugs(edit, reason):
    good = split_on(program(112), MACHINE).replace("%zero", "%z")
    check_on(program(112), good, MACHINE)
    bad = edit(good)
    assert bad != good
    with pytest.raises(ValueError, match=reason):
        check_on(program(112), bad, MACHINE)


def test_the_checker_judges_the_machine_it_is_given_not_the_one_the_pass_used():
    text = split_on(program(112), MACHINE)
    narrow = replace(MACHINE, load=replace(MACHINE.load, max_row_bytes=48))
    with raises(TransferBoundsError, contains="64 B exceeds the dma bound of 48 B"):
        check_on(program(112), text, narrow)


def test_every_declared_fact_changes_a_plan_or_a_verdict():
    """One fact at a time: a fact no program depends on should not be declared as needed."""
    base = Movement(TransferBounds("dma", "load", 64, 4, 4), TransferBounds("dma", "store", 64, 4, 4), (4,), 8)

    def outcome(machine, row=1024):
        try:
            return split_on(program(row, trips=1), machine)
        except TransferBoundsError as refusal:
            return str(refusal)

    changes = {
        "channels": replace(base, channels=2), "local_rows": replace(base, local_rows=(48,)),
        **{f"{d}.{field}": replace(base, **{d: replace(getattr(base, d), **{field: value})})
           for d in ("load", "store")
           for field, value in (("max_row_bytes", 32), ("size_multiple", 64), ("address_multiple", 24))}}
    same = [fact for fact, machine in changes.items()
            if outcome(machine) == outcome(base) and outcome(machine, 100) == outcome(base, 100)]
    assert not same
    assert rows.resolve(load_design(DESIGNS / "atlas" / "spec")).channels == 8
