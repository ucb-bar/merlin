"""Judge the shared ``commands`` level by what the design's own commands do.

A schedule is lowered to the commands the design would issue (:mod:`merlin.compiler.lower.device_commands`), and those are
judged by what its spec says they read, write and compute. So nothing here describes a target, and whoever wrote the
passes, what is checked is what runs.
"""

from __future__ import annotations

from math import prod

from merlin.compiler.lower.device_commands import WAIT, select
from merlin.compiler.schedule.commands.ir import (
    ConcretePtr,
    Loop,
    concretize,
    instances,
)
from merlin.compiler.target.common.loops.scf_commands import read_schedules
from merlin.contracts.isa.encoding import decode_payload
from merlin.verification import rewrite, slots
from merlin.verification.schedule import (
    COMMAND_LIMIT,
    ScheduleError,
    TransferProfile,
    check_schedule,
)

#: Tensors lie this far apart in the host memory the commands address, so none reaches into another.
APART = 1 << 40


def _read(text):
    from xdsl.utils.exceptions import ParseError, VerifyException

    try:
        return read_schedules(text)
    except (ParseError, VerifyException, ValueError) as error:
        raise ScheduleError(f"the text holds no schedules: {error}") from None


def _instances(schedule):
    def count(body):
        return sum(s.extent * (1 + count(s.body)) if isinstance(s, Loop) else 1 for s in body)

    if (commands := count(schedule.body)) > COMMAND_LIMIT:
        raise ScheduleError(f"issues {commands} commands; more than {COMMAND_LIMIT} are not checked")
    return instances(schedule)


def computes(schedule):
    """What a routine has to compute: on which tensors, the window of a convolution or a pool, and the constant of a sum."""
    return schedule.args, schedule.window, schedule.offset, schedule.sum_relu


def issued(schedule, design):
    """(where, command, the fields in its registers) for every command a routine issues. One without a name is a wait."""
    return _issued(select(schedule, design), design)


def _issued(selected, design):
    base = {tensor.name: at * APART for at, tensor in enumerate(selected.args, 1)}
    rows, fields = {row["id"]: row for row in design.isa["instructions"]}, {}
    for call, loops in _instances(selected):
        where = f"in iteration {[*loops.values()]}"
        if call.instr == WAIT:
            yield where, None, {}
            continue
        registers = tuple((name, (base[value.tensor] + value.offset if isinstance(value, ConcretePtr) else value) & (1 << 64) - 1)
                          for name, value in concretize(call, loops).items())
        if (found := fields.get((call.instr, registers))) is None:
            row = rows[call.instr.partition(".")[0]]
            unused = {register["register"]: 0 for form in row["payloads"] for register in form["registers"]}
            _, decoded = decode_payload(row, {**unused, **dict(registers)})
            found = fields[call.instr, registers] = {k: v for register in decoded.values() for k, v in register.items()}
        yield where, call.instr, found


def check_product(schedule, design, *, profile=None) -> dict:
    """The routine computes its product, convolution, sum or pool; returns how many commands it issues."""
    count = len(schedule.args)
    if not 2 <= count <= 4 or [tensor.access for tensor in schedule.args] != [*["read"] * (count - 1), "write"]:
        raise ScheduleError("the tensors are not those of one matrix product")
    if design.software.get("programming", {}).get("hazard_policy") == "software_scheduled":
        if schedule.window or schedule.offset is not None:
            raise ScheduleError("a unit whose software places the waits has no window or sum schedule yet")
        commands = ((call, concretize(call, loops), loops) for call, loops in _instances(schedule))
        return slots.check(design, schedule.args, commands, profile=profile)
    selected = select(schedule, design)
    tensors = [{"name": tensor.name, "address": at * APART, "shape": tensor.shape, "bytes": tensor.nbytes // prod(tensor.shape)}
               for at, tensor in enumerate(selected.args, 1)]
    tensors.append(tensors.pop(count - 1))  # the constant that the lowering adds is an input
    return check_schedule(design, _issued(selected, design), *tensors, window=schedule.window,
                          offset=schedule.offset, sum_relu=schedule.sum_relu, profile=profile)


def check_schedules(before: str | None, after: str, design, *, profile=False) -> dict:
    """Every schedule of the ``commands`` text ``after`` computes its product, and ``before``'s products remain."""
    old, new = _read(before) if before is not None else {}, _read(after)
    if not new or before is not None and {s: computes(r) for s, r in old.items()} != {s: computes(r) for s, r in new.items()}:
        raise ScheduleError("the pass changed which products are computed")
    report, checked = {}, {}
    for symbol, schedule in new.items():
        try:
            for version in (schedule, old[symbol]) if symbol in old else (schedule,):
                if version not in checked:
                    traffic = TransferProfile() if profile else None
                    checked[version] = check_product(version, design, profile=traffic)
                    if traffic is not None:
                        checked[version]["tensor_payloads"] = traffic.tensors
                if checked[version].get("arithmetic") != checked[schedule].get("arithmetic"):
                    raise ScheduleError("the pass changed the numerical contract of an output tile")
                if checked[version].get("readout") != checked[schedule].get("readout"):
                    raise ScheduleError("the pass changed the scaled readout")
        except ValueError as error:
            raise ScheduleError(f"{symbol}: {error}") from None
        report[symbol] = dict(checked[schedule])
        if profile and symbol in old:
            report[symbol]["before"] = checked[old[symbol]]
    return report


def check_same_commands(before, after, design) -> None:
    """The schedule ``after`` issues the commands of ``before``, except for repeats and the order of independent ones."""
    if computes(before) != computes(after):
        raise ScheduleError("the schedules do not have the same tensors")
    selected = [select(schedule, design) for schedule in (before, after)]
    buffers = [(at * APART, at * APART + tensor.nbytes) for at, tensor in enumerate(selected[0].args, 1)]
    rewrite.check_same_commands(design, *([(command, fields) for _, command, fields in _issued(schedule, design) if command]
                                          for schedule in selected), buffers)
