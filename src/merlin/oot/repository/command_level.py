"""Check the shared ``commands`` level of a compile: whoever wrote its passes, the schedules must be right.

The driver returns the level's final text and the text on both sides of every pass that ran on it. Merlin
judges the final schedules by the design's own commands (:mod:`merlin.compiler.lower.checks`), requires them to be
the products the host program calls, and names the pass that broke one.
"""

from __future__ import annotations

from pathlib import Path

from merlin.common.digest import sha256_text, write_pretty_json
from merlin.compiler.lower.checks import check_schedules
from merlin.oot.repository.manifest import SHARED_COMMANDS as DIALECT
from merlin.verification.schedule import ScheduleError

RECEIPT = "command-schedules.json"
SCHEMA = "merlin.oot.command_schedules"


def _read(out: Path, relative) -> str:
    path = (out / str(relative)).resolve()
    if not path.is_relative_to(out.resolve()) or not path.is_file():
        raise ValueError(f"{relative} is not a file in the compile directory")
    return path.read_text()


def host_calls(text: str, symbols: set[str]) -> dict:
    """The ordered buffer types the host graph gives its device routines."""
    from xdsl.dialects import builtin, func

    from merlin.compiler.frontend import ir

    module = ir.parse_stage(text)
    calls = {}
    for op in module.walk():
        if not isinstance(op, func.CallOp) or (symbol := op.callee.root_reference.data) not in symbols:
            continue
        types = [arg.type for arg in op.arguments]
        if any(not isinstance(typ, builtin.MemRefType) for typ in types):
            raise ScheduleError(f"{symbol} requires one memref per scheduled tensor")
        signature = [(tuple(typ.get_shape()), str(typ.element_type)) for typ in types]
        if calls.setdefault(symbol, signature) != signature:
            raise ScheduleError(f"calls to {symbol} disagree on the scheduled tensor types")
    return calls


def check(out: Path, record: dict, names: dict[str, str], design, *, placed_text: str, dialects=()) -> dict:
    """Replay the level's schedules; raises ``ValueError`` with the pass or conversion at fault."""
    level = next(level for level, name in names.items() if name == DIALECT)
    stage = next(stage["ir"] for stage in record["stages"] if stage["level"] == level)
    final = _read(out, stage)
    try:
        report = check_schedules(None, final, design)
    except ValueError as error:
        raise ScheduleError(f"{_culprit(out, record, final, design)}: {error}") from None
    bindings = record["program_bindings"]
    if report.keys() != set(bindings.values()):
        raise ScheduleError("the command routines do not match the verified program bindings")
    verify_products(placed_text, _read(out, record["host_graph"]), bindings, final, design,
                    report=report, dialects=dialects)
    write_pretty_json(out / RECEIPT, {"schema": SCHEMA, "commands": Path(stage).as_posix(),
                                     "design_sha256": design.sha256, "commands_sha256": sha256_text(final),
                                     "routines": report})
    return report


def verify_products(placed_text, host, bindings, commands, design, *, report=None, dialects=()):
    """Check placed arithmetic and, after host lowering, the actual ordered host buffers."""
    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from merlin.compiler.target.systolic.dense.products import plan_function
    from merlin.contracts.numerics.readout import GroupedScale, scale_bits
    from merlin.oot.placement import PlacedProgram

    placed = PlacedProgram(placed_text, design, dialects=dialects)
    routines = read_schedules(commands)
    if host is None and bindings is None:
        from merlin.compiler.target.systolic.dense.products import routine

        bindings = {str(i): routine(design, i) for i in range(len(placed.dispatches))}
        if set(bindings.values()) != routines.keys():
            raise ScheduleError("pre-emission inspection requires one command routine per placed dispatch")
    if not routines or not routines.keys() <= set(bindings.values()):
        raise ScheduleError("the command stage names a routine outside the placed bindings")
    calls = host_calls(host, set(routines)) if host is not None else {}
    for index, dispatch in enumerate(placed.dispatches):
        symbol = bindings[str(index)]
        if symbol not in routines:
            continue
        planned = plan_function(dispatch.function, design, name=symbol, mapping=dispatch.mapping)
        placed_abi = [(tensor.shape, tensor.dtype) for tensor in planned.args]
        command_abi = [(tensor.shape, tensor.dtype) for tensor in routines[symbol].args]
        called = calls.get(symbol, [])
        shape = placed_abi[0][0]
        if planned.offset is not None and not planned.window and len({at for at, _ in called}) == 1 and sorted(called[0][0]) == sorted(shape):
            called = [(shape, dtype) for _, dtype in called]  # a sum is the same in any layout its buffers share
        actual = routines[symbol]
        same = (planned.window, planned.offset, planned.sum_relu) == (actual.window, actual.offset, actual.sum_relu)
        if (host is not None and called != placed_abi) or placed_abi != command_abi or not same:
            raise ScheduleError(f"{symbol}: placed product, command schedule and host ABI disagree")
        if placed_abi[-1][1] == "i8" and planned.offset is None:
            if report is None:
                report = check_schedules(None, commands, design)
            readout, = [dispatch.window_readout()] if dispatch.schedule else dispatch.projections()
            bits = [scale_bits(readout.scale.at(column) if isinstance(readout.scale, GroupedScale) else readout.scale)
                    for column in range(placed_abi[-1][0][-1])]
            want = {"scale_bits": bits[0] if len(set(bits)) == 1 else bits, "relu": readout.relu}
            if report[symbol].get("readout") != want:
                raise ScheduleError(f"{symbol}: the executed command plan changes the placed readout")
    return placed


def _culprit(out, record, final, design) -> str:
    """The first pass whose result is wrong, read from the recorded IR."""
    recorded = record.get("pass_ir") or {}
    for name in (name for name in record.get("passes", ()) if name in recorded):
        for side, who in (("before", "the schedule before pass " + name), ("after", "pass " + name)):
            try:
                check_schedules(None, _read(out, recorded[name][side]), design)
            except ValueError:
                return who
            if _read(out, recorded[name][side]) == final:
                break
    return "the final schedule"
