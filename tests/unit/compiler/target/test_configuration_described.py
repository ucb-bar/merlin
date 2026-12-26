"""The configuration passes on real settings of more than one design, with the adapter each design's description gives."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.assertions import raises

from merlin.compiler.lower.device_commands import _Selector
from merlin.compiler.schedule.commands.ir import CommandSchedule, Const, Loop, Ptr, TensorArg, Var, mul
from merlin.compiler.target.common.loops.configuration import (
    ConfigurationUnavailable,
    described_configuration,
    eliminate_redundant_configuration,
    verify_configuration_rewrite,
)
from merlin.compiler.target.common.loops.configuration_loops import (
    eliminate_counted_configuration,
    hoist_loop_configuration,
    verify_counted_configuration_rewrite,
    verify_loop_configuration_rewrite,
)
from merlin.contracts import load_design
from merlin.contracts.isa.issue import Data, issues
from merlin.contracts.isa.operands import commands, references
from merlin.contracts.isa.policy import forbidden

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
ARGS = (TensorArg("a", (64, 128), "i8", "read"),)


def loads(design, moves):
    """The design's own commands for each (host address, host row pitch, local row) of ``moves``: settings, then the load."""
    instructions, memory = design.isa["instructions"], next(iter(design.software["memories"]))
    prohibited = forbidden(design)
    for at, pitch, row in moves:
        way = issues(instructions, "move", [Data("host", Ptr("a", at), 16, 16, stride=pitch)],
                     Data(memory, row, 16, 16, block_stride=16), usable=lambda name: name not in prohibited)[0]
        yield from (*way.settings, *way.commands)


def packed(design, commands_):
    """Each command as the commands level writes it: fields packed into register words."""
    selector = SimpleNamespace(instructions=design.isa["instructions"])
    return [_Selector.call(selector, command) for command in commands_]


def observed(design, program):
    """What each working command sees: its own fields and the value of every setting field it names as its last."""
    forms = {(key.partition(".")[0], name): form for key, name, _, form in commands(design.isa)}
    held, seen = {}, []
    for command in program:
        form = forms[command.instruction, command.form]
        if not form["then"] and all(case["op"] == "config" for case in form["cases"]):
            bank = (command.fields.get(form["bank"], 0),) if form["bank"] else ()
            held[(command.form, *bank)] = command.fields
        else:
            last = sorted({tuple(r[1:]) for r in references(form["cases"]) if r[0] == "last"}, key=str)
            seen.append((command, [(r, held[r[:-1]].get(r[-1], 0)) for r in last]))
    return seen


@pytest.mark.parametrize("name", ["gemmini", "mx_gemmini"])
def test_the_design_s_own_description_lets_the_passes_remove_its_repeated_settings(name):
    design = load_design(DESIGNS / name / "spec")
    adapter = described_configuration(design)
    # Four loads: two with one host row pitch, then two with another. Each comes with its setting.
    program = list(loads(design, [(Const(0), 64, 0), (Const(1024), 64, 16), (Const(2048), 128, 32), (Const(4096), 128, 48)]))
    flat = CommandSchedule("loads", ARGS, tuple(packed(design, program)))
    named = dict(zip(flat.body, program))
    kept = eliminate_redundant_configuration(flat, adapter)
    assert (len(flat.body), len(kept.kernel.body)) == (8, 6) and verify_configuration_rewrite(flat, kept.kernel, adapter)
    # Judged without the adapter: every load still sees the settings it saw, the changed pitch included.
    assert observed(design, [named[call] for call in kept.kernel.body]) == observed(design, program)
    assert len({str(settings) for _, settings in observed(design, program)}) == 2

    setting, load = packed(design, loads(design, [(mul(Var("i"), 1024), 64, mul(Var("i"), 16))]))
    loop = CommandSchedule("loads", ARGS, (Loop("i", 4, (setting, load)),))
    hoisted = hoist_loop_configuration(loop, adapter)
    assert hoisted.kernel.body == (setting, Loop("i", 4, (load,))) and hoisted.report["removed_dynamic_configuration_calls"] == 3
    verify_loop_configuration_rewrite(loop, hoisted.kernel, adapter)
    entered = CommandSchedule("loads", ARGS, (setting, *loop.body))
    counted = eliminate_counted_configuration(entered, adapter)
    assert counted.kernel.body == hoisted.kernel.body and counted.report["removed_dynamic_calls"] == 4
    verify_counted_configuration_rewrite(entered, counted.kernel, adapter)

    # A setting whose value a loop changes is not one the passes know: it stays where it is.
    varying, load = packed(design, loads(design, [(mul(Var("i"), 1024), mul(Var("i"), 64), mul(Var("i"), 16))]))
    assert adapter.project(varying) is None
    assert hoist_loop_configuration(CommandSchedule("loads", ARGS, (Loop("i", 4, (varying, load)),)), adapter).kernel.body[0].body == (varying, load)


def test_a_design_that_leaves_hazards_to_software_gets_no_adapter_from_its_description():
    with raises(ConfigurationUnavailable, contains="leaves hazards to software"):
        described_configuration(load_design(DESIGNS / "atlas" / "spec"))
