"""Study policy follows the compiler through scheduling, emission and placement."""

import pytest
import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from tests.assertions import raises

from merlin.compiler.pipeline import _refuse_forbidden
from merlin.compiler.schedule import from_design
from merlin.compiler.schedule.derive import ForbiddenInstruction
from merlin.compiler.schedule.commands.verify import check_forbidden, check_kernel
from merlin.compiler.lower.command_c import emit_c_function
from merlin.compiler.schedule.commands.ir import (InstrDef, InstructionSet, IsaError, CommandSchedule, Operand, TensorArg,
                                                   call, loop)
from merlin.compiler.schedule.machine import MachError, Machine, Sync
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
RULE = "isa.LOOP_WS.hw_ctrl"


@pytest.fixture
def software_only(monkeypatch):
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    return monkeypatch


def gemmini():
    return load_design(DESIGNS / "gemmini" / "spec")


def mx_gemmini():
    return load_design(DESIGNS / "mx_gemmini" / "spec")


def with_software(design, change):
    software = copy.deepcopy(design.software)
    change(software)
    return replace(design, software=software)


def test_the_machine_carries_the_designs_forbidden_instructions(software_only):
    m = from_design(gemmini())
    assert m.forbidden["LOOP_WS"].startswith(f"{RULE}: experiment excludes hardware-controlled instructions")
    assert len(m.forbidden) == 15 and "MVIN" not in m.forbidden
    assert m.to_dict()["forbidden"] == dict(m.forbidden)
    assert "forbidden LOOP_CONV_WS: isa.LOOP_CONV_WS.hw_ctrl" in m.text()
    assert from_design(load_design(DESIGNS / "atlas" / "spec")).forbidden == {}


def test_mx_gemmini_derives_a_machine_from_its_loop_mapping():
    m = from_design(mx_gemmini())  # the projection mapping's stages are LOOP_WS and its configuration
    assert m.forbidden == {} and "forbidden" not in m.text()


def test_a_mapping_stage_naming_a_forbidden_instruction_is_refused(software_only):
    design = with_software(gemmini(), lambda sw: sw["mappings"]["matmul"]["stages"].append(
        {"role": "loop", "instruction": "LOOP_WS", "controls": []}))
    with raises(ForbiddenInstruction, contains=f"LOOP_WS at software.mappings.matmul.stages[4] (loop) is forbidden by {RULE}"):
        from_design(design)


def test_a_wait_naming_a_forbidden_instruction_is_refused_on_gemmini_only(software_only):
    def wait(sw):
        sw["programming"].update(wait_instructions=["LOOP_CONV_WS"])

    with raises(ForbiddenInstruction, contains="LOOP_CONV_WS at software.programming.wait_instructions is forbidden by isa.LOOP_CONV_WS.hw_ctrl"):
        from_design(with_software(gemmini(), wait))
    software_only.setenv("MERLIN_EXCLUDE_HW_CTRL", "0")
    machine = from_design(with_software(mx_gemmini(), wait))
    assert not machine.syncs
    assert any(u.quantity == "sync.completion" and u.where == "LOOP_CONV_WS" for u in machine.unknowns)


def test_a_readout_binding_naming_a_forbidden_instruction_is_refused(software_only):
    def bind(sw):
        sw["readout_bindings"]["matmul"]["raw"]["bias_preload"] = ["LOOP_WS_CONFIG_BOUNDS", "loop_ws_config_bounds",
                                                                  "rs2", "max_i", 1]

    with raises(ForbiddenInstruction, contains="LOOP_WS_CONFIG_BOUNDS at software.readout_bindings.matmul.raw"):
        from_design(with_software(gemmini(), bind))


def test_machine_construction_refuses_a_forbidden_sync_or_delay():
    forbidden = {"LOOP_WS": f"{RULE}: reason"}
    with raises(MachError, contains=("sync 'LOOP_WS' ", ' forbidden by ' + str(RULE))):
        Machine("t", "interlocked", syncs=(Sync("LOOP_WS", "completion"),), forbidden=forbidden)
    with raises(MachError, contains="delay_instruction 'LOOP_WS'"):
        Machine("t", "interlocked", delay_instruction="LOOP_WS", forbidden=forbidden)
    assert Machine("t", "interlocked", syncs=(Sync("FENCE", "completion"),), forbidden=forbidden)
    assert Machine("t", "interlocked", syncs=(Sync("LOOP_WS", "completion"),),
                   forbidden=from_design(mx_gemmini()).forbidden)


def _iset(forbidden=None):
    op = InstrDef("LOOP_WS", (Operand("n", "int"),), render_c=lambda a: f"loop_ws({a[0]});")
    mv = InstrDef("MVIN", (Operand("n", "int"),), render_c=lambda a: f"mvin({a[0]});")
    return InstructionSet("toy", {"LOOP_WS": op, "MVIN": mv}, {"i8": "int8_t"}, "drain();",
                          forbidden=forbidden or {})


def _kernel(*names):
    return CommandSchedule("k", (TensorArg("x", (16,), "i8", "read"),), (loop("i", 2, *(call(n, n=1) for n in names)),))


def test_kernel_checks_refuse_a_call_of_a_forbidden_instruction(software_only):
    machine = from_design(gemmini())
    kernel = _kernel("MVIN", "LOOP_WS")
    assert check_forbidden(kernel, machine) == [
        f"LOOP_WS: the compiler must not emit it on gemmini, forbidden by {machine.forbidden['LOOP_WS']}"]
    assert check_forbidden(_kernel("MVIN"), machine) == []
    errors = check_kernel(kernel, _iset(machine.forbidden))
    assert errors == [f"LOOP_WS: the compiler must not emit it, forbidden by {machine.forbidden['LOOP_WS']}"]
    assert check_kernel(kernel, _iset()) == []


def test_kernel_checks_let_mx_gemmini_call_its_loops():
    machine = from_design(mx_gemmini())
    kernel = _kernel("MVIN", "LOOP_WS")
    assert check_forbidden(kernel, machine) == []
    assert check_kernel(kernel, _iset(machine.forbidden)) == []


def test_emission_refuses_a_forbidden_instruction(software_only):
    machine = from_design(gemmini())
    with raises(IsaError, contains=f"toy: LOOP_WS must not be emitted, forbidden by {RULE}"):
        emit_c_function(_kernel("MVIN", "LOOP_WS"), _iset(machine.forbidden), symbol="k")
    assert "mvin(1);" in emit_c_function(_kernel("MVIN"), _iset(machine.forbidden), symbol="k")
    assert _iset(machine.forbidden).digest() != _iset().digest()


def test_emission_lets_mx_gemmini_emit_its_loops():
    machine = from_design(mx_gemmini())
    assert "loop_ws(1);" in emit_c_function(_kernel("MVIN", "LOOP_WS"), _iset(machine.forbidden), symbol="k")


def test_placement_refuses_a_dispatch_whose_mapping_issues_a_forbidden_instruction(software_only):
    design = with_software(gemmini(), lambda sw: sw["mappings"]["matmul"]["stages"].append(
        {"role": "loop", "instruction": "LOOP_WS", "controls": []}))
    placement = SimpleNamespace(regions=[("gemmini", {"mapping": "matmul", "exit": "raw"}, ["matmul_0"])])
    with raises(ForbiddenInstruction, contains=('the dispatch of matmul_0 to gemmini (mapping matmul, exit raw) uses a forbidden instruction: LOOP_WS ', '' + str(RULE))):
        _refuse_forbidden(placement, [design])
    _refuse_forbidden(placement, [gemmini()])


def test_placement_lets_mx_gemmini_dispatch_its_loop_mapping():
    placement = SimpleNamespace(regions=[("mx_gemmini", {"mapping": "projection", "exit": None}, ["matmul_0"])])
    _refuse_forbidden(placement, [mx_gemmini(), gemmini()])
