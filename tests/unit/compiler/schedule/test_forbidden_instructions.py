"""Merlin's compiler refuses the instructions a design forbids: machine, kernel checks, emission, placement."""

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.compiler.pipeline import _refuse_forbidden
from merlin.compiler.schedule import from_design
from merlin.compiler.schedule.derive import ForbiddenInstruction
from merlin.compiler.schedule.kernel_ir.checks import check_forbidden, check_kernel
from merlin.compiler.schedule.kernel_ir.codegen import emit_c_function
from merlin.compiler.schedule.kernel_ir.ir import (InstrDef, InstructionSet, IsaError, Kernel, Operand, TensorArg,
                                                   call, loop)
from merlin.compiler.schedule.kernel_ir.machine import MachError, Machine, Sync
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
RULE = "software.forbidden_instructions.hardware_loop"


def gemmini():
    return load_design(DESIGNS / "gemmini" / "spec")


def with_software(design, change):
    software = copy.deepcopy(design.software)
    change(software)
    return replace(design, software=software)


def test_the_machine_carries_the_designs_forbidden_instructions():
    m = from_design(gemmini())
    assert m.forbidden["LOOP_WS"].startswith(f"{RULE}: LOOP_WS and LOOP_CONV_WS hand tiling")
    assert len(m.forbidden) == 15 and "MVIN" not in m.forbidden
    assert m.to_dict()["forbidden"] == dict(m.forbidden)
    assert f"forbidden LOOP_CONV_WS: {RULE}" in m.text()
    assert from_design(load_design(DESIGNS / "atlas" / "spec")).forbidden == {}


def test_a_mapping_stage_naming_a_forbidden_instruction_is_refused():
    design = with_software(gemmini(), lambda sw: sw["mappings"]["matmul"]["stages"].append(
        {"role": "loop", "instruction": "LOOP_WS", "controls": []}))
    with pytest.raises(ForbiddenInstruction, match=rf"LOOP_WS at software.mappings.matmul.stages\[4\] \(loop\) "
                                                   rf"is forbidden by {RULE}"):
        from_design(design)


def test_a_wait_naming_a_forbidden_instruction_is_refused():
    design = with_software(gemmini(), lambda sw: sw["programming"].update(wait_instructions=["LOOP_CONV_WS"]))
    with pytest.raises(ForbiddenInstruction, match=r"LOOP_CONV_WS at software.programming.wait_instructions"):
        from_design(design)


def test_a_readout_binding_naming_a_forbidden_instruction_is_refused():
    def bind(sw):
        sw["readout_bindings"]["matmul"]["raw"]["bias_preload"] = ["LOOP_WS_CONFIG_BOUNDS", "loop_ws_config_bounds",
                                                                  "rs2", "max_i", 1]

    with pytest.raises(ForbiddenInstruction, match=r"LOOP_WS_CONFIG_BOUNDS at software.readout_bindings.matmul.raw"):
        from_design(with_software(gemmini(), bind))


def test_machine_construction_refuses_a_forbidden_sync_or_delay():
    forbidden = {"LOOP_WS": f"{RULE}: reason"}
    with pytest.raises(MachError, match=rf"sync 'LOOP_WS' .* forbidden by {RULE}"):
        Machine("t", "interlocked", syncs=(Sync("LOOP_WS", "completion"),), forbidden=forbidden)
    with pytest.raises(MachError, match="delay_instruction 'LOOP_WS'"):
        Machine("t", "interlocked", delay_instruction="LOOP_WS", forbidden=forbidden)
    assert Machine("t", "interlocked", syncs=(Sync("FENCE", "completion"),), forbidden=forbidden)


def _iset(forbidden=None):
    op = InstrDef("LOOP_WS", (Operand("n", "int"),), render_c=lambda a: f"loop_ws({a[0]});")
    mv = InstrDef("MVIN", (Operand("n", "int"),), render_c=lambda a: f"mvin({a[0]});")
    return InstructionSet("toy", {"LOOP_WS": op, "MVIN": mv}, {"i8": "int8_t"}, "drain();",
                          forbidden=forbidden or {})


def _kernel(*names):
    return Kernel("k", (TensorArg("x", (16,), "i8", "read"),), (loop("i", 2, *(call(n, n=1) for n in names)),))


def test_kernel_checks_refuse_a_call_of_a_forbidden_instruction():
    machine = from_design(gemmini())
    kernel = _kernel("MVIN", "LOOP_WS")
    assert check_forbidden(kernel, machine) == [
        f"LOOP_WS: the compiler must not emit it on gemmini, forbidden by {machine.forbidden['LOOP_WS']}"]
    assert check_forbidden(_kernel("MVIN"), machine) == []
    errors = check_kernel(kernel, _iset(machine.forbidden))
    assert errors == [f"LOOP_WS: the compiler must not emit it, forbidden by {machine.forbidden['LOOP_WS']}"]
    assert check_kernel(kernel, _iset()) == []


def test_emission_refuses_a_forbidden_instruction():
    machine = from_design(gemmini())
    with pytest.raises(IsaError, match=rf"toy: LOOP_WS must not be emitted, forbidden by {RULE}"):
        emit_c_function(_kernel("MVIN", "LOOP_WS"), _iset(machine.forbidden), symbol="k")
    assert "mvin(1);" in emit_c_function(_kernel("MVIN"), _iset(machine.forbidden), symbol="k")
    assert _iset(machine.forbidden).digest() != _iset().digest()


def test_placement_refuses_a_dispatch_whose_mapping_issues_a_forbidden_instruction():
    design = with_software(gemmini(), lambda sw: sw["mappings"]["matmul"]["stages"].append(
        {"role": "loop", "instruction": "LOOP_WS", "controls": []}))
    placement = SimpleNamespace(regions=[("gemmini", {"mapping": "matmul", "exit": "raw"}, ["matmul_0"])])
    with pytest.raises(ForbiddenInstruction, match=r"the dispatch of matmul_0 to gemmini \(mapping matmul, exit raw\) "
                                                   r"uses a forbidden instruction: LOOP_WS"):
        _refuse_forbidden(placement, [design])
    _refuse_forbidden(placement, [gemmini()])
