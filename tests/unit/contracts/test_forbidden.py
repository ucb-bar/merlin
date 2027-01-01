"""The instructions a design forbids its compilers to emit (``compiler_use`` on its ISA rows)."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.dialects.machine import isa_digest, machine_files, operations
from merlin.contracts.isa.policy import (
    ForbiddenInstruction,
    forbidden,
    instruction_uses,
    refuse,
    violations,
)
from tests.assertions import raises

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"
LOOPS = {"LOOP_WS", "LOOP_WS_CONFIG_BOUNDS", "LOOP_WS_CONFIG_ADDRS_AB", "LOOP_WS_CONFIG_ADDRS_DC",
         "LOOP_WS_CONFIG_STRIDES_AB", "LOOP_WS_CONFIG_STRIDES_DC", "LOOP_WS_CONFIG_SPAD_AB", "LOOP_WS_CONFIG_SPAD_C",
         "LOOP_CONV_WS", *(f"LOOP_CONV_WS_CONFIG_{i}" for i in range(1, 7))}
MX_LOOPS = LOOPS | {"LOOP_WS_CONFIG_SCALES", "LOOP_WS_CONFIG_SCALE_STRIDES", "LOOP_WS_CONFIG_LUTS",
                    "LOOP_WS_CONFIG_KMIX", "LOOP_WS_CONFIG_KMASK", "LOOP_WS_CONFIG_KMIX_A"}


def design(name="gemmini"):
    return load_design(DESIGNS / name / "spec")


def with_use(design, instruction, use):
    isa = copy.deepcopy(design.isa)
    row = next(row for row in isa["instructions"] if row["id"] == instruction)
    if use is None:
        row.pop("compiler_use", None)
    else:
        row["compiler_use"] = use
    return replace(design, isa=isa)


def uses(design):
    return {row["id"]: row["compiler_use"]["policy"] for row in design.isa["instructions"] if "compiler_use" in row}


@pytest.mark.parametrize(("target", "loops"), [("gemmini", LOOPS), ("mx_gemmini", MX_LOOPS)])
def test_loops_are_hardware_facts_with_an_independent_study_policy(target, loops, monkeypatch):
    from merlin.contracts.isa.policy import EXCLUDE_HW_CTRL

    device = design(target)
    assert uses(device) == {}
    assert {op["id"] for op in device.isa["instructions"] if op.get("hw_ctrl")} == loops
    monkeypatch.setenv(EXCLUDE_HW_CTRL, "0")
    assert not forbidden(device)
    baseline = machine_files(device)
    monkeypatch.setenv(EXCLUDE_HW_CTRL, "1")
    assert set(forbidden(device)) == loops
    assert {rule.source for rule in forbidden(device).values()} == {f"isa.{i}.hw_ctrl" for i in loops}
    assert machine_files(device) == baseline
    assert not set(instruction_uses(design())) & LOOPS
    assert {"LOOP_WS", "LOOP_WS_CONFIG_SCALES"} <= set(instruction_uses(design("mx_gemmini")))


def test_atlas_marks_nothing_and_forbids_nothing():
    atlas = design("atlas")
    assert forbidden(atlas) == {} and uses(atlas) == {}


def test_absent_and_allowed_both_mean_a_compiler_may_emit_it():
    gemmini = design()
    assert "LOOP_WS" not in forbidden(with_use(gemmini, "LOOP_WS", None))
    allowed = with_use(gemmini, "LOOP_WS", {"policy": "allowed", "reason": "x"})
    assert "LOOP_WS" not in forbidden(allowed) and "LOOP_CONV_WS" not in forbidden(allowed)
    assert "MVIN" in forbidden(with_use(gemmini, "MVIN", {"policy": "forbidden", "reason": "x"}))


def test_uses_say_where_each_instruction_is_named():
    uses = instruction_uses(design())
    assert uses["PRELOAD"] == ["software.mappings.matmul.stages[0] (load_weights)",
                               "software.region_mappings.weighted.stages[0] (load_weights)",
                               "software.region_mappings.weighted_wide.stages[1] (load_weights)"]
    assert "software.readout_bindings.matmul.raw.bias_preload" in uses["MVIN"]
    scaled = instruction_uses(design(), "matmul", "scaled")
    assert "MVIN" not in scaled and "CONFIG" in scaled


def test_refusal_names_the_instruction_where_it_is_used_and_its_compiler_use():
    policy = forbidden(with_use(design(), "LOOP_WS", {"policy": "forbidden", "reason": "superseded"}))
    with raises(ForbiddenInstruction, contains="LOOP_WS at here is forbidden by isa.LOOP_WS.compiler_use: superseded"):
        refuse(policy, {"LOOP_WS": ["here"], "MVIN": ["there"]}, "a test")
    assert violations(policy, ["MVIN", "PRELOAD"]) == []
    refuse(policy, ["MVIN"], "a test")
    refuse(forbidden(design("mx_gemmini")), instruction_uses(design("mx_gemmini")), "an MX test")


@pytest.mark.parametrize("use, message", [
    ("forbidden", "exactly policy and reason"),
    ({"policy": "forbidden"}, "exactly policy and reason"),
    ({"policy": "forbidden", "reason": "x", "rule": "loops"}, "exactly policy and reason"),
    ({"policy": "discouraged", "reason": "x"}, "one of allowed, forbidden, not 'discouraged'"),
    ({"policy": "forbidden", "reason": " "}, "states its reason"),
])
def test_an_invalid_compiler_use_is_refused_when_the_design_is_read(use, message):
    with raises(ValueError, contains=('isa.LOOP_WS.compiler_use: ', '' + str(message))):
        with_use(design(), "LOOP_WS", use)


def test_the_generated_machine_carries_the_policy_and_its_hash_covers_it():
    gemmini, mx = design(), design("mx_gemmini")
    gemmini = with_use(gemmini, "LOOP_WS", {"policy": "forbidden", "reason": "superseded"})
    mx = with_use(mx, "LOOP_WS", {"policy": "allowed", "reason": "superseded"})
    ops = operations(gemmini)
    assert ops["loop_ws"]["compiler_use"]["policy"] == "forbidden" and "compiler_use" not in ops["mvin"]
    assert operations(mx)["loop_ws"]["compiler_use"]["policy"] == "allowed"
    files = machine_files(gemmini)
    assert 'let summary = "Forbidden to compilers by isa.LOOP_WS.compiler_use";' in files["dialect/isa/Machine.td"]
    assert "Forbidden to compilers by isa.LOOP_WS.compiler_use: superseded" in files["dialect/isa/machine.py"]
    assert "Forbidden to compilers" not in machine_files(mx)["dialect/isa/Machine.td"]
    assert isa_digest(with_use(gemmini, "LOOP_WS", {"policy": "allowed", "reason": "x"})) != isa_digest(gemmini)


def test_controller_class_follows_decorated_instructions_and_preserves_decode_order():
    from merlin.contracts.isa.rocc import (
        Command,
        InstructionCatalog,
        SourceRegisters,
        word,
    )

    class Codes:
        START = Command(1, SourceRegisters())
        LOOP_COUNTER = Command(2, SourceRegisters())
        WRONG = Command(3, SourceRegisters())

    catalog = InstructionCatalog()

    @catalog.family(word(0x7B), hw_ctrl=True).instruction(Codes)
    def START():
        """Start the engine."""

    command = catalog.family(word(0x7B))
    command(Codes.LOOP_COUNTER, "Read a counter.")
    first, second = catalog.build()
    assert first["hw_ctrl"] and "hw_ctrl" not in second
    assert (first["priority"], second["priority"]) == (0, 1)
    with pytest.raises(ValueError, match="hw_ctrl"):
        command(Codes.WRONG, "Test.", hw_ctrl="false")


def test_study_veto_tightens_the_design_only(monkeypatch):
    from merlin.contracts.isa.policy import EXCLUDE_HW_CTRL

    mx = design("mx_gemmini")
    monkeypatch.setenv(EXCLUDE_HW_CTRL, "1")
    assert set(forbidden(mx)) == MX_LOOPS
    assert set(forbidden(design())) == LOOPS
    assert operations(mx)["loop_ws"]["hw_ctrl"] is True
    assert "hw_ctrl" not in operations(mx)["mvin"]
    monkeypatch.setenv(EXCLUDE_HW_CTRL, "0")
    assert not forbidden(mx)
    assert not forbidden(design())
