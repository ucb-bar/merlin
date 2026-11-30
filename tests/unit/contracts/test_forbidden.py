"""The instructions a design forbids its compilers to emit (``compiler_use`` on its ISA rows)."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.forbidden import ForbiddenInstruction, forbidden, instruction_uses, refuse, violations
from merlin.contracts.machine import isa_digest, machine_files, operations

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
        del row["compiler_use"]
    else:
        row["compiler_use"] = use
    return replace(design, isa=isa)


def uses(design):
    return {row["id"]: row["compiler_use"]["policy"] for row in design.isa["instructions"] if "compiler_use" in row}


def test_gemmini_forbids_its_hardware_loops_and_keeps_them_in_the_isa():
    gemmini = design()
    policy = forbidden(gemmini)
    assert set(policy) == LOOPS and uses(gemmini) == dict.fromkeys(LOOPS, "forbidden")
    assert {rule.source for rule in policy.values()} == {f"isa.{i}.compiler_use" for i in LOOPS}
    assert policy["LOOP_WS"].reason.startswith("LOOP_WS and LOOP_CONV_WS hand tiling")
    assert LOOPS <= {row["id"] for row in gemmini.isa["instructions"]}
    assert not set(instruction_uses(gemmini)) & LOOPS


def test_mx_gemmini_allows_its_hardware_loops_explicitly():
    mx = design("mx_gemmini")
    assert forbidden(mx) == {}
    assert uses(mx) == dict.fromkeys(MX_LOOPS, "allowed")
    assert {"LOOP_WS", "LOOP_WS_CONFIG_SCALES"} <= set(instruction_uses(mx))  # its projection mapping is a loop


def test_atlas_marks_nothing_and_forbids_nothing():
    atlas = design("atlas")
    assert forbidden(atlas) == {} and uses(atlas) == {}


def test_absent_and_allowed_both_mean_a_compiler_may_emit_it():
    gemmini = design()
    assert "LOOP_WS" not in forbidden(with_use(gemmini, "LOOP_WS", None))
    allowed = with_use(gemmini, "LOOP_WS", {"policy": "allowed", "reason": "x"})
    assert "LOOP_WS" not in forbidden(allowed) and "LOOP_CONV_WS" in forbidden(allowed)
    assert "MVIN" in forbidden(with_use(gemmini, "MVIN", {"policy": "forbidden", "reason": "x"}))


def test_uses_say_where_each_instruction_is_named():
    uses = instruction_uses(design())
    assert uses["PRELOAD"] == ["software.mappings.matmul.stages[0] (load_weights)"]
    assert "software.readout_bindings.matmul.raw.bias_preload" in uses["MVIN"]
    scaled = instruction_uses(design(), "matmul", "scaled")
    assert "MVIN" not in scaled and "CONFIG" in scaled


def test_refusal_names_the_instruction_where_it_is_used_and_its_compiler_use():
    policy = forbidden(design())
    with pytest.raises(ForbiddenInstruction, match=r"LOOP_WS at here is forbidden by "
                                                   r"isa.LOOP_WS.compiler_use: LOOP_WS and"):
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
    with pytest.raises(ValueError, match=rf"isa.LOOP_WS.compiler_use: .*{message}"):
        with_use(design(), "LOOP_WS", use)


def test_the_generated_machine_carries_the_policy_and_its_hash_covers_it():
    gemmini, mx = design(), design("mx_gemmini")
    ops = operations(gemmini)
    assert ops["loop_ws"]["compiler_use"]["policy"] == "forbidden" and "compiler_use" not in ops["mvin"]
    assert operations(mx)["loop_ws"]["compiler_use"]["policy"] == "allowed"
    files = machine_files(gemmini)
    assert 'let summary = "Forbidden to compilers by isa.LOOP_WS.compiler_use";' in files["dialect/isa/Machine.td"]
    assert "    \"Forbidden to compilers by isa.LOOP_WS.compiler_use: LOOP_WS and" in files["dialect/isa/machine.py"]
    assert "Forbidden to compilers" not in machine_files(mx)["dialect/isa/Machine.td"]
    assert isa_digest(with_use(gemmini, "LOOP_WS", {"policy": "allowed", "reason": "x"})) != isa_digest(gemmini)
