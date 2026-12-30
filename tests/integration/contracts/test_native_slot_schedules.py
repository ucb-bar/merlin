"""Differential execution of concrete register schedules on the pinned software model."""

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.compiler.lower.checks import check_schedules
from merlin.compiler.schedule.commands.ir import Const
from merlin.compiler.target.common.contraction.slots import plan, rotate_slots
from merlin.compiler.target.common.loops.scf_commands import (
    print_schedules,
    read_schedules,
)
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile
from merlin.contracts.isa import encode
from merlin.verification.schedule import ScheduleError

pytestmark = pytest.mark.skipif(not os.getenv("MERLIN_TEST_NATIVE_PROBES"), reason="set MERLIN_TEST_NATIVE_PROBES=1, MERLIN_IMAGE_RUNNER to the Atlas image runner and MERLIN_IMAGE_RUNNER_SHA256 to its digest")
DESIGN = load_design("examples/designs/atlas/spec")
BASE = {"lhs": 0, "rhs": 4096, "out": 8192}


def command(call, index):
    args = {name: operand if name == "memory" else operand.value for name, operand in call.args}
    reg = args.get("register")
    if call.instr == "wait":
        return "DELAY", args
    if call.instr in ("tile_load", "tile_store"):
        ref = args["memory"]
        line, offset = divmod(BASE[ref.tensor] + ref.offset.value, 128)
        assert offset == 0
        if call.instr == "tile_load":
            return "VLOAD", {"rs1": 0, "destination": reg, "immediate": line}
        return "VSTORE", {"rs1": 0, "source": reg, "immediate": line}
    if call.instr == "weight_fill":
        return f"VMATPUSH_W_MXU{index}", {"source": reg, "weight_slot": args["weight_slot"]}
    if call.instr == "readout":
        return f"VMATPOP_BF16_MXU{index}", {"destination": reg, "accumulator": args["accumulator"]}
    assert call.instr == "product"
    name = "VMATMUL_ACC" if args["accumulate"] else "VMATMUL"
    return f"{name}_MXU{index}", {"activation": reg, "accumulator": args["accumulator"], "weight_slot": args["weight_slot"]}


def native(tmp_path, index, schedule, initial):
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    args = [command(call, index) for call in schedule.body] + [("ECALL", {})]
    code = b"".join(encode(DESIGN.isa["instructions"], *pair).to_bytes(4, "little") for pair in args)
    (tmp_path / "program.bin").write_bytes(code)
    (tmp_path / "input.bin").write_bytes(initial)
    size = schedule.args[-1].nbytes
    for filename in ("status.json", "result.bin"):
        (tmp_path / filename).unlink(missing_ok=True)
    completed = subprocess.run([runner, "program.bin", "--json", "status.json", "--max-cycles", "100000",
                    "--vmem", "input.bin@0", "--dump-vmem", f"result.bin@{BASE['out']}:{size}"],
                   cwd=tmp_path, capture_output=True, timeout=15, check=False)
    status = json.loads((tmp_path / "status.json").read_text())
    if status["halt"] != "ecall":
        return status, None
    completed.check_returncode()
    return status, (tmp_path / "result.bin").read_bytes()


def test_reduction_rewrite_has_distinct_native_answers(tmp_path):
    x = bytes((0x38, 0x18, 0x18)) + bytes(1021)
    initial = x + bytes(3072) + x + bytes(3072) + bytes([0xAB]) * 2048
    versions = []
    for index, first in enumerate((0x3F80, 0x3F81)):
        mapping = f"mxu{index}_matmul"
        schedule = plan((32, 32, 32), DESIGN, mapping)
        versions.append(print_schedules({"p": schedule}))
        assert check_schedules(None, versions[-1], DESIGN)["p"]["arithmetic"]["tiles"] == 1
        status, result = native(tmp_path, index, schedule, initial)
        assert status["halt"] == "ecall"
        assert result == evaluate_virtual_tile(DESIGN, mapping, x, x)
        assert int.from_bytes(result[:2], "little") == first
    with pytest.raises(ScheduleError, match="numerical contract"):
        check_schedules(*versions, DESIGN)


def rotated(index, shape=(64, 64, 32)):
    schedule = plan(shape, DESIGN, f"mxu{index}_matmul")
    return read_schedules(rotate_slots(print_schedules({"p": schedule}), DESIGN))["p"]


@pytest.mark.parametrize("gap", [4, 30, 31, 32, 33])
def test_accumulator_readiness_and_occupancy_are_separate(tmp_path, gap):
    schedule = rotated(1)
    body = list(schedule.body)
    last = max(i for i, call in enumerate(body) if call.instr == "readout")
    assert body[last - 1].instr == "wait" and body[last - 2].instr == "product"
    assert dict(body[last - 2].args)["accumulate"].value
    assert dict(body[last - 1].args)["cycles"].value == 30
    body[last - 1] = replace(body[last - 1], args=(("cycles", Const(gap - 2)),))
    probe = replace(schedule, body=tuple(body))
    status, result = native(tmp_path, 1, probe, bytes([0x38]) * 8192 + bytes([0x55]) * 4096)
    text = print_schedules({"p": probe})
    if gap < 32:
        assert status["stop"] == "error" and "AccRead" in status["error"]
        with pytest.raises(ScheduleError, match="accumulator 1 read port"):
            check_schedules(None, text, DESIGN)
    else:
        assert check_schedules(None, text, DESIGN)["p"]["cycles"] == 485 + gap - 32
        assert result == bytes.fromhex("8042") * 2048  # 64 in BF16


@pytest.mark.parametrize("index,old,new,collision", [
    (0, 7, 7, ""), (0, 7, 41, "Write"), (0, 7, 45, ""), (1, 6, 41, "Read"), (1, 6, 45, ""),
])
def test_an_architectural_rename_can_alias_a_physical_port(tmp_path, index, old, new, collision):
    schedule = rotated(index)
    probe = replace(schedule, body=tuple(
        replace(call, args=tuple((k, Const(new) if k == "register" and v.value == old else v)
                                 for k, v in call.args)) for call in schedule.body
    ))
    text = print_schedules({"p": probe})
    status, result = native(tmp_path, index, probe, bytes([0x38]) * 8192 + bytes([0x55]) * 4096)
    if collision:
        assert status["stop"] == "error" and f"MrfBank{collision}(9)" in status["error"]
        with pytest.raises(ScheduleError, match=f"bank 9 {collision.lower()} port"):
            check_schedules(None, text, DESIGN)
    else:
        assert result == bytes.fromhex("8042") * 2048
        expected = (487, 485)[index]  # MXU0 can consume the first row during a weight fill.
        assert check_schedules(None, text, DESIGN)["p"]["cycles"] == expected
        assert status["cycles"] == expected + 1  # native() appends ECALL.


def test_rotated_continuation_chain_against_native(tmp_path):
    schedule = rotated(1, (32, 128, 32))
    assert check_schedules(None, print_schedules({"p": schedule}), DESIGN)["p"]["cycles"] == 447
    _, result = native(tmp_path, 1, schedule, bytes([0x38]) * 8192 + bytes([0x55]) * 2048)
    assert result == bytes.fromhex("0043") * 1024  # 128 in BF16
