"""Bind static command lifetimes to the selected design's real decoded effects."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.cli import main
from merlin.compiler.frontend.ir import print_custom
from merlin.compiler.schedule.commands.ir import Call, Const, CommandSchedule, Stage
from merlin.compiler.target.common.loops.physical_storage import verify_scf_command_storage
from merlin.compiler.target.common.loops.scf_commands import materialize_scf_commands
from merlin.contracts import load_design

DESIGN = Path(__file__).resolve().parents[3] / "examples/designs/atlas"


def _fields(**values):
    return tuple((name, Const(value)) for name, value in values.items())


@pytest.fixture
def atlas():
    facts = os.environ.get("MERLIN_ATLAS_FACTS")
    if not facts:
        pytest.skip("set MERLIN_ATLAS_FACTS to the extracted AtlasCore facts")
    return load_design(DESIGN / "spec"), Path(facts), DESIGN / "cca.json"


def _calls():
    launch = Call("DMA_LOAD_ANY", _fields(channel=1, local_address_register=768,
                                         size_register=1024, host_address_register=0x90004000),
                  unit="transfer", produces="loaded", stages=(Stage("vmem", 96, 32, writes=True),))
    wait = Call("DMA_WAIT_ANY", _fields(channel=1), unit="transfer", awaits=("loaded",))
    read = Call("VLOAD", _fields(rs1=768, destination=3, immediate=0),
                stages=(Stage("vmem", 96, 32), Stage("mreg", 96, 32, writes=True)))
    return launch, wait, read


def _module(calls):
    return materialize_scf_commands(CommandSchedule("command_rows", (), calls))


def test_atlas_static_storage_binds_operands_completion_and_physical_intervals(atlas, tmp_path, capsys):
    source = tmp_path / "commands.mlir"
    source.write_text(print_custom(_module(_calls())))
    _, facts, binding = atlas
    assert main(["schedule", "commands", str(source), "--physical-storage", "--design",
                 str(DESIGN / "spec"), "--facts", str(facts), "--commands", str(binding)]) == 0
    report = json.loads(capsys.readouterr().out)
    proof = report["physical_storage_binding"]
    load, wait, vector = proof["commands"]
    assert load["word_fields"] == {"channel": 1}
    assert load["register_contents"]["local_address_register"] == 768
    assert load["intervals"] == [{"memory": "vmem", "access": "write", "rows": [96, 128]}]
    assert load["channel_effects"] == {"issues": 1}
    assert load["host_footprints"]["reads"]["inputs"] == ["DMA_CONFIG_ANY.host_base_register"]
    assert wait["intervals"] == [] and wait["channel_effects"] == {"completes": 1}
    assert vector["intervals"] == [
        {"memory": "mreg", "access": "write", "rows": [96, 128]},
        {"memory": "vmem", "access": "read", "rows": [96, 128]},
    ]
    assert vector["read_regions"][0]["storage_fact"] == "storage.Vmem.banks"
    assert vector["write_regions"][0]["storage_fact"] == "storage.MregFile.banks"
    assert proof["bank_address_translation"] == proof["host_ownership"] == "NOT_ESTABLISHED"


@pytest.mark.parametrize(("change", "reason"), [
    ("wrong-row", "differ from decoded effects"),
    ("no-stage", "differ from decoded effects"),
    ("wrong-mode", "differ from decoded effects"),
    ("wrong-size", "differ from decoded effects"),
    ("missing-address", "missing operands"),
    ("wrong-register-width", "unsigned 32-bit"),
    ("bank", "separate bank annotation"),
    ("wrong-wait-channel", "same qualified channel"),
    ("early-vload", "reused before"),
    ("wrong-vload-immediate", "differ from decoded effects"),
])
def test_atlas_declared_row_or_operand_mismatch_cannot_qualify(atlas, change, reason):
    launch, wait, vector = _calls()
    stage, = launch.stages
    if change == "wrong-row":
        launch = replace(launch, stages=(replace(stage, row=97),))
    elif change == "no-stage":
        launch = replace(launch, stages=())
    elif change == "wrong-mode":
        launch = replace(launch, stages=(replace(stage, writes=False),))
    elif change == "wrong-size":
        launch = replace(launch, args=tuple((key, Const(512) if key == "size_register" else value)
                                            for key, value in launch.args))
    elif change == "missing-address":
        launch = replace(launch, args=tuple((key, value) for key, value in launch.args
                                            if key != "local_address_register"))
    elif change == "wrong-register-width":
        launch = replace(launch, args=tuple((key, Const(1 << 32) if key == "local_address_register" else value)
                                            for key, value in launch.args))
    elif change == "bank":
        launch = replace(launch, stages=(replace(stage, bank=0),))
    elif change == "wrong-wait-channel":
        wait = replace(wait, args=_fields(channel=2))
    elif change == "early-vload":
        wait, vector = vector, wait
    elif change == "wrong-vload-immediate":
        vector = replace(vector, args=_fields(rs1=768, destination=3, immediate=1))
    with pytest.raises(ValueError, match=reason):
        verify_scf_command_storage(_module((launch, wait, vector)), *atlas)


def test_atlas_one_channel_cannot_hold_two_distinct_producers(atlas):
    launch, wait, vector = _calls()
    second = replace(launch, produces="second",
                     args=_fields(channel=1, local_address_register=1024, size_register=1024,
                                  host_address_register=0x90004400),
                     stages=(Stage("vmem", 128, 32, writes=True),))
    other_wait = replace(wait, awaits=("second",))
    with pytest.raises(ValueError, match="channel 1 is reused"):
        verify_scf_command_storage(_module((launch, second, wait, other_wait, vector)), *atlas)
