"""Local SCF evidence must refer to the placed dispatch and the emitted plan."""

from copy import deepcopy
import json

from xdsl.dialects import func
from xdsl.dialects.builtin import ModuleOp, StringAttr

from merlin.common.digest import sha256_file, sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import tile_program
from merlin.compiler.placement.outlined import adapt_tile_panel
from merlin.compiler.schedule.commands.ir import Call, CommandSchedule, Const, Loop, Ptr, TensorArg
from merlin.compiler.target.common.loops.scf_commands import SCHEMA, materialize_scf_commands
from merlin.contracts import load_design
from merlin.oot.designs import root as designs_root
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import command_scf
from tests.assertions import raises


def test_publication_replays_actual_scf_and_binds_the_placed_abi(tmp_path):
    design = load_design(designs_root() / "gemmini" / "spec")
    source = ir.print_generic(adapt_tile_panel(ir.parse(tile_program(design, "matmul")), design))
    dispatch, = PlacedProgram(source, design).dispatches
    kernel = CommandSchedule("device_commands", (TensorArg("lhs", (16, 16), "i8", "read"),
                                     TensorArg("rhs", (16, 16), "i8", "read"),
                                     TensorArg("out", (16, 16), "i32", "write")),
                    (Loop("tile", 1, (Call("MVIN", (("host", Ptr("lhs", Const(0))),)),)),))
    module = materialize_scf_commands(kernel)
    row = command_scf.publish(tmp_path, dispatch, 0, "device", kernel, module, ports=(0, 1, 2))
    assert row["plan"]["path"] == "command-scf/0/command-plan.txt"
    device = tmp_path / "device.mlir"
    device.write_text(ir.print_generic(ModuleOp([])))
    record = {"input_sha256": sha256_text(source), "program_bindings": {"0": "device"}, "command_scf": [row]}
    emitted = {"device_ir": device.name}

    def verify(data=record):
        return command_scf.verify_and_write(tmp_path, data, source, design, defined={"device"}, emitted=emitted)

    receipt = verify()
    checked, = receipt["dispatches"]
    assert checked["verification"]["source_schedule_sha256"] == kernel.digest()
    assert checked["verification"]["target_execution"] == "NOT_ESTABLISHED"
    assert receipt["emission_artifacts"]["device_ir"]["sha256"] == sha256_file(device)
    path = tmp_path / command_scf.FILENAME
    assert command_scf.read_published(path) == (tmp_path / row["ir"]["path"]).read_text()
    export = tmp_path / "review"
    command_scf.export_published(path, export)
    assert command_scf.read_published(export / path.name) == command_scf.read_published(path)
    assert (export / device.name).read_bytes() == device.read_bytes()
    previous = tmp_path / "previous-receipt.json"
    previous.write_text(json.dumps(receipt | {"schema": "merlin.oot.command_scf.v1"}))
    with raises(ValueError, contains="expected an OOT command-SCF verification receipt"):
        command_scf.read_published(previous)
    with raises(ValueError, contains="no unique command SCF"):
        command_scf.read_published(path, dispatch=1)

    for key, value, message in (
        ("dispatch", 1, "lexical placed dispatch index"),
        ("dispatch_sha256", "0" * 64, "selected dispatch function"),
        ("routine", "other", "selected dispatch"),
        ("ports", [2, 0, 1], "port type or access"),
        ("plan", {"path": "../command-plan.txt", "sha256": row["plan"]["sha256"]}, "inside the compile directory"),
    ):
        bad = deepcopy(record)
        bad["command_scf"][0][key] = value
        with raises(ValueError, contains=message):
            verify(bad)

    bad = deepcopy(record)
    bad["input_sha256"] = "a" * 64
    with raises(ValueError, contains="exact placed input"):
        verify(bad)

    schedule = tmp_path / row["ir"]["path"]
    retyped = module.clone()
    call, = [op for op in retyped.walk() if isinstance(op, func.CallOp)]
    call.attributes[SCHEMA] = StringAttr(json.dumps({
        "instruction": "MVIN", "operands": ["host"], "pointers": {"host": "lhs"},
        "unit": None, "produces": None, "awaits": [], "stages": [],
    }))
    schedule.write_text(ir.print_generic(retyped))
    row["ir"]["sha256"] = sha256_file(schedule)
    with raises(ValueError, contains="unexpected SCF command attribute type"):
        verify()

    changed = CommandSchedule(kernel.name, kernel.args, (Loop("tile", 2, kernel.body[0].body),))
    schedule.write_text(ir.print_generic(materialize_scf_commands(changed)))
    with raises(ValueError, contains="compile receipt digest"):
        command_scf.read_published(path, dispatch=0)
    with raises(ValueError, contains="compile receipt digest"):
        verify()
    row["ir"]["sha256"] = sha256_file(schedule)
    with raises(ValueError, contains="replay of the emitted counted plan"):
        verify()
