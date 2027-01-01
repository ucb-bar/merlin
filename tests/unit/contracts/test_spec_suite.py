"""Independent, file-only design. No packaged software, backend, or target-specific reference."""

import json

import numpy as np
import pytest

from merlin.contracts.io import load_design, write_design
from merlin.contracts.isa.operands import Tile
from merlin.contracts.isa.rocc import Command, InstructionCatalog, word
from merlin.contracts.model import Design
from merlin.contracts.numerics.arithmetic import floating, signed
from merlin.testgen.qualification import suite


def _new_design(columns=7):
    class Layout:
        ROUTE = Command.pair(11, "source", "destination")

    isa = InstructionCatalog()
    command = isa.family(word(0x2B, xlen=32))

    @command.instruction(Layout)
    def ROUTE(source, destination):
        "Copy a rectangle."
        Tile("host", destination, 3, columns)[:] = Tile("host", source, 3, columns)

    def view(key, **kw):
        return dict(schema="merlin.design." + key, target="parcel", unresolved=[], **kw)

    return Design(
        view("sw", configuration={"cols": columns}, memories={}, address_spaces={}, programming={}, transfers={},
             mappings={}, move_mappings={"extract": {"formats": ["byte", "half"], "tile": [3, columns],
                                                    "instructions": ["ROUTE"]}}),
        view("nums", formats={"byte": signed(8), "half": signed(16)}, functions={}, reductions={}, policy={}),
        view("isa", xlen=32, instructions=isa.build()), view("app", matmuls=[], workloads=[], acceptance={}), {})


@pytest.mark.parametrize("columns", [5, 7])
def test_unseen_target_from_four_files(tmp_path, columns):
    design = load_design(write_design(_new_design(columns), tmp_path / "spec"))
    out = tmp_path / "run"
    report = suite.generate(design, out)
    assert report["counts"] == {"evaluated": 2}
    assert set(report["encodings"]) == {"ROUTE.route"}
    assert report["encodings"]["ROUTE.route"]["status"] == "checked"
    assert not report["missing_effects"]
    for row in report["cases"]:
        assert row["device_execution"] == "unmeasured"
        dtype = {"byte": np.int8, "half": np.int16}[row["operation"]]
        with np.load(out / row["directory"] / "words.npz") as words:
            assert np.array_equal(words["arg_0"].view(dtype)[columns:], words["out_0"].view(dtype))
    assert report == json.loads((out / "suite.json").read_text())


def test_new_format_or_missing_effect_survives_as_a_gap(tmp_path, monkeypatch):
    design = _new_design()
    design.numerics["formats"]["half"] = floating("novel", 16)
    design.software["move_mappings"]["extract"]["formats"].reverse()
    form, = design.isa["instructions"][0]["payloads"]
    del form["cases"]
    spec = write_design(design, tmp_path / "spec")
    out = tmp_path / "run"
    monkeypatch.setattr("sys.argv", ["suite", str(spec), "--out", str(out)])
    assert suite.main() == 1
    report = json.loads((out / "suite.json").read_text())
    assert report["missing_effects"] == ["ROUTE.route"]
    assert report["counts"] == {"evaluated": 1, "blocked": 1}
    assert "unsupported tensor element" in report["cases"][0]["reason"]


def test_guard_replays_writer_bank_and_forbidden_values():
    from merlin.contracts.isa.operands import last
    from merlin.contracts.isa.rocc import bits, whole

    class Controls:
        SELECT = Command(3, rs1=(bits("port", 0),), rs2=whole("gain"))
        PLAY = Command(4, rs1=whole("level"))

    isa = InstructionCatalog()
    command = isa.family(word(0x2B, xlen=32))

    @command.instruction(Controls, bank="port")
    def SELECT():
        "Set the gain of a port."

    @command.instruction(Controls)
    def PLAY(level):
        "Reject a muted port at full scale."
        if last.select[1].gain == 0:
            assert not level, "muted"

    from merlin.testgen.qualification.guards import generate

    results = list(generate({"instructions": isa.build()}))
    negative, = [r for r in results if r["kind"] == "forbidden"]
    assert negative["reason"].startswith("muted")
    first, last_event = negative["events"]
    assert first["registers"] == {"rs1": 1, "rs2": 0}
    assert last_event["registers"] == {"rs1": 1}


def test_changed_operand_bytes_cannot_be_graded(tmp_path):
    from merlin.testgen.qualification.device import _inputs

    design = _new_design()
    report = suite.generate(design, tmp_path / "run")
    row = report["cases"][0]
    directory = tmp_path / "run" / row["directory"]
    (directory / "words.npz").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="bytes changed"):
        _inputs(design, directory, row)


def test_missing_compiler_cannot_shrink_the_denominator(tmp_path):
    report = suite.generate(_new_design(), tmp_path / "run", compiler=tmp_path / "absent")
    assert report["compiler_refusal"]
    assert report["counts"] == {"evaluated": 2}
    assert all(row["compiler_form"] == "refused" for row in report["cases"])
