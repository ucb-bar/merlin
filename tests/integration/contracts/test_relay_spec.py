"""An independent six-file design with unfamiliar names and in-place writes."""

from pathlib import Path

import pytest

from merlin.contracts.architecture import Compute
from merlin.contracts.assembly import Assembly
from merlin.contracts.io import load_design, write_design
from merlin.contracts.structure import check_structure
from merlin.testgen.qualification.registers import qualify_registers
from tests.fixtures.designs.relay.spec import config


@pytest.fixture
def relay(tmp_path: Path):
    check_structure(Path(config.__file__).parent)
    compiler_input = Assembly(config.__package__)
    compiler_input.check_equations()
    return load_design(write_design(compiler_input._design(), tmp_path / "snapshot"))


def test_indexed_unit_preserves_equation_order_without_implying_a_handoff(relay):
    flow = relay.software["dataflow"]
    assert flow["engines"] == {"team": ["add", "sub", "mul", "minimum", "maximum"]}
    assert flow["edges"] == []
    assert flow["families"] == {"team": {"family": "simt", "threads": 5}}
    with pytest.raises(ValueError, match="distinct mappings"):
        Compute().indexed_engine("empty")


def test_two_cells_allow_in_place_results_but_require_distinct_inputs(relay):
    rows = qualify_registers(relay)
    assert set(rows) == {"LOW", "HIGH", "DISTANCE", "COMBINE", "SCALE"}
    for row in rows.values():
        assert row["status"] == "checked_cpu" and row["cases"] == 5
        assigned = row["example"]["fields"]
        assert {assigned["north"], assigned["east"]} == {0, 1}
        assert assigned["south"] in (0, 1)
    for field in relay.isa["instructions"][0]["operands"]:
        if field["name"] != "south":
            field["maximum"] = 0
    with pytest.raises(ValueError, match="independent register sources"):
        relay.validate()


def test_generated_checks_for_an_unrecognized_machine(relay, tmp_path: Path):
    pytest.importorskip("m2m.api")
    from merlin.testgen.support.indexed import generate_indexed

    (tmp_path / "tests").mkdir()
    rows = []
    generate_indexed(tmp_path, relay, rows)
    assert len(rows) == 5
    for row in rows:
        assert row["status"] == "checked" and row["export_match"] and row["mlir_match"], row
        sample = row["register_sample"]
        assert sample["status"] == "checked_cpu" and not sample["device_executed"]
        assert sample["masks"] == ["0x1f", "0x15"]
        word = int(sample["word"], 16)
        assert word >> 25 == 13 and word & 127 == 0x5B
        assert sample["fields"] == {"north": word >> 7 & 31, "south": word >> 15 & 31, "east": word >> 20 & 31}
