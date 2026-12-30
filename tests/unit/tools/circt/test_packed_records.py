from pathlib import Path

from tests.assertions import raises

from merlin.tools.circt import api
from merlin.tools.circt.facts import FactSet


IR = """
"builtin.module"() ({
  "hw.module"() ({
  ^bb0(%a0: i12, %a1: i12, %b0: i12, %b1: i12, %select: i1):
    %e0 = "comb.extract"(%a0) <{lowBit = 0 : i32}> : (i12) -> i6 loc("Tables.scala":5:8)
    %e1 = "comb.extract"(%a0) <{lowBit = 6 : i32}> : (i12) -> i6 loc("Tables.scala":5:8)
    %e2 = "comb.extract"(%a1) <{lowBit = 0 : i32}> : (i12) -> i6 loc("Tables.scala":5:8)
    %e3 = "comb.extract"(%a1) <{lowBit = 6 : i32}> : (i12) -> i6 loc("Tables.scala":5:8)
    %array = "hw.array_create"(%b1, %b0) : (i12, i12) -> !hw.array<2xi12>
    %mux = "hw.array_get"(%array, %select) : (!hw.array<2xi12>, i1) -> i12
    %e4 = "comb.extract"(%mux) <{lowBit = 0 : i32}> : (i12) -> i6 loc("Tables.scala":9:8)
    %e5 = "comb.extract"(%mux) <{lowBit = 6 : i32}> : (i12) -> i6 loc("Tables.scala":9:8)
    "hw.output"() : () -> ()
  }) {module_type = !hw.modty<input table_a_0 : i12, input table_a_1 : i12, input table_b_0 : i12, input table_b_1 : i12, input select : i1>, parameters = [], result_locs = [], sym_name = "Tables"} : () -> ()
}) : () -> ()
""".lstrip()


def extract(directory: Path, text: str, selector: str):
    source = directory / "generic.mlir"
    source.write_text(text)
    return api.extract(top="Tables", out=directory, source_root=directory, hw=source,
                       packed_inputs=[selector])


def test_packed_record_layout_through_direct_slices_and_record_selection(tmp_path):
    facts = extract(tmp_path, IR, "Tables:table_*")
    a, b = facts.of_kind("packed_record")
    assert a.id == "packed_record.Tables.table_a"
    assert b.id == "packed_record.Tables.table_b"
    for fact in (a, b):
        value = fact.value
        assert (value["records"], value["record_bits"], value["entry_bits"], value["entries_per_record"]) == (2, 12, 6, 2)
        assert value["offsets"] == [0, 6]
        assert len(fact.evidence) == 3
    assert str(a.evidence[0].rtl[0]) == "Tables.scala:5:8"
    assert str(b.evidence[0].rtl[0]) == "Tables.scala:9:8"
    assert FactSet.read(tmp_path / "facts.json").get(b.id) == b
    assert "Packed input records (2)" in (tmp_path / "report.html").read_text()


def test_packed_record_layout_requires_all_indexed_records_to_agree(tmp_path):
    malformed = IR.replace('%e3 = "comb.extract"(%a1) <{lowBit = 6',
                           '%e3 = "comb.extract"(%a1) <{lowBit = 1')
    with raises(ValueError, contains="complete uniform packed-record layout"):
        extract(tmp_path, malformed, "Tables:table_a_0")
