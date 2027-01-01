"""The hardware facts adapter: spec values, RTL agreement, disagreement and absence."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.compiler.hardware.isa.spec import IsaSpecError, resolve_fact_integer
from merlin.contracts.hardware import facts as hardware_facts
from merlin.contracts import load_design
from merlin.contracts.hardware.facts import FactDisagreement, Source
from merlin.tools.circt.configuration import rtl_declaration
from merlin.tools.circt.facts import Evidence, Fact, FactSet, SourceRef

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"


def _design(name="gemmini"):
    return load_design(DESIGNS / name / "spec")


def _evidence(module, file, line):
    return (Evidence(module, f'"hw.module" @{module}', (SourceRef(file, line, 7),)),)


def _storage(depth=4096, width=128, instances=4):
    return Fact("storage.ScratchpadBank.mem", "storage", "operand store",
                {"module": "Bank", "memory": "mem", "instances": instances, "banks": 1, "depth": depth,
                 "width": width, "total_bytes": instances * depth * width // 8, "authored": True},
                _evidence("Bank", "src/Bank.scala", 12))


def _array(edge=16, operand_bits=8):
    ports = [{"name": "io_in_a", "direction": "input", "width": operand_bits},
             {"name": "io_in_b", "direction": "input", "width": operand_bits},
             {"name": "io_in_c", "direction": "input", "width": 32}]
    return Fact("compute.Mac.mesh", "compute", "array",
                {"unit": "Mac", "shape": [edge, edge], "unit_ports": ports}, _evidence("Mac", "src/Mac.scala", 9))


MX_MESH = "compute.Multiplier2x2.Gemmini.ex_controller.mesh.mesh"


def _units(fact_id, unit, shape, operand_bits, line):
    ports = [{"name": "io_a", "direction": "input", "width": operand_bits},
             {"name": "io_b", "direction": "input", "width": operand_bits}]
    return Fact(fact_id, "compute", unit, {"unit": unit, "shape": list(shape), "unit_ports": ports},
                _evidence(unit, f"src/{unit}.scala", line))


def _mx_mesh(shape=(16, 16, 2, 2)):
    """MX-Gemmini's mesh: 16 x 16 PEs of 2 x 2 multipliers, each narrower than an FP8 operand."""
    return _units(MX_MESH, "Multiplier2x2", shape, 4, 40)


def _vpu():
    """The MX vector unit's multipliers: a two-dimensional compute array that is not the mesh."""
    return _units("compute.MulFullRawFN.Gemmini.vpu", "MulFullRawFN", (2, 8), 24, 60)


def _command(accepted, names=None):
    names = names or {}
    return Fact("command.funct", "command", "decoded funct",
                {"source": "Top:io_funct", "field_width": 7,
                 "accepted": [{"value": v, "name": names.get(v, f"F{v}")} for v in accepted]},
                _evidence("Decoder", "src/Decoder.scala", 30))


def _factset(*facts):
    return FactSet("gemmini", "Gemmini", {}, list(facts))


def _scaled_facts(*facts):
    return FactSet("gemmini-mx", "Gemmini", {}, list(facts))


def _vector_facts(*facts):
    return FactSet("atlas", "AtlasCore", {}, list(facts))


def _scales(*, name="storage.ScalingFactorMem.subs", width=128, depth=128, banks=8):
    return Fact(name, "storage", "scale memory",
                {"instances": 1, "banks": banks, "depth": depth, "width": width,
                 "total_bytes": banks * depth * width // 8},
                _evidence("ScalingFactorMem", "src/ScaleFactorMem.scala", 105))


def _value(facts, *path):
    return resolve_fact_integer({"fact": ["facts", *path]}, facts.document, label="test")


def test_spec_alone_supplies_every_value_with_a_spec_source():
    facts = hardware_facts.derive(_design())
    assert _value(facts, "memories", "scratchpad", "bytes") == 262144
    assert _value(facts, "memories", "accumulator", "row_bytes") == 64
    assert _value(facts, "mappings", "matmul", "tile", "k") == 16
    assert _value(facts, "mappings", "matmul", "element_bits", "accumulator") == 32
    assert _value(facts, "instructions", "MVIN", "payloads", "move_in", "rs2", "fields", "destination_rows",
                  "offset") == 48
    assert facts.source(("facts", "memories", "scratchpad", "bytes")) == Source(spec="sw.memories.scratchpad.bytes")
    assert all(source.spec and not source.fact for source in facts.provenance.values())
    assert hardware_facts.check(json.loads(facts.bytes)) == facts.document


def test_agreeing_rtl_facts_are_recorded_with_their_citation():
    command = _command(range(0, 128))
    facts = hardware_facts.derive(_design(), _factset(_storage(), _array(), command))
    source = facts.source(("facts", "memories", "scratchpad", "row_bytes"))
    assert source == Source("sw.memories.scratchpad.row_elements*format.bits", "storage.ScratchpadBank.mem",
                            "src/Bank.scala:12:7")
    assert facts.source(("facts", "mappings", "matmul", "tile", "n")).fact == "compute.Mac.mesh"
    assert facts.source(("facts", "mappings", "matmul", "element_bits", "lhs")).fact == "compute.Mac.mesh"
    funct = facts.source(("facts", "instructions", "MVIN", "fixed", 1, "value"))
    assert funct.fact == "command.funct" and funct.spec == "isa.instructions[MVIN].match"
    # The opcode run takes one value only, so the funct field cannot be said to speak to it.
    assert facts.source(("facts", "instructions", "MVIN", "fixed", 0, "value")).fact is None
    # The tile row count has no RTL counterpart.
    assert facts.source(("facts", "mappings", "matmul", "tile", "m")).fact is None


@pytest.mark.parametrize("fact, quantity, design_value, rtl_value", [
    (_storage(width=256, depth=2048), "memories/scratchpad/row_bytes", 16, 32),
    (_array(edge=32), "mappings/matmul/tile", "16x16", "[(32, 32)]"),
    (_array(operand_bits=4), "mappings/matmul/element_bits/lhs", 8, 4),
    (_command([v for v in range(128) if v != 2], {5: "MVIN"}), "instructions/MVIN/fixed", 2, "[5]"),
])
def test_disagreement_names_both_values(fact, quantity, design_value, rtl_value):
    with pytest.raises(FactDisagreement) as error:
        hardware_facts.derive(_design(), _factset(fact))
    message = str(error.value)
    assert message.startswith(quantity) and str(design_value) in message and str(rtl_value) in message
    assert fact.id in message


@pytest.mark.parametrize("vpu", [(), (_vpu(),)], ids=["no_vpu", "vpu"])
def test_block_scaled_stationary_block_joins_the_mesh_of_pes(vpu):
    # the vector unit's multipliers come first: the mesh is found by its rows and columns
    facts = hardware_facts.derive(_design("mx_gemmini"), _scaled_facts(_scales(), *vpu, _mx_mesh()))
    tile = ("facts", "mappings", "projection", "tile")
    assert _value(facts, *tile[1:], "k") == _value(facts, *tile[1:], "n") == 16
    for dim, index in (("k", 2), ("n", 1)):
        assert facts.source((*tile, dim)) == Source(f"sw.mappings.projection.tile[{index}]", MX_MESH,
                                                    "src/Multiplier2x2.scala:40:7")
    # a multiplier inside a PE does not carry a whole operand, so the operand width stays the design's
    lhs = ("facts", "mappings", "projection", "element_bits", "lhs")
    assert facts.source(lhs) == Source(spec="nums.formats.operand.bits") and _value(facts, *lhs[1:]) == 8
    # mappings that retain no input do not join an array
    assert facts.source(("facts", "mappings", "matmul_fp4", "tile", "n")).fact is None


@pytest.mark.parametrize("computes, shapes", [
    ((_mx_mesh(shape=(8, 8, 2, 2)), _vpu()), "[(2, 8), (8, 8, 2, 2)]"),
    ((_vpu(),), "[(2, 8)]"),
    ((_mx_mesh(shape=(1024,)),), "[(1024,)]"),
], ids=["wrong_mesh", "no_mesh", "flat_units"])
def test_compute_facts_without_the_stationary_block_disagree(computes, shapes):
    with pytest.raises(FactDisagreement) as error:
        hardware_facts.derive(_design("mx_gemmini"), _scaled_facts(_scales(), *computes))
    message = str(error.value)
    assert message.startswith("mappings/projection/tile") and "16x16" in message and shapes in message
    assert all(fact.id in message for fact in computes)


def test_an_array_of_exactly_the_block_comes_before_an_array_of_pes():
    scale = _units("compute.MulRecFN.Gemmini.scale", "MulRecFN", (4,), 24, 70)
    facts = hardware_facts.derive(_design(), _factset(scale, _mx_mesh(), _array()))
    for path in (("tile", "k"), ("tile", "n"), ("element_bits", "lhs"), ("element_bits", "rhs")):
        assert facts.source(("facts", "mappings", "matmul", *path)).fact == "compute.Mac.mesh"


def test_mappings_that_retain_no_input_join_no_array():
    arrays = [_units(f"compute.E4M3Mul.AtlasCore.{c}", "E4M3Mul", (32, 32), 8, 20)
              for c in ("mxu0.core.peMesh", "mxu1.core")]
    facts = hardware_facts.derive(_design("atlas"), _vector_facts(*arrays, _units(
        "compute.BF16Mul.AtlasCore.vpu.core.mul", "BF16Mul", (16,), 16, 30)))
    assert not any(source.fact for path, source in facts.provenance.items() if path[1] == "mappings")


def test_described_instruction_rtl_never_decodes_is_absent_not_refused():
    facts = hardware_facts.derive(_design(), _factset(_command([v for v in range(128) if v != 2])))
    assert "MVIN" not in facts.facts["instructions"] and "MVIN2" in facts.facts["instructions"]
    assert set(facts.not_decoded) == {"MVIN"} and "never accepts" in facts.not_decoded["MVIN"]
    with raises(IsaSpecError, contains="unresolved fact path"):
        _value(facts, "instructions", "MVIN", "width")
    assert hardware_facts.check(json.loads(facts.bytes)) == facts.document
    stale = json.loads(facts.bytes)
    stale["sources"]["not_decoded"]["MVIN2"] = "listed but present"
    with raises(ValueError, contains="not_decoded"):
        hardware_facts.check(stale)


def test_undeclared_banks_join_the_named_store():
    def accumulator(banks, slices, width):
        return Fact("storage.AsymmetricTwoPortSyncMem.banks", "storage", "accumulator",
                    {"module": "Acc", "memory": "banks", "instances": 2, "banks": banks, "slices": slices,
                     "depth": 256, "width": width, "total_bytes": 65536, "authored": True},
                    _evidence("Acc", "src/Acc.scala", 82))

    # Two side-by-side slices share an address. Two independent banks do not.
    separate = _scaled_facts(_scales(), accumulator(2, 1, 512))
    with raises(FactDisagreement, contains="memories/accumulator/banks: the design states 2"):
        hardware_facts.derive(_design("mx_gemmini"), separate)
    design = _design("mx_gemmini")
    design.software["memories"]["accumulator"]["banks"] = None
    facts = hardware_facts.derive(design, _scaled_facts(_scales(), accumulator(1, 2, 1024)))
    assert facts.source(("facts", "memories", "accumulator", "row_bytes")).fact == "storage.AsymmetricTwoPortSyncMem.banks"
    assert _value(facts, "memories", "accumulator", "element_bits") == 16
    with raises(FactDisagreement, contains="memories/accumulator/row_bytes: the design states 128"):
        hardware_facts.derive(design, separate)


def test_not_decoded_reason_quotes_the_design_when_it_marks_the_instruction_disabled():
    facts = hardware_facts.derive(_design("mx_gemmini"),
                                  _scaled_facts(_scales(), _command([v for v in range(128) if v != 28])))
    assert list(facts.not_decoded) == ["MX_READ_SMEM"]
    assert "never accepts" in facts.not_decoded["MX_READ_SMEM"]
    assert "the design marks it disabled: The pinned RTL neither names nor decodes funct 28" in facts.not_decoded["MX_READ_SMEM"]


def test_storage_resources_use_the_named_identity_even_with_equal_capacity():
    design = _design("mx_gemmini")
    path = ("storage_resources", "scale_memory")
    facts = hardware_facts.derive(design, _scaled_facts(_scales(name="storage.Other.same_geometry"), _scales()))
    assert facts.facts["storage_resources"]["scale_memory"] == {
        "bytes": 16384, "banks": 8, "row_bytes": 16, "rows_per_bank": 128,
    }
    for field in ("bytes", "banks", "row_bytes", "rows_per_bank"):
        assert facts.source(("facts", *path, field)).fact == "storage.ScalingFactorMem.subs"
        assert hardware_facts.derive(design).source(("facts", *path, field)).fact is None


@pytest.mark.parametrize("fact, diagnostic", [
    (_scales(name="storage.Other.same_geometry"), "missing required RTL storage fact"),
    (replace(_scales(), kind="operand"), "expected storage"),
    (_scales(width=64, depth=256), "row_bytes"),
    (_scales(depth=64, banks=16), "banks"),
    (_scales(depth=64), "bytes"),
])
def test_storage_resources_reject_wrong_or_missing_selected_rtl(fact, diagnostic):
    with raises(FactDisagreement, contains=diagnostic):
        hardware_facts.derive(_design("mx_gemmini"), _scaled_facts(fact))


def test_a_quantity_neither_source_establishes_is_absent_and_refused():
    facts = hardware_facts.derive(_design())
    # A dense store's origin is a software allocation choice, not a hardware number.
    for path in (("origin",), ("memories", "scratchpad", "origin_bytes"), ("memories", "nothing", "bytes")):
        with raises(IsaSpecError, contains="unresolved fact path"):
            _value(facts, *path)
    # A word-addressed store does not fix a row alignment.
    atlas = hardware_facts.derive(_design("atlas"))
    with raises(IsaSpecError, contains="unresolved fact path"):
        _value(atlas, "memories", "vmem", "alignment_rows")
    assert _value(atlas, "memories", "vmem", "row_bytes") == 32


def test_documents_without_complete_sources_are_refused():
    document = hardware_facts.derive(_design()).document
    unsourced = {**document, "facts": {**document["facts"], "extra": 1}}
    with raises(ValueError, contains="without a source"):
        hardware_facts.check(unsourced)
    for bad in (None, {"facts": document["facts"]}, {**document, "schema": "merlin.introspection"},
                {**document, "facts": {**document["facts"], "unknown": "UNKNOWN"}}):
        with pytest.raises(ValueError):
            hardware_facts.check(bad)
    with pytest.raises(ValueError):
        Source()


def test_fact_set_written_by_circt_round_trips_through_load(tmp_path):
    extracted = _factset(_storage(), _array())
    (tmp_path / "facts.json").write_text(json.dumps(extracted.to_json()))
    facts = hardware_facts.load(DESIGNS / "gemmini" / "spec", tmp_path)
    assert facts.origin["rtl_sha256"] == extracted.digest()
    assert facts.origin["facts_dir"] == str(tmp_path.resolve())
    assert facts.source(("facts", "memories", "scratchpad", "bytes")).fact == "storage.ScratchpadBank.mem"
    assert facts.bytes == hardware_facts.load(DESIGNS / "gemmini" / "spec", tmp_path).bytes


CIRCT = os.environ.get("MERLIN_CIRCT_FACTS")
INTROSPECTION = os.environ.get("MERLIN_GEMMINI_DONOR_FACTS")


@pytest.mark.skipif(not (CIRCT and INTROSPECTION), reason="set MERLIN_CIRCT_FACTS to the merlin circt output root and "
                    "MERLIN_GEMMINI_DONOR_FACTS to a facts.json that another introspection tool wrote for the same Gemmini build")
def test_gemmini_values_equal_an_independent_introspection_at_the_same_quantities():
    facts = hardware_facts.load(DESIGNS / "gemmini" / "spec", Path(CIRCT) / "gemmini").facts
    other = json.loads(Path(INTROSPECTION).read_text())["facts"]
    memories = {row["name"]: row for row in other["memories"]}
    accumulator, array = other["memory_address_spaces"][0], other["arrays"][0]
    datapaths = {row["name"]: int(row["dtype"][1:]) for row in other["datapaths"]}
    interfaces = {row["name"]: row for row in other["interfaces"]}
    mvin = interfaces["register_bundle_layouts"]["bundles"]["MvinRs2"]["fields"]
    mvin_spec = facts["instructions"]["MVIN"]["payloads"]["move_in"]["rs2"]["fields"]
    pairs = [
        (facts["memories"]["scratchpad"]["bytes"], memories["scratchpad.mem"]["bytes"]),
        (facts["memories"]["scratchpad"]["row_bytes"], memories["scratchpad.mem"]["row_bits_rtl"] // 8),
        (facts["memories"]["scratchpad"]["element_bits"], memories["scratchpad.mem"]["elem_bits"]),
        (facts["memories"]["accumulator"]["bytes"], accumulator["bytes"]),
        (facts["memories"]["accumulator"]["row_bytes"], accumulator["row_bytes"]),
        (facts["memories"]["accumulator"]["element_bits"], accumulator["elem_bits"]),
        (facts["mappings"]["matmul"]["tile"]["m"], array["rows"]),
        (facts["mappings"]["matmul"]["tile"]["k"], array["rows"]),
        (facts["mappings"]["matmul"]["tile"]["n"], array["cols"]),
        (facts["mappings"]["matmul"]["element_bits"]["lhs"], datapaths["input"]),
        (facts["mappings"]["matmul"]["element_bits"]["rhs"], datapaths["input"]),
        (facts["mappings"]["matmul"]["element_bits"]["accumulator"], datapaths["accumulator"]),
        (mvin_spec["destination_row"]["offset"], mvin["local_addr"]["offset"]),
        (mvin_spec["destination_columns"]["offset"], mvin["num_cols"]["offset"]),
        (mvin_spec["destination_rows"]["offset"], mvin["num_rows"]["offset"]),
    ]
    assert [left for left, _ in pairs] == [right for _, right in pairs]
    table = interfaces["funct_decode_table"]
    instructions = facts["instructions"].values()
    assert {row["fixed"][0]["value"] for row in instructions} == {table["custom_opcode"]}
    functs = {name: row["fixed"][1]["value"] for name, row in facts["instructions"].items()}
    # The other tool parses the funct block of the ISA header, which lacks the counter command that
    # the design declares and the RTL decodes (CIRCT accepts 126 in the funct field).
    assert {name: value for name, value in functs.items() if value not in table["legal_funct"]} == {"COUNTER_OP": 126}
    assert set(table["legal_funct"]) <= set(functs.values())


@pytest.mark.skipif(not CIRCT, reason="set MERLIN_CIRCT_FACTS to the merlin circt output root")
@pytest.mark.parametrize("design, facts_dir", [("gemmini", "gemmini"), ("atlas", "atlas")])
def test_extracted_rtl_facts_agree_with_the_designs(design, facts_dir):
    facts = hardware_facts.load(DESIGNS / design / "spec", Path(CIRCT) / facts_dir)
    assert any(source.fact for source in facts.provenance.values())


@pytest.mark.skipif(not CIRCT, reason="set MERLIN_CIRCT_FACTS to the merlin circt output root")
def test_block_scaled_design_lists_the_funct_its_rtl_never_decodes():
    design, declaration = rtl_declaration("mx_gemmini", DESIGNS / "mx_gemmini")
    facts = hardware_facts.load(design / "spec", Path(CIRCT) / declaration["name"])
    assert list(facts.not_decoded) == ["MX_READ_SMEM"] and " 28 " in facts.not_decoded["MX_READ_SMEM"]
    assert "MX_READ_SMEM" not in facts.facts["instructions"]
    with raises(IsaSpecError, contains="unresolved fact path"):
        _value(facts, "instructions", "MX_READ_SMEM", "fixed", 1, "value")
    assert facts.source(("facts", "instructions", "MX_LOAD_LUT", "fixed", 1, "value")).fact
    assert "marks it disabled" in facts.not_decoded["MX_READ_SMEM"]
    # the 128-byte accumulator row is one RTL word of two 64-byte memories written together
    row = facts.source(("facts", "memories", "accumulator", "row_bytes"))
    assert row.fact == "storage.AsymmetricTwoPortSyncMem.banks" and _value(facts, "memories", "accumulator",
                                                                            "row_bytes") == 128
    # the stationary block joins the 16 x 16 mesh of PEs, with or without the VPU's multipliers
    assert facts.source(("facts", "mappings", "projection", "tile", "n")).fact == MX_MESH


def test_addressed_memory_retains_identity_without_source_labels():
    design = _design()
    store = _storage()
    unnamed = replace(store, value={**store.value, "authored": False})
    unrelated = replace(store, id="storage.Another.mem")
    path = ("facts", "memories", "scratchpad", "bytes")
    assert design.memory("scratchpad")["rtl_fact"] == store.id
    facts = hardware_facts.derive(design, _factset(unrelated, unnamed))
    assert facts.source(path).fact == store.id
    assert hardware_facts.derive(design, _factset(unrelated)).source(path).fact is None
    with raises(FactDisagreement, contains="expected one RTL storage fact"):
        hardware_facts.derive(design, _factset(unnamed, store))
    with raises(FactDisagreement, contains="scratchpad/banks"):
        hardware_facts.derive(design, _factset(_storage(instances=2, depth=8192)))
    with raises(FactDisagreement, contains="scratchpad/bytes"):
        hardware_facts.derive(design, _factset(_storage(depth=2048)))
    with raises(FactDisagreement, contains="inconsistent row and bank geometry"):
        hardware_facts.derive(design, _factset(replace(store, value={**store.value, "depth": 64})))


def test_unbound_memory_requires_a_unique_authored_geometry():
    from copy import deepcopy

    design = deepcopy(_design())
    design.software["memories"]["scratchpad"].pop("rtl_fact")
    store = _storage()
    path = ("facts", "memories", "scratchpad", "bytes")
    assert hardware_facts.derive(design, _factset(store)).source(path).fact == store.id
    ambiguous = _factset(store, replace(store, id="storage.Other.mem"))
    assert hardware_facts.derive(design, ambiguous).source(path).fact is None


@pytest.mark.parametrize(("target", "name", "top", "reason"), [
    ("gemmini", "gemmini-mx", "Gemmini", "expected RTL"),
    ("gemmini", "gemmini", "DifferentTop", "expected RTL"),
    ("rvv", "gemmini", "Gemmini", "no CIRCT declaration"),
])
def test_external_facts_require_the_declared_design_and_top(tmp_path, target, name, top, reason):
    extracted = replace(_factset(_storage(), _array()), design=name, top=top)
    (tmp_path / "facts.json").write_text(json.dumps(extracted.to_json()))
    with pytest.raises(hardware_facts.FactDisagreement, match=reason):
        hardware_facts.load(DESIGNS / target / "spec", tmp_path)
    with pytest.raises(hardware_facts.FactDisagreement, match=reason):
        hardware_facts.derive(_design(target), extracted)


def test_ambiguous_array_evidence_is_independent_of_enumeration_order():
    first = _array()
    second = replace(_array(operand_bits=4), id="compute.second")
    for order in ((first, second), (second, first)):
        with pytest.raises(hardware_facts.FactDisagreement, match="ambiguous stationary array"):
            hardware_facts.derive(_design(), _factset(*order))


@pytest.mark.skipif(not CIRCT, reason="set MERLIN_CIRCT_FACTS to the merlin circt output root")
def test_cross_product_of_real_rtl_and_component_designs():
    from merlin.compiler.schedule import DecodeDisagreement, from_design
    from merlin.contracts.structure import component_specs

    for source in ("gemmini", "mx_gemmini", "atlas"):
        _, declaration = rtl_declaration(source, DESIGNS / source)
        root = Path(CIRCT) / declaration["name"]
        evidence = FactSet.read(root / "facts.json")
        for path in component_specs(DESIGNS):
            design = load_design(path)
            if path.parent.name == source:
                assert hardware_facts.load(path, root).origin["rtl_sha256"] == evidence.digest()
                assert from_design(design, evidence).provenance["rtl_sha256"] == evidence.digest()
            else:
                with pytest.raises(hardware_facts.FactDisagreement):
                    hardware_facts.load(path, root)
                with pytest.raises(DecodeDisagreement):
                    from_design(design, evidence)


def test_alias_cannot_double_allocatable_memory():
    design = _design()
    stores = design.software["memories"]
    stores["second"] = dict(stores["scratchpad"])
    with pytest.raises(ValueError, match="both claim"):
        design.validate()
    stores["second"].pop("rtl_fact")
    design.validate()  # Equal sizes alone do not establish aliasing.
    with pytest.raises(hardware_facts.FactDisagreement, match="both claim"):
        hardware_facts.derive(design, _factset(_storage()))


@pytest.mark.parametrize("target", ["rvv", "vortex", "muon"])
def test_logical_register_views_do_not_become_independent_physical_stores(target):
    from merlin.compiler.schedule import from_design

    design = _design(target)
    assert design.software["memories"]
    machine = from_design(design)
    assert not machine.memories
    assert any(row.quantity == "register.capacity" for row in machine.unknowns)
    assert not hardware_facts.derive(design).facts.get("memories")


def test_managed_storage_cannot_duplicate_a_local_store_or_isa_bank():
    design = _design("mx_gemmini")
    managed = design.software["storage_resources"]
    key, = managed
    managed[key]["rtl_fact"] = design.memory("scratchpad")["rtl_fact"]
    with pytest.raises(ValueError, match="both claim"):
        design.validate()
    managed["mesh"] = managed.pop(key)
    with pytest.raises(ValueError, match="invalid physical"):
        design.validate()
