"""A machine and block geometry from each shared design description, and their refusals."""

import json
from pathlib import Path

from tests.assertions import raises

from merlin.compiler.schedule import (BlockScheduleError, DecodeDisagreement, from_design, geometry_from_machine,
                                      load_facts)
from merlin.compiler.schedule.kernel_ir.machine import GeometryDisagreement
from merlin.contracts import load_design, write_design
from merlin.contracts.isa.operations import limiting_sizes
from merlin.tools.circt.facts import Fact, FactSet

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def machine(name, facts=None):
    return from_design(load_design(DESIGNS / name / "spec"), facts)


def test_row_addressed_stationary_design_projects_to_a_block_geometry():
    m = machine("gemmini")
    assert (m.hazard_resolution, m.array_edge) == ("interlocked", 16)
    assert {(x.name, x.rows, x.banks, x.accumulates) for x in m.memories} == {
        ("scratchpad", 16384, 4, False), ("accumulator", 1024, 2, True)}
    g = geometry_from_machine(m)
    assert (g.block, g.operand_rows, g.operand_bank_rows, g.accumulator_rows, g.separate_accumulator_space) == (
        16, 16384, 4096, 1024, True)
    assert not m.unknowns


def test_a_block_schedule_and_the_operations_of_the_design_have_the_same_memory():
    for name in ("gemmini", "mx_gemmini"):
        geometry, sizes = geometry_from_machine(machine(name)), limiting_sizes(load_design(DESIGNS / name / "spec"))
        assert (geometry.block, geometry.operand_rows, geometry.accumulator_rows) == (
            sizes["MESH_DIM"], sizes["SCRATCHPAD_ROWS"], sizes["ACCUMULATOR_ROWS"])


def test_design_without_an_accumulator_store_is_refused_by_the_block_schedule():
    m = machine("atlas")
    assert m.hazard_resolution == "explicit"
    assert not m.syncs
    assert {u.where for u in m.unknowns if u.quantity == "sync.completion"} == {"DELAY", "DMA_WAIT_ANY"}
    with raises(BlockScheduleError, contains="no addressable accumulator"):
        geometry_from_machine(m)


def test_undeclared_compute_organization_and_banks_stay_unknown(tmp_path):
    # MX-Gemmini retains the weights of its weight-stationary mesh (ConfigsMx.scala Dataflow.WS, LoopMatmul.scala
    # preloads B and streams A); its accumulator partition stays undeclared
    m = machine("mx_gemmini")
    assert (m.array_edge, [(u.quantity, u.where) for u in m.unknowns]) == (16, [("memory.banks", "accumulator")])
    assert geometry_from_machine(m).block == 16
    # A native weight-stationary loop is still evidence when the frontend exposes no retained operand.
    design = load_design(DESIGNS / "mx_gemmini" / "spec")
    projection = design.software["mappings"]["projection"]
    del projection["indexing"], projection["retained_inputs"]
    assert from_design(load_design(write_design(design, tmp_path / "spec")), None).array_edge == 16
    for mapping in design.software["mappings"].values():
        for stage in mapping["stages"]:
            if stage["role"] == "compute":
                stage["role"] = "matmul_command"
    m = from_design(load_design(write_design(design, tmp_path / "renamed")), None)
    assert m.array_edge is None
    assert {(u.quantity, u.where) for u in m.unknowns} == {("memory.banks", "accumulator"), ("unit.kind", "compute")}
    with raises(BlockScheduleError, contains="no square array edge"):
        geometry_from_machine(m)


def facts(*items):
    return FactSet("test", "Top", {}, [Fact(i, k, "", v) for i, k, v in items])


def storage(instances, banks, depth, width, authored=True, slices=1):
    return {"instances": instances, "banks": banks, "slices": slices, "depth": depth, "width": width,
            "authored": authored, "total_bytes": instances * banks * depth * width // 8}


def test_rtl_facts_confirm_or_contradict_the_declared_geometry():
    agreeing = machine("gemmini", facts(("storage.sp", "storage", storage(4, 1, 4096, 128)),
                                        ("compute.mesh", "compute", {"shape": [16, 16]})))
    assert agreeing.provenance["memory.scratchpad"] == "rtl:storage.sp (262144 bytes)"
    assert agreeing.provenance["memory.scratchpad.banks"].startswith("software.memories.scratchpad.banks = rtl:storage.sp")
    assert agreeing.provenance["array_edge.rtl"] == "compute.mesh"
    with raises(GeometryDisagreement, contains="8x8"):
        machine("gemmini", facts(("compute.mesh", "compute", {"shape": [8, 8]})))


def test_rtl_storage_banks_agree_disagree_or_stay_unknown():
    # one RTL word per declared row: the arrays are the banks and the word is the row's element width
    agreeing = machine("gemmini", facts(("storage.acc", "storage", storage(2, 1, 512, 512))))
    assert agreeing.memory("accumulator").banks == 2
    assert agreeing.provenance["memory.accumulator.row_bits"].startswith(
        "512 = software.memories.accumulator.row_elements x numerics.formats.int32.bits")
    with raises(GeometryDisagreement, contains=('declares 4 banks', '8 arrays of 2048 rows')):
        machine("gemmini", facts(("storage.sp", "storage", storage(8, 1, 2048, 128))))
    # an undeclared partition is taken from the RTL when one RTL word is one row
    scales = ("storage.ScalingFactorMem.subs", "storage", storage(1, 8, 128, 128))
    derived = machine("mx_gemmini", facts(scales, ("storage.acc", "storage", storage(4, 1, 128, 1024))))
    assert (derived.memory("accumulator").banks, derived.memory("accumulator").rows_per_bank) == (4, 128)
    assert derived.provenance["memory.accumulator.banks"] == "rtl:storage.acc (4 instance(s) x 1 bank(s) x 128 x 1024 bits)"
    assert ("memory.banks", "accumulator") not in {(u.quantity, u.where) for u in derived.unknowns}
    # a word held by memories side by side is still one word: one row per word, the instances the banks
    sliced = machine("mx_gemmini", facts(scales, ("storage.acc", "storage", storage(2, 1, 256, 1024, slices=2))))
    assert (sliced.memory("accumulator").banks, sliced.memory("accumulator").rows_per_bank) == (2, 256)
    assert sliced.provenance["memory.accumulator.banks"] == (
        "rtl:storage.acc (2 instance(s) x 1 bank(s) x 256 x 1024 bits, each word 2 memories side by side)")
    # a row spanning several RTL words, or no authored memory of the declared capacity, decides nothing
    spanning = machine("mx_gemmini", facts(scales, ("storage.acc", "storage", storage(2, 2, 256, 512))))
    reason = next(u.reason for u in spanning.unknowns if u.quantity == "memory.banks")
    assert "declared row is 1024 bits" in reason and spanning.memory("accumulator").banks is None
    absent = machine("gemmini", facts(("storage.q", "storage", storage(4, 1, 4096, 128, authored=False))))
    assert absent.memory("scratchpad").banks == 4
    assert absent.provenance["memory.scratchpad"] == "rtl: no authored storage fact holds 262144 bytes"


def test_rtl_compute_arrays_of_another_shape_are_recorded_not_compared():
    m = machine("gemmini", facts(("compute.a", "compute", {"shape": [16, 32]}),
                                 ("compute.b", "compute", {"shape": [16, 16]})))
    assert m.provenance["array_edge.rtl"] == "compute.b"
    m = machine("gemmini", facts(("compute.a", "compute", {"shape": [16, 16, 2, 2]})))
    assert m.provenance["array_edge.rtl"].startswith("no square two-dimensional RTL compute array")
    assert m.array_edge == 16


def binding(tmp_path, design, drop=(), *extra):
    """RTL facts whose command catalog decodes ``design``'s instruction words, and a command binding."""
    spec = load_design(DESIGNS / design / "spec")
    entries = [{"compare": "==", "pattern": "b" + format(ins["match"] >> 25, "07b"), "value": ins["match"] >> 25,
                "name": ins["id"], "defined_at": None, "decoded_in": ["Decoder"]}
               for ins in spec.isa["instructions"] if ins["id"] not in drop]
    rtl = facts(("command.funct", "command", {"source": "Top:funct", "field_width": 7, "entries": entries}), *extra)
    description = tmp_path / "cca.json"
    description.write_text(json.dumps({
        "schema": "merlin.cca_target", "spec": {"path": str(DESIGNS / design / "spec"), "host_registers": "host_gpr"},
        "machine": {}, "commands": {"catalog": "command.funct", "field": [25, 7]}}))
    return rtl, description


def test_decoded_instructions_agree_disagree_or_stay_unknown(tmp_path):
    gemmini = load_design(DESIGNS / "gemmini" / "spec")
    rtl, description = binding(tmp_path, "gemmini", ("CLKGATE_EN",))
    m = from_design(gemmini, rtl, description)
    assert (m.decodes("PRELOAD"), m.decodes("CLKGATE_EN")) == (True, False)
    assert m.provenance["instructions"].startswith("26/27 decoded by rtl:command.funct")
    assert "not decoded by the RTL: CLKGATE_EN" in m.text()
    with raises(DecodeDisagreement, contains="joins RTL commands with design"):
        from_design(load_design(DESIGNS / "mx_gemmini" / "spec"), rtl, description)
    rtl, description = binding(tmp_path, "gemmini", ("PRELOAD",))
    with raises(DecodeDisagreement, contains="use ['PRELOAD']"):
        from_design(gemmini, rtl, description)
    unbound = machine("gemmini", rtl)
    assert unbound.decodes("PRELOAD") is None
    assert "instructions.decoded" in {u.quantity for u in unbound.unknowns}
    assert machine("gemmini").decodes("PRELOAD") is None and not machine("gemmini").unknowns
    with raises(ValueError, contains="pass facts"):
        from_design(gemmini, None, description)


def test_preloaded_commands_are_tied_to_the_exact_rtl_facts(tmp_path):
    from merlin.contracts.isa.command_binding import load_command_binding

    gemmini = load_design(DESIGNS / "gemmini" / "spec")
    original, description = binding(tmp_path, "gemmini")
    document = json.loads(description.read_text())
    document["schema"] = "merlin.command_binding"
    description.write_text(json.dumps(document))
    commands = load_command_binding(description, original)
    reloaded = FactSet.from_json(original.to_json())
    machine = from_design(gemmini, reloaded, commands)
    assert machine.provenance["instructions.rtl_facts_sha256"] == original.digest()

    changed, _ = binding(tmp_path, "gemmini", ("CLKGATE_EN",))
    assert changed.design == original.design and changed.top == original.top
    with raises(DecodeDisagreement, contains="loaded with different RTL facts"):
        from_design(gemmini, changed, commands)


def test_facts_load_from_a_directory_or_file_and_reach_the_design_command_line(tmp_path, capsys):
    from merlin.contracts.cli import main

    rtl, description = binding(tmp_path, "gemmini", (), ("storage.sp", "storage", storage(4, 1, 4096, 128)))
    rtl.write(tmp_path / "facts.json")
    assert load_facts(tmp_path).facts == rtl.facts == load_facts(tmp_path / "facts.json").facts
    assert load_facts(rtl) is rtl and load_facts(None) is None
    assert machine("gemmini", tmp_path).provenance["memory.scratchpad"] == "rtl:storage.sp (262144 bytes)"
    assert not main(["inspect", str(DESIGNS / "gemmini" / "spec"), "--facts", str(tmp_path),
                     "--commands", str(description)])
    shown = json.loads(capsys.readouterr().out)["machine"]
    assert shown["provenance"]["memory.scratchpad"] == "rtl:storage.sp (262144 bytes)"
    assert shown["decoded"]["MVIN"] == "MVIN"
