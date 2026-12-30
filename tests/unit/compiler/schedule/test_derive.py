"""A machine and block geometry from each shared design description, and their refusals."""

import json
from copy import deepcopy
from pathlib import Path

from tests.assertions import raises

from merlin.compiler.schedule import (BlockScheduleError, DecodeDisagreement, from_design, geometry_from_machine,
                                      load_facts)
from merlin.compiler.schedule.machine import GeometryDisagreement
from merlin.contracts import load_design, write_design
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


def test_design_without_an_accumulator_store_is_refused_by_the_block_schedule():
    m = machine("atlas")
    assert m.hazard_resolution == "explicit"
    assert not m.syncs
    assert {u.where for u in m.unknowns if u.quantity == "sync.completion"} == {"DMA_WAIT_ANY"}
    with raises(BlockScheduleError, contains="no addressable accumulator"):
        geometry_from_machine(m)


def test_undeclared_compute_organization_and_banks_stay_unknown(tmp_path):
    # MX-Gemmini retains the weights of its weight-stationary mesh (ConfigsMx.scala Dataflow.WS, LoopMatmul.scala
    # preloads B and streams A); its accumulator partition stays undeclared
    m = machine("mx_gemmini")
    assert (m.array_edge, [(u.quantity, u.where) for u in m.unknowns]) == (16, [("memory.banks", "accumulator")])
    assert geometry_from_machine(m).block == 16
    # Without the retained operand, the name of the loop instruction is no evidence of a stationary mesh.
    design = load_design(DESIGNS / "mx_gemmini" / "spec")
    projection = design.software["mappings"]["projection"]
    del projection["indexing"], projection["retained_inputs"], design.software["elementwise_mappings"]
    for table in ("engines", "families"):
        del design.software["dataflow"][table]["vpu"]
    m = from_design(load_design(write_design(design, tmp_path / "spec")), None)
    assert m.array_edge is None
    assert {(u.quantity, u.where) for u in m.unknowns} == {("memory.banks", "accumulator"), ("unit.kind", "compute")}
    with raises(BlockScheduleError, contains="no square array edge"):
        geometry_from_machine(m)


def facts(*items, name="gemmini"):
    return FactSet(name, "Gemmini", {}, [Fact(i, k, "", v) for i, k, v in items])


def scaled_facts(*items):
    return facts(*items, name="gemmini-mx")


def storage(instances, banks, depth, width, authored=True, slices=1):
    return {"instances": instances, "banks": banks, "slices": slices, "depth": depth, "width": width,
            "authored": authored, "total_bytes": instances * banks * depth * width // 8}


def test_rtl_facts_confirm_or_contradict_the_declared_geometry():
    agreeing = machine("gemmini", facts(("storage.ScratchpadBank.mem", "storage", storage(4, 1, 4096, 128)),
                                        ("compute.mesh", "compute", {"shape": [16, 16]})))
    assert agreeing.provenance["memory.scratchpad"] == "rtl:storage.ScratchpadBank.mem (262144 bytes)"
    assert agreeing.provenance["memory.scratchpad.banks"].startswith(
        "software.memories.scratchpad.banks = rtl:storage.ScratchpadBank.mem")
    assert agreeing.provenance["array_edge.rtl"] == "compute.mesh"
    with raises(GeometryDisagreement, contains="8x8"):
        machine("gemmini", facts(("compute.mesh", "compute", {"shape": [8, 8]})))


def test_rtl_storage_banks_agree_disagree_or_stay_unknown():
    # one RTL word per declared row: the arrays are the banks and the word is the row's element width
    agreeing = machine("gemmini", facts(("storage.TwoPortSyncMem.mem", "storage", storage(2, 1, 512, 512))))
    assert agreeing.memory("accumulator").banks == 2
    assert agreeing.provenance["memory.accumulator.row_bits"].startswith(
        "512 = software.memories.accumulator.row_elements x numerics.formats.accumulator.bits")
    with raises(GeometryDisagreement, contains=('declares 4 banks', '8 arrays of 2048 rows')):
        machine("gemmini", facts(("storage.ScratchpadBank.mem", "storage", storage(8, 1, 2048, 128))))
    # an undeclared partition is taken from the RTL when one RTL word is one row
    scales = ("storage.ScalingFactorMem.subs", "storage", storage(1, 8, 128, 128))
    acc = "storage.AsymmetricTwoPortSyncMem.banks"
    derived = machine("mx_gemmini", scaled_facts(scales, (acc, "storage", storage(4, 1, 128, 1024))))
    assert (derived.memory("accumulator").banks, derived.memory("accumulator").rows_per_bank) == (4, 128)
    assert derived.provenance["memory.accumulator.banks"] == f"rtl:{acc} (4 instance(s) x 1 bank(s) x 128 x 1024 bits)"
    assert ("memory.banks", "accumulator") not in {(u.quantity, u.where) for u in derived.unknowns}
    # a word held by memories side by side is still one word: one row per word, the instances the banks
    sliced = machine("mx_gemmini", scaled_facts(scales, (acc, "storage", storage(2, 1, 256, 1024, slices=2))))
    assert (sliced.memory("accumulator").banks, sliced.memory("accumulator").rows_per_bank) == (2, 256)
    assert sliced.provenance["memory.accumulator.banks"] == (
        f"rtl:{acc} (2 instance(s) x 1 bank(s) x 256 x 1024 bits, each word 2 memories side by side)")

def test_named_memory_binds_by_identity_even_without_a_source_label():
    name = "storage.ScratchpadBank.mem"
    selected = (name, "storage", storage(4, 1, 4096, 128, authored=False))
    other = ("storage.neighbor", "storage", storage(8, 1, 2048, 128))
    m = machine("gemmini", facts(other, selected))
    assert m.provenance["memory.scratchpad"] == f"rtl:{name} (262144 bytes)"
    missing = machine("gemmini", facts(other))
    assert missing.provenance["memory.scratchpad"] == f"rtl: missing storage fact {name}"
    assert "memory.scratchpad.banks" not in missing.provenance
    for malformed in (facts(selected, selected), facts((name, "compute", {}))):
        with raises(GeometryDisagreement, contains="expected one RTL storage fact"):
            machine("gemmini", malformed)
    for wrong in (storage(4, 1, 1024, 128), storage(4, 1, 2048, 256),
                  dict(selected[2], depth=4095)):
        with raises(GeometryDisagreement, contains=name):
            machine("gemmini", facts((name, "storage", wrong), other))


def test_unnamed_storage_requires_unique_authored_geometry():
    design = deepcopy(load_design(DESIGNS / "mx_gemmini" / "spec"))
    design.software["memories"]["accumulator"].pop("rtl_fact")
    scales = ("storage.ScalingFactorMem.subs", "storage", storage(1, 8, 128, 128))
    match = ("storage.acc", "storage", storage(2, 1, 256, 1024))
    assert from_design(design, scaled_facts(scales, match)).memory("accumulator").banks == 2
    spanning = from_design(design, scaled_facts(scales, ("storage.acc", "storage", storage(2, 2, 256, 512))))
    reason = next(u.reason for u in spanning.unknowns if u.quantity == "memory.banks")
    assert "declared row is 1024 bits" in reason and spanning.memory("accumulator").banks is None
    for unresolved in (scaled_facts(scales, ("storage.q", "storage", dict(match[2], authored=False))),
                       scaled_facts(scales, match, ("storage.neighbor", "storage", match[2]))):
        m = from_design(design, unresolved)
        assert m.memory("accumulator").banks is None
        assert "no unique authored storage" in m.provenance["memory.accumulator"]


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
    with raises(DecodeDisagreement, contains="expected RTL gemmini-mx:Gemmini"):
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

    store = ("storage.ScratchpadBank.mem", "storage", storage(4, 1, 4096, 128))
    rtl, description = binding(tmp_path, "gemmini", (), store)
    rtl.write(tmp_path / "facts.json")
    assert load_facts(tmp_path).facts == rtl.facts == load_facts(tmp_path / "facts.json").facts
    assert load_facts(rtl) is rtl and load_facts(None) is None
    expected = "rtl:storage.ScratchpadBank.mem (262144 bytes)"
    assert machine("gemmini", tmp_path).provenance["memory.scratchpad"] == expected
    assert not main(["inspect", str(DESIGNS / "gemmini" / "spec"), "--facts", str(tmp_path),
                     "--commands", str(description)])
    shown = json.loads(capsys.readouterr().out)["machine"]
    assert shown["provenance"]["memory.scratchpad"] == expected
    assert shown["decoded"]["MVIN"] == "MVIN"


def test_external_facts_without_commands_are_still_bound_to_the_design(tmp_path):
    from dataclasses import replace

    source = facts(("storage.ScratchpadBank.mem", "storage", storage(4, 1, 4096, 128)))
    for other in (replace(source, design="gemmini-mx"), replace(source, top="Other")):
        other.write(tmp_path / "facts.json")
        for evidence in (other, tmp_path):
            with raises(DecodeDisagreement, contains="expected RTL"):
                machine("gemmini", evidence)
    with raises(DecodeDisagreement, contains="no CIRCT declaration"):
        machine("vta", source)
    assert machine("gemmini", source).provenance["rtl_sha256"] == source.digest()
