"""Scheduling contracts resolve their hardware references in a design description."""

import os
from pathlib import Path

import pytest
import yaml

from merlin.compiler.hardware.isa import spec as isa_spec
from merlin.compiler.hardware.isa.dialect_generation import encode_instruction
from merlin.compiler.target.common.device.shim import tile_edge_for
from merlin.compiler.target.common.pipeline.selected_contracts import design_scheduling_contracts
from merlin.contracts import hardware_facts, load_design

DESIGN = Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini" / "spec"
ORDER = ("rd", "xs2", "xs1", "xd", "rs1", "rs2")


def ref(*path):
    return {"fact": ["facts", *path]}


def software(facts, *, capacity=("memories", "scratchpad", "bytes")):
    """One instruction, with every number a reference into the design's facts."""
    base = ("instructions", "MVIN")
    encoding = [dict(offset=ref(*base, "fixed", i, "offset"), width=ref(*base, "fixed", i, "width"),
                     fixed=ref(*base, "fixed", i, "value")) for i in range(2)]
    encoding += [dict(offset=ref(*base, "fields", name, "offset"), width=ref(*base, "fields", name, "width"),
                      argument=name) for name in ORDER]
    operands = [dict(name=name, unit="integer", type=dict(kind="integer", signed=False,
                                                        bits=ref(*base, "fields", name, "width"))) for name in ORDER]
    isa = dict(schema="merlin.isa_spec.v1", namespace="design_test", facts_sha256=facts.sha256,
               word_bits=ref(*base, "width"),
               resources=[dict(name="scratchpad", kind="memory", unit="bytes", capacity=ref(*capacity))],
               instructions=[dict(name="MVIN", operands=operands, results=[], immediates=[], encoding=encoding)])
    return dict(schema="merlin.software_spec.v1", target="gemmini", status="reviewed", isa=isa,
                scheduling=dict(schema="merlin.schedule_effects.v1", numerical_policy="ordered-integer-wrap-v1",
                                instruction_byteorder="little", configuration={}))


def write(tmp_path, document):
    path = tmp_path / "software.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def test_design_supplies_every_resolved_number(tmp_path):
    facts = hardware_facts.load(DESIGN)
    selected = design_scheduling_contracts(DESIGN, write(tmp_path, software(facts)), target="gemmini")
    assert selected.facts_bytes == facts.bytes
    assert selected.isa.word_bits == 32
    assert selected.isa.resources[0].capacity == 262144
    rows = {row["id"]: row for row in load_design(DESIGN).isa["instructions"]}
    word = encode_instruction(selected.isa, "MVIN", dict.fromkeys(ORDER, 0))
    assert word == rows["MVIN"]["match"]
    assert selected.record()["rtl_facts"]["design"] == str(DESIGN.resolve())
    selected.revalidate()


def test_absent_quantities_and_stale_pins_refuse(tmp_path):
    facts = hardware_facts.load(DESIGN)
    with pytest.raises(isa_spec.IsaSpecError, match="unresolved fact path"):
        design_scheduling_contracts(DESIGN, write(tmp_path, software(facts, capacity=("origin",))),
                                    target="gemmini")
    stale = software(facts)
    stale["isa"]["facts_sha256"] = "0" * 64
    with pytest.raises(isa_spec.IsaSpecError, match="pin"):
        design_scheduling_contracts(DESIGN, write(tmp_path, stale), target="gemmini")


@pytest.mark.skipif(not os.environ.get("MERLIN_CIRCT_FACTS"), reason="set MERLIN_CIRCT_FACTS to the merlin circt output root")
def test_rtl_facts_change_the_pinned_document(tmp_path):
    rtl = Path(os.environ["MERLIN_CIRCT_FACTS"]) / "gemmini"
    facts = hardware_facts.load(DESIGN, rtl)
    assert facts.bytes != hardware_facts.load(DESIGN).bytes
    selected = design_scheduling_contracts(DESIGN, write(tmp_path, software(facts)), target="gemmini", facts_dir=rtl)
    assert selected.isa.resources[0].capacity == 262144
    with pytest.raises(isa_spec.IsaSpecError, match="pin"):
        design_scheduling_contracts(DESIGN, write(tmp_path, software(facts)), target="gemmini")


def test_resolution_without_facts_yields_no_numbers(tmp_path):
    facts = hardware_facts.load(DESIGN)
    declaration = software(facts)["isa"]
    isa_spec.validate_isa_spec(declaration)
    assert isa_spec._resolve(declaration, None, "") is None
    with pytest.raises(isa_spec.IsaSpecError, match="explicit RTL facts"):
        isa_spec.resolve_fact_integer(ref("memories", "scratchpad", "bytes"), None, label="capacity")


def test_tile_edge_comes_from_the_design_facts():
    facts = hardware_facts.load(DESIGN)
    assert tile_edge_for(facts.document) == 16
    assert tile_edge_for(None) is None
    with pytest.raises(ValueError):
        tile_edge_for({"facts": {"arrays": [{"rows": 16, "cols": 16}]}})
