"""Word-indexed Atlas control and register evidence without external tools."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.tools.cca.images import load_image
from merlin.tools.cca.registers import register_dependencies
from merlin.contracts import isa, load_design
from merlin.contracts.isa.command_binding import _spec_layout
from merlin.contracts.isa.command_effects import command_effects
from merlin.contracts.isa.effect_memory import EffectError, LocalMemory
from merlin.contracts.isa.host import HostMachine
from merlin.tools.cca import word_image as atlas


DESIGN = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"


def test_raw_image_is_little_endian_and_requires_complete_words(tmp_path):
    path = tmp_path / "image.bin"
    for data in (b"", b"\x73\0\0"):
        path.write_bytes(data)
        with pytest.raises(ValueError, match="whole instruction"):
            load_image(path)
    path.write_bytes(b"\x73\0\0\0")
    assert load_image(path).words == [0x73]


def test_branch_slot_and_stalls_are_checked_against_words():
    design = load_design(DESIGN)
    # BEQ x0, x0, +2 words. One ADDI delay slot, seven explicit cycles, ECALL.
    words = [0x00000263, 0x00000013, 0x00701067, 0x00000073]
    machine = HostMachine(xlen=32, pc_unit="word", delay_slots=1, extensions="")
    catalog = design.isa["instructions"]
    names = [isa.decode(catalog, w)[0] for w in words]
    from merlin.contracts.isa.command_binding import binding_document
    target = SimpleNamespace(spec=binding_document(DESIGN), machine=machine, layouts={n: SimpleNamespace(spec=n) for n in names},
                             classify=lambda w: SimpleNamespace(name=isa.decode(catalog, w)[0]))
    ops, entries = [], []
    for pc, kind in enumerate(["branch", "alu_imm", "delay", "trap"]):
        common = dict(word_index=pc, operation=f"atlas.{kind}", word_hex=f"{words[pc]:08x}")
        entries.append(dict(common, byte_offset=4 * pc))
        ops.append(dict(common, fields={}, word_u32=words[pc], control={"kind": "sequential"}))
    ops[0]["control"] = {"kind": "conditional_direct", "target_word_index": 2, "fallthrough_word_index": 2,
                         "delay_slot_word_index": 1}
    entries[0]["direct_target_word_index"] = 2
    entries[1]["delay_slot_for_word_index"] = ops[1]["delay_slot_for_word_index"] = 0
    entries[2]["explicit_stall_cycles"] = ops[2]["explicit_delay_cycles"] = 7
    ops[3]["control"] = {"kind": "trap"}
    physical = {"schema": "atlas.physical_program.v1", "instructions": ops,
                "entry_word_index": 0, "word_count": 4, "pc_unit": "instruction_word", "word_endianness": "little",
                "timing_state": "timed", "timing_provider": "test",
                "selected_rtl_revision": design.configuration["constants"]["REVISION"]}
    word_map = {"schema": "atlas.machine_word_map.v1", "word_count": 4, "operations": entries}
    rows = atlas._verify_map(word_map, physical, words, target, design)
    assert rows[1]["delay_slot_for"] == 0 and rows[2]["explicit_delay_cycles"] == 7
    for row, key in ((0, "direct_target_word_index"), (1, "delay_slot_for_word_index"),
                     (2, "explicit_stall_cycles"), (3, "byte_offset")):
        entries[row][key] += 1
        with pytest.raises(ValueError, match=f"word {row}"):
            atlas._verify_map(word_map, physical, words, target, design)
        entries[row][key] -= 1

    # A word can be encodable but impossible to issue even with interlocks.
    words[2] = isa.encode(catalog, "VADD_BF16", {"destination": 0, "lhs": 12, "rhs": 44})
    with pytest.raises(ValueError, match="VADD_BF16 at word 2: .*read bank 12"):
        atlas._verify_map(word_map, physical, words, target, design)
    physical["timing_state"] = "untimed"
    with pytest.raises(ValueError, match="timed"):
        atlas._verify_map(word_map, physical, words, target, design)


def test_mxu_pair_wrap_is_derived_from_the_selected_register_file():
    design = load_design(DESIGN)
    name = "VMATPOP_BF16_MXU0"
    mode = next(m for m in design.isa["instructions"] if m["id"] == name)
    layout = _spec_layout(mode, "scalar_register", design.isa["state"])
    storage = LocalMemory("mreg", 2048, 32, 64, 32, 8, "array")
    effects = command_effects(
        {name: {"scope": "operand_only", "register_files": {"mreg": {"memory": "mreg", "rows": "32"}}}},
        None, {name: layout}, set(), {}, {}, {"mreg": storage},
        operand_slices={(7, 6): "operand.io_instr.12_7"}, spec_constants={},
    )
    access, = effects[name].writes
    assert [r["rows"] for r in access.evaluate({"destination": 63}, ())] == [[2016, 2048], [0, 32]]
    with pytest.raises(EffectError, match="crosses"):
        replace(access, wraps=False).evaluate({"destination": 63}, ())


def test_raw_register_edges_do_not_prove_completion_or_cross_a_clobber():
    def event(seq, read=(), write=()):
        return {"seq": seq, "effects": {"scope": "operand_only", "local_reads": read, "local_writes": write}}

    first = {"memory": "mxu0_weights", "rows": [0, 32]}
    other = {"memory": "mxu1_weights", "rows": [0, 32]}
    tile = {"memory": "mreg", "rows": [32, 64]}
    events = [event(0, write=[first]), event(1, read=[other]), event(2, read=[first], write=[tile]),
              event(3, read=[tile]), event(4, write=[dict(tile, wait_for_readers=False, operand_fact="rtl")]),
              {"seq": 5, "effects": {"unknown": "opaque"}}, event(6, read=[first])]
    result = register_dependencies({"events": events})
    assert result["resolved_reads"] == {"mxu0_weights": 1, "mreg": 1}
    assert result["timing"] == "unverified" and result["limitations"]["unresolved_register_reads"] == 2
    hazard, = result["reader_bypasses"]
    assert (hazard["readers"], hazard["writer"]) == ([3], 4)


def test_completion_obligations_distinguish_issue_from_observed_writes():
    from merlin.testgen.qualification.resources import describe

    resources = describe(load_design(DESIGN))
    spec = {"names": {"column": "VREDSUM_BF16"}, "semantics": resources}
    events = [{"seq": i, "name": name, "effects": {"local_reads": [], "local_writes": []}}
              for i, name in enumerate(("column", "VEXP", "VEXP2", "VADD_BF16"))]
    r = register_dependencies({"target": {"spec": spec}, "events": events})["completion"]
    col = r["instructions"]["VREDSUM_BF16"]
    assert col["responses"] == [128] and col["writes"] == [64] and col["first"] == 0
    assert r["observed_writebacks"] is None and r["row_ports"]["banks"] == 32
    assert r["required_releases_between_adjacent_pool_issues"] == {"shared_logic": 1, "insufficient_slots": 1}
    assert [(row["prior"], row["issue"]) for row in r["examples"]] == [(1, 2), (2, 3)]


def test_load_projection_uses_encoded_gaps_and_abstains_at_branches():
    design = load_design(DESIGN)
    rows = [{"control": {"kind": "sequential"}} for _ in range(3)]

    def timing(gap):
        commands = [("SELD", dict(scale_register=1, rs1=0, immediate=0)), ("DELAY", dict(cycles=gap)),
                    ("ADDI", dict(rd=3, rs1=0, immediate=1))]
        words = [isa.encode(design.isa["instructions"], *item) for item in commands]
        return atlas._load_timing(design, words, rows)["load_timing"]

    assert timing(0)["status"] == timing(2)["status"] == "no_conflict"
    assert timing(1)["checks"] == [
        dict(pc=0, instruction="SELD", port="scalar", issue=0, response=3, stalls=0),
        dict(pc=2, instruction="ADDI", issue=4, stalls=1),
    ]
    rows[1]["control"]["kind"] = "conditional_direct"
    assert timing(1)["status"] == "unresolved"
