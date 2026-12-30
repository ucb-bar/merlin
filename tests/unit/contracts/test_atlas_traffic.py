"""Physical operands and addresses at atlas-npu 0079c054."""

import pytest

from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import operations
from merlin.contracts.isa import encode
from merlin.contracts.isa.command_binding import binding_document
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.effect_memory import constants
from merlin.contracts.isa.stream import stream_rules


def test_matrix_slots_and_pair_alignment():
    design = load_design(repo_root() / "examples/designs/atlas/spec")
    modes, rules = design.isa["instructions"], stream_rules(design.isa)
    assert design.isa["state"]["mreg"]["wraps"]
    for unit in (0, 1):
        # Instructions.scala selects bit 25. ScalarCore.scala:189 reads vd(0) and vs2(0).
        product = f"VMATMUL_MXU{unit}"
        fields = dict(activation=63, accumulator=1, weight_slot=1)
        assert encode(modes, product, fields) == 5 << 26 | unit << 25 | 1 << 19 | 63 << 13 | 1 << 7 | 0x77
        for slot in ("weight_slot", "accumulator"):
            with pytest.raises(ValueError, match=slot):
                encode(modes, product, {**fields, slot: 2})
        for op, field in (("VMATPOP_BF16", "destination"), ("VMATPUSH_ABF16", "source")):
            name = f"{op}_MXU{unit}"
            assert not rules[name]["align"]
            encode(modes, name, {field: 63, "accumulator": 1})
    relu = operations(design)["vrelu"]["attributes"]
    for field in ("source", "destination"):
        assert relu["word_" + field][2] == 2
        with pytest.raises(ValueError, match=field):
            encode(modes, "VRELU", {"source": 2, "destination": 4, field: 3})


def test_scale_registers_are_written_by_commands_only():
    spec = repo_root() / "examples/designs/atlas/spec"
    traffic = binding_document(spec)
    assert "scale_registers" not in traffic["register_storage"]["scalar_writable"]
    design = load_design(spec)
    writers = {op["id"] for op in design.isa["instructions"] for arg in op.get("register_operands", ())
               if arg["register_file"] == "e8m0_scale_register" and arg["access"] == "write"}
    assert writers == {"SELI", "SELD"}
    for name in writers:
        effect = traffic["command_effects"][name]["register_files"]["e8m0_scale_register"]
        assert effect == {"memory": "scale_registers", "rows": "1"}


@pytest.mark.parametrize("op, access", [("VLOAD", "reads"), ("VSTORE", "writes")])
def test_vector_address_uses_signed_word_displacement_and_register_alignment(op, access):
    spec = repo_root() / "examples/designs/atlas/spec"
    values = constants(load_design(spec))
    effect = binding_document(spec)["command_effects"][op]
    fields = set(values) | {"rs1", "immediate"}
    row = Expr(effect[access][0]["row"], fields)
    legal = Expr(effect["requires"], fields)
    # rs1 is in words, the encoded displacement counts groups of 32 words.
    for base, offset, first, accepted in (
        (0, 8, 32, True),
        (512, -8, 32, True),
        (8, 0, 1, False),
        (0, 1, 4, False),
        (393216, -8, 49120, True),
        (393216, 0, 49152, False),
    ):
        operands = {**values, "rs1": base, "immediate": offset & 0xfff}
        assert row(operands) == first
        assert legal(operands) == accepted


def test_broadcasts_and_zero_fills_establish_full_register_producers():
    # Penguin 6184baa9, isa_definition.rs:154–170, 185–202 and 394–397.
    spec = repo_root() / "examples/designs/atlas/spec"
    design = load_design(spec)
    effects = binding_document(spec)["command_effects"]
    instructions = {op["id"]: op for op in design.isa["instructions"]}
    reductions = [f"VRED{op}{axis}_BF16" for op in ("MIN", "MAX", "SUM") for axis in ("", "_ROW")]
    for op in [*reductions, "VLI_ALL", "VLI_ROW", "VLI_COL", "VLI_ONE"]:
        storage = effects[op]["register_files"]["mreg"]
        assert storage["memory"] == "mreg"
        writer, = [r for r in instructions[op]["register_operands"] if r["access"] == "write"]
        assert writer["register_file"] == "mreg"
        assert writer["span"] == (1 if op in ("VLI_COL", "VLI_ONE") else 2)
