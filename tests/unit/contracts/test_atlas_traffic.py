"""Vector transfers must start on a register boundary (LSU.scala, lines 204–215 at 0079c054)."""

import pytest

from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import binding_document
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.effect_memory import constants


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
