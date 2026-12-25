"""Parsing a text again gives a module that no earlier reader has changed."""

from merlin.compiler.frontend import ir


def test_a_change_to_a_parsed_module_stays_out_of_the_next_one():
    text = "builtin.module {\n  func.func @main() {\n    func.return\n  }\n}"
    module = ir.parse(text)
    module.body.block.first_op.detach()
    assert ir.entry_function(ir.parse(text)).sym_name.data == "main" and not list(module.body.block.ops)
