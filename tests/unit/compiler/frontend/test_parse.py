"""Reading MLIR text: every reader gets its own module, and text that cannot be read is a ValueError."""

import pytest

from merlin.compiler.frontend import ir


def test_a_change_to_a_parsed_module_stays_out_of_the_next_one():
    text = "builtin.module {\n  func.func @main() {\n    func.return\n  }\n}"
    module = ir.parse(text)
    module.body.block.first_op.detach()
    assert ir.entry_function(ir.parse(text)).sym_name.data == "main" and not list(module.body.block.ops)


def test_a_stage_with_a_constant_too_large_for_memory_is_unreadable():
    size = 10**31
    with pytest.raises(ValueError, match="more elements than memory can hold"):
        ir.parse_stage(f"llvm.mlir.global internal @t(dense<0> : tensor<{size}xi8>) : !llvm.array<{size} x i8>")
