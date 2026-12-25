"""What runs before the counted model, and what stays in it."""

import re

import numpy as np

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.bundle import Argument, Bundle, Program, Result, TensorRef
from merlin.runtime.abi import signature
from merlin.runtime.native_session import CompiledPreparation, read_preparations, write_harness
from merlin.runtime.pre_model import split

# Two products. The first takes a weight and the program input, the second a weight and the result of the first.
PROGRAM = """
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>,
      arg_attrs = [{prov.arg_kind = "parameter"}, {prov.arg_kind = "buffer"}, {prov.arg_kind = "input"}]}> ({
  ^bb0(%w: tensor<4xf32>, %v: tensor<4xf32>, %x: tensor<4xf32>):
    %a = "arith.negf"(%w) {prov.fqn = "first"} : (tensor<4xf32>) -> tensor<4xf32>
    %b = "arith.negf"(%INPUT) {prov.fqn = "first"} : (tensor<4xf32>) -> tensor<4xf32>
    %r = "func.call"(%a, %b) <{callee = @tile_0}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %c = "arith.negf"(%v) {prov.fqn = "second"} : (tensor<4xf32>) -> tensor<4xf32>
    %d = "arith.negf"(%r) {prov.fqn = "second"} : (tensor<4xf32>) -> tensor<4xf32>
    %s = "func.call"(%c, %d) <{callee = @tile_1}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%s) : (tensor<4xf32>) -> ()
  }) : () -> ()
  TILES
}) : () -> ()
"""
TILE = """"func.func"() <{sym_name = "tile_N", sym_visibility = "private",
      function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>}> ({
  ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):
    "func.return"(%a) : (tensor<4xf32>) -> ()
  }) {merlin.placement = {}} : () -> ()
"""


def _program(before="", value="x"):
    text = PROGRAM.replace("%INPUT", f"%{value}").replace("TILES", TILE.replace("_N", "_0") + TILE.replace("_N", "_1"))
    return ir.parse(text.replace("    %a =", before + "    %a =", 1))


def _conversions(module):
    return sum(op.name == "arith.negf" for op in ir.entry_function(module).body.block.ops)


def test_weights_and_inputs_are_converted_before_the_model():
    module = _program()
    weights, inputs = split(module)
    assert (weights.kind, weights.arguments, len(weights.results)) == ("weights", (0, 1), 2)
    assert (inputs.kind, inputs.arguments, len(inputs.results)) == ("inputs", (2,), 1)
    # Only the result of the first product is converted in the model. The prepared operands follow its arguments.
    assert _conversions(module) == 1
    kinds = [row.data["prov.arg_kind"].data for row in ir.entry_function(module).arg_attrs]
    assert kinds == ["parameter", "buffer", "input", *["prepared weights"] * 2, "prepared inputs"]


def test_an_input_that_another_invocation_supplies_stays_in_the_model():
    module = _program()
    assert [one.kind for one in split(module, varying={2})] == ["weights"]
    assert _conversions(module) == 2


def test_a_computation_of_the_model_on_an_input_stays_counted():
    module = _program('    %y = "math.absf"(%x) {prov.fqn = "activation"} : (tensor<4xf32>) -> tensor<4xf32>\n', "y")
    assert [one.kind for one in split(module)] == ["weights"]
    assert _conversions(module) == 2


def test_the_session_prepares_operands_outside_of_the_counted_window(tmp_path):
    np.savez(tmp_path / "inputs.npz", x=np.ones(4, np.float32))
    argument = Argument(0, "x", "input", TensorRef("f32", (4,), "inputs.npz", "x"))
    program = Program("forward", tmp_path, "forward", (argument,), (Result(0, TensorRef("f32", (4,), "o.npz", "r")),),
                      {"files": {"inputs.npz": {}}})

    def params(inputs, output):
        types = ", ".join(f"%{n}: tensor<4x{t}>" for n, t in enumerate(inputs))
        return signature(f"func.func @forward({types}) -> tensor<4x{output}> {{\n"
                         f'  %r = "test.op"() : () -> tensor<4x{output}>\n  func.return %r : tensor<4x{output}>\n}}')

    preparation = CompiledPreparation("inputs", tmp_path / "prepare.o", (0,), params(["f32"], "i8"))
    harness = write_harness(tmp_path, Bundle(tmp_path, {}, (program,)), {}, {}, [(params(["f32", "i8"], "f32"), {})],
                            preparations=[[preparation]])
    text = harness.source.read_text()
    assert "merlin_prepare_0_inputs(in_0_0, ready_0_0);" in text
    assert "merlin_phase_0(in_0_0, ready_0_0, out_0_0);" in text
    main = text[text.index("int main(void)"):]
    assert re.search(r"= prepare_inputs\(\);\s+unsigned long start = cycle\(\);\s+forward\(\);", main)
    log = tmp_path / "run.log"
    log.write_text("merlin-prepare inputs 42\nmerlin-oot-run cycles=7 mismatches=0\n")
    assert read_preparations(log) == {"inputs": 42}
