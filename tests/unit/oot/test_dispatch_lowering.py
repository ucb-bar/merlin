import random
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError, verify as verify_interface
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading import families
from merlin.oot.grading.run import inputs_for, signature
from merlin.oot.repository.dispatch_checks import requirements, verify
from merlin.oot.repository.forms import program
from merlin.verification import reference


def test_convolution_outline_removes_host_window_materialization():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    _, source = families.draw("conv", random.Random(5), 16)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    plan = {"schema": "merlin.plan",
            "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    lowered = lower_prepared(prepared, [design], plan)
    module = ir.parse(lowered.text)
    compute, = [op for op in module.walk() if ir.op_name(op) == "merlin_iface.conv2d"]
    assert "tensor.concat" not in lowered.text and "tensor.insert_slice" not in lowered.text
    assert all(len(value.type.get_shape()) == 4 for value in compute.operands)
    inputs = inputs_for(signature(source), 17, 0)
    for actual, expected in zip(reference.evaluate(module, inputs),
                                reference.evaluate(prepared.module, inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)
    del compute.attributes["stride"]
    with pytest.raises(InterfaceError, match="stride"):
        verify_interface(module)


def test_checked_dispatch_abi_refuses_packed_input_dead_output_and_missing_command():
    needed = requirements(program("dispatch_scale", 3, 5, 7, unit="gemmini"))
    host = """module {
      func.func private @run(memref<3x5xi8>, memref<5x7xi8>, memref<3x7xi8>)
      func.func @forward(%lhs: tensor<3x5xi8>, %rhs: tensor<5x7xi8>) -> tensor<3x7xi8> {
        %a = bufferization.to_buffer %lhs read_only : tensor<3x5xi8> to memref<3x5xi8>
        %b = bufferization.to_buffer %rhs read_only : tensor<5x7xi8> to memref<5x7xi8>
        %c = memref.alloc() : memref<3x7xi8>
        %unused = memref.alloc() : memref<3x7xi8>
        %wrong_input = memref.alloc() : memref<3x5xi8>
        func.call @run(%a, %b, %c) : (memref<3x5xi8>, memref<5x7xi8>, memref<3x7xi8>) -> ()
        %out = bufferization.to_tensor %c restrict writable : memref<3x7xi8> to tensor<3x7xi8>
        return %out : tensor<3x7xi8>
      }
    }"""
    device = """module {
      llvm.func @run(%a: !llvm.ptr, %b: !llvm.ptr, %c: !llvm.ptr) {
        llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 3, x0, x0, x0", "~{memory}" : () -> ()
        llvm.return
      }
    }"""
    receipt = {"dispatch_lowerings": {"0": "run"}}
    assert verify(needed, host, receipt, device)[0]["scaled"]
    with pytest.raises(ValueError, match="dispatch_lowerings"):
        verify(needed, host, {}, device)
    with pytest.raises(ValueError, match="does not use interface argument"):
        verify(needed, host.replace("@run(%a, %b", "@run(%wrong_input, %b"), receipt, device)
    with pytest.raises(ValueError, match="live device output"):
        verify(needed, host.replace("to_tensor %c", "to_tensor %unused"), receipt, device)
    with pytest.raises(ValueError, match="no device command"):
        verify(needed, host, receipt, device.replace(".insn r 0x7b, 3, 3, x0, x0, x0", "nop"))
