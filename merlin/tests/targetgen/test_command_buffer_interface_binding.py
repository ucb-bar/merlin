"""The emitted command buffer must preserve the input interface's logical tensor ABI."""

from __future__ import annotations

import pytest

from merlin.targetgen.capsule_common import validate_interface_tensor_dtypes, validate_result_types
from merlin.targetgen.contract.schemas import ContractViolation


def _interface(*, src: str = "f8E4M3FN", dst: str = "f32") -> str:
    return f'''module attributes {{merlin_iface.version = "0.1", merlin_iface.target = "t", merlin_iface.abi_version = "0.1"}} {{
  %X = merlin_iface.tensor {{name = "X", role = "input"}} : tensor<4x8x{src}>
  %Y0 = merlin_iface.movement %X {{name = "Y0", semantic = "mvin_mvout", output_dtype = "{dst}"}} : (tensor<4x8x{src}>) -> tensor<4x8x{dst}>
}}'''


def _buffer(*, src: str = "fp8_e4m3", dst: str = "float32") -> dict:
    return {
        "tensors": {
            "X": {"shape": [4, 8], "dtype": src, "role": "input"},
            "Y0": {"shape": [4, 8], "dtype": dst, "role": "output"},
        }
    }


def test_interface_dtype_binding_accepts_registry_and_machine_aliases():
    validate_interface_tensor_dtypes(_buffer(), _interface())
    validate_interface_tensor_dtypes(_buffer(src="int8", dst="int32"), _interface(src="i8", dst="i32"))


def test_interface_dtype_binding_rejects_narrowed_output_despite_physical_hint():
    cb = _buffer(dst="bf16")
    cb["tensors"]["Y0"]["physical"] = {"logical_dtype": "f32"}

    with pytest.raises(ContractViolation, match="Y0.*f32.*bf16"):
        validate_interface_tensor_dtypes(cb, _interface())


def test_interface_dtype_binding_rejects_retyped_input():
    with pytest.raises(ContractViolation, match="X.*f8E4M3FN.*bf16"):
        validate_interface_tensor_dtypes(_buffer(src="bf16"), _interface())


def test_interface_dtype_binding_leaves_non_interface_frontends_alone():
    validate_interface_tensor_dtypes(
        _buffer(dst="bf16"),
        "module { func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> }",
    )


_FUNCTION = """module {
  func.func @forward(%a: tensor<4x8xi8>) -> (tensor<4x8xi8>, tensor<2xi32>) {
    %b = arith.constant dense<0> : tensor<2xi32>
    func.return %a, %b : tensor<4x8xi8>, tensor<2xi32>
  }
}"""


def _function_buffer(first: list[int], second: dict | None = None) -> dict:
    second = second or {"shape": [2], "dtype": "i32"}
    return {
        "tensors": {
            "a": {"shape": [4, 8], "dtype": "i8", "role": "input"},
            "p": {"shape": first, "dtype": "i8", "role": "output"},
            "q": {**second, "role": "output"},
        },
        "kernel_abi": {"kind": "whole_program", "args": [], "outputs": ["p", "q"]},
    }


def test_results_keep_the_shape_and_type_the_source_function_returns():
    validate_result_types(_function_buffer([4, 8]), _FUNCTION)
    for shape in ([32], [8, 4], [4, 8, 1]):
        with pytest.raises(ContractViolation, match="'p'.*4, 8"):
            validate_result_types(_function_buffer(shape), _FUNCTION)
    with pytest.raises(ContractViolation, match="'q'.*i32.*i64"):
        validate_result_types(_function_buffer([4, 8], {"shape": [2], "dtype": "i64"}), _FUNCTION)


def test_results_keep_the_shape_the_interface_names():
    cb = _buffer()
    validate_result_types(cb, _interface())
    cb["tensors"]["Y0"]["shape"] = [32]
    with pytest.raises(ContractViolation, match="'Y0'.*4, 8"):
        validate_result_types(cb, _interface())


def test_a_result_the_source_does_not_return_is_refused():
    extra = {"shape": [100, 100], "dtype": "i8", "role": "output"}
    named = _buffer()
    named["tensors"]["extra"] = extra
    plain = _function_buffer([4, 8])
    plain["tensors"]["extra"] = extra
    plain["kernel_abi"]["outputs"].append("extra")
    for cb, source in ((named, _interface()), (plain, _FUNCTION)):
        with pytest.raises(ContractViolation, match="does not return 'extra'"):
            validate_result_types(cb, source)


def test_a_program_whose_result_types_cannot_be_read_is_left_to_its_own_checks():
    validate_result_types(_function_buffer([32]), "not a module")
