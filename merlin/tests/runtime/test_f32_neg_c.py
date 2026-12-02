"""The Atlas host route for source f32 negate flips only the sign bit."""

import ctypes
import shutil
import subprocess
from dataclasses import replace

import pytest

from merlin.compile.c_float_arithmetic import emit_float_arithmetic_c
from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps


def _request():
    type_ = TensorType((4,), "f32", "raw-bit-pattern")
    source = SemanticNode("source", "input", (), type_, effect="input")
    result = SemanticNode(
        "result",
        "f32_neg",
        (source.id,),
        type_,
        attrs=(("numeric_semantics", "f32-sign-bit-flip-v1"),),
        index_maps=pointwise_identity_maps(1, 1),
    )
    return KernelRequest((source, result), (result.id,), ("external",), ((source.id, "external"),), "synthetic")


def test_generated_f32_neg_preserves_nan_payload_and_signed_zero(tmp_path):
    source = _request()
    record, files = emit_float_arithmetic_c(source, "negate")
    assert record["numeric_semantics"] == "f32-sign-bit-flip-v1"
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    library = tmp_path / "negate.so"
    subprocess.run(
        [
            shutil.which("cc"),
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(tmp_path / "negate.c"),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
    )
    function = ctypes.CDLL(str(library)).negate
    function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    function.restype = ctypes.c_int
    words = (0, 0x80000000, 0x7FC12345, 0x3F800000)
    original = ctypes.create_string_buffer(b"".join(word.to_bytes(4, "little") for word in words))
    output = ctypes.create_string_buffer(16)
    inputs = (ctypes.c_void_p * 1)(ctypes.addressof(original))
    outputs = (ctypes.c_void_p * 1)(ctypes.addressof(output))
    assert function(None, inputs, outputs) == 0
    assert tuple(int.from_bytes(output.raw[i : i + 4], "little") for i in range(0, 16, 4)) == tuple(
        word ^ 0x80000000 for word in words
    )
    assert function(None, inputs, (ctypes.c_void_p * 1)(ctypes.addressof(original))) == -1


def test_f32_neg_requires_exact_bit_flip_contract():
    source = _request()
    result = replace(source.nodes[-1], attrs=(("numeric_semantics", "f32-arithmetic-negate"),))
    with pytest.raises(ValueError, match="numerical policy"):
        emit_float_arithmetic_c(replace(source, nodes=(source.nodes[0], result)), "negate")
