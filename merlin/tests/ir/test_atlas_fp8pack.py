"""Atlas BF16/E8M0 FP8Pack bytes agree across Python and generated C."""

import ctypes
import subprocess

import numpy as np
import pytest

from merlin.compile.c_conversions import render_f32_operand_c
from merlin.semantic_compiler.model import TensorType
from merlin.semantic_compiler.precision_intake import SourceValueRef
from merlin.semantic_compiler.precision_transform import BoundaryConversion
from merlin.semantic_compiler.precision_values import FloatBoundarySpec
from merlin.semantic_compiler.rtl_fp8pack import rtl_fp8pack_codes

SOURCE = np.array(
    [0.0, -0.0, 0.001, -0.001, 0.01, -0.01, 0.02, -0.02, 0.1, -0.1, 1.0, -1.0],
    dtype=np.float32,
).reshape(3, 4)
# Generated once with pinned npu_model RtlNumerics.to_fp8(x.to(torch.bfloat16), code).
RTL_CODES = {
    116: [0, 0, 64, 192, 90, 218, 98, 226, 117, 245, 126, 254],
    121: [0, 0, 24, 152, 50, 178, 58, 186, 77, 205, 104, 232],
    127: [0, 0, 0, 0, 0, 0, 10, 138, 29, 157, 56, 184],
}


def spec(code, *, finite_normal=False):
    return FloatBoundarySpec(
        f"atlas-rtl-fp8pack-bf16-e8m0-{code}-v1",
        "fp8_e4m3",
        "encode",
        max_normal_exponent_code=15,
        flush_below_normal=True,
        admitted_code_ranges=((0, 0), (8, 119), (136, 247)) if finite_normal else ((0, 0), (8, 126), (136, 254)),
        pre_encode_scale_exponent=127 - code,
        rtl_fp8pack_scale_code=code,
    )


@pytest.mark.parametrize("code", [116, 121, 127])
def test_python_pack_matches_pinned_rtl_codes(code):
    expected = np.array(RTL_CODES[code], dtype=np.uint8).reshape(SOURCE.shape)
    assert np.array_equal(rtl_fp8pack_codes(SOURCE, code), expected)
    assert np.array_equal(spec(code).encode(SOURCE), expected)


def test_selected_finite_normal_domain_rejects_exponent_15():
    with pytest.raises(ValueError, match="outside the selected target input domain"):
        spec(116, finite_normal=True).encode(SOURCE)
    with pytest.raises(ValueError, match="finite F32"):
        rtl_fp8pack_codes(np.array([np.inf], dtype=np.float32), 121)


def test_generated_c_matches_rtl_codes_and_rejects_disallowed_values(tmp_path):
    selected = spec(121, finite_normal=True)
    conversion = BoundaryConversion(
        "rhs",
        SourceValueRef("argument", 0),
        TensorType((3, 4), "f32", "raw-bit-pattern"),
        TensorType((3, 4), "fp8_e4m3", "raw-bit-pattern"),
        (0, 1),
        selected.policy,
        selected,
    )
    source = tmp_path / "pack.c"
    library = tmp_path / "pack.so"
    source.write_text(
        render_f32_operand_c(conversion, "atlas_pack")
        + "\nint wrapped(const float *a,unsigned char *b){return atlas_pack(a,b);}\n"
    )
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", str(library), str(source)], check=True)
    call = ctypes.CDLL(str(library)).wrapped
    call.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    call.restype = ctypes.c_int
    output = np.zeros(SOURCE.shape, dtype=np.uint8)
    assert call(SOURCE.ctypes.data, output.ctypes.data) == 0
    assert output.ravel().tolist() == RTL_CODES[121]
    changed = SOURCE.copy()
    changed[0, 0] = 100.0
    output[:] = 0xAA
    assert call(changed.ctypes.data, output.ctypes.data) == 2
    assert np.all(output == 0xAA)
