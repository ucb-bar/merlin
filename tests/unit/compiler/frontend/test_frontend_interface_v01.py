"""Parsing previous-pipeline merlin_iface v0.1 modules for shape comparison."""

import pytest

from merlin.compiler.frontend import interface_v01

CONV = """module attributes {merlin_iface.version = "0.1", merlin_iface.target = "gemmini", merlin_iface.abi_version = "0.1"} {
  %IFM = merlin_iface.tensor {name = "IFM", role = "input"} : tensor<1x224x224x3xi8>
  %W = merlin_iface.tensor {name = "W", role = "weight"} : tensor<147x64xi8>
  %W_res = merlin_iface.resident_pack %W {layout = "packed_conv_rhs"} : (tensor<147x64xi8>) -> !merlin_iface.resident
  %Y0 = merlin_iface.conv2d %IFM, %W_res {kernel = [7, 7, 3, 64], stride = [2, 2], padding = [3, 3, 3, 3], epilogue = ["bias_add"], output_dtype = "i32", layout = "nhwc"} : (tensor<1x224x224x3xi8>, !merlin_iface.resident) -> tensor<12544x64xi32>
  merlin_iface.evict %W_res : (!merlin_iface.resident) -> ()
}
"""

MATMUL = """module attributes {merlin_iface.version = "0.1"} {
  %W = merlin_iface.tensor {name = "W", role = "weight"} : tensor<5728x2048xi8>
  %A0 = merlin_iface.tensor {name = "A0", role = "input"} : tensor<1x5728xi8>
  %W_res = merlin_iface.resident_pack %W {layout = "packed_rhs"} : (tensor<5728x2048xi8>) -> !merlin_iface.resident
  %acc0 = merlin_iface.matmul %A0, %W_res : (tensor<1x5728xi8>, !merlin_iface.resident) -> !merlin_iface.acc<i32>
  %Y0 = merlin_iface.commit %acc0 {name = "Y0", epilogue = [], output_dtype = "i32"} : (!merlin_iface.acc<i32>) -> tensor<1x2048xi32>
  merlin_iface.evict %W_res : (!merlin_iface.resident) -> ()
}
"""


def test_statements_are_parsed_with_attributes_and_types():
    statements = interface_v01.parse(CONV)
    assert [s.op for s in statements] == ["merlin_iface.tensor", "merlin_iface.tensor", "merlin_iface.resident_pack",
                                          "merlin_iface.conv2d", "merlin_iface.evict"]
    conv = statements[3]
    assert conv.results == ["%Y0"] and conv.operands == ["%IFM", "%W_res"]
    assert conv.attributes["kernel"] == [7, 7, 3, 64] and conv.attributes["epilogue"] == ["bias_add"]
    assert conv.operand_types == ["tensor<1x224x224x3xi8>", "!merlin_iface.resident"]
    assert conv.result_types == ["tensor<12544x64xi32>"]
    assert statements[4].result_types == []


def test_contraction_shapes(tmp_path):
    (tmp_path / "merlin_dev_gemmini_0.mlir").write_text(CONV)
    (tmp_path / "merlin_dev_gemmini_1.mlir").write_text(MATMUL)
    (tmp_path / "merlin_dev_gemmini_1.target.mlir").write_text("not an interface module")
    assert dict(interface_v01.contraction_shapes(tmp_path)) == {"12544x64x147": 1, "1x2048x5728": 1}


def test_other_text_is_refused():
    with pytest.raises(interface_v01.InterfaceParseError):
        interface_v01.parse('module attributes {merlin_iface.version = "0.2"} {\n}')
    with pytest.raises(interface_v01.InterfaceParseError):
        interface_v01.parse(MATMUL.replace("%acc0 =", "%acc0 = ="))
