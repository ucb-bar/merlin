"""Exercise the source and physical tile conversions without a simulator."""

from importlib import import_module
import json
from pathlib import Path
from struct import iter_unpack
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import _repo


def compiler(level):
    return import_module(f"{_repo.install(ROOT)}.conversion.{level}")


def test_source_relu_to_image(monkeypatch, tmp_path):
    source = """
    module {
      func.func @forward(%x: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
        %init = "tensor.empty"() : () -> tensor<32x32xbf16>
        %y = "linalg.generic"(%x, %init) <{
          indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                           affine_map<(d0, d1) -> (d0, d1)>],
          iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>],
          operandSegmentSizes = array<i32: 1, 1>
        }> ({
          ^bb0(%lane: bf16, %unused: bf16):
            %zero = "arith.constant"() <{value = 0.0 : bf16}> : () -> bf16
            %negative = "arith.cmpf"(%lane, %zero) <{predicate = 4 : i64}> : (bf16, bf16) -> i1
            %result = "arith.select"(%negative, %zero, %lane) : (i1, bf16, bf16) -> bf16
            "linalg.yield"(%result) : (bf16) -> ()
        }) : (tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>
        func.return %y : tensor<32x32xbf16>
      }
    }
    """
    base = {"shape": [32, 32], "dtype": "uint16", "transpose": False}
    inputs = [dict(base, address=0x90002000)]
    outputs = [dict(base, address=0x90012000)]
    abi_file = tmp_path / "abi.json"
    abi_file.write_text(json.dumps({"abi": "atlas.capsules.tiled",
                                   "inputs": inputs, "outputs": outputs}))
    dispatch_file = tmp_path / "dispatch.json"
    dispatch_file.write_text(json.dumps({"conditional_vectors": [{"instruction": "VRELU"}]}))
    monkeypatch.setenv("ATLAS_TENSOR_ABI", str(abi_file))
    monkeypatch.setenv("MERLIN_DISPATCH_CANDIDATES", str(dispatch_file))

    tiles = compiler("input_to_tile").convert(source)
    assert '"atlas_tile.relu"' in tiles
    assert "preserve_negative_zero = 1" in tiles
    assert str(inputs[0]["address"]) in tiles
    assert str(outputs[0]["address"]) in tiles

    backend = compiler("tile_to_isa")
    isa = backend.convert(tiles)
    assert isa.count('"atlas_isa.vrelu"') == 1
    assert isa.count('"atlas_isa.vload"') == isa.count('"atlas_isa.vstore"') == 2
    image = (tmp_path / backend.emit(isa, tmp_path)).read_bytes()
    assert tuple(iter_unpack("<I", image))[-1] == (0x00100073,)


def test_shared_mxu_panel_emitter():
    source = """
    builtin.module {
      %a0 = "atlas_tile.load"() {address = 2415919104 : i64} : () -> tensor<32x32xf8E4M3FN>
      %b0 = "atlas_tile.load"() {address = 2415984640 : i64} : () -> tensor<32x32xf8E4M3FN>
      %a1 = "atlas_tile.load"() {address = 2415920128 : i64} : () -> tensor<32x32xf8E4M3FN>
      %b1 = "atlas_tile.load"() {address = 2415985664 : i64} : () -> tensor<32x32xf8E4M3FN>
      %result = "atlas_tile.ordered_mxu0"(%a0, %b0, %a1, %b1)
          : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>,
             tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
      "atlas_tile.store"(%result) {address = 2416967680 : i64} : (tensor<32x32xbf16>) -> ()
    }
    """
    isa = compiler("tile_to_isa").convert(source)
    first = isa.index('"atlas_isa.vmatmul_mxu0"')
    accumulate = isa.index('"atlas_isa.vmatmul_acc_mxu0"')
    readout = isa.index('"atlas_isa.vmatpop_bf16_mxu0"')
    assert first < accumulate < readout
    assert isa.count('"atlas_isa.dma_wait_any"') == 5
