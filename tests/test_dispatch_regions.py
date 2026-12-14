"""Pin the lifetime and capacity conditions used by the regional lowering."""
import sys
from pathlib import Path

import pytest
from xdsl.dialects.builtin import IntegerAttr, ModuleOp, StringAttr, i64

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compile_dispatches
from atlas_mlir.conversion.tile_to_isa import region
from atlas_mlir.conversion.tile_to_isa.projection import compile_projection
from atlas_mlir.dialect.tile import tile


def load(address, element):
    return tile.Load.create(result_types=[element], attributes={"address": IntegerAttr(address, i64)})


def store(value, address):
    return tile.Store.create(operands=[value.results[0]], attributes={"address": IntegerAttr(address, i64)})


def product(a, b):
    return tile.OrderedProduct.create(operands=[a.value, b.value], result_types=[tile.BF16])


@pytest.mark.parametrize("same_weight", [True, False])
def test_weight_slot_reuse_requires_same_value(same_weight):
    a, b, c = [load(address, tile.FP8) for address in (0, 1024, 2048)]
    x = product(a, b)
    y = product(c, b if same_weight else a)
    module = ModuleOp([a, b, c, x, y, store(x, 8192), store(y, 10240)])
    result = region.lower(module)
    assert result.count('"atlas_isa.vmatpush_w_mxu0"') == (1 if same_weight else 2)
    assert result.count('"atlas_isa.vmatmul_mxu0"') == 2


@pytest.mark.parametrize("second_use", [True, False])
def test_forwarding_requires_one_use(second_use):
    a, b = load(0, tile.FP8), load(1024, tile.FP8)
    x = product(a, b)
    bias = load(2048, tile.BF16)
    y = tile.VectorBinary.create(operands=[x.value, bias.value], result_types=[tile.BF16],
                                 attributes={"opcode": StringAttr("vadd_bf16")})
    ops = [a, b, x, bias, y, store(y, 8192)]
    if second_use:
        ops.append(store(x, 10240))
    module = ModuleOp(ops)
    fused = region.lower(module)
    materialized = region.lower(module, forward=False)
    assert materialized.count('"atlas_isa.vstore"') - fused.count('"atlas_isa.vstore"') == (0 if second_use else 2)


def test_refuse_unsupported_packing():
    reg = {"mapping": "mxu0_matmul", "parameters": {"pack": "rhs"}}
    with pytest.raises(ValueError, match="unsupported regional lowering parameter"):
        compile_dispatches.selected_roots({"regions": [{"unit": "atlas", "region": reg}]}, {})


@pytest.mark.parametrize("groups,cols,panels,src,dst,reason", [
    (0, 1, 1, 0, 8192, "positive"),
    (1, 1, 1, 0, 1024, "disjoint"),
    (1, 1, 1, 1, 8192, "aligned"),
    (1, 1, 1600, 0, 1 << 24, "VMEM"),
])
def test_projection_rejects_invalid_frames(groups, cols, panels, src, dst, reason):
    with pytest.raises(ValueError, match=reason):
        compile_projection(groups, cols, panels, src, dst)


def test_signed_zero_relu_uses_existing_fixup():
    a, b = load(0, tile.FP8), load(1024, tile.FP8)
    x = product(a, b)
    y = tile.Relu.create(operands=[x.value], result_types=[tile.BF16],
                         attributes={"preserve_negative_zero": IntegerAttr(1, i64)})
    module = ModuleOp([a, b, x, y, store(y, 8192)])
    assert region.lower(module) == region.lower(module, forward=False)
