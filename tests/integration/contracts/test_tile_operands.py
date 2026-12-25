"""A matrix product of FP32 on device tiles: the compiled conversions give the bits of PyTorch, for every operand format."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest

from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("name, mapping, error", [
    ("mx_gemmini", "projection", 0.08), ("mx_gemmini", "matmul_fp8", 0.08),
    ("mx_gemmini", "matmul_fp8_unscaled", 0.08), ("mx_gemmini", "matmul_fp4", 0.25),
    ("mx_gemmini", "matmul_fp6_lut", 0.25), ("atlas", "mxu0_matmul", 0.05), ("atlas", "mxu1_matmul", 0.05)])
def test_a_product_on_tiles_is_compiled_as_pytorch_computes_it(tmp_path, name, mapping, error):
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.ir.block_scaled")
    if not shutil.which("mlir-opt") or not shutil.which("cc"):
        pytest.skip("needs MLIR and a C compiler")
    from m2m.api import convert

    from merlin.compiler.frontend.ir import parse_stage
    from merlin.compiler.ir.certificates import ir_text
    from merlin.compiler.placement.outlined import materialize_tiles
    from merlin.compiler.quantization.operands import TiledProduct, register_reference
    from merlin.runtime.host_phase import HostProfile, compile_host

    design = load_design(ROOT / "examples/designs" / name / "spec")
    register_reference(design, mapping)
    model = TiledProduct(design, mapping)
    random = torch.Generator().manual_seed(0)
    # No size is a multiple of the tile, and one row and one column hold only zeros.
    a, b = torch.randn(20, 40, generator=random) * 3, torch.randn(40, 24, generator=random) / 7
    a[3], b[:, 5] = 0, 0
    expected = model(a, b)
    assert (expected - a @ b).norm() < error * (a @ b).norm()

    program = convert(torch.export.export(model, (a, b)), (a, b))
    assert not program.opaque_calls
    module = parse_stage(program.mlir_text)
    tiles = program.mlir_text.count('"m2m_contract.tile"')
    materialize_tiles(module, [design], model.recipe, host=range(tiles))
    source, compiled, library = tmp_path / "source.mlir", tmp_path / "compiled", tmp_path / "program.so"
    source.write_text(ir_text(module))
    compiled.mkdir()
    inputs = [argument.value.detach().contiguous() for argument in program.arguments]
    triple = subprocess.check_output(["cc", "-dumpmachine"], text=True).strip()
    host = HostProfile(target_triple=triple, object_flags=("-relocation-model=pic",))
    built = compile_host(source, compiled, len(inputs) + 1, 120, profile=host)
    subprocess.run(["cc", "-shared", "-fPIC", built, ROOT / "src/merlin/runtime/memref_copy.c", "-lm", "-o", library],
                   check=True, capture_output=True)
    result = torch.empty_like(expected)
    ctypes.CDLL(str(library)).forward(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in (*inputs, result)))
    assert torch.equal(result, expected)
