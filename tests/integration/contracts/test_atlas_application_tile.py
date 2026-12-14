"""Application-backed floating tiles bind source axes and verify their own goldens."""

import os
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design


ROOT = Path(__file__).resolve().parents[3]


def test_live_convolution_panels_retain_source_order_and_lower(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("torchao.float8.float8_utils")
    pytest.importorskip("atlas_mlir_native.tile_reference")
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    from merlin.testgen.workload.contraction_case import build
    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Convolution(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(64, 32, 1, bias=False)

        def forward(self, activation):
            return self.conv(activation)

    model = Convolution().eval()
    activations = torch.arange(64 * 8 * 8, dtype=torch.float32).reshape(1, 64, 8, 8) / 1024
    with torch.no_grad():
        model.conv.weight.copy_(torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64, 1, 1) / 512)
        goldens = [model(activations).numpy()]
    saved = tmp_path / "saved"
    saved.mkdir()
    torch.export.save(torch.export.export(model, (activations,)), saved / "program.pt2")
    design = load_design(ROOT / "examples/designs/atlas/spec")
    parent = tmp_path / "application"
    package_cases(design, parent, [("forward", saved, (activations,), goldens)])
    out = tmp_path / "panels"
    record = build(design, parent / "bundle", out, program="forward", mapping="mxu0_matmul", fqn="conv")
    assert record["source"]["source_matmul_mkn"] == [64, 64, 32]
    assert [panel["m"] for panel in record["panels"]] == [[0, 32], [32, 64]]
    assert record["verification"]["programs"][0]["interface"]["dispatches"] == {"atlas": 2}
    for index in range(2):
        with np.load(out / "pytorch-fp8" / f"row-tile-{index}/tensors.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["lhs"], activations.reshape(64, 64).T[index * 32:(index + 1) * 32, :32])
            np.testing.assert_array_equal(arrays["rhs"], model.conv.weight.detach().reshape(32, 64)[:, :32])
    with raises(ValueError, contains="exactly one source matmul"):
        build(design, parent / "bundle", tmp_path / "wrong-source", program="forward", mapping="mxu0_matmul", fqn="missing")
    assert not (tmp_path / "wrong-source").exists()


def test_mx_panel_bundle_binds_fp8_codes_and_e8m0_scales(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("mx_gemmini_support.tile_reference")
    archive = Path(os.environ.get("MERLIN_PREP_MXQ", ROOT / "out/tutorials/prep-dependencies/mxquant-47f6ba3.tar.gz"))
    if not archive.exists():
        pytest.skip("set MERLIN_PREP_MXQ to the pinned archive or checkout")
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    from merlin.testgen.workload.contraction_case import build
    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Projection(torch.nn.Module):
        def forward(self, activation, weight):
            return activation @ weight

    operands = (torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64) / 1024,
                torch.arange(64 * 32, dtype=torch.float32).reshape(64, 32) / 512)
    model = Projection().eval()
    saved = tmp_path / "saved"
    saved.mkdir()
    torch.export.save(torch.export.export(model, operands), saved / "program.pt2")
    design = load_design(ROOT / "examples/designs/mx_gemmini/spec")
    parent = tmp_path / "application"
    package_cases(design, parent, [("forward", saved, operands, [model(*operands).numpy()])])
    out = tmp_path / "panels"
    record = build(design, parent / "bundle", out, program="forward", mapping="projection", region="matmul_0", mxq=archive)
    assert record["source"]["source_matmul_mkn"] == [64, 64, 32]
    assert record["source"]["input_order"] == ["activation[M,K]", "weight[K,N]"]
    assert [panel["m"] for panel in record["panels"]] == [[0, 16], [16, 32]]
    assert record["verification"]["programs"][0]["interface"]["dispatches"] == {"mx_gemmini": 2}
    for index in range(2):
        with np.load(out / "pytorch-fp8" / f"row-tile-{index}/tensors.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["lhs"], operands[0][index * 16:(index + 1) * 16, :32])
            np.testing.assert_array_equal(arrays["rhs"], operands[1][:32, :16])
            for key, axis, scales in (("lhs", 1, arrays["lhs_packed"][:, -1]),
                                      ("rhs", 0, arrays["rhs_packed"][-1, :])):
                want = np.frexp(np.maximum(np.abs(arrays[key]).max(axis=axis), 2**-23))[1] - 1 + 127
                np.testing.assert_array_equal(scales.view(np.uint8), want)


def test_gemmini_uses_deployed_signed_operands_and_exact_i32_golden(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("m2m")
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    from merlin.testgen.workload.contraction_case import build
    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Projection(torch.nn.Module):
        def forward(self, activation, weight):
            return torch.ops.aten._int_mm.default(activation, weight)

    case = Projection().eval()
    rand = torch.Generator().manual_seed(17)
    lhs = torch.randint(-128, 128, (32, 32), dtype=torch.int8, generator=rand)
    rhs = torch.randint(-128, 128, (32, 16), dtype=torch.int8, generator=rand)
    saved = tmp_path / "saved"
    saved.mkdir()
    torch.export.save(torch.export.export(case, (lhs, rhs)), saved / "program.pt2")
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    parent = tmp_path / "application"
    package_cases(design, parent, [("forward", saved, (lhs, rhs), [case(lhs, rhs).numpy()])])
    out = tmp_path / "panels"
    record = build(design, parent / "bundle", out, program="forward", mapping="matmul", region="matmul_0")
    assert record["source"]["aten"] == "aten._int_mm.default"
    assert record["weight_source_sha256"] == record["weight_operand_sha256"]
    assert record["verification"]["programs"][0]["interface"]["dispatches"] == {"gemmini": 2}
    for i in range(2):
        with np.load(out / "pytorch-i8" / f"row-tile-{i}/tensors.npz", allow_pickle=False) as arrays:
            panel, weight = lhs[i * 16:(i + 1) * 16, :16], rhs[:16, :]
            np.testing.assert_array_equal(arrays["lhs"], panel, strict=True)
            np.testing.assert_array_equal(arrays["rhs"], weight, strict=True)
            want = case(panel.contiguous(), weight.contiguous()).numpy()
            np.testing.assert_array_equal(arrays["result"], want, strict=True)
