"""Application-backed floating tiles bind source axes and verify their own goldens."""

import os
from pathlib import Path

import pytest

from merlin.contracts import load_design


ROOT = Path(__file__).resolve().parents[3]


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
