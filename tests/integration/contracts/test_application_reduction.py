"""A captured tail through PyTorch, the common interface and ordered dispatch formation."""

import json
from copy import deepcopy

import numpy as np
import pytest

from merlin.contracts import load_design


def test_complete_reduction_uses_whole_tensor_scales_and_checks_real_ssa(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m")
    pytest.importorskip("torchao.float8.float8_utils")
    from merlin.testgen.workload.contraction_case import build
    from merlin.testgen.workload.pytorch_corpus import package_cases
    from merlin.testgen.workload.reduction_case import _check_schedule

    class Query(torch.nn.Module):
        def forward(self, x, weights):
            return x @ weights

    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    model = Query().eval()
    rng = torch.Generator().manual_seed(502)
    x = torch.randn((33, 67), generator=rng)
    w = torch.randn((67, 39), generator=rng)
    # The largest values lie outside the selected output tile.
    x[0, 0], w[0, 0] = 64, -32
    folder = tmp_path / "saved"
    folder.mkdir()
    torch.export.save(torch.export.export(model, (x, w)), folder / "program.pt2")
    design = load_design("examples/designs/atlas/spec")
    parent = tmp_path / "source"
    package_cases(design, parent, [("query", folder, (x, w), [model(x, w).numpy()])])
    destination = tmp_path / "case"
    name = "mxu1_matmul"
    row = build(design, parent / "bundle", destination, program="query", mapping=name, rows=[32],
                column=32, full_reduction=True)
    assert row["padded_depth"] == 96 and row["continuation"]["updates"] == 3
    panel, = row["panels"]
    assert panel["m"] == [32, 33] and panel["n"] == [32, 39] and panel["k"] == [0, 67]
    assert panel["verification"]["scale_exponents"] == [-2, -3]
    for operand in panel["verification"]["packing"]:
        assert operand["padding"] == 29 * 32
        assert any(entry["differences"] == 0 for entry in operand["equations"])
    assert panel["schedule"]["steps"] == 3
    assert row["verification"]["programs"][0]["final_check"]
    assert json.loads((destination / "application-witness.json").read_bytes())["panels"] == [panel]
    altered = deepcopy(panel["updates"])
    altered[2]["seed"] = altered[0]["result"]
    with pytest.raises(ValueError, match="window 2"):
        _check_schedule(destination / "bound/lowered/row_32", design, name, altered)
    with pytest.raises(ValueError, match="starts at K=0"):
        build(design, parent / "bundle", tmp_path / "short", program="query", mapping=name,
              full_reduction=True, reduction=1)


def test_corrupted_operand_or_padding_does_not_become_a_golden():
    from merlin.testgen.quantization.operand import check_codes

    d = load_design("examples/designs/atlas/spec")
    name = "mxu1_matmul"
    x = np.array([[1.0, 31 / 2048, -30 / 2048]], dtype="<f4")
    packed = np.array([[56, 8, 0, 0]], dtype="u1")
    check_codes(d, name, x, 0, packed)
    for col, reason in [(2, "packed word"), (3, "padding")]:
        wrong = packed.copy()
        wrong[0, col] ^= 8
        with pytest.raises(ValueError, match=reason):
            check_codes(d, name, x, 0, wrong)
