import json
import os
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest

from merlin.contracts import load_design, write_design
from merlin.oot.repository.manifest import ENCODED_ISA, IFACE
from merlin.oot.repository.scaffold import create
from merlin.oot.repository.scheme_contracts import contract_digest

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
ATLAS = DESIGNS / "atlas/spec"


def test_atlas_torchao_rule_checks_hardware_domain():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    pytest.importorskip("m2m.quantize.authored")
    from m2m.quantize.authored import rewrite

    from merlin.compiler.quantization.torchao import FloatingTileQuantization

    class Product(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    adapter = FloatingTileQuantization(load_design(ATLAS), "mxu0_matmul")
    narrow = torch.ones(32, 16), torch.ones(16, 32)
    with pytest.raises(ValueError, match="expected logical CPU FP32 operand"):
        rewrite(torch.export.export(Product(), narrow), adapter.quantizer())

    lhs = torch.zeros(32, 32)
    boundary = adapter.profile["flush_below"]
    lhs[0, :4] = torch.tensor([boundary / 2, -boundary / 2, boundary, 448.0])
    packed, _ = adapter.encode(lhs, lhs)
    assert packed[0, :4].view(torch.uint8).tolist() == [0, 128, 8, 119]
    lhs[0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="requires finite inputs"):
        adapter.encode(lhs, lhs)


def _frontend(tmp_path, target):
    initial = tmp_path / "starter"
    files = create(initial, target=target, design=DESIGNS / target / "spec",
                   flavor="xdsl", levels=["tile", "isa"], input=IFACE, output=ENCODED_ISA)
    assert initial / "frontend/torchao_quantizer.py" in files
    return initial.rename(tmp_path / "relocated")


def test_generated_quantizer_pins_design_and_admission(tmp_path):
    oot = _frontend(tmp_path, "atlas")
    hook = run_path(str(oot / "frontend/torchao_quantizer.py"))
    profile = hook["profile"]
    with pytest.raises(ValueError, match="unknown design mapping"):
        profile("absent")
    with pytest.raises(ValueError, match="numerical spec"):
        profile("mxu0_matmul", scale=0.5)
    schemes = oot / "global-opt/quantization/schemes.json"
    selected = profile("mxu0_matmul")
    original = schemes.read_text()
    for policy in (selected["recipe"], selected["cast"]):
        restricted = json.loads(original)
        del restricted["contracts"][contract_digest(policy)]
        schemes.write_text(json.dumps(restricted))
        with pytest.raises(ValueError, match="does not match a numerical contract"):
            hook["quantizer"]("mxu0_matmul")
    schemes.write_text(original)

    design = load_design(ATLAS)
    design.application["matmuls"][0]["seed"] += 1
    changed = write_design(design, tmp_path / "changed")
    (oot / "frontend/spec/app.py").write_bytes((changed / "app.py").read_bytes())
    with pytest.raises(ValueError, match="differs from the prepared design"):
        profile("mxu0_matmul")


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_generated_rule_through_virtual_interface(tmp_path, mapping):
    pytest.importorskip("m2m.quantize.authored")
    oot = _frontend(tmp_path, "atlas")
    if mapping == "mxu1_matmul":
        pytest.importorskip("atlas_mlir_native.mxu1_capture")
        if not os.environ.get("ATLAS_TORCHAO_ROOT"):
            pytest.skip("set ATLAS_TORCHAO_ROOT for the calibrated frontend")
        with pytest.raises(ValueError, match="calibration operand pair"):
            run_path(str(oot / "frontend/torchao_quantizer.py"))["quantizer"](mapping)
    # model2MLIR binds a contract to one eager implementation per process.
    # The experiment's independent raw-tile oracle runs in a separate process.
    script = Path(__file__).with_name("check_torchao.py")
    subprocess.run([sys.executable, str(script), str(oot), mapping, str(tmp_path / "capture")], check=True)


def test_generated_gemmini_rule_uses_pt2e(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    pytest.importorskip("m2m.quantize.pt2e")
    oot = _frontend(tmp_path, "gemmini")
    hook = run_path(str(oot / "frontend/torchao_quantizer.py"))
    model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU()).eval()
    options = {"calibration_count": 4, "quant_format": "W4A4"}
    assert hook["profile"]("matmul", **options)["activation"]["quant_max"] == 7
    quantizer = hook["quantizer"]("matmul", model=model, **options)
    graph = torch.export.export(model, (torch.ones(16, 16),)).module()
    quantizer.validate(quantizer.annotate(graph))
    annotated = [node.target for node in graph.graph.nodes if "quantization_annotation" in node.meta]
    assert annotated == [torch.ops.aten.linear.default]
