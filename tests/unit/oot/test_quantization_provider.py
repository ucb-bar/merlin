"""An OOT owns its quantizer. Merlin checks the selected design, mapping and emitted policy."""

import json
from types import SimpleNamespace

import pytest

from merlin.oot.repository.quantization import QuantizationProvider
from merlin.oot.repository.scaffold import create
from merlin.oot.repository.scheme_contracts import SCHEMA, contract_digest


@pytest.fixture
def provider(tmp_path):
    root = tmp_path / "backend"
    create(root, target="toy", flavor="xdsl", levels=["tile", "isa"])
    design = SimpleNamespace(name="toy", sha256="1" * 64, software={"mappings": {"product": {}}})
    record = {"mapping": "product", "design_sha256": design.sha256, "quantizer": "local"}
    folder = root / "global-opt/quantization"
    schemes = {"schema": SCHEMA, "design_sha256": design.sha256, "contracts": {contract_digest(record): "toy product"}}
    (folder / "schemes.json").write_text(json.dumps(schemes))
    (folder / "capture.py").write_text(
        'import json\n'
        'def recipe_for(design, mapping):\n'
        '    return {"design_sha256": design.sha256, "mapping": mapping, "quantizer": "local"}\n'
        'def capture_section(root, design, mapping, lhs, rhs, out):\n'
        '    out.mkdir()\n'
        '    recipe = recipe_for(design, mapping)\n'
        '    recipe["quantizer"] = lhs\n'
        '    (out / "recipe.json").write_text(json.dumps(recipe))\n'
    )
    return QuantizationProvider(root, design)


def test_oot_controls_encoding_and_only_matching_section_is_published(provider, tmp_path):
    dest = tmp_path / "section"
    with pytest.raises(ValueError, match="used a different"):
        provider.capture("product", "different", None, dest)
    assert not dest.exists()
    with pytest.raises(ValueError, match="implement capture_full_reduction"):
        provider.capture("product", "local", None, dest, full_reduction=True)
    provider.capture("product", "local", None, dest)
    assert json.loads((dest / "recipe.json").read_text()) == provider.recipe("product")
    with pytest.raises(FileExistsError):
        provider.capture("product", "local", None, dest)


def test_oot_admission_checks_the_design_mapping_and_digest(provider):
    with pytest.raises(ValueError, match="unknown design mapping"):
        provider.recipe("another")
    provider.schemes["contracts"].clear()
    with pytest.raises(ValueError, match="numerical contract"):
        provider.recipe("product")
    provider.design.sha256 = "2" * 64
    with pytest.raises(ValueError, match="different design"):
        QuantizationProvider(provider.root, provider.design)


def test_capsule_replays_full_operands_and_detects_a_changed_zero_sign(provider, tmp_path):
    import numpy as np

    from merlin.common.digest import sha256_file
    from merlin.testgen.quantization.section import (
        capture_provider_sections,
        replay_provider_section,
    )

    provider.design.software["mappings"]["product"]["tile"] = [2, 2, 2]
    provider.design.reduction_policy = lambda mapping: {}
    hook = provider.root / "global-opt/quantization/capture.py"
    with hook.open("a") as stream:
        stream.write(
            'def capture_full_reduction(root, design, mapping, lhs, rhs, out):\n'
            '    import numpy as np\n'
            '    out.mkdir()\n'
            '    (out / "recipe.json").write_text(json.dumps(recipe_for(design, mapping)))\n'
            '    (out / "program.mlir").write_text("module { func.func @forward(%a: tensor<3x2xf32>) -> tensor<3x2xf32> { func.return %a : tensor<3x2xf32> } }")\n'
            '    np.savez(out / "tensors.npz", result=lhs)\n'
            '    lhs.fill(0)\n'
        )
    lhs = np.array([[1, 2], [3, 4], [-0.0, 6]], dtype=np.float32)
    inputs = tmp_path / "parents.npz"
    np.savez(inputs, lhs=lhs, rhs=np.eye(2, dtype=np.float32))
    ((folder, origin),) = capture_provider_sections(provider.design, provider.root, "product", inputs, tmp_path / "case")
    assert origin["full_reduction"]
    inputs.unlink()
    replay_provider_section(provider.design, provider.root, folder, origin, tmp_path / "replay")

    np.savez(folder / "tensors.npz", result=np.abs(lhs))
    origin["files"]["tensors.npz"] = sha256_file(folder / "tensors.npz")
    with pytest.raises(ValueError, match="tensor result differs"):
        replay_provider_section(provider.design, provider.root, folder, origin, tmp_path / "wrong-golden")
