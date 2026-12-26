"""An OOT owns its quantizer. Merlin checks the selected design, mapping and emitted policy."""

import json
from types import SimpleNamespace

import pytest

from tests.assertions import raises

from merlin.oot.repository.hooks import admit_recipe
from merlin.oot.repository.quantization import QuantizationProvider, schemes_for
from merlin.oot.repository.scaffold import create
from merlin.oot.repository.scheme_contracts import MULTI_DESIGN, SCHEMA, contract_digest, validate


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
    with raises(ValueError, contains="used a different"):
        provider.capture("product", "different", None, dest)
    assert not dest.exists()
    with raises(ValueError, contains="implement capture_full_reduction"):
        provider.capture("product", "local", None, dest, full_reduction=True)
    provider.capture("product", "local", None, dest)
    assert json.loads((dest / "recipe.json").read_text()) == provider.recipe("product")
    with pytest.raises(FileExistsError):
        provider.capture("product", "local", None, dest)


def test_oot_admission_checks_the_design_mapping_and_digest(provider):
    with raises(ValueError, contains="unknown design mapping"):
        provider.recipe("another")
    provider.schemes["contracts"].clear()
    with raises(ValueError, contains="numerical contract"):
        provider.recipe("product")
    provider.design.sha256 = "2" * 64
    with raises(ValueError, contains="different design"):
        QuantizationProvider(provider.root, provider.design)


def test_multi_design_schemes_admit_only_the_recipes_pinned_to_each_revision(provider):
    first = provider.recipe("product")
    second = {**first, "design_sha256": "2" * 64}
    first_key, second_key = map(contract_digest, (first, second))
    schemes = {"schema": MULTI_DESIGN, "designs": {
        first["design_sha256"]: {first_key: "first revision", second_key: "misfiled recipe"},
        second["design_sha256"]: {},
    }}
    assert validate(schemes) == []
    path = provider.root / "global-opt/quantization/schemes.json"
    path.write_text(json.dumps(schemes))
    loaded = schemes_for(provider.root, provider.design)
    assert admit_recipe(loaded, {"recipe": first}) == []
    assert admit_recipe(loaded, second)
    schemes["designs"][second["design_sha256"]][second_key] = "second revision"
    assert admit_recipe(schemes, second) == []
    assert admit_recipe(schemes, {**second, "design_sha256": []})
    for pin in ("3" * 64, *schemes["designs"]):  # each refusal names the selected design and every declared one
        assert pin in admit_recipe(schemes, {**second, "design_sha256": "3" * 64})[0]
        provider.design.sha256 = "3" * 64
        with raises(ValueError, contains=pin):
            schemes_for(provider.root, provider.design)
    assert validate({"schema": MULTI_DESIGN, "designs": {}})
    assert validate({"schema": MULTI_DESIGN, "designs": {"short": {first_key: "invalid pin"}}})
