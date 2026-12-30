"""A numerical contract is data. No capture code from the OOT may execute."""

import json
from types import SimpleNamespace

import pytest

from tests.assertions import raises

from merlin.oot.repository.hooks import admit_recipe
from merlin.oot.repository.quantization import tile_recipe, schemes_for
from merlin.oot.repository.scaffold import create
from merlin.oot.repository.scheme_contracts import MULTI_DESIGN, SCHEMA, contract_digest, validate


@pytest.fixture
def backend(tmp_path):
    root = tmp_path / "backend"
    create(root, target="atlas", flavor="xdsl", levels=["tile", "isa"])
    from merlin.contracts import load_design
    from merlin.compiler.interface.tiles import reference_recipe
    from pathlib import Path

    spec = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    design = load_design(spec)
    mapping = "mxu1_matmul"
    record = reference_recipe(design, mapping)
    folder = root / "global-opt/quantization"
    schemes = {"schema": SCHEMA, "design_sha256": design.sha256, "contracts": {contract_digest(record): "product"}}
    (folder / "schemes.json").write_text(json.dumps(schemes))
    (folder / "capture.py").write_text("raise AssertionError('candidate code executed')")
    return SimpleNamespace(root=root, spec=spec, design=design, mapping=mapping)


def test_only_admitted_recipe_is_used(backend):
    root, design = backend.root, backend.design
    assert tile_recipe(root, design, backend.mapping)["mapping"] == backend.mapping
    with raises(ValueError, contains="unknown design mapping"):
        tile_recipe(root, design, "another")
    with raises(ValueError, contains="numerical contract"):
        tile_recipe(root, design, "mxu0_matmul")


def test_preplaced_image_cannot_bypass_facts_or_recipe_admission(backend, tmp_path, monkeypatch):
    from merlin.common.digest import sha256_file
    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.oot.grading.image_panel import grade_cases

    checker = tmp_path / "checker.py"
    checker.write_text("")
    runner = tmp_path / "runner"
    runner.write_bytes(b"pinned runner")
    panel = tmp_path / "panel.json"
    pins = {"design_sha256": backend.design.sha256, "runner_sha256": sha256_file(runner)}
    panel.write_text(json.dumps(pins))
    recipe = reference_recipe(backend.design, "mxu0_matmul")
    cases = {"product": (tmp_path / "unread.mlir", tmp_path, "product")}

    def grade():
        return grade_cases(backend.root, panel, backend.spec, checker, runner, tmp_path / "out",
                           pins, cases, lambda *_: (None, {"recipe": recipe}))

    with pytest.raises(ValueError, match="pin its RTL facts"):
        grade()
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    monkeypatch.setenv("MERLIN_RTL_FACTS", str(tmp_path))
    monkeypatch.setattr("merlin.contracts.isa.command_binding.load_command_binding", lambda *_: object())
    pins["facts_sha256"] = sha256_file(facts)
    panel.write_text(json.dumps(pins))
    verdict = grade()
    assert not verdict["passed"]
    assert "numerical contract" in verdict["cases"]["product"]["summary"]


def test_multi_design_schemes_admit_only_the_recipes_pinned_to_each_revision(backend):
    first = tile_recipe(backend.root, backend.design, backend.mapping)
    second = {**first, "design_sha256": "2" * 64}
    first_key, second_key = map(contract_digest, (first, second))
    schemes = {"schema": MULTI_DESIGN, "designs": {
        first["design_sha256"]: {first_key: "first revision", second_key: "misfiled recipe"},
        second["design_sha256"]: {},
    }}
    assert validate(schemes) == []
    path = backend.root / "global-opt/quantization/schemes.json"
    path.write_text(json.dumps(schemes))
    loaded = schemes_for(backend.root, backend.design)
    assert admit_recipe(loaded, {"recipe": first}) == []
    assert admit_recipe(loaded, second)
    schemes["designs"][second["design_sha256"]][second_key] = "second revision"
    assert admit_recipe(schemes, second) == []
    assert admit_recipe(schemes, {**second, "design_sha256": []})
    for pin in ("3" * 64, *schemes["designs"]):  # each refusal names the selected design and every declared one
        assert pin in admit_recipe(schemes, {**second, "design_sha256": "3" * 64})[0]
        unknown = SimpleNamespace(name=backend.design.name, sha256="3" * 64)
        with raises(ValueError, contains=pin):
            schemes_for(backend.root, unknown)
    assert validate({"schema": MULTI_DESIGN, "designs": {}})
    assert validate({"schema": MULTI_DESIGN, "designs": {"short": {first_key: "invalid pin"}}})
