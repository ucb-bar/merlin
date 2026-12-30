"""Published compilers cannot supply implementations or answers to a fresh run."""

from types import SimpleNamespace

import pytest

from merlin.oot import designs
from merlin.oot.repository import driver, translation_validation


def test_compiler_cannot_redirect_even_outside_an_experiment(tmp_path):
    (tmp_path / "compiler-provider.json").write_text("{}")
    with pytest.raises(ValueError, match="own repository"):
        with driver._compile_env(tmp_path, {}, {}):
            pytest.fail("compiler redirection was accepted")


@pytest.mark.parametrize("environment", [
    {"MERLIN_AGENT_AUTHORS_LOWERING": "1"},
    {"MERLIN_COMPILER_PROFILE": "framework"},
    {"MERLIN_COMPILER_PROFILE": "native"},
])
def test_construction_masks_publications_and_rejects_provider(tmp_path, monkeypatch, environment):
    root = tmp_path / "checkout"
    root.mkdir()
    archive = tmp_path / "archive"
    archive.mkdir()
    monkeypatch.setenv("MERLIN_OTHER_ARRAY_OOT_SOURCE", str(archive))
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    assert designs.publication_paths("other_array", checkout=root) == (archive, tmp_path / "other-array-mlir")
    with pytest.raises(ValueError, match="published compiler"):
        designs.backend_source("other_array", checkout=root)
    (root / "compiler-provider.json").write_text("{}")
    with pytest.raises(ValueError, match="own repository"):
        with driver._compile_env(root, {}, environment):
            pytest.fail("published provider reached compilation")


def test_construction_cannot_import_a_translation_verifier(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_AGENT_AUTHORS_LOWERING", "1")
    archive = tmp_path / "other-array-mlir"
    (archive / "verification").mkdir(parents=True)
    (archive / "verification/translation.py").write_text("raise AssertionError('archive executed')")
    monkeypatch.setenv("MERLIN_OTHER_ARRAY_OOT_SOURCE", str(archive))
    design = SimpleNamespace(name="other_array")
    with pytest.raises(ValueError, match="independent translation proof"):
        translation_validation.evaluator(design)
    refs = tmp_path / "other_array/references"
    refs.mkdir(parents=True)
    (refs.parent / "spec").mkdir()
    (refs.parent / "spec/__init__.py").touch()
    (refs / "__init__.py").write_text(
        "from types import SimpleNamespace\n"
        "def provide(): return SimpleNamespace(translation=SimpleNamespace(validate=lambda: 'independent'))\n"
    )
    with pytest.raises(ValueError, match="independent translation proof"):
        translation_validation.evaluator(design)


def test_rolling_verification_does_not_import_an_ambient_backend(tmp_path, monkeypatch):
    from merlin.tools.cca.mixed import _rolling_checker

    monkeypatch.setenv("MERLIN_AGENT_AUTHORS_LOWERING", "1")
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "verification.py").write_text("raise AssertionError('ambient module ran')")
    with pytest.raises(ValueError, match="programming.row_transfer"):
        _rolling_checker(SimpleNamespace(name="other_array"))
