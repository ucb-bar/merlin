"""Graders find Merlin's checkout and a design's declarations from any directory, as agent runs call them."""

from pathlib import Path

from merlin.common import paths
from merlin.oot import designs

ROOT = Path(__file__).resolve().parents[3]


def test_the_checkout_is_found_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_REPO_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.checkout_root() == ROOT
    assert designs.root() == ROOT / "examples" / "designs"


def test_a_spec_directory_in_the_environment_finds_its_design(monkeypatch):
    """Agent runs set MERLIN_OOT_DESIGN to the design's spec views; the hardware binding lives with those views."""
    spec = ROOT / "examples" / "designs" / "gemmini" / "spec"
    monkeypatch.setenv(designs.ENV, str(spec))
    found, _ = designs.find("gemmini", "config.py")
    assert found == spec / "config.py"
    assert not (spec / "circt.json").exists()
    assert not (spec.parent / "circt.json").exists()
    assert designs.candidates("gemmini")[:2] == [spec, spec.parent]


def test_rtl_selectors_must_be_literal_data(tmp_path):
    import pytest
    from merlin.tools.circt.configuration import rtl_declaration

    (tmp_path / "config.py").write_text("CIRCT = dict(top='Top')\n")
    with pytest.raises(ValueError, match="literal data"):
        rtl_declaration("example", tmp_path)
