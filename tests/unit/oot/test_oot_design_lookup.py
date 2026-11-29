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
    """Agent runs set MERLIN_OOT_DESIGN to the design's spec views; sims/ and rtl-checks.json sit beside them."""
    spec = ROOT / "examples" / "designs" / "gemmini" / "spec"
    monkeypatch.setenv(designs.ENV, str(spec))
    found, _ = designs.find("gemmini", "rtl-checks.json")
    assert found == spec.parent / "rtl-checks.json"
    assert designs.candidates("gemmini")[:2] == [spec, spec.parent]
