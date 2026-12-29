"""The proof gate accepts the recorded theorems and rejects missing, unproved or reworded ones."""

import json

import pytest

from merlin.verification import proofs

MODULE = "target.common.loops.configuration"
THEOREM = "Merlin.Lib.Configuration.verify_sound"

pytestmark = pytest.mark.skipif(proofs.installed() is None, reason="Lean is not installed")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((proofs.HERE / "theorems.json").read_text())


def test_every_recorded_theorem_holds(manifest):
    problems, current = proofs.check(manifest)
    assert problems == [] and current == manifest


def test_a_reworded_or_missing_theorem_is_reported(manifest):
    reworded = {MODULE: {THEOREM: manifest[MODULE][THEOREM] + " ∨ True", "Merlin.Lib.Configuration.absent": ""}}
    assert proofs.check(reworded)[0] == [(THEOREM, "statement changed"), ("Merlin.Lib.Configuration.absent", "missing")]


def test_an_unproved_theorem_rests_on_an_extra_axiom():
    root = proofs.project()
    source = "theorem gap : 1 = 2 := sorry\n#print axioms gap\n"
    out = proofs.subprocess.run([proofs.lake(), "env", "lean", "--stdin"], cwd=root, input=source, text=True, capture_output=True)
    assert "sorryAx" in out.stdout and "sorryAx" not in proofs.CORE
