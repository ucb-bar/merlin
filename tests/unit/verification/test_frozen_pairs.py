"""Prevent selective removal or reclassification of predictions after observing timings."""

from copy import deepcopy

import pytest

from merlin.tools.cca.frozen_pairs import _population, _read, _replay


def _sample():
    roster = ["alpha", "beta"]
    predictions = {k: {"decision": choice, "timing": "unmeasured"}
                   for k, choice in zip(roster, ("trial", "abstain"), strict=True)}
    validated = {k: row | {"before": 12, "after": 15, "speedup": 0.8} for k, row in predictions.items()}
    grade = {"passed": True, "panel_sha256": "f"*64, "seed": 21, "programs": [{"name": k} for k in roster],
             "metrics": {"profile_by_program": {k: {} for k in roster}, "cycles_by_program": dict.fromkeys(roster, 12)}}
    return predictions, validated, roster, [grade, deepcopy(grade)]


def test_refuse_missing_or_relabelled_trials_and_unmeasured_controls():
    frozen, observed, roster, grades = _sample()
    _population(frozen, observed, roster, grades)
    observed["alpha"]["decision"] = "abstain"
    with pytest.raises(ValueError, match="frozen prediction"):
        _population(frozen, observed, roster, grades)
    observed.pop("alpha")
    with pytest.raises(ValueError, match="population"):
        _population(frozen, observed, roster, grades)
    frozen.pop("alpha")
    with pytest.raises(ValueError, match="population"):
        _population(frozen, observed, roster, grades)
    frozen, observed, roster, grades = _sample()
    grades[1]["metrics"]["profile_by_program"].pop("beta")
    with pytest.raises(ValueError, match="population"):
        _population(frozen, observed, roster, grades)


def test_scope_and_cycles_are_type_sensitive():
    frozen, observed, roster, grades = _sample()
    grades[1]["seed"] = 21.0
    with pytest.raises(ValueError, match="seeded panels"):
        _population(frozen, observed, roster, grades)
    grades[1]["seed"] = 21
    observed["alpha"]["before"] = True
    with pytest.raises(ValueError, match="integer cycle"):
        _population(frozen, observed, roster, grades)


def test_unique_inputs_and_unambiguous_replay(tmp_path):
    source = tmp_path / "predictions.json"
    source.write_text('{"x": {}, "x": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        _read(source)
    with pytest.raises(ValueError, match="changed"):
        _read(source, "f"*64)
    roots = tmp_path / "first", tmp_path / "second"
    with pytest.raises(ValueError, match="one replay"):
        _replay(roots, "op:X", "before")
    for root in roots:
        (root / "X-before").mkdir(parents=True)
        (root / "X-before/elf-replay.json").write_text("{}")
    with pytest.raises(ValueError, match="one replay"):
        _replay(roots, "op:X", "before")
