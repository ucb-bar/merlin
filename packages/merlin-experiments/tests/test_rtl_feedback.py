"""Deferred hardware simulation: feedback during a turn stops at the functional engine."""

import pytest
from merlin_experiments.phase1.feedback import dispatch, promotion


def test_deferred_rtl_feedback_keeps_only_the_functional_engine(monkeypatch, tmp_path):
    monkeypatch.setenv("MERLIN_RTL_FEEDBACK", "deferred")
    assert dispatch.grade_selection_for("verilator") == "spike"
    assert promotion.resolve_tiers(tmp_path, context=None) == (None, None, None)
    monkeypatch.setenv("MERLIN_RTL_FEEDBACK", "sometimes")
    with pytest.raises(ValueError, match="inline or deferred"):
        dispatch.rtl_feedback_deferred()
