"""The bounded two-window selector shares the ordinary dense compiler path."""

from dataclasses import replace

import pytest

from merlin.compiler.target.systolic.panels.ready_schedule import schedule_dense_pipeline

from test_compact_dense import ADAPTER
from test_dense_panel_pipeline import setup


def test_automatic_dense_panels_use_checked_storage_and_issue_geometry():
    p, r, s, _, admission = setup()
    common = dict(name="dense", dtypes=("i8", "i8", "i32"), external_buffers_disjoint=True)
    automatic = dict(source_identity="a" * 64, automatic_panels=4)
    ordinary = schedule_dense_pipeline(p, r, s, ADAPTER, **common)
    checked = schedule_dense_pipeline(p, r, s, ADAPTER, pipeline_admission=admission, **common, **automatic)
    feedback = checked.realization["automatic_panels"]
    assert feedback["selected"] == "two_window"
    assert 1 <= feedback["proof_attempts"] <= 4
    assert feedback["profitability"] == "not_measured"
    assert checked.realization["overlapped_compute_pairs"] > 0
    assert checked.realization["source"]["output_tiles"] == ordinary.realization["output_tiles"]
    assert checked.realization["schedule_ir"]["prefetch"] is True
    checked.materialize_scf().verify()

    narrow = replace(s, lhs=replace(s.lhs, capacity=4))
    changed = schedule_dense_pipeline(p, r, narrow, ADAPTER, pipeline_admission=admission, **common, **automatic)
    assert changed.realization["automatic_panels"]["selected"] == "two_window"
    assert changed.realization["automatic_panels"]["block_tiles"][0] == 1
    assert changed.realization["automatic_panels"]["block_tiles"] != feedback["block_tiles"]

    one_slot = replace(s, lhs=replace(s.lhs, capacity=2))
    baseline = schedule_dense_pipeline(p, r, one_slot, ADAPTER, **common)
    fallback = schedule_dense_pipeline(p, r, one_slot, ADAPTER, pipeline_admission=admission, **common, **automatic)
    assert fallback.kernel == baseline.kernel
    feedback = fallback.realization["automatic_panels"]
    assert feedback["selected"] == "compact"
    assert feedback["proof_attempts"] == 0
    assert "storage" in feedback["reason"]


@pytest.mark.parametrize("case", ["no-qualification", "changed-hardware", "issue-limit", "no-next-panel"])
def test_automatic_panel_refusals_preserve_the_normal_compiler_path(case):
    p, r, s, _, admission = setup()
    adapter = ADAPTER
    if case == "no-qualification":
        admission = None
    elif case == "changed-hardware":
        adapter = replace(adapter, configuration_identity="new-hardware")
    elif case == "issue-limit":
        admission = replace(admission, max_issued_loads=1)
    elif case == "no-next-panel":
        p = replace(p, k=p.tile_k)
    common = dict(name="dense", dtypes=("i8", "i8", "i32"), external_buffers_disjoint=True)
    ordinary = schedule_dense_pipeline(p, r, s, adapter, **common)
    fallback = schedule_dense_pipeline(
        p, r, s, adapter, automatic_panels=1, source_identity="a" * 64, pipeline_admission=admission, **common,
    )
    assert fallback.kernel == ordinary.kernel
    assert fallback.realization["automatic_panels"]["selected"] == "compact"
    assert fallback.realization["automatic_panels"]["proof_attempts"] == 0


def test_automatic_panels_stop_at_the_proof_budget_and_preserve_compact():
    p, r, s, _, admission = setup()
    common = dict(name="dense", dtypes=("i8", "i8", "i32"), external_buffers_disjoint=True, static_budget=12)
    ordinary = schedule_dense_pipeline(p, r, s, ADAPTER, **common)
    fallback = schedule_dense_pipeline(
        p, r, s, ADAPTER, source_identity="a" * 64, automatic_panels=2, pipeline_admission=admission, **common,
    )
    assert fallback.kernel == ordinary.kernel
    feedback = fallback.realization["automatic_panels"]
    assert feedback["selected"] == "compact"
    assert feedback["candidate_count"] > feedback["proof_attempts"] == 2
    assert len(feedback["refusals"]) == 2
    assert all("static command budget" in refusal["reason"] for refusal in feedback["refusals"])
