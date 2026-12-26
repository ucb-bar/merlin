"""Retained evaluator publications, including negative controls for each pairing."""

import json
import os
from pathlib import Path

import pytest

from merlin.tools.cca import advice, api, followup, paired

DESIGNS = Path(__file__).resolve().parents[4] / "examples/designs"


def paths(*names):
    if not all(os.getenv(k) for k in names):
        pytest.skip("set " + ", ".join(names))
    return (Path(os.environ[k]) for k in names)


def test_atlas_dma_revalidation(tmp_path):
    root, facts, emitter = paths("MERLIN_ATLAS_CONNECTED", "MERLIN_ATLAS_FACTS", "ATLAS_EMIT")
    kwargs = dict(before=root / "width-64-mandatory", target=DESIGNS / "atlas/cca.json", emitter=emitter, facts=facts)
    report = paired.atlas_dma(**kwargs, after=root / "width-64-optimized", out=tmp_path / "match")
    assert report["timing"]["expert_minus_candidate_cycles"] == -199
    with pytest.raises(ValueError, match="same checked workload"):
        paired.atlas_dma(**kwargs, after=root / "width-288-optimized", out=tmp_path / "mismatch")


def test_mx_resident_pair(tmp_path):
    root, facts, pair = paths("MERLIN_MX_CONNECTED", "MERLIN_GEMMINI_MX_FACTS", "MERLIN_MX_PAIR")
    kwargs = dict(publication=root / "narrow", target=DESIGNS / "mx_gemmini/cca.json", facts=facts,
                  before_trace="ddf14436d189c52b4fd1e4b85f83e66b735c07f4ba796fd78444999ea8722065",
                  after_trace="ef656543f968fa8920063ce2f57da4c73874125ed137c870a65c8eb1cf3923f5",
                  before=pair / "reload")
    report = paired.mx_residency(**kwargs, after=pair / "resident", out=tmp_path / "match")
    assert report["emitted_effect"]["reload_bytes_removed"] == 128 and report["timing"] is None
    assert report["numerics"]["golden_bytes_per_arm"] == 14528
    for variant in ("unfenced", "wrong-row"):
        with pytest.raises(ValueError, match="resident_requantization edge"):
            paired.mx_residency(**kwargs, after=pair / variant, out=tmp_path / variant)


def test_direct_convolution_replay(tmp_path):
    root, facts, catalog = paths("MERLIN_CCA_CONV_ROOT", "MERLIN_GEMMINI_FACTS", "MERLIN_CCA_CONV_CATALOG")
    pytest.importorskip("conversion.input_to_matrix.rolling_conv")
    before, after = (root / k / "verdict.json" for k in ("control-tail", "cca-tail"))
    grade = json.loads(before.read_bytes())
    inputs = dict(target=DESIGNS / "gemmini/cca.json", facts=facts)
    case = advice.focus(grade, **inputs)
    inputs["expert_catalog"] = catalog
    directory = tmp_path / "seed"
    expert, = api.expert_ids(catalog)
    report = advice.diagnose(grade=grade, case=case, expert_id=expert, out=directory, **inputs)
    proposal, = report["probes"]
    assert proposal["additional_cache_bytes"] == 8192 and proposal["transport_fences_removed"] == 8
    brief = tmp_path / "retrospective.md"
    brief.write_text(advice.render(report))
    result = followup.reconcile(**inputs, directory=directory, brief=brief, citation=report["citation"],
                                before_grade=before, after_grade=after, out=tmp_path / "review")
    assert result["modeled_cycle_delta"] == -49421 and result["probes"][0]["emitted_effect"] == "unestablished"
    assert result["reads_after_minus_before"]["image"]["delta"] == {"requests": -464, "footprint_bytes": -25384}
    grade["metrics"]["profile_by_program"][case]["dispatch_commands"]["calls"][0]["loads"] -= 1
    with pytest.raises(ValueError, match="inconsistent dispatch"):
        advice.diagnose(grade=grade, case=case, expert_id=expert, out=tmp_path / "wrong", **inputs)


def test_rolling_group_pair(tmp_path):
    roots, facts = paths("MERLIN_GEMMINI_REPLAYS", "MERLIN_GEMMINI_FACTS")
    pytest.importorskip("verification.rolling_commands")
    report = paired.rolling(root=roots / "rolling-command-replay/stride2-narrow/forward",
                            target=DESIGNS / "gemmini/cca.json", facts=facts, out=tmp_path)
    effect = report["emitted_effect"]
    assert effect["fences_removed"] == 6 and effect["extra_cache_bytes"] == 12288
    assert effect["candidate"]["compute_commands"] == effect["expert"]["compute_commands"] == 576
    assert "rtl_cycle_delta" not in report["timing"]
