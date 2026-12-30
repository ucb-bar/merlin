"""Retrospective partition sensitivity of one independently timed transformation."""

import json
import os
from pathlib import Path

import pytest

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.tools.cca import calibration, feedback, panel
from merlin.tools.cca.split_audit import balanced_splits

PANEL = "ee556e6dcbe5b26cc6a39c926cfbf11ff4e5a57789d2f8a47c8e85842770be48"


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_REORDER_PANEL"), reason="set MERLIN_TEST_REORDER_PANEL to the saved panel directory (verified-dense.overlap_loads.json and "
                    "its grades) and MERLIN_TEST_REORDER_RTL to its further RTL replays (not distributed with the repository)")
def test_split_sensitivity_across_matched_timings():
    root = Path(os.environ["MERLIN_TEST_REORDER_PANEL"])
    extra = Path(os.environ["MERLIN_TEST_REORDER_RTL"])
    path = root / "verified-dense.overlap_loads.json"
    assert sha256_file(path) == PANEL
    data = json.loads(path.read_bytes())
    assert data.pop("citation") == canonical_sha256(data)
    for digest, arm, side in zip(data["grades"], ("wide", "starter"), ("before", "after"), strict=True):
        grade_path = root / f"{arm}.log"
        assert sha256_file(grade_path) == digest
        grade = json.loads(grade_path.read_bytes())
        assert len(grade["programs"]) == len(data["cases"]) == 12
        for i, program in enumerate(grade["programs"]):
            _, actual = panel.verified_arm(grade, program, data["design_sha256"])
            saved = data["cases"][program["name"]][side]
            assert actual == saved
            name = f"{arm}-{i}/elf-replay.json"
            existing = root / "rtl" / name
            saved["rtl"] = feedback._rtl(existing if existing.is_file() else extra / name, actual)
    data["citation"] = canonical_sha256(data)
    for rtl, qualified, better, median in [(False, 23, 909, 639), (True, 28, 908, 626)]:
        rows = list(calibration.observations(data, rtl=rtl))
        results = balanced_splits(rows)
        assert results["splits"] == 924 and results["queries"] == 5544
        assert results["outside"] == 4787
        assert results["qualified"] == qualified
        assert results["beat_neutral"] == better and results["beat_median"] == median
