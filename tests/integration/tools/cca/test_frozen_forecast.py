"""Check all arms of the saved pre-emission screen against cycle-accurate replays."""

import json
import os
from pathlib import Path

import pytest

from merlin.tools.cca.frozen_pairs import compare
from merlin.common.digest import write_pretty_json

FROZEN = "6ed9dd360f8d38446dbabc5360fc4c2e8a3c10b381d30717f4bd025edfbc28fb"


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_PREDICTIONS"), reason="set MERLIN_TEST_PREDICTIONS to the saved panel directory (validation.json, starter.log, "
                    "starter-stage.log) and MERLIN_TEST_CYCLE_REPLAYS to its replay directories (not distributed with the repository)")
def test_full_population_and_selective_relabel(tmp_path):
    p = Path(os.environ["MERLIN_TEST_PREDICTIONS"])
    replays = tuple(map(Path, os.environ["MERLIN_TEST_CYCLE_REPLAYS"].split(os.pathsep)))
    report = compare(p/"validation.json", p/"starter.log", p/"starter-stage.log", *replays, predictions_sha256=FROZEN)
    write_pretty_json(tmp_path / "measured.json", report)
    assert len(report["cases"]) == 22
    rtl = report["rtl"]
    assert rtl["trial_only"]["cases"] == 9 and rtl["withheld"]["cases"] == 13
    assert rtl["trial_only"]["speedup"] == pytest.approx(0.99990020)
    assert rtl["with_fallback"] == pytest.approx(0.99995917)
    assert rtl["saved_cycles"] == 765
    assert report["modeled"]["trial_only"]["speedup"] == pytest.approx(1.01151284)
    # A dishonest comparison would keep the same 22 cases and omit only the four losing trials.
    data = json.loads((p/"validation.json").read_bytes())
    for case, row in report["cases"].items():
        if row["decision"] == "trial" and row["speedup"] < 1:
            data["cases"][case]["decision"] = "abstain"
    for name in ("predictions.json", "extra/panel.json", "extra/package.json"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes((p / name).read_bytes())
    write_pretty_json(tmp_path / "validation.json", data)
    with pytest.raises(ValueError, match="frozen prediction"):
        compare(tmp_path/"validation.json", p/"starter.log", p/"starter-stage.log", *replays, predictions_sha256=FROZEN)
