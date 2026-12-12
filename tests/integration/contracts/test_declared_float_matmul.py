import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design, write_design
from merlin.contracts.cli import main
from merlin.testgen.matmul.floating import replay_declared


def test_generate_and_replay_declared_fp8_matrix(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    app = deepcopy(design.application)
    (case,) = app["matmuls"]
    case.update(name="projection", m=3, k=6, n=5, seed=37)
    software = deepcopy(design.software)
    software["mappings"][case["mapping"]]["tile"] = [3, 5, 4]
    spec = write_design(
        replace(design, application=app, software=software), tmp_path / "spec"
    )
    output = tmp_path / "case"
    assert (
        main(["generate", str(spec), "--case", case["name"], "--out", str(output)]) == 0
    )
    record = json.loads((output / "test.json").read_text())
    assert record["case"] == case
    assert record["checks"]["device_execution"] == "not_checked"
    continuation = record["checks"]["k_continuation"]
    assert (continuation["tile_k"], continuation["panels"]) == (4, 2)
    assert continuation["reset_mismatched_words"] > 0
    assert continuation["sum_of_partials_mismatched_words"] > 0
    assert replay_declared(output) == 15

    record["expected"][1][0] += 1
    (output / "test.json").write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        replay_declared(output)
