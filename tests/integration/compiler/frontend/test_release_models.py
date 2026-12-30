"""ResNet-50, TinyLlama and SmolVLA bundles through Merlin's frontend and numerical checks.

The bundles live outside the repository. Point ``MERLIN_TEST_BUNDLES`` at a JSON list:

    [{"bundle": "/path/to/resnet50_v1_5/int8",
      "baselines": {"forward": "/path/to/previous/model.prepared.mlir"}}]

Each entry is inspected with the numpy verification and native execution on the host CPU;
the test fails on any refusal or numerical failure.
"""

import json
import os
from pathlib import Path

import pytest

from merlin.compiler.frontend.inspect import inspect_bundle

CONFIG = os.environ.get("MERLIN_TEST_BUNDLES")
ENTRIES = json.loads(Path(CONFIG).read_text()) if CONFIG else []


@pytest.mark.skipif(not CONFIG, reason="set MERLIN_TEST_BUNDLES to a JSON file that lists model bundle directories")
@pytest.mark.parametrize("entry", ENTRIES, ids=[Path(e["bundle"]).parent.name + "/" + Path(e["bundle"]).name
                                                for e in ENTRIES])
def test_release_bundle(entry, tmp_path):
    root = inspect_bundle(entry["bundle"], out=tmp_path / "inspect", verify=True, native=True, snapshots=False,
                          baselines={k: Path(v) for k, v in entry.get("baselines", {}).items()})
    summary = json.loads((root / "inspect.json").read_text())
    assert all(row["ok"] for row in summary["session"] or [])
    for name, program in summary["programs"].items():
        assert "refused" not in program, program.get("refused")
        assert not [f for f in program["findings"] if f[1] == "E"]
        assert program["verify"]["ok"], name
        assert program["native"]["ok"], (name, program["native"])
        prepared = program["census"]["prepared"]
        assert prepared["func_calls"] == 0 and prepared["quantize_ops"] == 0
        if summary["format"] == "policy":
            assert prepared["integer_contractions"] == program["census"]["received"]["integer_contractions"]
            if program["capture"]["int8_conversions"]:
                assert program["verify"]["anchored"]["ok"] and program["native"]["anchored"]["ok"]
        elif summary["format"] == "int8" and program["capture"]["integer_contractions"]:
            capture = program["capture"]
            assert prepared["integer_contractions"] == capture["integer_contractions"] > 0
            assert prepared["int8_conversions"] == capture["int8_conversions"] > 0
            assert program["verify"]["anchored"]["ok"]
        elif summary["format"] == "int8":  # no selected contraction: the program stays float
            assert prepared["integer_contractions"] == 0 and program["verify"]["anchored"] is None
