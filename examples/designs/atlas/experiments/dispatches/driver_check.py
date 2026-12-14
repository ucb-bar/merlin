"""Validate the ordinary OOT manifest command on the original corpus and on selected trials."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from merlin.oot.grading import probe
from capsule_io import corpus, programs, samples, layout
from merlin.contracts import load_design

d = Path(sys.argv[1]).resolve()
expected = dict(json.loads(Path(__file__).with_name("baseline-images.json").read_text()))
spec = Path("examples/designs/atlas/spec").resolve()
design = load_design(spec)
os.environ["MERLIN_OOT_DESIGN"] = str(spec)
os.environ.pop("MERLIN_DISPATCH_SELECTION", None)
checked = []
for i, case in enumerate(programs()):
    src = corpus() / case["directory"] / "program.mlir"
    abi = d / f"abi-{i:02}.json"
    abi.write_text(json.dumps(layout(*samples(case, design))))
    os.environ["ATLAS_TENSOR_ABI"] = str(abi)
    with TemporaryDirectory() as temp:
        build = Path(temp) / "build"
        result = probe.compile(d / "oot", src, build, timeout_s=90)
        assert result["image_sha256"] == expected[case["directory"]]
        checked.append([case["directory"], result["image_sha256"]])
    if i not in (5, 13):
        continue
    for branch in ("fused", "split"):
        root = d / f"dispatch-{i:03}" / branch
        os.environ["MERLIN_DISPATCH_SELECTION"] = str(root / "selection.json")
        try:
            with TemporaryDirectory() as temp:
                build = Path(temp) / "build"
                try:
                    r = probe.compile(d / "oot", src, build, timeout_s=90)
                except RuntimeError as exc:
                    if branch == "split" and "multi-launch selections require" in str(exc):
                        continue
                    raise
                assert branch == "fused"
                ack = json.loads((root / "images/launches.json").read_bytes())
                assert r["dispatch_trial_sha256"] == ack["dispatch_trial_sha256"]
                assert r["image_sha256"] == ack["launches"][0]["sha256"]
        finally:
            del os.environ["MERLIN_DISPATCH_SELECTION"]
assert {case for case, _ in checked} == set(expected)
print(
    f"{len(checked)} default images byte-identical; two selected fused images verified; two multi-launch selections rejected by single-image driver"
)
(d / "driver-check.json").write_text(json.dumps(checked, indent=2))
