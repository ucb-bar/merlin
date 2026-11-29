"""A workload capture is captured once and linked into every later study (merlin.testgen.study + the cache)."""

import os
import stat
from pathlib import Path

import pytest

from merlin.common import cache
from merlin.contracts.io import load_design
from merlin.testgen.study import capture_workload

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "tests" / "fixtures" / "frontend" / "int8"
FAKE = """#!/bin/sh
# stands in for `python -m m2m.cli capture ... --out DIR`: counts calls, copies the fixture bundle
echo call >> "{calls}"
while [ $# -gt 0 ]; do [ "$1" = "--out" ] && out=$2; shift; done
cp -r "{bundle}" "$out"
"""


@pytest.fixture
def producer(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.delenv("MERLIN_M2M_DIR", raising=False)
    monkeypatch.delenv("MERLIN_MODEL2MLIR", raising=False)
    fake = tmp_path / "python"
    fake.write_text(FAKE.format(calls=tmp_path / "calls", bundle=BUNDLE))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return fake


def test_the_second_study_reuses_the_published_capture(tmp_path, producer):
    design = load_design(ROOT / "examples" / "designs" / "gemmini" / "spec")
    try:
        first = capture_workload(design, "resnet50", "matmul", producer, [], tmp_path / "a")
    except ValueError as exc:  # the fixture bundle must match the application's roster
        pytest.skip(f"fixture bundle does not fit the gemmini resnet50 workload: {exc}")
    second = capture_workload(design, "resnet50", "matmul", producer, [], tmp_path / "b")
    assert (tmp_path / "calls").read_text().count("call") == 1
    payloads = [p for p in (first / "bundle").rglob("*") if p.is_file() and p.stat().st_size]
    assert payloads and all(os.path.samefile(p, second / "bundle" / p.relative_to(first / "bundle")) for p in payloads)
    assert len([e for e in cache.entries() if e.area == "bundles"]) == 1
