"""A workload capture is captured once and linked into every later study (merlin.compiler.quantization.workload + the cache)."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.common import cache
from merlin.contracts.io import load_design
from merlin.compiler.quantization.workload import capture_workload

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "tests" / "fixtures" / "frontend" / "int8"
# The producer stands in for the external model2MLIR process. Its numerical
# payload is the fixture; only the declared request and cache identity are tested here.
FAKE = """#!{python}
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
Path({calls!r}).open("a").write("call\\n")
out = Path(args[args.index("--out") + 1])
shutil.copytree({bundle!r}, out)
selected = Path(args[args.index("--recipe") + 1]).read_text()
(out / "recipe.json").write_text(selected)
manifest = json.loads((out / "bundle.json").read_text())
manifest["workload"]["name"] = args[args.index("capture") + 1]
manifest["quantization"]["recipe"]["sha256"] = json.loads(selected)["recipe_sha256"]
(out / "bundle.json").write_text(json.dumps(manifest))
"""


@pytest.fixture
def producer(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.delenv("MERLIN_M2M_DIR", raising=False)
    fake = tmp_path / "python"
    fake.write_text(FAKE.format(python=sys.executable, calls=str(tmp_path / "calls"), bundle=str(BUNDLE)))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return fake


def test_the_second_study_reuses_the_published_capture(tmp_path, producer):
    design = load_design(ROOT / "examples" / "designs" / "gemmini" / "spec")
    first = capture_workload(design, "resnet50", "matmul", producer, [], tmp_path / "a")
    second = capture_workload(design, "resnet50", "matmul", producer, [], tmp_path / "b")
    assert (tmp_path / "calls").read_text().count("call") == 1
    payloads = [p for p in (first / "bundle").rglob("*") if p.is_file() and p.stat().st_size]
    assert payloads and all(os.path.samefile(p, second / "bundle" / p.relative_to(first / "bundle")) for p in payloads)
    assert len([e for e in cache.entries() if e.area == "bundles"]) == 1


def test_capture_validates_before_publishing_and_on_reuse(tmp_path, producer):
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    source = producer.read_text()
    producer.write_text(source.replace('json.loads(selected)["recipe_sha256"]', '"wrong"'))
    with raises(ValueError, contains="digest"):
        capture_workload(design, "resnet50", "matmul", producer, [], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    assert not [entry for entry in cache.entries() if entry.area == "bundles"]
    producer.write_text(source)
    result = capture_workload(design, "resnet50", "matmul", producer, [], tmp_path / "ok", quant_format="W4A4")
    recipe = json.loads((result / "recipe.json").read_text())
    assert recipe["epilogue"]["exits"] == {"accumulator": True, "requant": False}
    # materialize() hard-links cache payloads into this study.
    payload = result / "bundle/recipe.json"
    payload.chmod(payload.stat().st_mode | stat.S_IWUSR)
    payload.write_text("{}")
    with raises(ValueError, contains="selected recipe"):
        capture_workload(design, "resnet50", "matmul", producer, [], tmp_path / "stale", quant_format="W4A4")
    assert not (tmp_path / "stale").exists()
