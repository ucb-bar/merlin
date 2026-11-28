"""Native execution of prepared programs on the host CPU with upstream MLIR and LLVM."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from merlin.api import load_bundle, prepare
from merlin.infra.artifacts import file_sha256
from merlin.infra.toolchains import ToolNotFound, resolve
from merlin.verification.native import native_check

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "frontend"

try:
    for _tool in ("mlir-opt", "mlir-translate", "clang"):
        resolve(_tool)
except ToolNotFound as missing:  # pragma: no cover - depends on the machine
    pytest.skip(f"native execution needs {missing}", allow_module_level=True)


@pytest.mark.parametrize("fixture", ["fp32", "int8", "session-int8"])
def test_native_execution_matches_the_capture(fixture, tmp_path):
    bundle = load_bundle(FIXTURES / fixture)
    for program in prepare(bundle):
        report = native_check(bundle.path, program.name, program.prepared_text, tmp_path / program.name)
        assert report["ok"], report
        assert report["execution_s"]["runs"] == 3 and report["execution_s"]["median"] >= 0
        assert (tmp_path / program.name / f"{program.name}.so").is_file()
        if program.census["received"]["quantize_ops"]:
            assert report["anchored"]["quantizes"] == program.census["received"]["quantize_ops"]


def test_anchored_native_check_rejects_a_wrong_quantize_golden(tmp_path):
    import json

    root = tmp_path / "bundle"
    shutil.copytree(FIXTURES / "int8", root)
    manifest = json.loads((root / "bundle.json").read_text())
    path = root / manifest["programs"][0]["dir"] / "quantize_goldens.npz"
    with np.load(path) as data:
        goldens = {key: data[key] for key in data.files}
    goldens["q0"] = np.clip(goldens["q0"].astype(np.int16) + 5, -128, 127).astype(np.int8)
    np.savez(path, **goldens)
    manifest["programs"][0]["files"]["quantize_goldens.npz"]["sha256"] = file_sha256(path)
    (root / "bundle.json").write_text(json.dumps(manifest))
    (program,) = prepare(load_bundle(root))
    report = native_check(root, program.name, program.prepared_text, tmp_path / "native")
    assert not report["ok"] and report["anchored"]["flipped"][0]["max_code_difference"] > 1
