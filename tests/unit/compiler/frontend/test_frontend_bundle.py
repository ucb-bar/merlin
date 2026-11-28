"""Admitting m2m.bundle.v1 bundles: schema, hashes and argument/result binding."""

import json

import numpy as np
import pytest
from conftest import FIXTURES

from merlin.compiler.frontend import BundleError, open_bundle


@pytest.mark.parametrize("fmt", ["fp32", "int8"])
def test_fixture_bundles_are_admitted_with_bound_arguments(fmt):
    bundle = open_bundle(FIXTURES / fmt)
    assert bundle.format == fmt and bundle.workload == "merlin_fixture"
    (program,) = bundle.programs
    kinds = {a.kind for a in program.arguments}
    assert {"input", "parameter"} <= kinds
    inputs = [a for a in program.arguments if a.kind == "input"]
    assert [a.tensor.dtype for a in inputs] == ["f32", "i1"]
    assert [a.tensor.file for a in inputs] == ["inputs.npz", "inputs.npz"]
    assert program.results[0].tensor.shape == (1, 2)
    if fmt == "int8":
        assert any(a.tensor.dtype == "i8" for a in program.arguments)


def test_changed_file_is_refused(bundle_copy):
    root, _ = bundle_copy("fp32")
    np.savez(root / "programs" / "forward" / "outputs.npz", out0=np.zeros((1, 2), np.float32))
    with pytest.raises(BundleError, match="outputs.npz differs from its recorded sha256"):
        open_bundle(root)


def test_declared_argument_must_match_stored_tensor(bundle_copy):
    root, _ = bundle_copy("fp32")
    manifest = json.loads((root / "bundle.json").read_text())
    manifest["programs"][0]["arguments"][0]["shape"] = [9]
    (root / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="argument 0"):
        open_bundle(root)


def test_unknown_schema_and_escaping_directory_are_refused(bundle_copy):
    root, _ = bundle_copy("fp32")
    manifest = json.loads((root / "bundle.json").read_text())
    (root / "bundle.json").write_text(json.dumps({**manifest, "schema": "m2m.bundle.v2"}))
    with pytest.raises(BundleError, match="schema"):
        open_bundle(root)
    manifest["programs"][0]["dir"] = "../elsewhere"
    (root / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="leaves the bundle"):
        open_bundle(root)
