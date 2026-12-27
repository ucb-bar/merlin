"""An unrelated import can be between two finders while a design finishes loading."""

import shutil
import sys

from merlin.common.paths import repo_root
from merlin.contracts.authored import _call_bundled


def test_design_cleanup_preserves_an_inflight_grader_import(tmp_path, monkeypatch):
    root = tmp_path / "spec"
    source = repo_root() / "examples/designs/gemmini/spec"
    shutil.copytree(source, root, ignore=shutil.ignore_patterns("__pycache__"))
    from merlin.contracts.assembly import Assembly

    def in_flight(self):
        finders = iter(sys.meta_path)
        next(finders)
        return finders

    monkeypatch.setattr(Assembly, "target", in_flight)
    expected = list(sys.meta_path)
    pending, _ = _call_bundled(root, "target")
    assert list(pending) == expected
    assert sys.meta_path == expected
