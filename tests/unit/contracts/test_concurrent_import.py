"""An unrelated import can be between two finders while a design finishes loading."""

import shutil
import sys

from merlin.common.paths import repo_root
from merlin.contracts.authored import _call_bundled


def test_design_cleanup_preserves_an_inflight_grader_import(tmp_path):
    root = tmp_path / "spec"
    source = repo_root() / "examples/designs/gemmini/spec"
    shutil.copytree(source, root, ignore=shutil.ignore_patterns("__pycache__"))
    entry = root / "__init__.py"
    entry.write_text(
        entry.read_text() + "\n"
        "import sys\n"
        "def in_flight():\n"
        "    finders = iter(sys.meta_path)\n"
        "    next(finders)\n"
        "    return finders\n"
    )
    expected = list(sys.meta_path)
    pending, _ = _call_bundled(root, "in_flight")
    assert list(pending) == expected
    assert sys.meta_path == expected
