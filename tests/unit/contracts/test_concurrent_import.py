"""An unrelated import can be between two finders while a design finishes loading."""

import sys

from merlin.contracts.authored import _call_bundled


def test_design_cleanup_preserves_an_inflight_grader_import(tmp_path):
    root = tmp_path / "spec"
    root.mkdir()
    (root / "__init__.py").write_text(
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
