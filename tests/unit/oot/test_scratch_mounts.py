"""Avoid nested writable mounts while preserving isolation for separate outputs."""

from merlin.oot.repository.driver import CompileSandbox, _own_folders


def test_scratch_mount_covers_only_its_descendants(tmp_path):
    scratch = tmp_path / "build"
    jail = CompileSandbox((), (scratch,))
    with _own_folders(jail, {"out": scratch / "compiled"}) as inner:
        assert inner.writable == (scratch,)
    sibling = tmp_path / "build-other"
    with _own_folders(jail, {"out": sibling}) as outer:
        assert outer.writable == (sibling, scratch)
