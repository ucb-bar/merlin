"""A remembered digest must never outlive the bytes it describes."""

import os
import time

import pytest

from merlin.common import stat_memo
from merlin.common.tree_hash import hash_tree


@pytest.fixture
def tree(tmp_path, monkeypatch):
    stat_memo.clear()
    monkeypatch.setattr(stat_memo, "SETTLED_NS", 0)
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.txt").write_text("one")
    (root / "b.txt").write_text("two")
    time.sleep(0.02)  # file times advance in coarse ticks
    yield root
    stat_memo.clear()


def _edit_keeping_size_and_mtime(root):
    path = root / "a.txt"
    before = path.stat()
    path.write_text("ONE")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


@pytest.mark.parametrize(
    "change",
    [
        _edit_keeping_size_and_mtime,
        lambda root: (root / "c.txt").write_text("new"),
        lambda root: (root / "a.txt").unlink(),
        lambda root: (root / "a.txt").rename(root / "z.txt"),
    ],
    ids=["edit with the same size and mtime", "added file", "removed file", "renamed file"],
)
def test_a_changed_tree_is_hashed_again(tree, change):
    before = hash_tree(tree)
    assert hash_tree(tree) == before
    change(tree)
    after = hash_tree(tree)
    stat_memo.clear()
    assert after == hash_tree(tree)
    assert after["sha256"] != before["sha256"]


def _counted(root, value="value"):
    calls = []

    def read():
        return stat_memo.cached(
            "test", str(root), lambda: stat_memo.tree_signature(root), lambda: calls.append(1) or value
        )

    return read, calls


def test_an_unchanged_tree_is_read_once(tree):
    read, calls = _counted(tree)
    assert read() == read() == "value"
    assert len(calls) == 1


def test_a_link_is_never_remembered(tree, tmp_path):
    (tmp_path / "outside").write_text("x")
    (tree / "link").symlink_to(tmp_path / "outside")
    read, calls = _counted(tree)
    read(), read()
    assert len(calls) == 2


def test_a_file_written_a_moment_ago_is_not_remembered(tree, monkeypatch):
    monkeypatch.setattr(stat_memo, "SETTLED_NS", 60_000_000_000)
    read, calls = _counted(tree)
    read(), read()
    assert len(calls) == 2


def test_a_caller_cannot_change_the_remembered_value(tree):
    read, calls = _counted(tree, {"rows": [1]})
    read()["rows"].append(2)
    read()["rows"].append(3)
    assert read() == {"rows": [1]}
    assert len(calls) == 1
