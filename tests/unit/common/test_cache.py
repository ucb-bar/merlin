"""The shared store: objects, entries, deduplication, pins, leases and gc (merlin.common.cache)."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from merlin.common import cache, cache_cli

BIG = 1 << 20  # the default LINK_MIN


@pytest.fixture(autouse=True)
def _root(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv(cache.SHA256_ENV, raising=False)
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "sims_paths", lambda: [])


def _big(path, fill=b"w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fill * BIG)
    return path


def test_identical_files_are_stored_once_and_reach_copies_as_links(tmp_path):
    a, b = _big(tmp_path / "a.bin"), _big(tmp_path / "b.bin")
    assert cache.store(a) == cache.store(b)
    obj = cache.store(a)
    assert obj.stat().st_mode & 0o222 == 0 and a.stat().st_nlink == 1  # copied in, the source untouched
    dest = tmp_path / "x" / "copy.bin"
    assert cache.link(obj, dest) and os.path.samefile(obj, dest)


def test_copy_tree_links_large_files_and_copies_small_ones(tmp_path):
    src = tmp_path / "ws"
    _big(src / "weights.bin")
    (src / "kernel.c").write_text("int x;")
    (src / "link").symlink_to("kernel.c")
    one, two = cache.copy_tree(src, tmp_path / "r1"), cache.copy_tree(src, tmp_path / "r2")
    assert os.path.samefile(one / "weights.bin", two / "weights.bin")  # the second round costs no space
    assert (one / "kernel.c").stat().st_nlink == 1 and os.access(one / "kernel.c", os.W_OK)
    assert (one / "link").is_symlink()
    (src / "weights.bin").write_bytes(b"v" * BIG)  # the workspace changes; the snapshot does not
    assert (one / "weights.bin").read_bytes()[:1] == b"w"


def test_dedupe_frees_duplicate_bytes_and_counts_them_in_a_dry_run(tmp_path):
    d = tmp_path / "runs"
    for name in ("r1/w.bin", "r2/w.bin", "r3/w.bin"):
        _big(d / name)
    _big(d / "r3/other.bin", b"o")
    planned = cache.dedupe(d, dry_run=True)
    assert (planned.files, planned.bytes_saved) == (4, 2 * BIG)
    assert all((d / n).stat().st_nlink == 1 for n in ("r1/w.bin", "r2/w.bin"))  # a dry run changes nothing
    done = cache.dedupe(d)
    assert done.bytes_saved == 2 * BIG
    assert os.path.samefile(d / "r1/w.bin", d / "r3/w.bin") and (d / "r1/w.bin").read_bytes() == b"w" * BIG
    assert cache.dedupe(d).already == 4


def test_generated_artifacts_share_bytes_and_replace_without_mutating_previous_paths(tmp_path):
    source = tmp_path / "run-a/window.bin"
    other = tmp_path / "run-b/window.bin"
    cache.write_artifact(source, b"shared", threshold=1)
    cache.write_artifact(other, b"shared", threshold=1)
    assert source.samefile(other)
    assert source.stat().st_mode & 0o222 == 0
    cache.write_artifact(source, b"updated", threshold=1)
    assert other.read_bytes() == b"shared"
    assert source.read_bytes() == b"updated"


def test_file_and_byte_publishers_share_the_winning_inode(tmp_path, monkeypatch):
    source = _big(tmp_path / "source")
    from_file, from_bytes = tmp_path / "from-file", tmp_path / "from-bytes"
    ready = Barrier(2, timeout=5)
    publish = cache._publish_object

    def simultaneous_publish(staging, target):
        ready.wait()
        publish(staging, target)

    monkeypatch.setattr(cache, "_publish_object", simultaneous_publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        copied = pool.submit(cache.place, source, from_file)
        generated = pool.submit(cache.write_artifact, from_bytes, source.read_bytes())
        assert copied.result().samefile(generated.result())
    # Replacing a path with a link to its own inode must also clear the staging name.
    cache.write_artifact(from_bytes, source.read_bytes())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "from-bytes", "from-file", "source"]


def test_publish_is_atomic_and_read_only_and_memo_builds_once(tmp_path):
    calls = []

    def build(directory):
        calls.append(directory)
        _big(directory / "corpus.bin")
        (directory / "index.json").write_text("{}")

    first = cache.memo("tests", "gemmini", {"seed": 1}, build)
    again = cache.memo("tests", "gemmini", {"seed": 1}, build)
    assert first == again and len(calls) == 1 and first.name == cache.key("gemmini", {"seed": 1})
    assert json.loads((first / cache.ENTRY).read_text())["inputs"] == {"seed": 1}
    assert not os.access(first / "index.json", os.W_OK)
    assert not [p for p in first.parent.iterdir() if p.name.startswith(".")]  # no staging left behind
    copy = cache.materialize(first, tmp_path / "use")
    assert os.path.samefile(copy / "corpus.bin", first / "corpus.bin") and not (copy / cache.ENTRY).exists()


def test_gc_removes_least_recently_used_entries_but_keeps_pins_and_leases(tmp_path):
    def entry(label, age):
        path = cache.memo("builds", label, {}, lambda d: _big(d / "f.bin", label[0].encode()))
        stamp = time.time() - age
        os.utime(path / cache.USED, (stamp, stamp))
        return path

    old, pinned, held, fresh = entry("old", 900), entry("pinned", 800), entry("held", 700), entry("fresh", 1)
    cache.pin(pinned)
    with cache.lease([held / "f.bin"], "a running experiment"):
        dry = cache.gc(older_than_s=60, dry_run=True)
        assert [r["key"] for r in dry.removed] == [old.name] and old.exists()
        plan = cache.gc(older_than_s=60)
    assert not old.exists() and pinned.exists() and held.exists() and fresh.exists()
    assert {r["key"] for r in plan.kept} == {pinned.name, held.name}
    assert plan.objects_removed == 1  # the old entry's object had no other link
    assert cache.gc(max_bytes=0).removed  # the lease ended: held (and fresh) go when the cap is zero
    assert pinned.exists()


def test_a_registered_tree_is_found_but_never_moved_or_deleted(tmp_path):
    build = _big(tmp_path / "builds" / "spike-timing" / "spike").parent
    entry = cache.register("builds", cache.key("spike-timing", {"commit": "615306cf"}), build, inputs={"commit": "x"})
    assert entry.is_symlink() and entry.resolve() == build.resolve() and cache.root() / "builds" in cache.search_roots()
    (found,) = cache.entries()
    assert found.registered and found.size == 0 and found.inputs == {"commit": "x"}
    assert not cache.gc(max_bytes=0).removed  # it takes no space in the store, so a size limit keeps it
    cache.gc(older_than_s=-1)
    assert not entry.exists() and (build / "spike").is_file()  # only the index went


def test_the_default_root_is_cached_under_the_out_root(tmp_path, monkeypatch):
    monkeypatch.delenv(cache.ROOT_ENV)
    monkeypatch.setenv("MERLIN_OUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setattr(cache, "config_env", lambda k: os.environ.get(k))
    assert cache.root() == tmp_path / "out" / "cached"


def test_env_points_tools_at_the_cache_but_never_overrides_a_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_CACHE_DIR", "/elsewhere/uv")
    found = cache.env()
    assert found["UV_CACHE_DIR"] == "/elsewhere/uv"
    assert found["HF_HOME"] == str(tmp_path / "cache" / "models" / "huggingface")
    assert found["UV_LINK_MODE"] == "hardlink"


def test_du_counts_a_linked_file_once(tmp_path):
    cache.copy_tree(_big(tmp_path / "ws" / "w.bin").parent, tmp_path / "r1")
    cache.publish("weights", "w", tmp_path / "ws")
    sizes = cache.du()
    assert sizes["objects"] >= BIG and sizes["weights"] < BIG


def test_cli_sizes_parse():
    assert cache_cli._size("200G") == 200 << 30 and cache_cli._size("512m") == 512 << 20
