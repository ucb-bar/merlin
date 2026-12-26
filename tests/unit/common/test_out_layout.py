"""The out/ layout: path helpers, experiment manifests, and ``merlin out`` (ls, du, index, archive, restore, gc)."""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import pytest

from merlin.cli import main
from merlin.common import disk, experiment, out, paths

OLD = time.time() - 40 * 86400


@pytest.fixture
def root(tmp_path, monkeypatch):
    base = tmp_path / "out"
    monkeypatch.setenv("MERLIN_OUT_ROOT", str(base))
    return base


def _age(path: Path, when: float = OLD) -> None:
    """Make everything under ``path`` (and ``path``) look last modified at ``when``."""
    for item in sorted(path.rglob("*"), reverse=True):
        os.utime(item, (when, when), follow_symlinks=False)
    os.utime(path, (when, when))


def _old_run(design="gemmini", name="raw-matmul", label="study", payload=b"x" * 5000) -> Path:
    run = paths.run_dir(design, name, label)
    (run / "result.bin").write_bytes(payload)
    os.link(run / "result.bin", run / "same.bin")
    (run / "outside").symlink_to("/etc/hostname")
    _age(paths.experiment_dir(design, name))
    return run


# ---- paths ------------------------------------------------------------------------------------


def test_every_area_lives_under_the_out_root(root):
    assert paths.out_dir() == root
    helpers = [paths.models_dir(), paths.tools_dir(), paths.experiments_dir(), paths.archive_dir(), paths.scratch_dir()]
    assert helpers == [root / n for n in ("models", "tools", "experiments", "archive", "scratch")]
    assert paths.experiment_dir("gemmini", "compiler") == root / "experiments/gemmini/compiler"
    assert paths.model_dir("tiny_llama", "int8") == root / "models/tiny_llama/int8"
    assert paths.runs_dir() == root / "runs" and paths.build_dir() == root / "build"
    for bad in ("..", "", "a/b", "."):
        with pytest.raises(ValueError):
            paths.experiment_dir(bad, "x")


def test_run_dir_creates_a_unique_timestamped_run(root):
    first = paths.run_dir("gemmini", "compiler", "EL3 cca")
    second = paths.run_dir("gemmini", "compiler", "EL3 cca")
    assert first.is_dir() and second.is_dir() and first != second
    assert first.parent == root / "experiments/gemmini/compiler/runs"
    assert first.name.endswith("-EL3-cca") and second.name.startswith(first.name)
    stamp = first.name.removesuffix("-EL3-cca")
    assert datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").strftime("%Y%m%dT%H%M%SZ") == stamp
    proposed = paths.run_dir("gemmini", "compiler", create=False)
    stamp, dash, ordinal = proposed.name.partition("-")
    assert not proposed.exists() and (not dash or ordinal.isdecimal())
    assert datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").strftime("%Y%m%dT%H%M%SZ") == stamp


def test_reading_a_compressed_log_preserves_the_text_error_handler(tmp_path):
    path = tmp_path / "trace.log"
    path.write_bytes(b"banner\xff\ncommit\n")
    for compressed in (False, True):
        if compressed:
            disk.compress(path)
        with disk.open_text(path, errors="replace") as stream:
            assert list(stream) == ["banner\ufffd\n", "commit\n"]


# ---- experiment manifests ---------------------------------------------------------------------


def test_a_config_names_its_experiment_by_its_folder(tmp_path):
    config = tmp_path / "examples/designs/atlas/experiments/mlp/run.json"
    assert experiment.source_of(config) == ("atlas", "mlp")
    assert experiment.identify(config, "x") == ("atlas", "mlp")
    assert experiment.identify(tmp_path / "loop.json", "requantize") == ("misc", "requantize")
    assert experiment.identify(tmp_path / "loop.json", "r", design="gemmini") == ("gemmini", "r")


def test_start_and_finish_write_the_manifests(root, tmp_path):
    weights = tmp_path / "w.bin"
    weights.write_bytes(b"abc")
    run = experiment.start("gemmini", "compiler", tmp_path / "run.json", {"weights": weights}, label="run")
    (run / "transcript.jsonl").write_text("x" * (disk.EVIDENCE_MIN + 1))
    manifest = json.loads((root / "experiments/gemmini/compiler/experiment.json").read_text())
    assert manifest["design"] == "gemmini" and manifest["last_run"] == run.name
    assert manifest["inputs"]["weights"]["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    record = json.loads((run / "run.json").read_text())
    assert record["status"] == "running" and record["pid"] == os.getpid() and record["command"]
    assert experiment.locate(run) == ("gemmini", "compiler") and experiment.locate(tmp_path) is None
    finished = experiment.finish(run, "done")
    assert finished["status"] == "done" and finished["ended"] and finished["bytes"] > 0
    assert (run / f"transcript.jsonl{disk.suffix()}").exists()  # logs compressed by disk.finish_run
    experiment.start("gemmini", "compiler", run=run)
    assert json.loads((run / "run.json").read_text())["resumed"]


def test_latest_finds_the_newest_run_by_label_and_status(root):
    a = experiment.start("d", "e", label="study")
    experiment.finish(a, "done")
    b = experiment.start("d", "e", label="run")
    assert experiment.latest("d", "e") == b
    assert experiment.latest("d", "e", "study") == a
    assert experiment.latest("d", "e", "study", unfinished=True) is None
    assert experiment.latest("d", "e", "run", unfinished=True) == b


def test_recording_marks_a_failed_run_and_ignores_runs_elsewhere(root, tmp_path):
    run = paths.run_dir("d", "e", "run")
    with pytest.raises(RuntimeError), experiment.recording(run):
        raise RuntimeError("boom")
    record = json.loads((run / "run.json").read_text())
    assert record["status"] == "failed" and "boom" in record["detail"]
    with experiment.recording(tmp_path / "elsewhere") as outcome:
        outcome["status"] = "solved"
    assert not (tmp_path / "elsewhere" / "run.json").exists()


# ---- merlin out -------------------------------------------------------------------------------


def test_ls_and_du_describe_the_tree(root, capsys):
    run = _old_run()
    (root / "cached").mkdir()
    os.link(run / "result.bin", root / "cached" / "object")
    (root / "frontend").mkdir()
    assert main(["out", "ls", "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert (row["design"], row["name"], row["runs"], row["status"]) == ("gemmini", "raw-matmul", 1, "unrecorded")
    sizes = out.du()
    assert list(sizes)[:2] == ["cached", "experiments"] and not sizes["frontend"]["known"]
    assert sizes["cached"]["files"] == 1 and sizes["experiments"]["files"] == 0  # the shared inode counts once
    assert main(["out", "du"]) == 0
    assert "(not in the layout)" in capsys.readouterr().out


def test_index_writes_a_readable_summary(root, capsys):
    _old_run()
    (paths.model_dir("tiny_llama", "int8") / "bundle").mkdir(parents=True)
    (paths.tools_dir() / "circt" / "gemmini").mkdir(parents=True)
    assert main(["out", "index"]) == 0
    text = (root / "INDEX.md").read_text()
    assert "`gemmini/raw-matmul`" in text and "`tiny_llama/int8`" in text and "`circt/gemmini`" in text


def test_archive_verifies_then_leaves_a_stub_and_restore_brings_it_back(root, capsys):
    run = _old_run()
    exp = run.parent.parent
    assert main(["out", "archive", "gemmini/raw-matmul", "--dry-run"]) == 0
    assert "would archive" in capsys.readouterr().out and run.is_dir()
    assert main(["out", "archive", "gemmini/raw-matmul"]) == 0
    archive = root / "archive" / out.archive_name("gemmini", "raw-matmul")
    assert archive.is_file() and sorted(p.name for p in exp.iterdir()) == ["ARCHIVED.json"]
    if archive.suffix == ".zst":
        assert archive.read_bytes().startswith(bytes.fromhex("28b52ffd"))
    stub = json.loads((exp / "ARCHIVED.json").read_text())
    [row] = out.archive_rows()
    assert row["sha256"] == stub["sha256"] and row["source"] == "experiments/gemmini/raw-matmul"
    assert [e.status for e in out.experiments()] == ["archived"]
    assert main(["out", "restore", "gemmini/raw-matmul"]) == 0
    assert (run / "result.bin").read_bytes() == b"x" * 5000 and not archive.exists()
    assert os.path.samestat((run / "result.bin").stat(), (run / "same.bin").stat())  # hard links stay links
    assert os.readlink(run / "outside") == "/etc/hostname"  # a symlink is packed as a link, never followed
    assert [r["event"] for r in out.archive_rows()] == ["archived", "restored"]


def test_archive_older_runs_one_by_one(root, capsys):
    old = _old_run()
    new = paths.run_dir("gemmini", "raw-matmul", "run")
    assert main(["out", "archive", "gemmini/raw-matmul", "--older-than", "7"]) == 0
    assert sorted(p.name for p in old.iterdir()) == ["ARCHIVED.json"] and new.is_dir()
    assert (root / "archive" / out.archive_name("gemmini", "raw-matmul", old.name)).is_file()
    assert "skipped" in capsys.readouterr().out
    assert main(["out", "restore", f"gemmini/raw-matmul/{old.name}", "--keep"]) == 0
    assert (old / "result.bin").is_file()
    assert (root / "archive" / out.archive_name("gemmini", "raw-matmul", old.name)).is_file()


def test_archive_refuses_recent_held_immutable_and_linked_targets(root, monkeypatch, capsys):
    fresh = experiment.start("d", "fresh", label="run")
    experiment.finish(fresh, "done")
    assert main(["out", "archive", "d/fresh"]) == 1
    assert "modified" in capsys.readouterr().err and fresh.is_dir()
    assert main(["out", "archive", "d/fresh", "--force"]) == 0  # --force waives only the 2-hour rule

    run = _old_run("d", "held")
    with (run / "result.bin").open("rb"):
        assert main(["out", "archive", "d/held", "--force"]) == 1
        assert f"pid {os.getpid()}" in capsys.readouterr().err
    assert (run / "result.bin").is_file()

    run = _old_run("d", "frozen")
    with monkeypatch.context() as patched:
        patched.setattr(out, "immutable", lambda path: [path / "result.bin"])
        assert main(["out", "archive", "d/frozen", "--force"]) == 1
    assert "immutable" in capsys.readouterr().err and (run / "result.bin").is_file()

    elsewhere = root.parent / "elsewhere"
    (elsewhere / "runs").mkdir(parents=True)
    paths.experiments_dir().joinpath("d").mkdir(parents=True, exist_ok=True)
    paths.experiment_dir("d", "linked").symlink_to(elsewhere)
    assert main(["out", "archive", "d/linked", "--force"]) == 1
    assert "symlink" in capsys.readouterr().err and (elsewhere / "runs").is_dir()


def test_a_running_run_is_never_archived(root, capsys):
    run = _old_run("d", "busy")
    record = {"status": "running", "pid": os.getpid(), "host": __import__("socket").gethostname()}
    (run / "run.json").write_text(json.dumps(record))
    assert main(["out", "archive", "d/busy", "--force"]) == 1
    assert "is running" in capsys.readouterr().err


def test_restore_refuses_a_changed_archive_or_a_reused_place(root, capsys):
    run = _old_run()
    assert main(["out", "archive", "gemmini/raw-matmul"]) == 0
    archive = root / "archive" / out.archive_name("gemmini", "raw-matmul")
    (run.parent.parent / "new-data").write_text("x")
    assert main(["out", "restore", archive.name]) == 1
    assert "holds data again" in capsys.readouterr().err
    (run.parent.parent / "new-data").unlink()
    with archive.open("ab") as f:
        f.write(b"tampered")
    assert main(["out", "restore", archive.name]) == 1
    assert "sha256" in capsys.readouterr().err and archive.is_file()


def test_gc_removes_old_scratch_and_empty_dirs_and_only_reports_idle_experiments(root, capsys):
    old = paths.scratch_dir() / "old"
    old.mkdir(parents=True)
    (old / "f").write_text("x")
    _age(old)
    fresh = paths.scratch_dir() / "fresh"
    fresh.mkdir()
    empty = paths.experiments_dir() / "d" / "gone" / "runs"
    empty.mkdir(parents=True)
    _age(paths.experiments_dir() / "d")
    new_run = paths.run_dir("d", "starting", "run")  # empty, but just created: kept
    (root / "cached" / "e").mkdir(parents=True)
    _age(root / "cached")
    idle = _old_run()
    assert main(["out", "gc", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert old.exists() and "would remove" in text and "merlin out archive gemmini/raw-matmul" in text
    assert main(["out", "gc"]) == 0
    assert not old.exists() and fresh.exists() and not empty.exists() and new_run.is_dir()
    assert (root / "cached" / "e").is_dir() and idle.is_dir()  # never cached/, never an experiment


def test_gc_keeps_scratch_a_process_holds(root, capsys):
    held = paths.scratch_dir() / "held"
    held.mkdir(parents=True)
    (held / "f").write_text("x")
    _age(held)
    with (held / "f").open():
        assert main(["out", "gc"]) == 0
    assert held.exists() and "kept" in capsys.readouterr().out


def test_the_guard_reports_archive_candidates_when_space_is_low(root, monkeypatch, caplog):
    _old_run()
    monkeypatch.setenv("MERLIN_MIN_FREE", "1G")
    monkeypatch.setattr(disk, "free_bytes", lambda path: int(1.5 * (1 << 30)))
    with caplog.at_level(logging.WARNING, logger="merlin.common.disk"):
        assert disk.guard(root) == int(1.5 * (1 << 30))
    assert "archive candidate: gemmini/raw-matmul" in caplog.text
    assert paths.experiment_dir("gemmini", "raw-matmul").joinpath("runs").is_dir()  # reported, not archived
    caplog.clear()
    monkeypatch.setattr(disk, "free_bytes", lambda path: 10 << 30)
    with caplog.at_level(logging.WARNING, logger="merlin.common.disk"):
        disk.guard(root)
    assert "archive candidate" not in caplog.text


def test_optional_checkout_environment_can_be_hidden_from_compiler(monkeypatch):
    def blocked(path):
        raise PermissionError(path)

    monkeypatch.setattr(paths, "read_dotenv", blocked)
    monkeypatch.delenv("MERLIN_OPTIONAL_LOOKUP", raising=False)
    paths._dotenv.cache_clear()
    try:
        assert paths.env("MERLIN_OPTIONAL_LOOKUP", "fallback") == "fallback"
        monkeypatch.setenv("MERLIN_OPTIONAL_LOOKUP", "explicit")
        assert paths.env("MERLIN_OPTIONAL_LOOKUP") == "explicit"
    finally:
        paths._dotenv.cache_clear()
