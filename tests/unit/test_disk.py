"""Run disk use: compressing a finished run's evidence, reading it back, and the launch guard."""

import gzip
import os

import pytest

from tests.assertions import raises

from merlin.common import cache, disk


def test_sizes_parse_like_the_cache_cli():
    assert disk.size("200G") == 200 << 30 and disk.size("1.5T") == int(1.5 * (1 << 40))
    assert disk.size("512m") == 512 << 20 and disk.size("0") == 0 and disk.size("10 KiB") == 10 << 10
    with pytest.raises(ValueError):
        disk.size("lots")


def test_compress_replaces_the_file_and_reads_back_transparently(tmp_path):
    log = tmp_path / "events.raw.jsonl"
    log.write_text('{"seq": 1}\n' * 5000)
    target, before, after = disk.compress(log)
    assert not log.exists() and target.name == "events.raw.jsonl" + disk.suffix()
    assert before == 11 * 5000 and after < before // 10
    assert disk.resolve(log) == target and disk.read_text(log) == '{"seq": 1}\n' * 5000
    if target.suffix == ".zst":
        assert target.read_bytes().startswith(bytes.fromhex("28b52ffd"))


def test_compressing_again_appends_so_a_resumed_run_loses_nothing(tmp_path):
    log = tmp_path / "broker.jsonl"
    log.write_text("first\n")
    disk.compress(log)
    log.write_text("second\n")
    disk.compress(log)
    assert disk.read_text(log) == "first\nsecond\n"


def test_a_gzip_file_reads_back_on_any_interpreter(tmp_path):
    with gzip.open(tmp_path / "x.log.gz", "wt") as f:
        f.write("hello\n")
    assert disk.read_text(tmp_path / "x.log") == "hello\n"
    (tmp_path / "plain.log").write_text("plain\n")
    assert disk.read_text(tmp_path / "plain.log") == "plain\n"


def test_legacy_zst_named_gzip_log_can_be_read_and_appended(tmp_path, monkeypatch):
    log = tmp_path / "events.jsonl"
    target = log.with_suffix(".jsonl.zst")
    target.write_bytes(gzip.compress(b"first\n"))
    monkeypatch.setattr(disk, "suffix", lambda: ".zst")
    assert disk.read_text(log) == "first\n"
    log.write_text("second\n")
    disk.compress(log)
    assert gzip.decompress(target.read_bytes()) == b"first\nsecond\n"


def test_finish_run_compresses_large_logs_only(tmp_path):
    run = tmp_path / "run"
    (run / "rounds" / "001" / "turn").mkdir(parents=True)
    big = run / "rounds" / "001" / "turn" / "events.raw.jsonl"
    big.write_text("x" * (disk.EVIDENCE_MIN + 1))
    small = run / "broker" / "agent.jsonl"
    small.parent.mkdir()
    small.write_text("small\n")
    state = run / "state.json"
    state.write_text("{" + " " * disk.EVIDENCE_MIN + "}")  # records Merlin reads back stay as they are
    shared = run / "linked.log"
    shared.write_text("y" * (disk.EVIDENCE_MIN + 1))
    os.link(shared, tmp_path / "other-link")  # a cache object's link: never rewritten
    result = disk.finish_run(run)
    assert result.files == 1 and result.saved > 0
    assert not big.exists() and disk.read_text(big) == "x" * (disk.EVIDENCE_MIN + 1)
    assert small.exists() and state.exists() and shared.exists()
    assert disk.finish_run(tmp_path / "missing").files == 0


def test_the_guard_refuses_a_full_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(disk, "report_archive_candidates", lambda: [])
    monkeypatch.setenv(disk.MIN_FREE_ENV, "1000T")
    with raises(disk.DiskFull, contains="MERLIN_MIN_FREE"):
        disk.guard(tmp_path / "not-yet" / "run", what="test run")
    with pytest.raises(disk.DiskFull):
        disk.check_free(tmp_path, cap=disk.size("1000T"))
    assert disk.check_free(tmp_path, cap=1) > 0  # a grading run's floor caps the requirement
    monkeypatch.setenv(disk.MIN_FREE_ENV, "0")
    assert disk.guard(tmp_path / "not-yet" / "run") > 0


def test_the_guard_keeps_the_cache_within_its_budget(tmp_path, monkeypatch):
    for i in range(3):
        source = tmp_path / f"entry{i}"
        source.mkdir()
        (source / "blob").write_bytes(bytes([i]) * (64 << 10))
        cache.publish("tests", cache.key("t", i), source)
    assert len(cache.entries()) == 3
    monkeypatch.setenv(disk.BUDGET_ENV, "100K")
    freed = disk.keep_cache_in_budget()
    assert freed > 0 and len(cache.entries()) == 1
    monkeypatch.setenv(disk.BUDGET_ENV, "0")  # 0 turns the budget off
    assert disk.keep_cache_in_budget() == 0


def test_a_grading_run_on_a_full_disk_is_a_grader_error(tmp_path, monkeypatch, capsys):
    from merlin.oot import cli
    from merlin.oot.grading import run as execution

    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls: object()))
    monkeypatch.setattr(disk, "free_bytes", lambda path: 1 << 30)  # 1 GiB free, under the 10G grading floor
    monkeypatch.setenv(disk.MIN_FREE_ENV, "200G")
    assert cli.main(["run", str(tmp_path), "--verdict", "--out", str(tmp_path / "out")]) == 2
    assert "refusing to start merlin oot run" in capsys.readouterr().err


def test_agent_launch_avoids_archive_scan_without_weakening_free_space_guard(tmp_path, monkeypatch):
    reports = []
    monkeypatch.setattr(disk, "report_archive_candidates", lambda: reports.append(1))
    monkeypatch.setattr(disk, "keep_cache_in_budget", lambda: 0)
    monkeypatch.setattr(disk, "min_free", lambda: 100)
    monkeypatch.setattr(disk, "free_bytes", lambda path: 150)
    assert disk.guard(tmp_path, suggest_archives=False) == 150
    assert reports == []
    monkeypatch.setattr(disk, "free_bytes", lambda path: 99)
    with pytest.raises(disk.DiskFull):
        disk.guard(tmp_path, suggest_archives=False)
    assert reports == [1]
