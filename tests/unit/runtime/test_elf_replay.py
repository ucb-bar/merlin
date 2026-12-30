from contextlib import nullcontext
from types import SimpleNamespace

from merlin.common import cache
from merlin.runtime import elf


def test_replay_with_relative_output_can_open_elf_from_engine_directory(tmp_path, monkeypatch):
    class Engine:
        name = "test"
        fidelity = "functional"

        def hold(self, *, label):
            return nullcontext()

        def execute(self, tools, jobs, timeout):
            (job,) = jobs
            with monkeypatch.context() as context:
                context.chdir(job.dest)
                assert job.elf.read_bytes() == b"saved executable"
            job.outcome.passed = True

    monkeypatch.chdir(tmp_path)
    executable = tmp_path / "program.elf"
    executable.write_bytes(b"saved executable")
    monkeypatch.setattr(elf, "select", lambda *args, **kwargs: SimpleNamespace(engine=Engine(), engine_build={}))
    report = elf.replay_elf(executable, "gemmini", ["test"], "out/replay")
    assert report["runs"][0]["passed"]


def test_large_replays_share_immutable_elf_bytes(tmp_path, monkeypatch):
    executable = tmp_path / "program.elf"
    executable.write_bytes(b"shared executable")
    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "LINK_MIN", 1)

    def execute(tools, jobs, timeout):
        (job,) = jobs
        assert job.elf.read_bytes() == executable.read_bytes()
        job.outcome.passed = True

    def choice(target, *, engine, **kwargs):
        selected = SimpleNamespace(name=engine, fidelity="functional", hold=lambda **kw: nullcontext(), execute=execute)
        return SimpleNamespace(engine=selected, engine_build={})

    monkeypatch.setattr(elf, "select", choice)
    out = tmp_path / "replay"
    report = elf.replay_elf(executable, "gemmini", ["a", "b"], out)
    first, second = (out / name / executable.name for name in ("a", "b"))
    assert first.samefile(second) and not executable.samefile(first)
    assert first.stat().st_mode & 0o222 == 0
    assert all(row["passed"] for row in report["runs"])
