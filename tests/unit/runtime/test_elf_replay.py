from contextlib import nullcontext
from types import SimpleNamespace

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
