import shutil
import subprocess
from types import SimpleNamespace

import pytest

from merlin.agent import doctor
from merlin.agent.codex import CodexSettings, create_runner
from merlin.agent.codex.confined import refused


@pytest.mark.parametrize("runner,cli", [("exec", "codex"), ("claude", "claude")])
def test_the_runners_real_sandbox_refuses_what_it_hides(tmp_path, runner, cli):
    if shutil.which(cli) is None:
        pytest.skip(f"{cli} is not installed")
    for name in ("grader/key", "notes.md", "open/data", "workspace/kernel.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("text")
    hidden = [str(tmp_path / name) for name in ("grader", "grader/key", "notes.md")]
    settings = CodexSettings(runner=runner, deny_read=(tmp_path / "grader", tmp_path / "notes.md"),
                             read=(tmp_path / "open",))
    author = create_runner(settings, tmp_path / "workspace", "")
    assert refused(author, [*hidden, str(tmp_path / "open"), str(tmp_path / "open/data")]) == set(hidden)


def test_the_doctor_asks_the_sandbox_of_a_claude_author(tmp_path):
    if shutil.which("claude") is None:
        pytest.skip("claude is not installed")
    (tmp_path / "grader").mkdir()
    (tmp_path / "grader/key").write_text("text")
    config = SimpleNamespace(private_inputs=(tmp_path / "grader",), tool_inputs=(), inputs={}, baseline_receipts=None,
                             comparison_baseline=None, execution_receipts=None, native_target=None, oot=None, codex=CodexSettings(runner="claude"))
    assert doctor._sandbox_hides_inputs(config, (tmp_path / "grader",)).status == "ok"
    leaked = doctor._sandbox_hides_inputs(config, ())
    assert leaked.status == "fail" and leaked.detail.startswith("readable")


def test_a_try_that_does_not_run_gives_no_answer(tmp_path):
    for runner in ("exec", "claude"):
        for command in ("false", str(tmp_path / "missing")):
            author = create_runner(CodexSettings(runner=runner, command=(command,)), tmp_path, "")
            with pytest.raises((OSError, subprocess.SubprocessError)):
                refused(author, [str(tmp_path / "missing")])
