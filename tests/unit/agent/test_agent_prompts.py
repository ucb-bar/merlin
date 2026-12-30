"""Prompts live in files; each role is told about exactly the tools it is granted."""

import shutil
from pathlib import Path

import pytest

from merlin import library
from merlin.agent import prompts
from merlin.agent.experiments import resolve
from merlin.agent.nodes.tools import TOOLS, Transport
from merlin.agent.subagents import AUTHOR, REVIEWER, ROLES

EXPERIMENTS = Path(__file__).resolve().parents[3] / "examples/experiments/gemmini/functional"


def test_every_role_and_every_merlin_tool_has_its_prompt_file():
    for role in ROLES:
        assert (prompts.ROOT / "roles" / f"{role}.md").is_file()
    for tool in TOOLS.values():
        if tool.transport is Transport.BROKER:
            assert prompts.tool_guide(tool.name), f"write prompts/tools/{tool.name}.md"


def test_shared_prompts_leave_pass_selection_to_the_design_and_measurements():
    # The broker filters the catalog by capabilities. A static example bypasses that filter.
    entries = library.catalog()
    for path in prompts.ROOT.rglob("*.md"):
        text = path.read_text()
        named = [entry for entry in entries if entry in text]
        assert not named, (path, named)


def test_placeholders_are_strict():
    assert prompts.render("turns/task", task="do it") == "# Task\n\ndo it"
    with pytest.raises(KeyError):
        prompts.render("turns/task")


def test_level_one_gets_no_tools_section():
    text = AUTHOR.instructions("Use the standard library.", resolve(1).tools)
    assert "# Your role: author" in text and "Tools granted" not in text
    assert text.rstrip().endswith("# Task instructions\n\nUse the standard library.")


def test_granted_tools_bring_their_guides_and_nothing_else():
    text = AUTHOR.instructions("", resolve(3, add=["web_search"]).tools)
    assert "## design" in text and "## circt" in text and "## schedule" in text
    assert "## cca" not in text and "`cca_lift(" not in text
    assert "Codex's built-in `web_search` capability is enabled" in text
    assert prompts.text("tools/_paths") in text


def test_reviewer_is_told_about_no_tools():
    assert "Tools granted" not in REVIEWER.instructions("", resolve(4).tools)


def test_doctor_checks_the_local_mechanisms(tmp_path):
    from merlin.agent import doctor

    names = {c.name: c for c in doctor.run()}
    assert names["Merlin tool broker"].status == "ok" and "design_inspect" in names["Merlin tool broker"].detail
    assert names["graders can import Merlin"].status == "ok"
    assert names["sandbox hides Merlin's source"].status in ("ok", "skip")
    assert names["codex.helpers=3"].status in ("ok", "skip", "fail")  # the default; "fail" without a logged-in CLI
    assert names["cpu allowance"].status == "info" and "3 helper(s)" in names["cpu allowance"].detail
    assert "GRADE" in names["cpu allowance"].detail and "MERLIN_CPU_PRIORITY" in names["cpu allowance"].detail


def test_an_input_that_the_author_cannot_read_in_full_is_a_problem(tmp_path):
    from merlin.agent.architect import input_problem

    spec = tmp_path / "design/spec"
    spec.mkdir(parents=True)
    assert input_problem(spec, (tmp_path / "other",), "exec") is None
    assert "is hidden by" in input_problem(spec, (tmp_path / "design",), "exec")
    assert "does not exist" in input_problem(tmp_path / "missing", (), "exec")
    assert "which is hidden" in input_problem(tmp_path, (spec,), "claude")
    assert input_problem(tmp_path, (spec,), "exec") is None


def test_doctor_proves_the_helper_setting_and_the_cli_pin(tmp_path):
    import sys

    from merlin.agent import doctor
    from merlin.agent.codex.settings import CodexSettings

    # Stands in for `codex`: offers spawn_agent unless the last agents.enabled says false.
    fake = tmp_path / "codex.py"
    fake.write_text(
        "import sys\n"
        "if sys.argv[1:] == ['--version']: print('codex-cli 0.167.1'); sys.exit()\n"
        "last = [a for a in sys.argv if a.startswith('agents.enabled=')][-1:]\n"
        "off = last == ['agents.enabled=false']\n"
        "print('[]' if off else '[\"spawn_agent\", \"There are 3 available concurrency slots\"]')\n"
    )
    command = (sys.executable, str(fake))
    assert doctor._helpers(CodexSettings(command=command, helpers=0)).status == "ok"
    assert doctor._helpers(CodexSettings(command=command)).status == "ok"  # the default: 3 helpers, offered
    assert "3 available concurrency slots" in doctor._helpers(CodexSettings(command=command, helpers=2)).detail
    reenabled = CodexSettings(command=command, helpers=0, config_overrides=("agents.enabled=true",))
    assert doctor._helpers(reenabled).status == "fail"
    assert doctor._cli_version(CodexSettings(command=command, cli_version="0.167.1")).status == "ok"
    assert doctor._cli_version(CodexSettings(command=command, cli_version="0.170.0")).status == "fail"
    assert doctor._cli_version(CodexSettings(command=command)).status == "info"


@pytest.mark.parametrize("config,status", [("run-claude.json", "skip"), ("run.json", "fail")])
def test_doctor_asks_for_the_codex_cli_only_if_the_run_uses_it(monkeypatch, config, status):
    from merlin.agent import doctor

    which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *rest: None if name == "codex" else which(name, *rest))
    assert {check.name: check for check in doctor.run(EXPERIMENTS / config)}["codex CLI"].status == status
