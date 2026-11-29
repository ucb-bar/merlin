"""Prompts live in files; each role is told about exactly the tools it is granted."""

import pytest

from merlin.agent import prompts
from merlin.agent.experiments import resolve
from merlin.agent.nodes.tools import TOOLS, Transport
from merlin.agent.subagents import AUTHOR, REVIEWER, ROLES


def test_every_role_and_every_merlin_tool_has_its_prompt_file():
    for role in ROLES:
        assert (prompts.ROOT / "roles" / f"{role}.md").is_file()
    for tool in TOOLS.values():
        if tool.transport is Transport.BROKER:
            assert prompts.tool_guide(tool.name), f"write prompts/tools/{tool.name}.md"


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
    assert "## design" in text and "## cca" in text and "`cca_lift(" in text
    assert "## circt" not in text  # EL3 does not grant it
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
