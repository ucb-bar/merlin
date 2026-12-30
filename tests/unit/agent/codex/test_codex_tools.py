"""The toolset: Codex config for switches and MCP servers, skill installation, and the record of exposed tools."""

import json
from pathlib import Path

from merlin.agent.codex.overrides import sdk_config
from merlin.agent.codex.runners.exec import CodexExecRunner
from merlin.agent.codex.session import find_session_file, observe
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.tools import SKILLS_DIR, McpServer, Toolset, config_entries, install_skills
from merlin.agent.codex.turn import TurnRequest


def _skill(root: Path, name: str, body: str = "Run it.") -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Does {name}.\n---\n\n{body}\n")
    return path


def test_everything_optional_is_off_by_default():
    entries = dict(config_entries(Toolset()))
    assert entries["web_search"] == "disabled"
    assert entries["features.apps"] is False and entries["features.plugins"] is False
    assert entries["skills.bundled.enabled"] is False
    assert entries["project_doc_max_bytes"] == 0
    assert not any(key.startswith("mcp_servers") for key in entries)


def test_enabling_a_switch_and_adding_an_mcp_server():
    server = McpServer("calc", ("python3", "calc.py"), env={"A": "1"}, tools=("add",))
    entries = dict(config_entries(Toolset(enable=frozenset({"web_search", "project_docs"}), mcp=(server,))))
    assert entries["web_search"] == "cached"
    assert "project_doc_max_bytes" not in entries  # on means Codex's own default
    table = entries["mcp_servers.calc"]
    assert table["command"] == "python3" and table["args"] == ["calc.py"]
    assert table["enabled_tools"] == ["add"] and table["env"] == {"A": "1"} and table["required"] is True
    assert table["default_tools_approval_mode"] == "approve"  # approval_policy="never" refuses the rest


def test_both_runners_get_the_same_entries(tmp_path):
    settings = CodexSettings(tools=Toolset(enable=frozenset({"goals"})))
    argv = CodexExecRunner(settings, tmp_path, "").build_argv(
        TurnRequest("p", None, tmp_path, 1), tmp_path / "f", tmp_path / "s"
    )
    assert "features.goals=true" in argv and 'web_search="disabled"' in argv
    nested = sdk_config(settings)
    assert nested["features"]["goals"] is True and nested["web_search"] == "disabled"
    assert nested["default_permissions"] == "merlin-loop"  # merged with the permission profile
    assert nested["shell_environment_policy"]["inherit"] == "core"  # no launcher secrets in agent commands
    assert 'shell_environment_policy.inherit="core"' in argv


def test_user_overrides_come_after_the_toolset(tmp_path):
    settings = CodexSettings(config_overrides=("features.goals=true",))
    argv = CodexExecRunner(settings, tmp_path, "").build_argv(
        TurnRequest("p", None, tmp_path, 1), tmp_path / "f", tmp_path / "s"
    )
    assert argv.index("features.goals=true") > argv.index("features.goals=false")


def test_ambient_skills_are_disabled_by_file_and_grants_stay_local(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    external = [_skill(tmp_path / root, "one") for root in ("config/skills", ".agents/skills")]
    toolset = Toolset(skills=(external[0],))
    granted, = install_skills(toolset, tmp_path / "workspace")
    settings = CodexSettings(tools=toolset)
    disabled = sdk_config(settings)["skills"]["config"]
    assert disabled == [{"path": str(p / "SKILL.md"), "enabled": False} for p in sorted(external)]
    assert (granted / "SKILL.md").is_file()
    argv = CodexExecRunner(settings, tmp_path, "").build_argv(
        TurnRequest("p", "resume", tmp_path, 1), tmp_path / "output"
    )
    entry = next(arg for arg in argv if arg.startswith("skills.config="))
    assert all(str(p / "SKILL.md") in entry for p in external)
    assert str(granted) not in entry


def test_skills_are_installed_by_name_and_replaced(tmp_path):
    src = _skill(tmp_path / "src", "lint")
    ws = tmp_path / "ws"
    ws.mkdir()
    toolset = Toolset(skills=(src,))
    install_skills(toolset, ws)
    (src / "SKILL.md").write_text((src / "SKILL.md").read_text().replace("Run it.", "Run it twice."))
    before = toolset.fingerprint()
    install_skills(toolset, ws)
    assert "twice" in (ws / SKILLS_DIR / "lint" / "SKILL.md").read_text()
    (src / "extra.py").write_text("x = 1\n")
    # A changed skill changes the fingerprint, so a continued thread is restarted.
    assert toolset.fingerprint() != before


def _developer(text: str) -> dict:
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def _session(home: Path, thread_id: str, tools: list, skills_text: str) -> Path:
    path = home / "sessions" / "2026" / "11" / "28" / f"rollout-2026-11-28T00-00-00-{thread_id}.jsonl"
    path.parent.mkdir(parents=True)
    records = [
        {"type": "session_meta", "payload": {"id": thread_id}},
        {"type": "response_item", "payload": {"type": "additional_tools", "tools": tools}},
        {"type": "response_item", "payload": _developer(skills_text)},
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


TOOLS = [
    {
        "type": "namespace",
        "name": "functions",
        "tools": [
            {"type": "custom", "name": "exec", "description": "### `apply_patch`\n...\n### `web__run`\n..."},
            {"type": "function", "name": "wait"},
        ],
    },
    {"type": "namespace", "name": "clock", "tools": [{"type": "function", "name": "sleep"}]},
]
SKILLS = (
    # Codex's base instructions also mention "### Available skills"; only the skills block counts.
    'Skills are listed under "### Available skills".\n- Relevance: prose, not a skill.\n'
    "<skills_instructions>\n### Available skills\n- public-check: Run the examples. (file: r0/x/SKILL.md)\n"
    "</skills_instructions><permissions instructions>\n- not-a-skill: text\n"
)


TOOLS = [
    {
        "type": "namespace",
        "name": "functions",
        "tools": [
            {"type": "custom", "name": "exec", "description": "### `apply_patch`\n...\n### `web__run`\n..."},
            {"type": "function", "name": "wait"},
        ],
    },
    {"type": "namespace", "name": "clock", "tools": [{"type": "function", "name": "sleep"}]},
]
SKILLS = (
    # Codex's base instructions also mention "### Available skills"; only the skills block counts.
    'Skills are listed under "### Available skills".\n- Relevance: prose, not a skill.\n'
    "<skills_instructions>\n### Available skills\n- public-check: Run the examples. (file: r0/x/SKILL.md)\n"
    "</skills_instructions><permissions instructions>\n- not-a-skill: text\n"
)


def test_observe_reads_the_tool_list_and_flags_switched_off_tools(tmp_path):
    path = _session(tmp_path, "T9", TOOLS, SKILLS)
    assert find_session_file(tmp_path, "T9") == path
    seen = observe(path, Toolset(enable=frozenset({"sleep"})))
    assert seen["tools"] == ["functions.exec", "functions.exec/apply_patch", "functions.exec/web__run",
                             "functions.wait", "clock.sleep"]  # fmt: skip
    assert seen["skills"] == ["public-check"]
    # web search is off but exposed; sleep is on, so clock.sleep is expected.
    assert seen["unexpected"] == ["functions.exec/web__run"]
    assert find_session_file(tmp_path, "other") is None


def test_turn_deadline_follows_each_launch_without_changing_session(tmp_path, monkeypatch):
    from merlin.agent.codex.runners import exec as runner

    monkeypatch.setattr(runner.time, "time", lambda: 1000)
    server = McpServer("merlin", ("python3", "broker.py"), env={"A": "1"})
    settings = CodexSettings(tools=Toolset(mcp=(server,)))
    previous = config_entries(settings.tools)
    cli = CodexExecRunner(settings, tmp_path, "")
    for thread, seconds in [(None, 420), ("continued", 45)]:
        argv = cli.build_argv(TurnRequest("p", thread, tmp_path, seconds), tmp_path / "f")
        line = next(s for s in argv if s.startswith("mcp_servers.merlin="))
        assert "MERLIN_TURN_DEADLINE" in line and str(1000 + seconds) in line
    assert config_entries(settings.tools) == previous
