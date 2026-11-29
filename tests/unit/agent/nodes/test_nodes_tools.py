"""Tool definitions, their Codex toolset, and the Merlin broker that serves them."""

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from merlin.agent.nodes.tools import TOOLS, BrokerLaunch, Transport, toolset
from merlin.agent.nodes.tools.base import Action, Param
from merlin.agent.nodes.tools.broker import Broker

REPO = Path(__file__).resolve().parents[4]
DESIGN = REPO / "examples" / "designs" / "gemmini" / "spec"


def test_every_tool_is_well_formed():
    for name, tool in TOOLS.items():
        assert tool.name == name and tool.summary
        if tool.transport is Transport.BROKER:
            # The command-group module exists (checked by path: importing may need numpy or xdsl).
            assert (REPO / "src" / (tool.module.replace(".", "/") + ".py")).is_file(), tool.module
    actions = [a.name for t in TOOLS.values() for a in t.actions]
    assert len(actions) == len(set(actions))


def test_action_argv_maps_typed_arguments():
    action = Action(
        "x",
        "test",
        ("lift",),
        (
            Param("src", "path", "input", required=True, positional=True),
            Param("out", "out", "output", required=True),
            Param("set", "list", "registers"),
            Param("quiet", "bool", "no output"),
        ),
    )
    argv = action.argv({"src": "a.elf", "out": "o", "set": ["x1=2", "x2=3"], "quiet": True})
    assert argv == ["lift", "a.elf", "--out", "o", "--set", "x1=2", "--set", "x2=3", "--quiet"]
    assert action.input_schema()["required"] == ["src", "out"]
    with pytest.raises(ValueError, match="missing required"):
        action.argv({"src": "a"})
    with pytest.raises(ValueError, match="unknown arguments"):
        action.argv({"src": "a", "out": "o", "bogus": 1})
    with pytest.raises(ValueError, match="kind"):
        Param("p", "file", "bad kind")


def test_toolset_puts_broker_tools_behind_one_mcp_server(tmp_path):
    tools = [TOOLS["cca"], TOOLS["design"], TOOLS["web_search"]]
    ts = toolset(tools, BrokerLaunch(tmp_path / "ws", (tmp_path / "hidden",), tmp_path / "broker.jsonl"))
    assert ts.enable == {"web_search"}
    (server,) = ts.mcp
    assert server.name == "merlin" and "cca_lift" in server.tools and "design_inspect" in server.tools
    assert "--deny" in server.command and str(tmp_path / "hidden") in server.command
    assert server.cwd == tmp_path / "ws"
    with pytest.raises(ValueError, match="no broker launch"):
        toolset(tools, None)


def _broker(tmp_path, *names, log="broker.jsonl"):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return Broker([TOOLS[n] for n in names], ws, [tmp_path / "hidden"], tmp_path / log)


def test_broker_creates_its_log_directory(tmp_path):
    # A missing log directory once crashed the broker on its first call ("transport closed" in Codex).
    _broker(tmp_path, "design", log="broker/author.jsonl").call("cca_show", {"out": "x"})
    assert (tmp_path / "broker" / "author.jsonl").is_file()


def test_broker_runs_a_granted_action_and_logs_it(tmp_path):
    text, error = _broker(tmp_path, "design").call("design_inspect", {"spec": str(DESIGN)})
    assert not error and "app" in text
    (entry,) = [json.loads(line) for line in (tmp_path / "broker.jsonl").read_text().splitlines()]
    assert entry["action"] == "design_inspect" and entry["exit_code"] == 0 and entry["argv"][0] == "inspect"


def test_broker_refuses_hidden_inputs_outside_outputs_and_ungranted_actions(tmp_path):
    broker = _broker(tmp_path, "design")
    hidden = broker.call("design_inspect", {"spec": str(tmp_path / "hidden" / "spec")})
    outside = broker.call("design_generate", {"spec": str(DESIGN), "case": "c", "out": str(tmp_path / "elsewhere")})
    ungranted = broker.call("cca_show", {"out": "x"})
    assert hidden == (
        "refused: spec=" + str(tmp_path / "hidden" / "spec") + ": this path is not readable in this run",
        True,
    )
    assert outside[1] and "inside the workspace" in outside[0]
    assert ungranted == ("unknown action cca_show", True)
    log = [json.loads(line) for line in (tmp_path / "broker.jsonl").read_text().splitlines()]
    assert [e["refused"] for e in log] == [True, True, True]


def test_broker_speaks_mcp(tmp_path):
    broker = _broker(tmp_path, "design")
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "nope"},
    ]
    out = io.StringIO()
    broker.serve(io.StringIO("".join(json.dumps(r) + "\n" for r in requests)), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert [t["name"] for t in replies[1]["result"]["tools"]] == ["design_inspect", "design_generate"]
    assert replies[2]["error"]["code"] == -32601


def test_broker_runs_as_a_module(tmp_path):
    (tmp_path / "ws").mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "merlin.agent.nodes.tools.broker",
            "--tools",
            "design",
            "--workspace",
            str(tmp_path / "ws"),
        ],
        input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO / "src")},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["result"]["tools"][0]["name"] == "design_inspect"
