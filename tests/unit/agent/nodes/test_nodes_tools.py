"""Tool definitions, their Codex toolset, and the Merlin broker that serves them."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

from tests.assertions import raises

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
    with raises(ValueError, contains="missing required"):
        action.argv({"src": "a"})
    with raises(ValueError, contains="unknown arguments"):
        action.argv({"src": "a", "out": "o", "bogus": 1})
    with raises(ValueError, contains="kind"):
        Param("p", "file", "bad kind")


def test_toolset_puts_broker_tools_behind_one_mcp_server(tmp_path):
    tools = [TOOLS["cca"], TOOLS["design"], TOOLS["web_search"]]
    ts = toolset(tools, BrokerLaunch(tmp_path / "ws", (tmp_path / "hidden",), tmp_path / "broker.jsonl"))
    assert ts.enable == {"web_search"}
    (server,) = ts.mcp
    assert server.name == "merlin" and "cca_lift" in server.tools and "design_inspect" in server.tools
    assert "--deny" in server.command and str(tmp_path / "hidden") in server.command
    assert server.cwd == tmp_path / "ws"
    with raises(ValueError, contains="no broker launch"):
        toolset(tools, None)


def test_compiler_broker_pins_runtime_tools_without_forwarding_unrelated_environment(tmp_path, monkeypatch):
    launch = BrokerLaunch(tmp_path, (), tmp_path / "broker.jsonl")
    monkeypatch.setenv("MERLIN_EXT_CHIPYARD", str(tmp_path / "chipyard"))
    monkeypatch.setenv("MERLIN_EXT_SPIKE_TIMING", str(tmp_path / "spike"))
    monkeypatch.setenv("MERLIN_MLIR_INSTALL", str(tmp_path / "llvm"))
    monkeypatch.setenv("MERLIN_CPUS", "7")
    monkeypatch.setenv("EXAMPLE_PRIVATE_ENV", "ignored")
    server = launch.server((TOOLS["development"],))
    for name in ("MERLIN_EXT_CHIPYARD", "MERLIN_EXT_SPIKE_TIMING", "MERLIN_MLIR_INSTALL", "MERLIN_CPUS"):
        assert server.codex_table()["env"][name] == os.environ[name]
    assert "EXAMPLE_PRIVATE_ENV" not in server.env
    catalog = launch.server((TOOLS["transformations"],))
    assert "MERLIN_EXT_CHIPYARD" not in catalog.env


def test_compiler_broker_resolves_simulator_locations_from_the_design(tmp_path, monkeypatch):
    design = tmp_path / "target"
    spec = design / "spec"
    spec.mkdir(parents=True)
    sims = design / "sims"
    sims.mkdir()
    (sims / "functional.json").write_text('''{
      "schema": "merlin.oot.sims", "target": "example", "fidelity": "functional",
      "options": [{"name": "sim", "binaries": {"simulator": {
        "env": "EXAMPLE_SIM", "or": [{"env": "EXAMPLE_FALLBACK"}]
      }}}]
    }''')
    (design / ".env").write_text("EXAMPLE_SIM=/design-sim\nEXAMPLE_FALLBACK=/design-fallback\nEXAMPLE_UNUSED=private\n")
    monkeypatch.setenv("EXAMPLE_SIM", "/pinned-sim")
    launch = BrokerLaunch(tmp_path, (), tmp_path / "broker.jsonl", design=spec)
    server = launch.server((TOOLS["development"],))
    assert server.env["EXAMPLE_SIM"] == "/pinned-sim"
    assert server.env["EXAMPLE_FALLBACK"] == "/design-fallback"
    assert "EXAMPLE_UNUSED" not in server.env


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


def test_transformations_mcp_grant_is_separate_and_binds_the_selected_design(tmp_path):
    from merlin import library
    from merlin.agent.experiments import resolve
    from merlin.contracts import load_design

    spec = DESIGN.parent.parent / "atlas" / "spec"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    control = resolve(3, drop=["transformations"])
    treatment = resolve(3)
    assert set(treatment.names) - set(control.names) == {"transformations"}
    launch = BrokerLaunch(workspace, (spec,), tmp_path / "calls.jsonl",
                          bindings={"transformations": {"spec": spec}})
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "transformations_list", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "transformations_list", "arguments": {"strategies": "systolic"}}},
    ]
    wire = "".join(json.dumps(row) + "\n" for row in requests)
    for grant in (control, treatment):
        server, = toolset(grant.tools, launch).mcp
        result = subprocess.run(server.command, input=wire, text=True, capture_output=True,
                                cwd=workspace, env={**os.environ, **server.env}, timeout=30, check=True)
        listing, response, details = (json.loads(row)["result"] for row in result.stdout.splitlines())
        by_name = {entry["name"]: entry for entry in listing["tools"]}
        assert {"schedule_program", "schedule_dma", "lower_bundle"} <= set(by_name)
        if grant == treatment:
            assert set(by_name["transformations_list"]["inputSchema"]["properties"]) == {"strategies"}
            assert not response["isError"] and json.loads(response["content"][0]["text"]) == (
                library.transformations(load_design(spec))
            )
            assert not details["isError"] and json.loads(details["content"][0]["text"]) == (
                library.transformations(load_design(spec), strategies="systolic")
            )
        else:
            assert "transformations_list" not in by_name and response["isError"] and details["isError"]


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


def test_development_witness_library_access_comes_from_the_grant(tmp_path):
    workspace = tmp_path / "compiler"
    workspace.mkdir()
    timing = tmp_path / "timing.json"
    timing.write_text("{}")
    assignment = tmp_path / "assignment.json"
    assignment.write_text("{}")
    for with_library in (False, True):
        log = tmp_path / f"access-{with_library}.jsonl"
        tools = [TOOLS["development"]]
        if with_library:
            tools.append(TOOLS["transformations"])
        broker = Broker(tools, workspace, [], log, bindings={
            "development": {"assignment": assignment, "timing": timing},
        })
        try:
            # An unassigned case is refused in either configuration.
            assert broker.call("development_witness", {"case": "unassigned"})[1]
            assert broker.call("development_witness", {"case": "unassigned", "library": True})[1]
            normal, override = map(json.loads, log.read_text().splitlines())
            assert ("--library" in normal["argv"]) == with_library
            assert override["refused"]
        finally:
            broker.close()


def test_development_replay_defaults_to_workspace_and_reports_manifest_refusal(tmp_path):
    import hashlib

    workspace = tmp_path / "author"
    workspace.mkdir()
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"target": "gemmini"}))
    assignment = tmp_path / "assignment.json"
    assignment.write_text(json.dumps({"panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
                                      "cases": ["public_case"]}))
    broker = Broker([TOOLS["development"]], workspace, [], tmp_path / "broker.jsonl",
                    bindings={"development": {"panel": panel, "bundle": tmp_path, "assignment": assignment}})
    response, error = broker.call("development_replay", {"case": "public_case"})
    result = json.loads(response)
    (call,) = map(json.loads, (tmp_path / "broker.jsonl").read_text().splitlines())
    assert call["argv"][1] == str(workspace)
    assert error and not result["passed"]
    assert result["checks"] == [{"name": "manifest", "passed": False}]
    assert result["estimated_cycles"] is None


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


def test_oot_run_hides_the_evaluation_and_caps_its_size(tmp_path, monkeypatch):
    from merlin.agent.nodes.tools import oot
    from merlin.oot.grading import run as execution

    seen = []

    def fake_run(repo, **options):
        seen.append({**options, "env": {k: os.environ.get(k) for k in oot.HIDDEN_ENV}})
        out = options["out"] / "matmul_0_2x3x4"
        out.mkdir(parents=True)
        (out / "harness.c").write_text("int main(void) { return 0; }\n")
        result = execution.Outcome("matmul_0_2x3x4", "matmul", {"m": 2, "k": 3, "n": 4}, True, "50 cycles", 50)
        return execution.RunReport(options["engine"], options["seed"], [], [result])

    monkeypatch.setattr(execution, "run", fake_run)
    monkeypatch.setenv("MERLIN_EVAL_SEED", "1")
    monkeypatch.setenv("MERLIN_BASELINE", str(tmp_path / "seed"))
    monkeypatch.setenv("MERLIN_AGENT_SCRATCH", str(tmp_path))  # outputs stay in the test's directory
    from merlin.oot.repository import manifest

    monkeypatch.setattr(manifest, "load", lambda repo: type("Manifest", (), {"target": "gemmini"})())
    broker = _broker(tmp_path, "oot")
    text, error = broker.call("oot_run", {"engine": "verilator", "count": 1})
    assert not error, text
    (call,) = seen
    # The agent draws from its own seed space, never the evaluation's, with the evaluation variables unset.
    assert call["env"] == dict.fromkeys(oot.HIDDEN_ENV) and call["seed"] == oot.SEED_SPACE + oot.PUBLIC_SEED
    assert call["sandbox"] and call["count"] == 1 and call["max_dim"] == 16 and call["timeout_s"] == oot.TIMEOUT_S
    assert os.environ["MERLIN_EVAL_SEED"] == "1"  # the broker's own environment is restored
    reply = json.loads(text)
    (program,) = reply["programs"]
    assert reply["passed"] and program["cycles"] == 50 and program["harness"].endswith("harness.c")
    assert "log" not in program and reply["summary"] == "1/1 programs correct on verilator (seed 0)"
    text, error = broker.call("oot_run", {"engine": "verilator", "count": 1, "out": ".tmp/probe"})
    assert not error, text
    assert Path(json.loads(text)["programs"][0]["harness"]).is_file()
    assert seen[-1]["out"].name == "probe" and seen[-1]["out"].parent.name == ".tmp"
    _, error = broker.call("oot_run", {"engine": "verilator", "count": 1, "out": ".tmp/probe"})
    assert error
    for too_big in ({"count": oot.MAX_COUNT + 1}, {"max_dim": oot.MAX_DIM + 1}, {"count": 0}):
        text, error = broker.call("oot_run", too_big)
        assert error and "count must be" in text
    text, error = broker.call("oot_run", {"baseline": str(tmp_path / "seed")})
    assert error and text.startswith("refused: unknown arguments")
    assert len(seen) == 2


def test_development_status_only_publishes_passing_bound_pending_cases(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from merlin.oot.grading import panel
    from merlin.oot.grading.run import Outcome

    root = tmp_path / "rounds"
    directory = root / "003"
    monkeypatch.setenv("MERLIN_PROGRESS_TIER", "panel")
    monkeypatch.setenv("MERLIN_ROUND_DIR", str(directory))
    monkeypatch.setenv("MERLIN_SNAPSHOT_DIGEST", "snapshot")
    monkeypatch.setenv("MERLIN_DEVELOPMENT_PROGRESS", str(root))
    choice = SimpleNamespace(engine=SimpleNamespace(name="timed", fidelity="cycle-approx"),
                             engine_build={"pinned": True})
    result = Outcome("test", "op", {}, True, cycles=40,
                     profile={"timing_complete": True, "estimated_cycles": 40, "report": "/private"})
    panel._publish_timing(choice, 0, result)
    result.passed = False
    panel._publish_timing(choice, 1, result)
    result.passed = True
    for flag in ("MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION"):
        with monkeypatch.context() as env:
            env.setenv(flag, "1")
            panel._publish_timing(choice, 2, result)
            panel._publish_case(choice, 2, result)
    assert not (directory / "passing").exists()
    marker = directory / "progress/pending"
    assert len(list(marker.parent.glob("*.json"))) == 1
    broker = Broker([TOOLS["development"]], tmp_path, [], None,
                    {"development": {name: tmp_path / name for name in ("assignment", "panel", "bundle")}},
                    scratch=tmp_path / "scratch")
    try:
        def status():
            text, error = broker.call("development_status", {})
            assert not error
            return json.loads(text)

        marker.write_text("stale")
        assert "provisional" not in status()
        marker.write_text("snapshot")
        assert status()["provisional"] == {"round": 3, "passing_cases": [
            {"program": "test", "tier": "panel", "cycles": 40, "engine": "timed"}]}
        marker.unlink()
        assert "provisional" not in status()
    finally:
        broker.close()


def test_diagnostics_follow_the_graded_digest_and_exclude_private_values(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from merlin.agent.nodes.steps import background
    from merlin.oot.grading import diagnostics

    directory = tmp_path / "003"
    marker = directory / "progress/pending"
    marker.parent.mkdir(parents=True)
    monkeypatch.setenv("MERLIN_PROGRESS_TIER", "panel")
    monkeypatch.setenv("MERLIN_ROUND_DIR", str(directory))
    monkeypatch.setenv("MERLIN_SNAPSHOT_DIGEST", "snapshot")
    for flag in ("MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION"):
        with monkeypatch.context() as env:
            env.setenv(flag, "1")
            diagnostics.publish_failure(0, tmp_path)
            assert not (directory / "diagnostics").exists()
    diagnostics.publish_failure(1, tmp_path, detail="2 output elements wrong; first: private", witnesses=[
        {"offset": 117, "observable": [4], "trace": {"commands": 3, "address": 103}},
    ])
    marker.write_text("stale")
    assert diagnostics.failures(tmp_path) == []
    marker.write_text("snapshot")
    rows = diagnostics.failures(tmp_path)
    assert rows[0]["mismatches"] == 2 and "private" not in str(rows)
    assert rows[0]["witnesses"] == [{"observable": [4], "trace": {"commands": 3}}]
    marker.unlink()
    assert diagnostics.failures(tmp_path) == []
    result = background.Result(background.Verdict(False), 1)
    background.fill(SimpleNamespace(digest="snapshot"), result, directory)
    assert diagnostics.failures(tmp_path) == rows


def test_comparison_feedback_requires_schedule_grant_and_pinned_design(tmp_path):
    for names, pins, enabled in [
        (["ablation"], {"schedule": {"design": DESIGN}}, False),
        (["ablation", "schedule"], {}, False),
        (["ablation", "schedule"], {"schedule": {"design": DESIGN}}, True),
    ]:
        broker = Broker([TOOLS[n] for n in names], tmp_path, [], None, pins)
        tool, action = broker.actions["oot_compare"]
        assert "schedule_design" not in broker._schema(tool, action)["properties"]
        bound = broker.bound(tool, action)
        assert bound == ({"schedule_design": DESIGN} if enabled else {})
        argv = action.argv(broker._checked(action, {"without": "example"}, bound))
        assert ("--schedule-design" in argv) == enabled
        text, error = broker.call("oot_compare", {"without": "example", "schedule_design": "."})
        assert error and "supplied by the run" in text
