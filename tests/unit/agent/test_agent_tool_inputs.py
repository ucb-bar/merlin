"""Tool inputs the run supplies (task.tool_inputs): injected by the broker, hidden from every arm, recorded."""

import dataclasses
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.assertions import raises
from scripted import EXAMPLE, RIGHT, ScriptedRunner, report

from merlin.agent import Architect, ConfigError, Experiment, RunError, load_config
from merlin.agent.architect import hidden_paths, tool_input_problems
from merlin.agent.codex import TurnStatus
from merlin.agent.config import BoundInput
from merlin.agent.experiments import resolve
from merlin.agent.nodes.steps.decide import StopReason
from merlin.agent.nodes.tools import TOOLS, BrokerLaunch, toolset
from merlin.agent.nodes.tools import broker as broker_module
from merlin.agent.nodes.tools.broker import Broker
from merlin.agent.state import RunState
from merlin.agent.subagents import AUTHOR
from merlin.oot.repository import provenance

REPO = Path(__file__).resolve().parents[3]
CIRCT_FIXTURES = REPO / "tests" / "fixtures" / "circt"
COMPILER = REPO / "tests/fixtures/agent/gemmini/compiler"


@pytest.fixture(autouse=True)
def _no_codex_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))


@pytest.fixture(scope="module")
def facts(tmp_path_factory):
    """A real ``merlin circt extract`` directory, from the CIRCT unit-test fixture."""
    from merlin.tools.circt import api

    out = tmp_path_factory.mktemp("facts")
    api.extract(top="Top", out=out, source_root=CIRCT_FIXTURES, hw=CIRCT_FIXTURES / "accel.generic.mlir",
                commands=["Top:io_cmd_*"], name="accel")  # fmt: skip
    return out


def _inputs(tmp_path):
    hidden = tmp_path / "inputs"
    (hidden / "facts").mkdir(parents=True, exist_ok=True)
    (hidden / "facts" / "facts.json").write_text("{}")
    (hidden / "cca.json").write_text("{}")
    return hidden


def _config_file(tmp_path, tool_inputs):
    raw = json.loads(EXAMPLE.read_text())
    base = EXAMPLE.parent
    raw["task"]["tool_inputs"] = tool_inputs
    for key in ("prompt_file", "instructions_file"):
        raw["task"][key] = str(base / raw["task"][key])
    raw["task"]["skills"] = [str(base / s) for s in raw["task"].get("skills", ())]
    raw["workspace_template"] = str(base / raw["workspace_template"])
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str(base / tier.get("cwd", "."))
    raw["codex"]["deny_read"] = [str(base / p) for p in raw["codex"].get("deny_read", ())]
    path = tmp_path / "cfg" / "run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw))
    return path


# ---- config ----------------------------------------------------------------------------------


def test_tool_inputs_resolve_relative_to_the_config_or_from_the_environment(tmp_path, monkeypatch):
    hidden = _inputs(tmp_path)
    monkeypatch.setenv("MERLIN_TEST_INPUTS", str(hidden))
    monkeypatch.delenv("MERLIN_TEST_UNSET", raising=False)
    path = _config_file(tmp_path, {
        "cca": {"target": "../inputs/cca.json", "facts": "$MERLIN_TEST_INPUTS/facts"},
        "circt": {"facts": "$MERLIN_TEST_UNSET"},
    })  # fmt: skip
    config = load_config(path, run_dir=tmp_path / "run")
    by_name = {b.name: b for b in config.tool_inputs}
    assert by_name["cca.target"].path == hidden / "cca.json"
    assert by_name["cca.facts"].path == hidden / "facts" and by_name["cca.facts"].problem is None
    assert by_name["circt.facts"].path is None
    assert "$MERLIN_TEST_UNSET is not set" in by_name["circt.facts"].problem
    assert config.bound("cca") == {"target": hidden / "cca.json", "facts": hidden / "facts"}
    assert config.bound("circt") == {}


def test_a_tool_input_may_not_overlap_the_workspace(tmp_path):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    for path in (config.workspace / "facts", config.workspace.parent):
        with raises(ConfigError, contains="overlaps the workspace"):
            dataclasses.replace(config, tool_inputs=(BoundInput("cca", "facts", "x", path),)).validate()


def test_private_expert_bank_is_hidden_in_every_arm(tmp_path):
    catalog = tmp_path / "private" / "bank.json"
    catalog.parent.mkdir()
    catalog.write_text('{"schema": "merlin.cca_expert_catalog", "experts": {}}')
    config = load_config(_config_file(tmp_path, {"cca": {"expert_catalog": str(catalog)}}), run_dir=tmp_path / "run")
    assert catalog.parent in hidden_paths(config)
    assert config.run_dir / "grant.json" in hidden_paths(config)
    assert not tool_input_problems(config, resolve(3))
    assert "expected a CCA expert catalog" in tool_input_problems(config, resolve(4))[0]
    with raises(ConfigError, contains="overlaps the workspace"):
        sibling = BoundInput("cca", "expert_catalog", "x", config.workspace.parent / "bank.json")
        dataclasses.replace(config, tool_inputs=(sibling,)).validate()


def test_the_gemmini_compiler_experiment_binds_the_cca_target_and_the_facts():
    config = load_config(COMPILER / "run.yaml")
    specs = {b.name: b.spec for b in config.tool_inputs}
    assert config.bound("cca")["target"] == REPO / "examples/designs/gemmini/spec"
    assert specs == {"cca.target": "../../../../../examples/designs/gemmini/spec", "cca.facts": "$MERLIN_GEMMINI_FACTS",
                     "circt.facts": "$MERLIN_GEMMINI_FACTS"}  # fmt: skip


def test_library_study_can_query_transformations_without_naming_private_spec(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_LIBRARY_SEED", str(tmp_path))
    config = load_config(REPO / "examples/experiments/pilots/transformation-library.yaml", run_dir=REPO / "out/tests/library")
    spec = config.bound("design")["spec"]
    hidden = hidden_paths(config)
    for folder in ("kernels", "sims", "provenance"):
        path = Path(spec).resolve().parent / folder
        assert path.is_dir() and any(root == path or root in path.parents for root in hidden)
    assert config.bound("transformations") == {"spec": spec}
    broker = Broker([TOOLS["transformations"]], tmp_path, [spec], None,
                    {"transformations": config.bound("transformations")})
    assert "spec" not in _listing(broker)["transformations_list"]["properties"]
    answer, error = broker.call("transformations_list", {"strategies": "dense"})
    assert not error and str(spec) not in answer
    assert json.loads(answer)["schema"] == "merlin.lib.schedule_strategies"


# ---- broker ----------------------------------------------------------------------------------


def _broker(tmp_path, *names, bindings=None, deny=()):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return Broker([TOOLS[n] for n in names], ws, [tmp_path / "hidden", *deny], tmp_path / "broker.jsonl", bindings)


def _listing(broker):
    out = io.StringIO()
    broker.serve(io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"), out)
    return {t["name"]: t["inputSchema"] for t in json.loads(out.getvalue())["result"]["tools"]}


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_study_supplies_design_without_author_paths(tmp_path, monkeypatch, target):
    from merlin.agent import doctor

    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", target)
    recipe = REPO / "examples/experiments/pilots/compiler-smoke.yaml"
    config = load_config(recipe, run_dir=tmp_path / "run")
    bound = config.bound("design")
    assert bound == {"spec": config.inputs["DESIGN"]}
    broker = _broker(tmp_path, "design", bindings={"design": bound})
    assert all("spec" not in schema["properties"] for schema in _listing(broker).values())
    assert doctor.PROBES["design"](bound, ()).status == "ok"
    text, error = broker.call("design_inspect", {})
    assert not error and json.loads(text)["target"] == target
    assert broker.call("design_inspect", {"spec": "other/spec"})[1]


def test_bound_inputs_leave_the_schema_and_an_action_producing_one_is_not_served(tmp_path):
    hidden = _inputs(tmp_path)
    bindings = {"cca": {"target": hidden / "cca.json", "facts": hidden / "facts"}, "circt": {"facts": hidden}}
    tools = _listing(_broker(tmp_path, "cca", "circt", bindings=bindings))
    lift = tools["cca_lift"]
    assert "target" not in lift["properties"] and "facts" not in lift["properties"]
    assert "target" not in lift["required"] and "facts" not in lift["required"] and "out" in lift["required"]
    assert "circt_extract" not in tools and set(tools["circt_show"]["properties"]) == {"fact", "kind"}
    # Without bindings the agent sees and must give every input.
    unbound = _listing(_broker(tmp_path, "cca", "circt"))
    assert {"target", "facts"} <= set(unbound["cca_lift"]["required"]) and "circt_extract" in unbound


def test_the_broker_injects_bound_inputs_it_hides_and_refuses_overrides(tmp_path, monkeypatch):
    hidden = _inputs(tmp_path)
    seen = []
    monkeypatch.setattr(broker_module, "_run", lambda tool, argv: (seen.append(argv), (0, f"read {argv[-1]}"))[1])
    bindings = {"cca": {"target": hidden / "cca.json", "facts": hidden / "facts"}}
    # The bound paths are on the deny list (the architect puts them there), yet the broker supplies them.
    broker = _broker(tmp_path, "cca", bindings=bindings, deny=[hidden])
    text, error = broker.call("cca_lift", {"elf": "a.elf", "out": "lifted"})
    assert not error
    (argv,) = seen
    assert argv[argv.index("--target") + 1] == str(hidden / "cca.json")
    assert argv[argv.index("--facts") + 1] == str(hidden / "facts")
    # The agent may neither override a bound input nor pass a hidden path itself.
    override = broker.call("cca_lift", {"elf": "a.elf", "out": "o", "facts": str(tmp_path / "ws" / "mine")})
    named = broker.call("cca_show", {"out": str(hidden / "facts")})
    assert override == ("refused: facts: supplied by the run; leave it out", True)
    assert named[1] and "not readable in this run" in named[0]
    assert len(seen) == 1
    log = [json.loads(line) for line in (tmp_path / "broker.jsonl").read_text().splitlines()]
    assert log[0]["bound"] == ["facts", "target"] and "facts" not in log[0]["arguments"]
    assert [e.get("refused", False) for e in log] == [False, True, True]


def test_the_broker_ignores_bindings_of_tools_it_does_not_serve(tmp_path):
    hidden = _inputs(tmp_path)
    broker = _broker(tmp_path, "design", bindings={"cca": {"target": hidden / "cca.json"}})
    assert broker.bindings == {} and "cca_lift" not in broker.actions


def test_the_broker_returns_the_schedule_refusal(tmp_path):
    broker = _broker(tmp_path, "schedule")
    (tmp_path / "ws" / "wrong-stage.mlir").write_text("builtin.module {}\n")

    text, error = broker.call("schedule_commands", {"source": "wrong-stage.mlir", "effects": True})

    assert error
    assert text == "schedule commands: SCF command program requires its explicit source binding"


def test_qualified_schedule_completion_requires_evaluator_bindings(tmp_path):
    hidden = _inputs(tmp_path)
    qualified = {"design": hidden, "facts": hidden / "facts", "commands": hidden / "cca.json"}
    assert "schedule_completion" not in _listing(_broker(tmp_path, "schedule"))
    broker = _broker(tmp_path, "schedule", bindings={"schedule": qualified}, deny=[hidden])
    assert set(_listing(broker)["schedule_completion"]["properties"]) == {
        "source", "receipt", "dispatch", "physical_storage",
    }
    text, error = broker.call("schedule_completion", {"source": "calls.mlir", "commands": "substitute.json"})
    assert error and "supplied by the run" in text


def test_schedule_broker_applies_a_native_transform_sequence(tmp_path):
    from merlin.common.digest import sha256_file
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool

    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    broker = _broker(tmp_path, "schedule")
    source = broker.workspace / "source.mlir"
    sequence = broker.workspace / "schedule.mlir"
    source.write_text("""func.func @fold(%a: index) -> index {
      %c0 = arith.constant 0 : index
      %r = arith.addi %a, %c0 : index
      return %r : index
    }""")
    sequence.write_text("""module attributes {transform.with_named_sequence} {
      transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
        transform.apply_patterns to %root { transform.apply_patterns.canonicalization } : !transform.any_op
        transform.yield
      }
    }""")
    text, error = broker.call("schedule_transform", {"source": source.name, "sequence": sequence.name, "out": "out"})
    assert not error, text
    report = json.loads(text)
    rewritten = broker.workspace / "out" / report["payload"]
    assert "arith.addi" not in rewritten.read_text()
    assert report["sequence_sha256"] == sha256_file(sequence)
    assert report["output_sha256"] == sha256_file(rewritten)
    sequence.write_text("module {}")
    text, error = broker.call("schedule_transform", {"source": source.name, "sequence": sequence.name, "out": "refused"})
    assert error and "__transform_main" in text
    assert not (broker.workspace / "refused").exists()


def test_circt_show_lists_bound_facts_through_the_broker_and_hides_where_they_are(tmp_path, facts):
    broker = _broker(tmp_path, "circt", bindings={"circt": {"facts": facts}}, deny=[facts])
    text, error = broker.call("circt_show", {"kind": "storage"})
    assert not error and "storage.Spad.banks" in text
    text, error = broker.call("circt_show", {"fact": "decode.Ctrl.io_cmd_funct.7f"})
    assert not error and "val is_load = funct === LOAD_CMD" in text
    assert broker.call("circt_extract", {"top": "Top"}) == ("unknown action circt_extract", True)
    assert broker._redacted(f"wrote {facts}/facts.json", {"facts": facts}) == "wrote <facts>/facts.json"
    assert broker._redacted(f"try `tool --design {facts}`", {}) == "try `tool --design <private>`"
    assert broker._redacted(f"({facts}) {facts}\n{facts}", {}) == "(<private>) <private>\n<private>"
    assert broker._redacted(f"{facts}-elsewhere", {}) == f"{facts}-elsewhere"


def test_the_broker_command_line_takes_bindings(tmp_path, facts):
    (tmp_path / "ws").mkdir()
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "circt_show", "arguments": {}}},
    ]
    argv = [sys.executable, "-m", "merlin.agent.nodes.tools.broker", "--tools", "circt",
            "--workspace", str(tmp_path / "ws"), "--deny", str(facts), "--bind", f"circt.facts={facts}"]  # fmt: skip
    proc = subprocess.run(argv, input="".join(json.dumps(r) + "\n" for r in requests), capture_output=True,
                          text=True, env={"PYTHONPATH": str(REPO / "src")}, timeout=120)  # fmt: skip
    listing, call = (json.loads(line)["result"] for line in proc.stdout.splitlines())
    assert [t["name"] for t in listing["tools"]] == ["circt_show"]
    assert not call["isError"] and "decode.Ctrl.io_cmd_funct.7f" in call["content"][0]["text"]
    bad = subprocess.run([*argv[:-2], "--bind", "cca.target=x"], capture_output=True, text=True,
                         env={"PYTHONPATH": str(REPO / "src")}, timeout=60)  # fmt: skip
    assert bad.returncode == 2 and "input of a served tool" in bad.stderr


def test_the_broker_launch_binds_only_served_tools(tmp_path):
    bindings = {"circt": {"facts": tmp_path / "facts"}, "cca": {"target": tmp_path / "cca.json"}}
    launch = BrokerLaunch(tmp_path / "ws", (tmp_path / "facts",), tmp_path / "broker.jsonl", bindings=bindings)
    (server,) = toolset([TOOLS["circt"], TOOLS["design"]], launch).mcp
    assert f"circt.facts={tmp_path / 'facts'}" in server.command
    assert not any(str(a).startswith("cca.") for a in server.command)
    assert "circt_show" in server.tools and "circt_extract" not in server.tools


# ---- architect -------------------------------------------------------------------------------


def _architect(tmp_path, level, tool_inputs, steps=()):
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    config = dataclasses.replace(config, experiment=Experiment(level), tool_inputs=tool_inputs)
    runners = {"author": ScriptedRunner(config.workspace, list(steps))}
    return Architect(config, runners=runners, sleep=lambda s: None)


def _bound(tmp_path):
    hidden = _inputs(tmp_path)
    return hidden, (
        BoundInput("cca", "target", "cca.json", hidden / "cca.json"),
        BoundInput("cca", "facts", "$FACTS", hidden / "facts"),
        BoundInput("circt", "facts", "$FACTS", hidden / "facts"),
    )


def test_bound_inputs_are_hidden_in_every_arm_and_supplied_only_to_granted_tools(tmp_path):
    hidden, bound = _bound(tmp_path)
    el1, el3, el4 = (_architect(tmp_path, n, bound) for n in (1, 3, 4))
    for arch in (el1, el3, el4):
        assert hidden / "cca.json" in arch.deny and hidden / "facts" in arch.deny
    assert el1.bindings == {}
    assert el3.bindings == {"circt": {"facts": hidden / "facts"}}
    assert el4.bindings["cca"] == {"target": hidden / "cca.json", "facts": hidden / "facts"}
    assert el4.bindings["circt"] == {"facts": hidden / "facts"}
    assert el4.merlin_tools["circt"] == ("circt_show",) and "cca_lift" in el4.merlin_tools["cca"]


def test_an_input_the_task_hands_the_author_stays_readable_when_a_tool_takes_it_too(tmp_path):
    hidden, bound = _bound(tmp_path)
    config = load_config(EXAMPLE, run_dir=tmp_path / "run")
    public = tmp_path / "spec"
    public.mkdir()
    shared = (BoundInput("cca", "target", "spec", public), *bound[1:])
    config = dataclasses.replace(config, inputs={**config.inputs, "design": public}, tool_inputs=shared)
    deny = hidden_paths(config)
    assert public not in deny and hidden / "facts" in deny


def test_grader_identity_tracks_code_instead_of_live_jobs(tmp_path, monkeypatch):
    from merlin.agent import architect
    from merlin.agent.config import GradeTier

    code = tmp_path / "merlin"
    code.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(architect, "merlin_source", lambda: code)
    tiers = [GradeTier("panel", ("{python}", "-m", "merlin.oot", "grade-panel"), work),
             GradeTier("custom", ("python", "grade.py"), work)]
    before = architect.grader_digests(tiers)
    (work / "waiter").touch()
    during = architect.grader_digests(tiers)
    assert before["panel"] == during["panel"] and before["custom"] != during["custom"]
    (code / "grade.py").write_text("raise ValueError")
    assert during["panel"] != architect.grader_digests(tiers)["panel"]


def test_the_grant_and_the_experiment_record_carry_each_inputs_digest(tmp_path):
    hidden, bound = _bound(tmp_path)
    arch = _architect(tmp_path, 4, bound, [(RIGHT, TurnStatus.COMPLETED, report("done"))])
    assert arch.run().reason is StopReason.SOLVED
    grant = json.loads((arch.run_dir / "grant.json").read_text())
    inputs = grant["tool_inputs"]
    assert inputs["cca"]["target"] == {"spec": "cca.json", "path": str(hidden / "cca.json"),
                                       "sha256": provenance.digest(hidden / "cca.json"), "granted": True}  # fmt: skip
    assert inputs["cca"]["facts"]["sha256"] == provenance.digest(hidden / "facts")  # a directory's digest
    assert inputs["circt"]["facts"]["granted"] is True
    record = arch._experiment_record(RunState.load(arch.run_dir), StopReason.SOLVED, "version-1")
    assert record["task"]["tool_inputs"] == inputs
    assert str(hidden / "facts") in record["task"]["hidden_paths"]
    developer = (arch.run_dir / "prompts" / "author.md").read_text()
    assert "This run supplies `facts` and `target` to `cca` itself" in developer
    assert "## circt" in developer


def test_unresolved_or_missing_inputs_refuse_the_run(tmp_path):
    hidden, bound = _bound(tmp_path)
    unset = (*bound[:2], BoundInput("circt", "facts", "$NOPE", None))
    with raises(RunError, contains="$NOPE is not set"):
        _architect(tmp_path, 1, unset)  # cannot be hidden, so no arm may start
    missing = (BoundInput("cca", "target", "x", tmp_path / "absent.json"),)
    _architect(tmp_path, 1, missing)  # not granted at EL1: hiding an absent path is harmless
    with raises(RunError, contains="absent.json does not exist"):
        _architect(tmp_path, 4, missing)
    with raises(RunError, contains="cca has no input 'elf2'"):
        _architect(tmp_path, 3, (BoundInput("cca", "elf2", "x", hidden),))
    with raises(RunError, contains="not a Merlin broker tool"):
        _architect(tmp_path, 3, (BoundInput("web_search", "q", "x", hidden),))


def test_a_study_plan_reports_missing_inputs_per_configuration(tmp_path):
    from merlin.agent.study import blocking, load_study, plan

    path = _config_file(tmp_path, {"cca": {"target": "../absent.json"}})
    study_file = path.parent / "study.json"
    study_file.write_text(json.dumps({"name": "s", "run": "run.json", "repeats": 3, "eval_seed": 1,
                                      "arms": [{"level": 1}, {"level": 4}]}))  # fmt: skip
    _, problems = plan(load_study(study_file, out=tmp_path / "study"))
    (problem,) = blocking(problems)
    assert problem.startswith("configuration EL4: task.tool_inputs cca.target:") and "does not exist" in problem


def test_the_author_is_told_which_inputs_the_run_supplies():
    grant = resolve(4)
    text = AUTHOR.instructions("", grant.tools, {"cca": ["target", "facts"], "circt": ["facts"]})
    assert "This run supplies `facts` and `target` to `cca` itself" in text
    assert "This run supplies `facts` to `circt` itself" in text
    assert "`circt_show()` lists every fact" in text and "circt_extract" not in text
    unbound = AUTHOR.instructions("", grant.tools)
    assert "circt_extract(" in unbound and "This run supplies" not in unbound


# ---- doctor ----------------------------------------------------------------------------------


def test_doctor_checks_inputs_per_arm_with_one_probe_per_tool(tmp_path, monkeypatch):
    from merlin.agent import doctor

    hidden, bound = _bound(tmp_path)
    config = dataclasses.replace(load_config(EXAMPLE, run_dir=tmp_path / "run"), tool_inputs=bound)
    calls = []

    def probe(tool):
        def run(inputs, deny):
            calls.append(tool)
            assert hidden / "facts" in deny  # the broker reads inputs that are hidden from the agent
            return doctor.Check(f"{tool} works", "ok", str(sorted(inputs)))

        return run

    monkeypatch.setattr(doctor, "PROBES", {"cca": probe("cca"), "circt": probe("circt")})
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/bin/codex")
    sandbox = []

    def in_sandbox(deny, code, *paths):
        sandbox.append((deny, paths))
        return subprocess.CompletedProcess([], 0, "".join(f"PermissionError {p}\n" for p in paths), "")

    monkeypatch.setattr(doctor, "_in_sandbox", in_sandbox)
    checks = {c.name: c for c in doctor._tool_inputs(config, [Experiment(1), Experiment(3), Experiment(4)])}
    assert checks["EL1 tool inputs"].status == "ok" and "hidden only: cca.facts" in checks["EL1 tool inputs"].detail
    assert checks["EL4 cca works"].detail == "['facts', 'target']" and "EL3 cca works" not in checks
    assert checks["EL3 circt works"].status == "ok"
    assert calls == ["circt", "cca"]  # each probe runs once, whatever the number of arms
    assert checks["sandbox hides the tool inputs"].status == "ok"
    ((deny, paths),) = sandbox
    assert set(paths) == {str(hidden / "cca.json"), str(hidden / "facts"), *map(str, config.codex.deny_read)}
    assert hidden / "cca.json" in deny

    monkeypatch.setattr(doctor, "_in_sandbox", lambda deny, code, *paths: subprocess.CompletedProcess(
        [], 0, "".join(f"READABLE {p}\n" for p in paths), ""))  # fmt: skip
    leaked = doctor._sandbox_hides_inputs(config, ())
    assert leaked.status == "fail" and str(hidden / "facts") in leaked.detail
    def masked_parent(deny, code, *paths):
        rows = [f"{'FileNotFoundError' if Path(p).is_relative_to(hidden) else 'PermissionError'} {p}\n" for p in paths]
        return subprocess.CompletedProcess([], 0, "".join(rows), "")

    monkeypatch.setattr(doctor, "_in_sandbox", masked_parent)
    assert doctor._sandbox_hides_inputs(config, (hidden,)).status == "ok"
    absent = doctor._sandbox_hides_inputs(config, ())
    assert absent.status == "fail" and f"FileNotFoundError: {hidden / 'facts'}" in absent.detail


def test_doctor_reports_a_missing_binding_clearly(tmp_path, monkeypatch):
    from merlin.agent import doctor

    path = _config_file(tmp_path, {"cca": {"target": "../absent.json", "facts": "$MERLIN_TEST_UNSET"}})
    monkeypatch.delenv("MERLIN_TEST_UNSET", raising=False)
    config = load_config(path, run_dir=tmp_path / "run")
    checks = {c.name: c for c in doctor._tool_inputs(config, [Experiment(1), Experiment(4)])}
    assert checks["EL1 tool inputs"].status == "fail" and "$MERLIN_TEST_UNSET is not set" in checks[
        "EL1 tool inputs"].detail  # fmt: skip
    assert "absent.json does not exist" in checks["EL4 tool inputs"].detail
    assert checks["sandbox hides the tool inputs"].status == "fail"
    assert tool_input_problems(config, resolve(1)) == [checks["EL1 tool inputs"].detail]


def test_doctor_checks_the_cmake_package_inside_the_author_sandbox(tmp_path, monkeypatch):
    from merlin.agent import doctor
    from merlin.common import paths

    hidden = tmp_path / "private"
    directory = hidden / "lib/cmake/mlir"
    monkeypatch.setattr(paths, "mlir_dir", lambda: directory)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/bin/{name}")

    def run(deny, code, *args):
        assert deny == (hidden,)
        assert args == (str(directory),)
        assert "find_package(MLIR REQUIRED CONFIG)" in code
        return subprocess.CompletedProcess([], 1, "", "Could not find MLIRConfig.cmake")

    monkeypatch.setattr(doctor, "_in_sandbox", run)
    refused = doctor._compiler_cmake((hidden,))
    assert refused.status == "fail" and str(directory) in refused.detail
    assert "Could not find MLIRConfig.cmake" in refused.detail

    monkeypatch.setattr(doctor, "_in_sandbox", lambda *_: subprocess.CompletedProcess([], 0, "", ""))
    assert doctor._compiler_cmake((hidden,)).status == "ok"


def test_doctor_probes_call_the_real_broker(tmp_path, facts):
    from merlin.agent import doctor

    listed = doctor._probe_circt({"facts": facts}, (facts,))
    assert listed.status == "ok" and "circt_extract not served" in listed.detail
    (tmp_path / "cca.json").write_text(json.dumps({"schema": "wrong"}))
    bad = doctor._probe_cca({"target": tmp_path / "cca.json", "facts": facts}, (tmp_path,))
    assert bad.status == "fail" and "merlin.cca_target" in bad.detail


def test_native_grader_requires_a_linker_before_authoring(tmp_path, monkeypatch):
    from merlin.agent import doctor

    monkeypatch.setenv("MERLIN_EXT_CHIPYARD", str(tmp_path))
    monkeypatch.setenv("RISCV", str(tmp_path))
    check = doctor._grader_python(native=True)
    assert check.status == "fail" and "MERLIN_EXT_CHIPYARD" in check.detail


def test_doctor_checks_the_bundle_a_model_tier_names(tmp_path, monkeypatch):
    from merlin.agent import doctor
    from merlin.agent.config import GradeTier

    def tier(*argv):
        return GradeTier("t", ("{python}", "-m", "merlin.oot", *argv), tmp_path)

    (tmp_path / "bundle.json").write_text("{}")
    monkeypatch.setenv("MERLIN_BUNDLE_DOCTOR_TEST", str(tmp_path))
    monkeypatch.delenv("MERLIN_BUNDLE_DOCTOR_NONE", raising=False)
    assert doctor._qualify_bundle(tier("sections", "grade", "--bundle-env", "MERLIN_BUNDLE_DOCTOR_TEST")).status == "ok"
    missing = doctor._qualify_bundle(tier("qualify", "--whole-phase", "--bundle-env", "MERLIN_BUNDLE_DOCTOR_NONE"))
    assert missing.status == "fail" and "set MERLIN_BUNDLE_DOCTOR_NONE" in missing.detail
    assert doctor._qualify_bundle(tier("qualify", "--bundle", ".")) is None
    assert doctor._qualify_bundle(tier("run", "--count", "3")) is None


def test_snapshot_marker_does_not_hide_public_design(tmp_path):
    from merlin.agent import doctor
    from merlin.agent.architect import _git_metadata

    root = tmp_path / "snapshot"
    root.mkdir()
    entry = root / ".git"
    entry.touch()
    assert _git_metadata(root) == []
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    entry.write_text("gitdir: ../metadata\n")
    (metadata / "commondir").write_text("../shared\n")
    assert _git_metadata(root) == [metadata, tmp_path / "shared"]
    design = REPO / "examples/designs/gemmini/spec"
    assert doctor._probe_design(design, (design.parent,)).status == "fail"
    assert doctor._probe_design(design, (design.parent / "experiments",)).status == "ok"


def test_expert_source_access_requires_pins_and_never_exposes_lift(tmp_path, monkeypatch):
    from hashlib import sha256

    from merlin.tools.cca import api, experts

    folder = tmp_path / "hidden"
    folder.mkdir()
    source = folder / "program.py"
    source.write_text("a" * 8000 + "last line")
    digest = sha256(source.read_bytes()).hexdigest()
    (folder / "COPYING").write_text("example license")
    license_hash = sha256((folder / "COPYING").read_bytes()).hexdigest()
    pins = {
        "schema": "merlin.cca_collection.v1",
        "license_file": "licenses/COPYING",
        "license_sha256": license_hash,
        "variants": {"case": {"source": source.name, "source_sha256": digest, "elf_sha256": "d" * 64}},
    }
    (folder / "provenance.json").write_text(json.dumps(pins))
    bindings = {"expert_sources": {"collection": folder}}
    assert "expert_source" not in _listing(_broker(tmp_path, "expert_sources"))
    broker = _broker(tmp_path, "expert_sources", bindings=bindings)
    actions = _listing(broker)
    assert set(actions) == {"expert_source"} and "collection" not in actions["expert_source"]["properties"]
    listing, failed = broker.call("expert_source", {})
    assert not failed and "case" in listing and "elf_sha256" not in listing and str(folder) not in listing
    excerpt, failed = broker.call("expert_source", {"expert_id": "case", "offset": 8000})
    assert not failed and excerpt.endswith("last line\n[end 8009]")
    evidence = json.loads((tmp_path / "broker.jsonl").read_text().splitlines()[-1])["evidence"]
    assert evidence == {"file": "program.py", "sha256": digest, "start": 8000, "end": 8009}
    assert broker.call("expert_source", {"collection": "other"})[1]
    assert broker.call("expert_source", {"expert_id": "../secret"})[1]
    assert "example license" in broker.call("expert_source", {"license": True})[0]
    monkeypatch.setattr(api, "expert_programs", lambda _: {"case": "e" * 64})
    with pytest.raises(ValueError, match="binaries differ"):
        experts.read_sources(folder, catalog=tmp_path / "experts.json")
    source.write_text("changed")
    assert broker.call("expert_source", {"expert_id": "case"})[1]
    source.unlink()
    source.symlink_to(folder / "COPYING")
    with pytest.raises(ValueError, match="regular source file"):
        experts.read_sources(folder)
