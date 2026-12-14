"""The agent's oot tools hide held-out programs: own seed space, sandbox, no evaluation variables."""

import argparse
from pathlib import Path

from tests.assertions import raises

from merlin.agent.config import ConfigError, load_config
from merlin.agent.nodes.tools import oot


def test_agent_probe_is_sandboxed_in_its_own_seed_space(monkeypatch):
    seen = {}

    def fake_probe(args):
        import os

        seen.update(seed=args.seed, sandbox=args.sandbox, env=os.environ.get("MERLIN_EVAL_SEED"))
        return 0

    monkeypatch.setattr("merlin.oot.cli._probe", fake_probe)
    monkeypatch.setenv("MERLIN_EVAL_SEED", "7")
    commands = argparse.ArgumentParser().add_subparsers()
    oot.register(commands)
    args = commands.choices["probe"].parse_args(["--seed", "7"])
    assert args.func(args) == 0
    assert seen == {"seed": oot.SEED_SPACE + 7, "sandbox": True, "env": None}
    assert oot.agent_seed(None) >= oot.SEED_SPACE


def test_eval_seeds_stay_below_the_agent_seed_space(tmp_path):
    import dataclasses
    src = Path(__file__).resolve().parents[3] / "fixtures/agent/requantize/run.json"
    config = load_config(src, run_dir=tmp_path / "run")
    with raises(ConfigError, contains="eval.seed"):
        dataclasses.replace(config, eval_seed=2**30).validate()


def test_agent_run_offers_estimated_cycles_under_the_same_guard(tmp_path, monkeypatch, capsys):
    import json
    import os

    from merlin.oot.grading import run as execution

    seen = {}

    def fake_run(repo, **options):
        seen.update(fidelity=options["fidelity"], engine=options["engine"], seed=options["seed"],
                    sandbox=options["sandbox"], sims=options["sims"],
                    env=os.environ.get("MERLIN_EVAL_SEED"))  # fmt: skip
        result = execution.Outcome("matmul_0_2x3x4", "matmul", {"m": 2, "k": 3, "n": 4}, True, "50 cycles", 50)
        return execution.RunReport("spike-timing", options["seed"], [], [result], fidelity="cycle-approx")

    monkeypatch.setattr(execution, "run", fake_run)
    monkeypatch.setenv("MERLIN_EVAL_SEED", "7")
    monkeypatch.setenv("MERLIN_AGENT_SCRATCH", str(tmp_path))  # outputs stay in the test's directory
    commands = argparse.ArgumentParser().add_subparsers()
    oot.register(commands)
    args = commands.choices["run"].parse_args(["--fidelity", "cycle-approx", "--count", "1", "--sims", "/elsewhere"])
    assert args.func(args) == 0
    assert seen == {"fidelity": "cycle-approx", "engine": None, "seed": oot.SEED_SPACE, "sandbox": True,
                    "sims": None, "env": None}  # the agent cannot point the run at its own declarations  # fmt: skip
    reply = json.loads(capsys.readouterr().out)
    assert reply["metrics"]["fidelity"] == "cycle-approx" and "estimates, not measurements" in reply["summary"]
    assert "on spike-timing" in reply["summary"]  # the option that ran, not the level asked for
    (action,) = [a for a in oot.TOOLS[0].actions if a.name == "oot_run"]
    assert "cycle-approx" in action.summary and "ESTIMATES" in action.summary


def test_the_agent_cannot_reach_the_fpga(tmp_path, monkeypatch, capsys):
    from merlin.agent.nodes.tools import oot
    from merlin.oot.repository import manifest

    assert "MERLIN_ALLOW_FPGA" in oot.HIDDEN_ENV
    monkeypatch.delenv("MERLIN_OOT_DESIGN", raising=False)
    monkeypatch.setattr(manifest, "load", lambda repo: type("M", (), {"target": "gemmini"})())
    repo = tmp_path  # a gemmini repository: its design declares firesim at fpga-sim
    for engine, fidelity in (("firesim", None), (None, "fpga-sim")):
        args = type("A", (), {"count": 1, "max_dim": 8, "engine": engine, "fidelity": fidelity, "repo": repo})()
        assert oot._run(args) == 2 and "final grader tiers only" in capsys.readouterr().out
