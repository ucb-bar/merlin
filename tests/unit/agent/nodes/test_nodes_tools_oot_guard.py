"""The agent's oot tools hide held-out programs: own seed space, sandbox, no evaluation variables."""

import argparse

import pytest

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
    from pathlib import Path

    src = Path(__file__).resolve().parents[4] / "examples" / "agent" / "requantize" / "run.json"
    config = load_config(src, run_dir=tmp_path / "run")
    with pytest.raises(ConfigError, match="eval.seed"):
        dataclasses.replace(config, eval_seed=2**30).validate()


def test_agent_run_offers_approximate_cycles_under_the_same_guard(monkeypatch, capsys):
    import json
    import os

    from merlin.oot import run as execution

    seen = {}

    def fake_run(repo, **options):
        seen.update(engine=options["engine"], seed=options["seed"], sandbox=options["sandbox"],
                    env=os.environ.get("MERLIN_EVAL_SEED"))  # fmt: skip
        result = execution.Outcome("matmul_0_2x3x4", "matmul", {"m": 2, "k": 3, "n": 4}, True, "50 cycles", 50)
        return execution.RunReport(options["engine"], options["seed"], [], [result])

    monkeypatch.setattr(execution, "run", fake_run)
    monkeypatch.setenv("MERLIN_EVAL_SEED", "7")
    commands = argparse.ArgumentParser().add_subparsers()
    oot.register(commands)
    args = commands.choices["run"].parse_args(["--engine", "spike-timing", "--count", "1"])
    assert args.func(args) == 0
    assert seen == {"engine": "spike-timing", "seed": oot.SEED_SPACE, "sandbox": True, "env": None}
    reply = json.loads(capsys.readouterr().out)
    assert reply["metrics"]["fidelity"] == "approximate" and "approximate" in reply["summary"]
    (action,) = [a for a in oot.TOOLS[0].actions if a.name == "oot_run"]
    assert "spike-timing" in action.summary and "APPROXIMATE" in action.summary


def test_the_agent_cannot_reach_the_fpga(tmp_path, monkeypatch, capsys):
    from merlin.agent.nodes.tools import oot

    assert "MERLIN_ALLOW_FPGA" in oot.HIDDEN_ENV
    args = type("A", (), {"count": 1, "max_dim": 8, "engine": "firesim"})()
    assert oot._run(args) == 2 and "final grader tiers only" in capsys.readouterr().out
