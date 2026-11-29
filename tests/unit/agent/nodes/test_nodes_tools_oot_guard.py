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
