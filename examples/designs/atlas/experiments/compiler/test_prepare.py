import json
from pathlib import Path

from prepare import staged_config

from merlin.agent import stages
from merlin.agent.architect import hidden_paths
from merlin.agent.config import load_config


def test_performance_inherits_functional_gates_and_confirms_on_held_out_rtl(tmp_path):
    here = Path(__file__).parent
    for name in ("instructions.md", "task.md", "grader"):
        (tmp_path / name).symlink_to((here / name).resolve())
    functional = json.loads((here / "run.json").read_text())
    path = tmp_path / "staged.json"
    path.write_text(json.dumps(staged_config(functional)))
    base = load_config(path, run_dir=tmp_path / "run")
    assert tmp_path / ".env" in hidden_paths(base)
    plan = stages.load(path, base)
    first, perf = plan.stages
    assert functional["budget"]["max_rounds"] == 1 and "stages" not in functional
    assert plan.gates(first) == plan.gates(perf) == ["format", "penguin"]
    assert first.confirm == ("rtl-admit",) and plan.tier(first.confirm[0]).final
    assert perf.arms == perf.generations == len(perf.focus) == 3
    assert perf.objective.metric == "speedup" and perf.objective.min_gain == .02
    assert plan.tier(perf.objective.tier).measure
    confirm, = perf.confirm
    assert plan.tier(confirm).final and confirm not in perf.tiers
