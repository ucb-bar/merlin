"""Compiler runs: scaffold, a commit per graded round, a tagged version with its records, and seeding."""

import json
import os
import sys
from pathlib import Path

import pytest

from merlin.agent import Architect, StopReason, load_config
from merlin.agent.codex import TurnOutcome, TurnStatus, Usage
from merlin.oot.repository import versions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oot"))
from oot_fixtures import fill  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _codex_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))


def _config(tmp_path, name, seed=None, final=False):
    grader = tmp_path / "grader"
    grader.mkdir(exist_ok=True)
    # A final tier that reports which tree it graded.
    (grader / "where.py").write_text(
        "import json, os\n"
        "ws = os.environ['MERLIN_LOOP_WORKSPACE']\n"
        "ok = os.path.isfile(os.path.join(ws, 'merlin-oot.json'))\n"
        "print(json.dumps({'passed': ok, 'summary': ws, 'checks': [{'name': 'tree', 'passed': ok}]}))\n"
    )
    (tmp_path / "task.md").write_text("Build a Gemmini compiler in the merlin.oot layout.")
    raw = {
        "name": name,
        "task": {"prompt_file": "task.md", "tools": ["oot"]},
        "loop": "compiler",
        "oot": {"target": "gemmini", "flavor": "xdsl", "levels": ["tile", "isa"]},
        "experiment": {"level": 1},
        "codex": {"model": "pinned", "effort": "low", "deny_read": ["grader"]},
        "grader": {
            "tiers": [
                {"name": "format", "argv": ["{python}", "-m", "merlin.oot", "check", "--verdict"], "cwd": "grader"},
                {
                    "name": "probe",
                    "argv": ["{python}", "-m", "merlin.oot", "probe", "--verdict", "--count", "2", "--seed", "5"],
                    "cwd": "grader",
                },
            ]
        },  # fmt: skip
        "budget": {"max_rounds": 2, "plateau_rounds": 0},
    }
    if seed:
        raw["seed"] = {"from": str(seed)}
    if final:
        tier = {"name": "held-out", "argv": ["{python}", "where.py"], "cwd": "grader", "final": True}
        raw["grader"]["tiers"].append(tier)
        raw["eval"] = {"seed": 3}
    (tmp_path / f"{name}.json").write_text(json.dumps(raw))
    return load_config(tmp_path / f"{name}.json", run_dir=tmp_path / name)


class Author:
    """Round 0 does nothing; round 1 writes a working compiler (or only notes, when already compiled)."""

    def __init__(self, workspace):
        self.workspace, self.prompts, self.turn = workspace, [], 0

    def run_turn(self, request):
        self.prompts.append(request.prompt)
        if self.turn == 1:
            fill(self.workspace)
            (self.workspace / "NOTES.md").write_text("two levels, trivial conversions\n")
        self.turn += 1
        report = json.dumps({"status": "continue", "summary": f"turn {self.turn}", "next_steps": []})
        usage = Usage(100, 50, 10, 0)
        return TurnOutcome(TurnStatus.COMPLETED, request.thread_id or "T", [], report, usage, usage, duration_s=1.0)

    def close(self):
        pass


def test_a_compiler_run_is_versioned_with_its_records(tmp_path):
    config = _config(tmp_path, "first")
    arch = Architect(config, runners={"author": Author(config.workspace)})
    result = arch.run()
    assert result.reason is StopReason.SOLVED and result.grant.id == "EL1"
    # The scaffold was committed, then each graded round, then the version.
    history = arch.run_dir / "oot.git"
    log = versions.git(history, "log", "--format=%s").splitlines()
    assert log[-1].startswith("start: merlin.oot scaffold") and log[0].startswith("version-1: solved")
    assert [r.commit for r in result.state.rounds] and all(r.commit for r in result.state.rounds)
    assert result.state.versions[0]["version"] == "version-1"
    tagged = tmp_path / "tagged"
    versions.extract(history, "version-1", tagged)
    record = json.loads((tagged / "experiment" / "reproduce.json").read_text())
    assert record["agent"]["model"] == "pinned" and record["agent"]["effort"] == "low"
    assert record["budget"]["max_rounds"] == 2 and record["experiment"]["grant"] == "EL1"
    assert record["repositories"]["merlin"]["commit"] and record["outcome"]["stop_reason"] == "solved"
    assert [t["name"] for t in record["experiment"]["tools"]] == ["oot"]
    assert "--level 1" in record["reproduce"]["command"] and "--max-rounds 2" in record["reproduce"]["command"]
    report = (tagged / "experiment" / "REPORT.md").read_text()
    assert "**solved**" in report and "merlin.oot layout**: ok" in report
    assert (config.workspace / "experiment" / "REPORT.md").is_file()


def test_final_tiers_grade_the_last_round_commit_before_the_version_is_tagged(tmp_path):
    config = _config(tmp_path, "first", final=True)
    result = Architect(config, runners={"author": Author(config.workspace)}).run()
    final, last = result.state.final, result.state.rounds[-1]
    assert result.reason is StopReason.SOLVED and final["passed"] and final["seed"] == 3
    assert final["commit"] == last.commit and final["round"] == last.index
    assert final["verdict"]["summary"].endswith(str(config.run_dir / "final" / "workspace"))
    record = json.loads((config.workspace / "experiment" / "reproduce.json").read_text())
    assert record["final"]["commit"] == last.commit and record["final"]["graders"]["held-out"]
    assert [t["final"] for t in record["task"]["grader"]] == [False, False, True]
    assert record["task"]["eval_seed"] == 3


def test_a_seeded_run_starts_from_the_last_version_and_is_told_so(tmp_path, monkeypatch):
    first = _config(tmp_path, "first")
    Architect(first, runners={"author": Author(first.workspace)}).run()
    monkeypatch.setenv("MERLIN_TEST_SEED", str(first.run_dir))
    second = _config(tmp_path, "second", seed="$MERLIN_TEST_SEED")
    author = Author(second.workspace)
    author.turn = 2  # the seed already compiles; this author only takes notes
    result = Architect(second, runners={"author": author}).run()
    seed = result.state.seed
    assert seed["ref"] == "version-1" and seed["verdict"]["passed"] is True
    assert (second.workspace / "NOTES.md").is_file()  # the seed's files, including the notes
    assert "# Starting point" in author.prompts[0] and seed["commit"][:12] in author.prompts[0]
    # The history continues the seed's: the new version is version-2.
    assert result.state.versions[0]["version"] == "version-2"
    record = json.loads((second.workspace / "experiment" / "reproduce.json").read_text())
    # A run dir is not a repository (it may sit inside one, as when the temp dir is in a checkout).
    assert record["seed"]["ref"] == "version-1"
    assert (record["repositories"]["seed"] or {}).get("root") != str(first.run_dir)


def test_an_soc_run_extends_a_base_run(tmp_path):
    """The showcase: one run builds a base compiler, the next builds an SoC compiler on top of its version."""
    from oot_fixtures import fill_extension

    base_config = _config(tmp_path, "rvv")
    Architect(base_config, runners={"author": Author(base_config.workspace)}).run()

    raw = json.loads((tmp_path / "rvv.json").read_text())
    raw.update(name="soc", oot={"target": "saturn_gemmini", "flavor": "xdsl", "levels": ["matrix"], "unit": "gemmini",
                                "extends": {"from": str(base_config.run_dir)}})  # fmt: skip
    (tmp_path / "soc.json").write_text(json.dumps(raw))
    soc = load_config(tmp_path / "soc.json", run_dir=tmp_path / "soc")

    class SocAuthor(Author):
        def run_turn(self, request):
            if self.turn == 0:
                assert (self.workspace / "base" / "gemmini-mlir" / "SOURCE.json").is_file()
                fill_extension(self.workspace)
            return super().run_turn(request)

    result = Architect(soc, runners={"author": SocAuthor(soc.workspace)}).run()
    assert result.reason is StopReason.SOLVED, result.state.rounds[-1].verdict
    assert result.state.base["ref"] == "version-1" and result.state.base["target"] == "gemmini"
    manifest = json.loads((soc.workspace / "merlin-oot.json").read_text())
    assert manifest["extends"]["commit"] == result.state.base["commit"]
    record = json.loads((soc.workspace / "experiment" / "reproduce.json").read_text())
    assert record["base"]["commit"] == result.state.base["commit"]


def test_a_run_can_ask_for_some_of_the_tiles_of_a_design(tmp_path):
    _config(tmp_path, "tiles")
    raw = json.loads((tmp_path / "tiles.json").read_text())
    raw["task"]["paths"] = {"DESIGN": str(REPO / "examples/designs/mx_gemmini/spec")}
    raw["oot"] |= {"target": "mx_gemmini", "input": "merlin.placed", "design_input": "DESIGN", "tile_mappings": ["matmul_fp8"]}
    (tmp_path / "tiles.json").write_text(json.dumps(raw))
    config = load_config(tmp_path / "tiles.json", run_dir=tmp_path / "tiles")
    Architect(config, runners={"author": Author(config.workspace)})._start(False)
    manifest = json.loads((config.workspace / "merlin-oot.json").read_text())
    assert manifest["tile_mappings"] == ["matmul_fp8"] and manifest["accepts"] == ["dispatch_tile"]


def test_a_run_can_ask_for_operations_of_the_isa_without_tiles(tmp_path):
    _config(tmp_path, "operations")
    raw = json.loads((tmp_path / "operations.json").read_text())
    raw["task"]["paths"] = {"DESIGN": str(REPO / "examples/designs/gemmini/spec")}
    raw["oot"] |= {"input": "merlin.placed", "design_input": "DESIGN", "accepts": ["dispatch", "dispatch_operation"],
                   "isa_operations": ["accumulate"], "author_lowering": True}
    (tmp_path / "operations.json").write_text(json.dumps(raw))
    config = load_config(tmp_path / "operations.json", run_dir=tmp_path / "operations")
    Architect(config, runners={"author": Author(config.workspace)})._start(False)
    manifest = json.loads((config.workspace / "merlin-oot.json").read_text())
    assert manifest["isa_operations"] == ["accumulate"] and manifest["accepts"] == ["dispatch", "dispatch_operation"]


def test_a_seeded_run_gives_every_tier_the_seed_version_as_its_baseline(tmp_path):
    first = _config(tmp_path, "first")
    unseeded = Architect(first, runners={"author": Author(first.workspace)})
    assert not any("MERLIN_BASELINE" in t.env for t in unseeded.grader.graders)
    unseeded.run()
    assert not (first.run_dir / "baseline").exists()

    second = _config(tmp_path, "second", seed=first.run_dir, final=True)
    author = Author(second.workspace)
    author.turn = 2  # the seed already compiles
    arch = Architect(second, runners={"author": author})
    baseline = second.run_dir / "baseline"
    for tier in (*arch.grader.graders, *arch.final_grader.graders):
        assert tier.env["MERLIN_BASELINE"] == str(baseline)
        # Sandboxed graders may read the baseline (the seed the agent started from); the agent may not.
        assert str(baseline.resolve()) not in tier.env["MERLIN_LOOP_DENY"].split(os.pathsep)
    assert baseline.resolve() in arch.deny
    assert all(t.env["MERLIN_EVAL_SEED"] == "3" for t in arch.final_grader.graders)
    assert not any("MERLIN_EVAL_SEED" in t.env for t in arch.grader.graders)
    result = arch.run()
    seed = result.state.seed
    assert seed["baseline"] == "baseline" and (baseline / "merlin-oot.json").is_file()
    assert versions.extract(first.run_dir / "oot.git", "version-1", tmp_path / "v1") == seed["commit"]
    assert (baseline / "NOTES.md").read_text() == (tmp_path / "v1" / "NOTES.md").read_text()
    record = json.loads((second.workspace / "experiment" / "reproduce.json").read_text())
    assert record["seed"] == {"source": str(first.run_dir), "ref": "version-1", "commit": seed["commit"],
                              "baseline": "baseline"}  # fmt: skip


def test_only_the_tier_that_names_a_baseline_may_read_it(tmp_path, monkeypatch):
    monkeypatch.setenv("REFERENCE", str(tmp_path / "reference"))
    _config(tmp_path, "run")
    raw = json.loads((tmp_path / "run.json").read_text())
    raw["grader"]["tiers"][1]["argv"] += ["--baseline-env", "REFERENCE"]
    (tmp_path / "run.json").write_text(json.dumps(raw))
    config = load_config(tmp_path / "run.json", run_dir=tmp_path / "run")
    arch, hidden = Architect(config, runners={"author": Author(config.workspace)}), tmp_path / "reference"
    assert hidden in arch.deny
    assert [str(hidden) in tier.env["MERLIN_LOOP_DENY"].split(os.pathsep) for tier in arch.grader.graders] == [True, False]


def test_background_grading_leaves_the_same_history_and_version(tmp_path):
    """The author runs one round past the solve while it is graded; that round is neither committed nor released."""
    import dataclasses

    from merlin.agent import GradeSchedule

    class Keeps(Author):
        def run_turn(self, request):
            if self.turn == 2:  # the round past the stop: edits that must not reach the version
                (self.workspace / "LATER.md").write_text("after the solve\n")
            return super().run_turn(request)

    def tree(arch, ref):
        listing = versions.git(arch.run_dir / "oot.git", "ls-tree", "-r", ref).splitlines()
        # Records name the run; compiled bytecode embeds its source's mtime: neither says what was graded.
        skip = ("experiment/REPORT.md", "experiment/reproduce.json")
        return [line for line in listing if not line.endswith(skip) and "__pycache__" not in line]

    runs = {}
    for background in (False, True):
        (tmp_path / str(background)).mkdir()
        config = _config(tmp_path / str(background), "first")
        config = dataclasses.replace(config, grading=GradeSchedule(background=background),
                                     budget=dataclasses.replace(config.budget, max_rounds=3))  # fmt: skip
        arch = Architect(config, runners={"author": Keeps(config.workspace)})
        runs[background] = (arch, arch.run())
    (blocking, plain), (background, overlapped) = runs[False], runs[True]
    assert overlapped.reason is plain.reason is StopReason.SOLVED
    assert [r.index for r in overlapped.state.overrun] == [2] and not plain.state.overrun
    log = [versions.git(a.run_dir / "oot.git", "log", "--format=%s").splitlines() for a in (blocking, background)]
    assert log[0] == log[1]
    for before, after in zip(plain.state.rounds, overlapped.state.rounds, strict=True):
        assert tree(blocking, before.commit) == tree(background, after.commit)
    assert tree(blocking, "version-1") == tree(background, "version-1")
    assert not (background.config.workspace / "LATER.md").exists()
    assert (background.run_dir / "rounds" / "002.overrun" / "snapshot" / "LATER.md").is_file()
