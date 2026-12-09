"""The public OOT catalog supports exact replay and refuses changed files."""

import json
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.oot.cli import main
from merlin.oot.repository.dispatch_catalog import choices


ROOT = Path(__file__).resolve().parents[3]
DESIGN = ROOT / "examples/designs/gemmini/spec"
BUNDLE = ROOT / "tests/fixtures/frontend/int8"


def test_catalog_uses_the_repositories_upstream_pass_order(tmp_path, capsys):
    repo = tmp_path / "oot"
    assert main(["new", str(repo), "--target", "gemmini", "--flavor", "xdsl",
                 "--design", str(DESIGN), "--input", "merlin_iface", "--levels", "auto"]) == 0
    capsys.readouterr()
    plan = repo / "global-opt/plan.json"
    transforms = [{"pass": "layout.propagate"}, {"pass": "layout.islands"}]
    plan.write_text(json.dumps(json.loads(plan.read_text()) | {"transforms": transforms}))

    assert main(["dispatch", str(repo), "fixture", "--design", str(DESIGN), "--publish", str(BUNDLE)]) == 0
    catalog = Path(json.loads(capsys.readouterr().out)["catalog"]).parent
    assert json.loads((catalog / "selected-plan.json").read_text())["transforms"] == transforms
    record = json.loads((catalog / "forward/lowering.json").read_text())
    assert [row["pass"] for row in record["transforms"]] == [step["pass"] for step in transforms]


def test_dispatch_cli_publishes_lists_replays_and_checks_file_pins(tmp_path, capsys):
    repo = tmp_path / "oot"
    assert main(["new", str(repo), "--target", "gemmini", "--flavor", "xdsl",
                 "--design", str(DESIGN), "--input", "merlin_iface", "--levels", "auto"]) == 0
    capsys.readouterr()
    command = ["dispatch", str(repo), "fixture", "--design", str(DESIGN)]
    assert main([*command, "--publish", str(BUNDLE)]) == 0
    catalog = Path(json.loads(capsys.readouterr().out)["catalog"])
    assert main([*command, "--admission"]) == 0
    assert json.loads(capsys.readouterr().out)["precision_proposals"] == {}
    assert main([*command, "--program", "forward"]) == 0
    rows = json.loads(capsys.readouterr().out)["forward"]
    assert rows and len({row["choice"] for row in rows}) == len(rows)
    out = tmp_path / "replay"
    replay = [*command, "--program", "forward", "--choice", rows[0]["choice"], "--out", str(out)]
    assert main(replay) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["check"]["ok"] and receipt["interface_sha256"] != receipt["baseline_sha256"]
    assert (out / "forward/interface.mlir").is_file()
    assert json.loads((out / "catalog-replay.json").read_text()) == receipt

    runner = tmp_path / "counter"
    runner.write_text('''#!/usr/bin/env python3
import json
import sys
request = json.load(open(sys.argv[1]))
print(json.dumps({"schema": "merlin.dispatch_measurement.v1", "trial_sha256": request["trial_sha256"],
                  "context_sha256": "a" * 64, "cycles": len(request["regions"]) + 1, "exact": True}))
''')
    runner.chmod(0o755)
    tuning = tmp_path / "tuning"
    measure = [*command, "--runner", str(runner), "--out", str(tuning), "--repeats", "1"]
    assert main(measure) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["programs"]["forward"]["cover"] == "confirmed_on_runner"
    assert (tuning / "selected-plan.json").is_file()

    search = catalog.parent / "forward/dispatch-search.json"
    search.write_text(search.read_text() + "\n")
    assert main(replay) == 1
    assert "differs from the dispatch catalog digest" in capsys.readouterr().err
    assert main(measure) == 1
    assert "differs from the dispatch catalog digest" in capsys.readouterr().err
    assert main([*command, "--admission"]) == 1
    assert "differs from the dispatch catalog digest" in capsys.readouterr().err


def test_catalog_lists_a_repeated_component_as_an_explicit_choice(tmp_path):
    shared = {"class": "family", "baseline": "current", "options": {"current": [], "candidate": []}}
    search = {"program_key": "capture", "components": [shared | {"sites": [site]} for site in ("a", "b")],
              "trial_queue": [{"class": "family", "baseline": "current", "option": "candidate",
                               "rank_in_component": 0}]}
    (tmp_path / "search.json").write_text(json.dumps(search))
    record = {"programs": {"forward": {"program_key": "capture", "search": "search.json"}}}
    (representative, occurrence), _ = choices(tmp_path, record, "forward")
    assert representative["rank_in_component"] == 0
    assert occurrence["sites"] == ["b"] and occurrence["choice"] != representative["choice"]


def test_rv64_runner_binds_the_selected_repo_and_engine_without_mutating_environment(tmp_path, monkeypatch):
    import os

    from merlin.compiler.placement.experiment import DispatchRunner

    monkeypatch.setenv("MERLIN_DISPATCH_OOT", "old-compiler")
    monkeypatch.setenv("MERLIN_DISPATCH_ENGINE", "old-engine")
    runner = DispatchRunner.rv64(repository=tmp_path, engine="verilator-mx")
    assert runner.environment["MERLIN_DISPATCH_OOT"] == str(tmp_path.resolve())
    assert runner.environment["MERLIN_DISPATCH_ENGINE"] == "verilator-mx"
    assert os.environ["MERLIN_DISPATCH_OOT"] == "old-compiler"
    assert os.environ["MERLIN_DISPATCH_ENGINE"] == "old-engine"


def test_replay_composes_disjoint_covers(tmp_path):
    from merlin.contracts import load_design
    from merlin.oot.repository.dispatch_catalog import publish, replay
    from merlin.oot.repository.scaffold import create

    repo = tmp_path / "oot"
    create(repo, target="gemmini", flavor="xdsl", levels=None, design=DESIGN, input="merlin_iface")
    design = load_design(DESIGN)
    catalog, record = publish(BUNDLE, design, repo, catalog="compose")
    listed, _ = choices(catalog, record, "forward")
    first, second, *_ = [row["choice"] for row in listed if row["kind"] == "cover"]
    accepted = tmp_path / "composed"
    receipt = replay(repo, "compose", design, "forward", [second, first], accepted)
    assert receipt["check"]["ok"] and len(receipt["choices"]) == 2
    out = tmp_path / "refused"
    with pytest.raises(ValueError, match="distinct choice IDs"):
        replay(repo, "compose", design, "forward", [first, first], out)
    assert not out.exists()
    assert sha256_file(catalog / "forward/interface.mlir") == record["programs"]["forward"]["sha256"]["interface"]
