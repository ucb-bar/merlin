"""The public OOT catalog supports exact replay and refuses changed files."""

import json
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.common.digest import sha256_file
from merlin.oot.cli import main
from merlin.oot.repository.dispatch_catalog import choices


ROOT = Path(__file__).resolve().parents[3]
DESIGN = ROOT / "examples/designs/gemmini/spec"
BUNDLE = ROOT / "tests/fixtures/frontend/int8"


@pytest.mark.parametrize("split", [False, True])
def test_catalog_uses_the_repositories_upstream_pass_order(tmp_path, capsys, split):
    from merlin.oot.repository.hooks import GLOBAL_PIPELINE, PLAN

    repo = tmp_path / "oot"
    flags = ["--split-pipeline"] if split else []
    assert main(["new", str(repo), "--target", "gemmini", "--flavor", "xdsl",
                 "--design", str(DESIGN), "--input", "merlin.placed", "--levels", "auto", *flags]) == 0
    capsys.readouterr()
    plan = repo / (GLOBAL_PIPELINE if split else PLAN)
    field = "passes" if split else "transforms"
    transforms = [{"pass": "layout.propagate", "options": {"pointwise_only": True}}, {"pass": "layout.propagate"}]
    plan.write_text(json.dumps(json.loads(plan.read_text()) | {field: transforms}))

    assert main(["dispatch", str(repo), "fixture", "--design", str(DESIGN), "--publish", str(BUNDLE)]) == 0
    catalog = Path(json.loads(capsys.readouterr().out)["catalog"]).parent
    assert json.loads((catalog / "selected-plan.json").read_text())["transforms"] == transforms
    record = json.loads((catalog / "forward/lowering.json").read_text())
    assert [row["pass"] for row in record["transforms"]] == [step["pass"] for step in transforms]


def test_discovery_catalog_preserves_typed_edges_and_cannot_admit_study(tmp_path):
    from merlin.agent.preflight import _panel_digest
    from merlin.contracts import load_design
    from merlin.oot.repository.dispatch_catalog import publish
    from merlin.oot.repository.scaffold import create

    repo = tmp_path / "oot"
    create(repo, target="gemmini", flavor="xdsl", levels=None, design=DESIGN, input="merlin.placed")
    directory, record = publish(BUNDLE, load_design(DESIGN), repo, verify_cpu=False)
    assert record["validation"] == {"cpu_checked": False, "interface_verified": True}
    index = record["programs"]["forward"]
    graph = json.loads((directory / index["dataflow"]).read_text())
    values = {row["value"] for row in graph["arguments"]}
    for operation in graph["operations"]:
        assert set(operation["inputs"]) <= values
        for result in operation["results"]:
            assert result["value"] not in values and result["type"]
            values.add(result["value"])
    with raises(ValueError, contains="CPU-checked baseline"):
        _panel_digest("MERLIN_DEVELOPMENT_DISPATCH_CATALOG", directory / "catalog.json", record["bundle_sha256"])


def test_dispatch_cli_publishes_lists_replays_and_checks_file_pins(tmp_path, capsys):
    repo = tmp_path / "oot"
    assert main(["new", str(repo), "--target", "gemmini", "--flavor", "xdsl",
                 "--design", str(DESIGN), "--input", "merlin.placed", "--levels", "auto"]) == 0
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


def test_catalog_offers_bound_tile_route_outside_the_cover_limit(tmp_path):
    contract = "a" * 64
    alternatives = [{"id": unit, "unit": unit, "sites": ["tile"], "ops": [0],
                     "signature": {"mapping": "matmul", "contract_sha256": contract}}
                    for unit in ("host", "gemmini")]
    catalog = {"programs": {"forward": {"program_key": "capture", "search": "search.json"}}}
    for incumbent, other in (("gemmini", "host"), ("host", "gemmini")):
        search = {"program_key": "capture", "components": [], "trial_queue": [],
                  "baseline": [incumbent], "alternatives": alternatives}
        (tmp_path / "search.json").write_text(json.dumps(search))
        (option,), _ = choices(tmp_path, catalog, "forward")
        assert option["kind"] == "region" and option["unit"] == other
        assert option["contract_sha256"] == contract and option["replaces"] == [incumbent]


def test_region_choice_is_replayable_outside_the_bounded_cover_queue(tmp_path):
    from merlin.contracts import load_design
    from merlin.oot.repository.dispatch_catalog import publish, replay
    from merlin.oot.repository.scaffold import create

    repo = tmp_path / "oot"
    create(repo, target="gemmini", flavor="xdsl", levels=None, design=DESIGN, input="merlin.placed",
           dispatch_schedules=("direct_convolution",))
    design = load_design(DESIGN)
    catalog, record = publish(BUNDLE, design, repo, catalog="limited", limit=1)
    listed, search = choices(catalog, record, "forward")
    assert not search["trial_queue"]
    summary = record["programs"]["forward"]
    assert summary["components"] == summary["listed_component_covers"] == len(search["components"])
    assert summary["capped_components"] > 0
    region = next(row for row in listed if row["kind"] == "region")
    receipt = replay(repo, "limited", design, "forward", region["choice"], tmp_path / "replay")
    assert receipt["check"]["ok"] and receipt["choice"]["region"] == region["region"]


def test_study_fusion_reuses_only_current_catalogs(tmp_path, monkeypatch):
    from merlin.contracts import load_design
    from merlin.oot.repository import dispatch_catalog
    from merlin.oot.repository.scaffold import create
    from merlin.testgen.workload import study_fusion
    from merlin.testgen.workload.study_readiness import _application

    design = load_design(DESIGN)
    repo = tmp_path / "oot"
    create(repo, target=design.name, flavor="xdsl", levels=None, design=DESIGN, input="merlin.placed")
    digest = sha256_file(BUNDLE / "bundle.json")
    capture = {"bundle": str(BUNDLE), "bundle_sha256": digest, "live_sections": [], "format": "as_authored",
               "phases": [{"phase": 0, "program": "forward", "aten_overloads": []}]}

    def publish(name):
        report = study_fusion.emit_fusion(design, {"captures": [capture]}, repo, tmp_path / name)
        (key, record), = report["catalogs"].items()
        assert record["status"] == "published"
        program = record["programs"]["forward"]
        assert program["listed_component_covers"] > program["components"]
        application = _application(design, repo, capture, {digest: key})
        assert application["multi_op_regions"] == program["multi_op_regions"]
        assert application["sites_with_device_alternatives"] == program["sites_with_device_alternatives"]
        return key

    first = publish("first")
    assert publish("unchanged") == first
    for module in (dispatch_catalog, study_fusion):
        monkeypatch.setattr(module, "discovery_digest", lambda: "1" * 64)
    with pytest.raises(ValueError, match="refresh-dispatch"):
        dispatch_catalog.read_catalog(repo, first, design)
    assert publish("changed") != first


def test_policy_qualification_exports_only_the_reusable_plan(tmp_path):
    from merlin.contracts import load_design
    from merlin.oot.repository.dispatch_catalog import publish, qualify_policy
    from merlin.oot.repository.scaffold import create

    repo = tmp_path / "oot"
    create(repo, target="gemmini", flavor="xdsl", levels=None, design=DESIGN, input="merlin.placed",
           dispatch_schedules=("direct_convolution",))
    design = load_design(DESIGN)
    publish(BUNDLE, design, repo, catalog="policy")
    plan = {"schema": "merlin.plan", "placement": {
        "units": ["gemmini"], "automatic": {"fusion": {"prefer": ["direct_convolution"]}},
    }}

    class Runner:
        identity = "a" * 64
        repeats = 1

        def measure(self, bundle, program, units, text, normalized, prepared, regions):
            return {"cycles": 80 if 'schedule = "direct_convolution"' in text else 100}

    destination = tmp_path / "tuning"
    assert qualify_policy(repo, "policy", design, destination, Runner(), plan)["passed"]
    result = json.loads((destination / "compiler-plan.json").read_text())
    assert result["placement"] == plan["placement"]
    assert not qualify_policy(repo, "policy", design, destination, Runner(), plan, min_speedup=1.5)["passed"]
    assert not (destination / "compiler-plan.json").exists()


def test_weight_reuse_needs_measured_load_reductions_on_both_arms():
    from merlin.oot.repository.dispatch_catalog import _confirmed_weight_reuse

    baseline = {"command_trace": {"weight_loads": 12}}
    faster = {"command_trace": {"weight_loads": 6}}
    samples = {"baseline": [baseline], "candidate": [faster]}
    assert _confirmed_weight_reuse({"samples": samples}, 1)
    assert not _confirmed_weight_reuse({"samples": samples}, 2)
    assert not _confirmed_weight_reuse({"samples": samples | {"candidate": [baseline]}}, 1)
    assert not _confirmed_weight_reuse({"samples": samples | {"candidate": [{}]}}, 1)


def test_baseline_timing_domain_distinguishes_model_limits_from_timeouts():
    from merlin.oot.grading.panel import _baseline_domain
    from merlin.oot.grading.run import Outcome

    timed = Outcome("timed", "conv", {}, True, cycles=42)
    unsupported = Outcome("unsupported", "conv", {}, True, profile={"unresolved": ["cache service"]})
    timeout = Outcome("timeout", "conv", {}, False, detail="time limit")
    assert _baseline_domain([timed, unsupported, timeout]) == (["unsupported"], ["timeout"])


def test_rv64_runner_binds_the_selected_repo_and_engine_without_mutating_environment(tmp_path, monkeypatch):
    import os

    from merlin.compiler.placement.experiment import DispatchRunner

    monkeypatch.setenv("MERLIN_DISPATCH_OOT", "old-compiler")
    monkeypatch.setenv("MERLIN_DISPATCH_ENGINE", "old-engine")
    runner = DispatchRunner.rv64(repository=tmp_path, engine="verilator-mx", invocation="first")
    assert runner.invocation == "first"
    with pytest.raises(ValueError, match="first or warm"):
        DispatchRunner.rv64(repository=tmp_path, invocation="mixed")
    assert runner.environment["MERLIN_DISPATCH_OOT"] == str(tmp_path.resolve())
    assert runner.environment["MERLIN_DISPATCH_ENGINE"] == "verilator-mx"
    assert os.environ["MERLIN_DISPATCH_OOT"] == "old-compiler"
    assert os.environ["MERLIN_DISPATCH_ENGINE"] == "old-engine"


def test_runner_pins_the_invocation_in_each_trial_and_rejects_mixed_samples(tmp_path):
    from merlin.compiler.placement.experiment import DispatchRunner

    # Return the same execution context even if the requested protocol changes.
    # A mismatched protocol must be detected independently of the adapter digest.
    counter = tmp_path / "counter"
    counter.write_text("""#!/usr/bin/env python3
import json, sys
from pathlib import Path
from merlin.oot.grading.measurement import invocation_protocol
r = json.loads(Path(sys.argv[1]).read_text())
protocol = invocation_protocol(r["invocation"], default_warm=False)
if r["program"] == "misreported":
    protocol = "unrelated"
print(json.dumps(dict(schema="merlin.dispatch_measurement.v1", trial_sha256=r["trial_sha256"],
                      exact=True, context_sha256="a"*64, protocol=protocol, cycles=5)))
""")
    counter.chmod(0o755)
    runner = DispatchRunner.rv64(invocation="first")
    runner.command = [str(counter)]

    def sample(program="forward"):
        return runner.measure(BUNDLE, program, {}, "interface", {}, "prepared", [])

    first = sample()
    with pytest.raises(ValueError, match="different invocation"):
        sample("misreported")
    runner.invocation = "warm"
    with pytest.raises(ValueError, match="context changed"):
        sample()
    runner = DispatchRunner.rv64(invocation="warm")
    runner.command = [str(counter)]
    assert sample()["trial_sha256"] != first["trial_sha256"]


def test_replay_composes_disjoint_covers(tmp_path):
    from merlin.contracts import load_design
    from merlin.oot.repository.dispatch_catalog import publish, replay
    from merlin.oot.repository.scaffold import create

    repo = tmp_path / "oot"
    create(repo, target="gemmini", flavor="xdsl", levels=None, design=DESIGN, input="merlin.placed")
    design = load_design(DESIGN)
    catalog, record = publish(BUNDLE, design, repo, catalog="compose")
    listed, _ = choices(catalog, record, "forward")
    first, second, *_ = [row["choice"] for row in listed if row["kind"] == "cover"]
    accepted = tmp_path / "composed"
    receipt = replay(repo, "compose", design, "forward", [second, first], accepted)
    assert receipt["check"]["ok"] and len(receipt["choices"]) == 2
    out = tmp_path / "refused"
    with raises(ValueError, contains="distinct choice IDs"):
        replay(repo, "compose", design, "forward", [first, first], out)
    assert not out.exists()
    assert sha256_file(catalog / "forward/interface.mlir") == record["programs"]["forward"]["sha256"]["interface"]


def test_agent_sees_distinct_routes_blocked_forms_and_remaining_pages(tmp_path, capsys):
    from types import SimpleNamespace

    from merlin.agent.nodes.tools.development import _choices
    from merlin.compiler.placement import place
    from merlin.contracts import load_design
    from merlin.oot.grading.probe import _dot

    a, b, c = "tensor<3x5xi8>", "tensor<5x7xi8>", "tensor<3x7xi32>"
    count = 9
    inputs = ", ".join(f"%a{i}: {a}" for i in range(count))
    results = ", ".join(f"%result{i}" for i in range(count))
    types = ", ".join([c] * count)
    text = f"module {{ func.func @forward({inputs}, %rhs: {b}) -> ({types}) {{\n"
    text += "".join(_dot(a, b, c, f"%a{i}", "%rhs", str(i)) for i in range(count))
    text += f"func.return {results} : {types}\n}} }}"
    search = place(text, [load_design(DESIGN)], {"automatic": {"priority": "device_first"}}).search
    site = search["components"][0]["sites"][0]
    search["refusals"].append({"code": "backend_capability", "sites": [site], "unit": "unit",
                               "mapping": "lane", "ops": [1], "parameters": {"elementwise": {}}})
    path = tmp_path / "search.json"
    path.write_text(json.dumps(search))
    entry = {"program_key": search["program_key"], "source_sites": count,
             "search": path.name, "sha256": {"search": sha256_file(path)}}
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"programs": {"forward": entry}}))

    def page(index):
        assert _choices(SimpleNamespace(program="forward", site=site, catalog=catalog, page=index)) == 0
        return json.loads(capsys.readouterr().out)["forward"]

    first = page(0)
    assert first["requires_backend_support"][0]["form"] == "dispatch_elementwise"
    assert first["component_covers"]["total"] > first["component_covers"]["listed"]
    assert first["has_next_page"]
    assert {key for r in first["alternatives"] for key in r["parameters"]} == {
        "batch_products", "retain", "row_stack"
    }
    assert all("concat_bytes" in row for row in first["covers"])
    assert {r["id"] for r in first["alternatives"]}.isdisjoint(r["id"] for r in page(1)["alternatives"])


def test_program_tool_lists_all_tile_residency_edges(tmp_path, capsys):
    from types import SimpleNamespace

    from merlin.agent.nodes.tools.development import _choices

    edges = [{"id": str(i), "producer": i, "consumer": i + 1, "kind": "retain_weight",
              "unit": "unit", "mapping": "dot"} for i in range(25)]
    search = {"program_key": "capture", "components": [], "alternatives": [], "baseline": [],
              "trial_queue": [], "refusals": [], "tile_reuse_candidates": edges}
    path = tmp_path / "search.json"
    path.write_text(json.dumps(search))
    entry = {"program_key": "capture", "source_sites": len(edges) + 1,
             "search": path.name, "sha256": {"search": sha256_file(path)}}
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"programs": {"forward": entry}}))

    seen = []
    for page in range(len(edges)):
        assert _choices(SimpleNamespace(program="forward", site=None, catalog=catalog, page=page)) == 0
        report = json.loads(capsys.readouterr().out)["forward"]
        assert report["tile_residency_count"] == len(edges)
        seen.extend(row["edge"] for row in report["tile_residency"])
        if not report["has_next_page"]:
            break
    assert not report["has_next_page"]
    assert seen == edges


def test_development_summary_counts_only_host_sites_without_a_device_route(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from merlin.agent.nodes.tools.development import _choices

    monkeypatch.chdir(tmp_path)
    host = dict(id="host", sites=["first", "second", "third"], unit="host", signature={})
    device = dict(id="legal", sites=["third"], unit="other", signature={"parameters": {}})
    blocked = dict(code="backend_capability", unit="unit", mapping="lane", ops=[1],
                   parameters={"elementwise": {"operation": "add"}})
    refusals = [dict(blocked, sites=[site]) for site in ("first", "second", "first", "third")]
    search = dict(program_key="capture", components=[], alternatives=[host, device], baseline=["host"],
                  trial_queue=[], refusals=refusals)
    path = Path("search.json")
    path.write_text(json.dumps(search))
    entry = dict(program_key="capture", source_sites=3, search=path.name, sha256={"search": sha256_file(path)})
    catalog = Path("catalog.json")
    catalog.write_text(json.dumps({"programs": {"entry": entry}}))
    assert _choices(SimpleNamespace(program=None, site=None, catalog=catalog)) == 0
    result = json.loads(capsys.readouterr().out)["entry"]
    assert result["host_gaps"] == [dict(unit="unit", mapping="lane", form="dispatch_elementwise",
                                       operation="add", sites=2, example="first")]


def test_program_index_scales_without_loading_every_search(tmp_path, capsys):
    from types import SimpleNamespace
    from merlin.agent.nodes.tools.broker import OUTPUT_CAP
    from merlin.agent.nodes.tools.development import _choices

    catalog = tmp_path / "catalog.json"
    names = [f"layer_{i}" for i in range(53)]
    catalog.write_text(json.dumps({"programs": {name: {"source_sites": i} for i, name in enumerate(names)}}))
    found = []
    for page in range(3):
        assert _choices(SimpleNamespace(program=None, site=None, catalog=catalog, page=page)) == 0
        payload = capsys.readouterr().out
        assert len(payload) < OUTPUT_CAP
        rows = json.loads(payload)
        assert all(row["has_next_page"] == (page < 2) for row in rows.values())
        found.extend(rows)
    assert found == names
