"""Prompt frontmatter, trait-based selection and staging."""

from pathlib import Path

import pytest

from tests.assertions import raises

from merlin import library
from merlin.contracts import load_design
from merlin.contracts.hardware.traits import derive

DESIGNS = Path(__file__).resolve().parents[2] / "examples" / "designs"


def write(root, rel, requires=(), any_=(), body="Guidance.\n"):
    path = root / f"{rel}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    front = [f"id: {rel}", f"title: {rel}", f"requires: {list(requires)!r}".replace("'", '"'),
             f"any: {list(any_)!r}".replace("'", '"'), "facts: []", "sources: []"]
    path.write_text("---\n" + "\n".join(front) + "\n---\n" + body)
    return path


def test_selection_follows_requires_and_any(tmp_path):
    write(tmp_path, "compute/systolic", ["systolic"])
    write(tmp_path, "communication/mmio", ["mmio_csr"])
    write(tmp_path, "numerics/float", any_=["bf16", "fp8"])
    write(tmp_path, "method/evidence")
    prompts = library.load(tmp_path)
    gemmini = derive(load_design(DESIGNS / "gemmini" / "spec"))
    atlas = derive(load_design(DESIGNS / "atlas" / "spec"))
    assert [p.id for p in library.select(gemmini, prompts)] == ["compute/systolic", "method/evidence"]
    assert [p.id for p in library.select(atlas, prompts)] == [
        "communication/mmio", "compute/systolic", "method/evidence", "numerics/float"]
    mmio = next(p for p in prompts if p.id == "communication/mmio")
    assert mmio.reason(gemmini) == "missing ['mmio_csr']"


@pytest.mark.parametrize("front, message", [
    ('id: other\ntitle: t\nrequires: []\nany: []\nfacts: []\nsources: []', "is not its path"),
    ('id: x\ntitle: t\nrequires: ["gemmini"]\nany: []\nfacts: []\nsources: []', "not traits"),
    ('id: x\ntitle: t\nrequires: []\nany: []\nfacts: []', "needs"),
])
def test_malformed_frontmatter_is_refused(tmp_path, front, message):
    path = tmp_path / "x.md"
    path.write_text(f"---\n{front}\n---\nbody\n")
    with raises(ValueError, contains=message):
        library.parse(path, tmp_path)


def test_staging_copies_the_selection_with_digests(tmp_path):
    write(tmp_path / "src", "compute/systolic", ["systolic"])
    prompts = library.load(tmp_path / "src")
    record = library.stage(prompts, tmp_path / "out")
    assert (tmp_path / "out" / "compute" / "systolic.md").read_text() == (tmp_path / "src/compute/systolic.md").read_text()
    assert set(record["prompts"]) == {"compute/systolic"}
    with pytest.raises(FileExistsError):
        library.stage(prompts, tmp_path / "out")


def test_agent_templates_are_separate_from_the_optimization_library():
    from merlin.agent import prompts

    package = DESIGNS.parents[1] / "src" / "merlin"
    assert not (package / "prompts").exists()
    assert prompts.ROOT == package / "agent" / "prompts"
    assert "You are working inside a harness" in prompts.text("developer/harness")
    assert library.prompt_root() == DESIGNS.parents[1] / "lib" / "prompts"
    assert (library.prompt_root() / "mechanisms/catalog.json").is_file()
    assert not any(p.id.startswith(("developer/", "turns/", "roles/")) for p in library.load())


def test_every_library_prompt_parses():
    for prompt in library.load():
        assert prompt.body.strip(), prompt.id


@pytest.mark.parametrize("name, present, absent", [
    ("gemmini", {"compute/systolic", "communication/rocc", "memory/scratchpad-accumulator", "numerics/int8-int32-accumulation"},
     {"communication/mmio-csr", "numerics/block-scaled", "compute/simt"}),
    ("atlas", {"compute/systolic", "compute/reduction-tree", "compute/vector", "memory/register-files-and-caches",
               "communication/mmio-csr", "communication/dma", "numerics/mixed-precision-float"},
     {"communication/rocc", "memory/scratchpad-accumulator", "numerics/int8-int32-accumulation", "compute/simt"}),
    ("mx_gemmini", {"compute/systolic", "compute/vector", "communication/rocc", "numerics/block-scaled",
                    "numerics/mixed-precision-float"}, {"communication/mmio-csr"}),
])
def test_library_selection_follows_each_designs_traits(name, present, absent):
    chosen = {p.id for p in library.select(derive(load_design(DESIGNS / name / "spec")))}
    assert present <= chosen and not absent & chosen
    assert {"method/evidence", "method/generalization"} <= chosen


def test_transform_catalog_uses_real_passes_and_selected_design_traits(capsys):
    import json

    from merlin.cli import main
    from merlin.common.digest import is_sha256
    from merlin.compiler.pipeline import TRANSFORMS
    from merlin.oot.repository.hooks import family_requirements

    spec = DESIGNS / "gemmini" / "spec"
    design = load_design(spec)
    assert main(["lib", "transforms", str(spec)]) == 0
    published = json.loads(capsys.readouterr().out)
    assert published == library.transformations(design)
    assert published["design_sha256"] == design.sha256
    for row in published["global_transforms"]:
        transform = TRANSFORMS[row["pass"]]
        assert row["implementation"] == transform.source_record()
        assert {key: item["default"] for key, item in row["options"].items()} == transform.options
        assert {key: item["minimum"] for key, item in row["options"].items() if "minimum" in item} == transform.minimums
    changed = load_design(DESIGNS / "atlas" / "spec")
    observed = {row["family"]: row for row in published["target_families"]}
    reduced = {row["family"]: row for row in library.transformations(changed)["target_families"]}
    for name, requirements in family_requirements().items():
        assert observed[name]["requires"] == list(requirements)
        assert observed[name]["eligible"] is (not observed[name]["missing_traits"])
        assert is_sha256(observed[name]["implementation"]["tree_sha256"])
        assert reduced[name]["implementation"] == observed[name]["implementation"]
    assert observed["systolic"]["eligible"] and not reduced["systolic"]["eligible"]
    assert "accumulator" in reduced["systolic"]["missing_traits"]


def test_strategy_catalog_reports_checked_family_entry_points_and_fallbacks(monkeypatch):
    from importlib import import_module
    from inspect import Parameter, signature

    from merlin.common.digest import sha256_file
    from merlin.compiler.pipeline import Transform
    from merlin.compiler.target.common.library_sources import library_modules

    spec = load_design(DESIGNS / "gemmini" / "spec")
    unexpanded = library.transformations(spec)
    def unexpected_pass_digest(_):
        pytest.fail("strategy inspection should not open unrelated global transforms")

    monkeypatch.setattr(Transform, "source_record", unexpected_pass_digest)
    expanded = library.transformations(spec, strategies="systolic")
    systolic, = [row for row in unexpanded["target_families"] if row["family"] == "systolic"]
    assert expanded["family"] == systolic
    assert expanded["schema"] == "merlin.lib.schedule_strategies"
    strategies = expanded["strategies"]
    by_name = {}
    for row in strategies:
        module, _, name = row["entrypoint"].rpartition(".")
        assert module in library_modules()
        owner = import_module(module)
        function = getattr(owner, name)
        assert row["implementation_sha256"] == sha256_file(owner.__file__)
        assert row["required_arguments"] == [p.name for p in signature(function).parameters.values()
                                              if p.default is Parameter.empty
                                              and p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
        assert row["optional_arguments"] == [p.name for p in signature(function).parameters.values()
                                              if p.default is not Parameter.empty
                                              and p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)]
        assert row["admission_event"] == function.admission_api
        assert row["fallback"] == function.admission_fallback_route
        by_name[name] = row
    assert "consumer emits nothing on refusal" in by_name["schedule_dense_shared_rhs"]["fallback"]
    panels = by_name["schedule_dense_shared_rhs_panels"]
    assert "one verified loop body for all full panels" in panels["contract"]
    assert "raw accumulator-width outputs" in panels["contract"]
    assert "emits no segmented RHS schedule" in panels["fallback"]
    joined = by_name["schedule_dense_row_join"]
    assert "One physical M tile" in joined["contract"]
    assert "original shared RHS route" in joined["fallback"]
    assert {"dispatch", "storage", "epoch_law", "transfers", "external_buffers_disjoint"} <= set(
        joined["required_arguments"]
    )
    pipeline = by_name["schedule_dense_pipeline"]
    assert {"automatic_panels", "pipeline_admission", "source_identity"} <= set(pipeline["optional_arguments"])
    assert "independently qualified overlap law" in pipeline["contract"]
    assert "keeps the compact planner" in pipeline["contract"]
    assert "original readout" in by_name["schedule_dense_ready_readout"]["fallback"]
    assert "materializer emits nothing on refusal" in by_name["materialize_grouped_rolling_window"]["fallback"]
    assert "issue/progress laws" in by_name["materialize_grouped_rolling_window"]["contract"]
    with raises(ValueError, contains="unknown family, subpackage, module or entry"):
        library.transformations(spec, strategies="unregistered")


def test_grouped_rolling_catalog_fallback_is_reported_by_real_refusal(monkeypatch):
    from merlin.compiler.target.common import library_sources
    from merlin.compiler.target.systolic.spatial.rolling_window import materialize_grouped_rolling_window

    monkeypatch.setattr(library_sources, "_ADMISSIONS", {})
    monkeypatch.setattr(library_sources, "_ADMISSION_STATE", {"dropped": 0, "exit_hook": True})
    with raises(ValueError, contains="requires its original rolling-window plan"):
        materialize_grouped_rolling_window(None, output_rows=2)
    event = materialize_grouped_rolling_window.admission_api
    refused = [row for row in library_sources.admission_records() if row["api"] == event and not row["admitted"]]
    assert any(row["fallback_route"] == materialize_grouped_rolling_window.admission_fallback_route for row in refused)


# ---- the catalog of library entries -----------------------------------------------------------------

#: Reviewed admission entry points without a catalog entry, each with the reason; the list may only shrink.
UNCATALOGED = {
    "merlin.compiler.target.systolic.convolution.choices.plan_convolution_rhs_phases":
        "no test calls it, so the catalog has no test line to offer",
}


def test_every_catalog_entry_names_real_code_traits_and_a_test():
    import ast
    import json

    from merlin.contracts.hardware.traits import TRAITS
    from merlin.oot.engines.declarations import WORK
    from merlin.oot.repository.hooks import family_requirements

    root = DESIGNS.parents[1]
    entries = library.catalog()
    families = set(family_requirements()) | {"global"}
    lean = json.loads((root / "src/merlin/verification/proofs/theorems.json").read_text())
    for entry in entries.values():
        assert entry["family"] in families and set(entry["requires"]) | set(entry["any"]) <= TRAITS, entry["id"]
        for key in ("call", "checker"):
            assert callable(library.resolve(entry[key])), entry[key]
        assert entry["proof"] in library.PROOFS
        assert set(entry["relieves"]) <= {*WORK, "waiting"}, entry["id"]
        assert (entry["proof"] == "lean:proved") == ("lean" in entry) and ("lean" not in entry or entry["lean"] in lean), entry
        assert entry["when"].strip() and entry["effect"].strip()
        path, _, node = entry["test"].partition("::")
        tree = ast.parse((root / path).read_text())
        assert node.partition("[")[0] in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}, entry["test"]
        assert library.test_line(entry), f"{entry['test']} never calls {entry['call']}"
    # The refuted primitive stays off the menu until a verified hoist replaces it.
    assert not any(entry["call"].endswith(":hoist_config") for entry in entries.values())


def test_an_author_is_offered_only_the_entries_a_test_runs_on_more_than_one_design():
    import ast

    root, designs = DESIGNS.parents[1], [path.parent.name for path in DESIGNS.glob("*/spec")]
    offered = library.offered()
    assert offered and len(offered) < len(library.catalog())
    for entry in offered.values():
        path, _, name = entry["transfer"].partition("::")
        test, = (node for node in ast.parse((root / path).read_text()).body if getattr(node, "name", None) == name)
        assert sum(repr(design) in ast.unparse(test) for design in designs) > 1, entry["id"]
    sources = {path.relative_to(library.catalog_path().parent).as_posix() for path in library.offered_sources()}
    assert {f"target/{entry['call'].partition(':')[0].split('.target.')[1].replace('.', '/')}.py"
            for entry in offered.values()} <= sources
    assert not any(name.startswith("target/systolic/") for name in sources)  # the planner and what runs on one design


LEVEL_STUDIES = [
    DESIGNS.parent / f"experiments/full/{name}.yaml"
    for name in ("el1-native", "el2-framework", "el3-optimizer", "el4-experts")
]


def test_each_level_preserves_the_common_grader_and_only_its_own_tools():
    from merlin.agent.config import load_config, read_settings
    from merlin.agent.experiments.recipes import preview

    studies = [read_settings(path) for path in LEVEL_STUDIES]
    runs = [study["run"] for study in studies]
    assert len({load_config(path).task for path in LEVEL_STUDIES}) == 1
    assert runs[0]["compiler_profile"] == "native" and "oot" not in runs[0]
    assert runs[1]["oot"] == runs[2]["oot"] == runs[3]["oot"]
    assert runs[1]["oot"]["author_lowering"] and "commands" not in runs[1]["oot"]["levels"]
    for level, study in enumerate(studies, 1):
        assert "runs" not in study and len(study["arms"]) == 1
        assert study["arms"][0]["level"] == level
        assert (study["repeats"], study["authoring_seconds"], study["cpu_budget"]) == (3, 14400, 15)
        # Private input bindings include the two public development catalogs
        # only when this level actually grants the development tool.
        catalogs = {"$MERLIN_DEVELOPMENT_DISPATCH_CATALOG", "$MERLIN_DEVELOPMENT_WITNESS_CATALOG"}
        grader = study["run"]["grader"]
        assert catalogs.intersection(grader["private_inputs"]) == (catalogs if level >= 3 else set())
        assert {k[1:] for k in catalogs if k[1:] in study["preparation"]["files"]} == (
            {k[1:] for k in catalogs} if level >= 3 else set())
        common = [path for path in grader["private_inputs"] if path not in catalogs]
        assert dict(grader, private_inputs=common) == runs[0]["grader"]
        full, = (tier for tier in study["run"]["grader"]["tiers"] if "--all-functional" in tier["argv"])
        assert full["final"] and full["name"] not in study["run"]["stages"][0]["tiers"]
        assert study["run"]["stages"] == runs[0]["stages"]
        assert ("MERLIN_EXPERT_CATALOG" in study["preparation"]["files"]) == (level == 4)
        assert ("cca" in study["run"]["task"].get("tool_inputs", {})) == (level == 4)
        assert ("cca" in preview(study)["configurations"][0]["tools"]) == (level == 4)


def test_short_levels_keep_the_full_grader_and_expose_the_compiler_abi():
    from merlin.agent.config import load_config, read_settings
    from merlin.agent.experiments.recipes import preview

    framework = ["design", "frontend", "oot"]
    optimizer = [*framework, "circt", "development", "lower", "schedule", "transformations"]
    prompts = set()
    for path, tools in zip(LEVEL_STUDIES, [[], framework, optimizer, [*optimizer, "cca"]], strict=True):
        pilot = path.parents[1] / "pilots" / path.name
        study = read_settings(pilot)
        assert study["start"] == "fresh" and study["run"]["compiler"] == {"hardware_control": "forbidden"}
        assert (study["repeats"], study["authoring_seconds"], study["cpu_budget"]) == (1, 1800, 15)
        assert study["run"] == read_settings(path)["run"]
        assert preview(study)["configurations"][0]["tools"] == tools
        prompts.add(load_config(pilot).instructions)
    assert len(prompts) == 1
    instructions = prompts.pop()
    assert "./compile INPUT OUT" in instructions and "OUT/forward.o" in instructions


@pytest.mark.parametrize("study", LEVEL_STUDIES)
def test_only_a_final_tier_reads_the_network_that_the_ladder_keeps_unseen(study):
    import json

    from merlin.agent.config import read_settings
    from merlin.agent.preflight import declared_inputs

    unseen = "MERLIN_UNSEEN_BUNDLE"
    run, roles = read_settings(study)["run"], declared_inputs(study)
    assert unseen in roles["files"] and unseen not in (roles["development"], roles["qualification"])
    tier, = (tier for tier in run["grader"]["tiers"] if unseen in tier["argv"])
    assert tier["final"] and "--whole-phase" in tier["argv"] and unseen not in json.dumps(run["task"])


#: Study files whose agents start from Merlin's generated ``commands`` compiler instead of an empty scaffold. Their
#: numbers measure a change to that compiler, never what an agent builds. The list may only shrink.
SEEDED = {f"examples/{name}" for name in (
    "experiments/pilots/transformation-library.yaml", "experiments/pilots/scheduling-multi-shape.yaml",
    "experiments/pilots/scheduling-single-shape.yaml")}


def test_no_new_study_starts_an_agent_from_the_generated_compiler(monkeypatch):
    monkeypatch.setenv("MERLIN_EXPERIMENT_DESIGN", "gemmini")
    from merlin.agent.config import read_settings, run_variants

    root, found = DESIGNS.parent.parent, set()
    studies = (p for p in DESIGNS.parent.rglob("*") if p.suffix in (".yaml", ".json") and "experiments" in p.parts)
    for path in sorted(studies):
        raw = read_settings(path)
        for run in [*run_variants(raw).values(), raw.get("run"), raw] if isinstance(raw, dict) else []:
            oot = run.get("oot") if isinstance(run, dict) else None
            if isinstance(oot, dict) and run.get("compiler_profile") and "commands" in oot.get("levels", ()) \
                    and not oot.get("author_lowering"):
                found.add(str(path.relative_to(root)))
    assert found == SEEDED


def test_every_reviewed_admission_entry_point_is_catalogued():
    from merlin.compiler import target

    catalogued = {entry["call"].replace(":", ".") for entry in library.catalog().values()}
    points = {row["entrypoint"] for row in library._schedule_strategies(target.__name__)}
    assert points - catalogued == set(UNCATALOGED)


def test_catalog_test_lines_run(tmp_path):
    import subprocess
    import sys

    tests = sorted({entry["test"] for entry in library.catalog().values()})
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rsxX",
                          f"--basetemp={tmp_path}", *tests], cwd=DESIGNS.parents[1], capture_output=True, text=True)
    summary = out.stdout.strip().splitlines()[-1]
    assert out.returncode == 0 and summary.startswith(f"{len(tests)} passed") and "skipped" not in summary, out.stdout[-3000:]


def test_mechanism_guides_point_to_catalog_entries():
    import json

    entries = library.catalog()
    root = DESIGNS.parents[1] / "lib" / "prompts"
    linked = set()
    for mechanism in json.loads((root / "mechanisms/catalog.json").read_text())["mechanisms"]:
        assert set(mechanism["entries"]) <= set(entries), mechanism["id"]
        linked |= set(mechanism["entries"])
        text = (root / f"{mechanism['prompt']}.md").read_text()
        section = text[text.index(f"(`{mechanism['id']}`)"):]
        section = section.split("\n### ", 1)[0]
        bullet = [line for line in section.splitlines() if line.startswith("- **Library entries:**")]
        assert bullet == ([f"- **Library entries:** {', '.join(f'`{e}`' for e in mechanism['entries'])}. "
                           "`transformations_list` gives each one's call, checker, test and whether it applies "
                           "to this design."] if mechanism["entries"] else []), mechanism["id"]
    assert {"config.elide", "dense.compact", "storage.temporaries"} <= linked


@pytest.mark.parametrize("name, family, refusal", [
    ("gemmini", "systolic", None),
    ("mx_gemmini", "systolic", "e2m1/e3m2/fp8 operands with bf16 accumulation; "
                               "the dense family needs signed integer i8/i16/i32"),
    ("atlas", "systolic", "requires accumulator, which atlas does not have"),
])
def test_ineligible_families_list_no_entry_points_and_say_why(name, family, refusal):
    design = load_design(DESIGNS / name / "spec")
    listed = library.transformations(design)
    row, = [row for row in listed["target_families"] if row["family"] == family]
    assert row["refusal"] == refusal and row["eligible"] is (refusal is None)
    expanded = library.transformations(design, strategies=family)
    applicable = {e["id"] for e in listed["catalog"]["applicable"]}
    assert {"config.elide", "layout.propagate", "move.split_rows"} <= applicable
    if refusal is None:
        assert len(expanded["strategies"]) == 16 + len(UNCATALOGED)
        assert {e["id"] for e in expanded["catalog"]["applicable"]} <= applicable
    else:
        assert expanded["strategies"] == [] and expanded["catalog"]["applicable"] == []
        refused = {e["id"]: e["refusal"] for e in listed["catalog"]["refused"]}
        assert refused["dense.compact"] == f"family {family}: {refusal}"
        assert not any(e["family"] == family for e in listed["catalog"]["applicable"])


@pytest.mark.parametrize("name", ["gemmini", "mx_gemmini", "atlas"])
def test_the_unfiltered_listing_fits_the_broker_and_names_entries_in_full_on_request(name):
    import json

    from merlin.agent.nodes.tools.broker import OUTPUT_CAP

    design = load_design(DESIGNS / name / "spec")
    listed = library.transformations(design)
    # The broker elides the middle of longer outputs, which leaves the agent invalid JSON.
    assert len(json.dumps(listed, indent=2)) < OUTPUT_CAP
    for row in listed["catalog"]["applicable"]:
        assert tuple(row) == library.BRIEF
        full, = library.transformations(design, strategies=row["id"])["catalog"]["applicable"]
        assert {"checker", "test", "test_line", "effect"} <= set(full) and full["call"] == row["call"]


def test_strategies_accept_subpackages_modules_entries_and_suggest_near_names():
    design = load_design(DESIGNS / "gemmini" / "spec")

    def names(query):
        record = library.transformations(design, strategies=query)
        return ([row["entrypoint"].rpartition(".")[2] for row in record["strategies"]],
                [row["id"] for row in record["catalog"]["applicable"]])

    shared_rhs = (["schedule_dense_shared_rhs_panels", "schedule_dense_shared_rhs"],
                  ["dense.shared_rhs", "dense.shared_rhs_panels"])
    assert names("shared_rhs") == names("shared_operands.shared_rhs") == shared_rhs
    assert set(names("shared_operands")[0]) == {"schedule_dense_row_join", "schedule_compact_dense_group",
                                                 *shared_rhs[0]}
    assert names("dense.shared_rhs") == names("schedule_dense_shared_rhs") == (["schedule_dense_shared_rhs"],
                                                                                ["dense.shared_rhs"])
    assert names("config.elide") == ([], ["config.elide"])
    with raises(ValueError, contains="nearest: shared_rhs"):
        library.transformations(design, strategies="shared_rsh")
    with raises(ValueError, contains="names several library modules"):
        library.transformations(design, strategies="transfers")


def test_the_cli_accepts_a_design_directory_or_its_spec(capsys, monkeypatch, tmp_path):
    import json

    from merlin.cli import main

    assert main(["lib", "transforms", str(DESIGNS / "gemmini"), "--strategies", "shared_rhs"]) == 0
    from_directory = json.loads(capsys.readouterr().out)
    assert main(["lib", "transforms", str(DESIGNS / "gemmini" / "spec"), "--strategies", "shared_rhs"]) == 0
    assert json.loads(capsys.readouterr().out) == from_directory
    monkeypatch.setenv("MERLIN_OOT_DESIGN", str(DESIGNS / "gemmini" / "spec"))
    assert main(["lib", "transforms", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "pass a design directory or its spec/ subdirectory" in error and str(DESIGNS / "gemmini") in error


def test_the_time_of_a_program_goes_to_a_busy_unit_or_to_waiting():
    units = {"issue": ["cpu."], "movement": ["memory.", "dma"], "compute": ["mesh"]}
    assert library.diagnose({"mesh": 165, "memory.dram": 120}, 637, units)[0] == "waiting"  # 26% busy at most
    assert library.diagnose({"mesh": 400, "cpu.issue": 500}, 637, units) == ("issue", "cpu.issue", 500 / 637)
    assert library.diagnose({"port": 600, "mesh": 400}, 637, units)[0] is None  # busiest unit has no class


@pytest.mark.parametrize("name, applicable, unknown", [
    ("gemmini", "contract.accumulate", None), ("atlas", "contract.accumulate", None),
    ("mx_gemmini", "layout.propagate", "contract.accumulate"),
])
def test_suggestions_fit_the_design_and_name_a_fact_it_does_not_state(name, applicable, unknown):
    design = load_design(DESIGNS / name / "spec")
    found = library.suggest(design, "movement")
    ids = [row["id"] for row in found["applicable"]]
    assert applicable in ids and [row["id"] for row in found["unknown"]] == ([unknown] if unknown else [])
    assert ("dense.m_panels" in ids) == (name == "gemmini")  # the integer systolic family, by its requirements
    assert applicable not in [row["id"] for row in library.suggest(design, "movement", used={applicable})["applicable"]]


def test_snapshot_cannot_mix_guides_from_an_editable_install(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    local = snapshot / "lib/prompts"
    local.mkdir(parents=True)
    monkeypatch.setattr(library, "__file__", str(snapshot / "src/merlin/library.py"))
    monkeypatch.setattr(library.resources, "files", lambda _: tmp_path / "other")
    assert library.prompt_root() == local
    local.rmdir()
    with pytest.raises(FileNotFoundError, match="missing optimization guides"):
        library.prompt_root()
    monkeypatch.setattr(library, "__file__", str(tmp_path / "site-packages/merlin/library.py"))
    assert library.prompt_root() == tmp_path / "other"
