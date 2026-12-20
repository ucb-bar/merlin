"""The hooks between a repository and Merlin: forms, plan, pipeline, knobs, schemes, families, context, lower."""

import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
from oot_fixtures import fill

from merlin.oot.grading import probe
from merlin.oot.repository import forms, hooks, layout, scaffold
from merlin.oot.repository.manifest import IFACE, ManifestError, load, parse

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "frontend"
DESIGNS = ROOT / "examples" / "designs"

# The fixture compiler's first conversion, reading shapes from a merlin_iface signature.
IFACE_INPUT = """import re

PASS = "convert-input-to-gemmini-tile"  # produces gemmini_tile


def convert(text: str) -> str:
    signature = re.search(r"function_type = \\((.*?)\\) -> \\((.*?)\\)", text)
    shape = ",".join(re.findall(r"tensor<([0-9x]+xi[0-9]+)>", signature.group(0)))
    return '"gemmini_tile.op"() {shape = "%s"} : () -> ()\\n' % shape
"""


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def _edit(path: Path, change) -> None:
    value = json.loads(path.read_text())
    change(value)
    _write(path, value)


def _codes(repo: Path, **options) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for finding in layout.check(repo, **options).errors:
        found.setdefault(finding.code, []).append(finding.message)
    return found


def _iface_compiler(repo: Path, accepts=("dispatch", "dispatch_bias_relu_scale")) -> Path:
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"], input=IFACE)
    fill(repo)
    (repo / "conversion" / "input_to_tile" / "__init__.py").write_text(IFACE_INPUT)
    _edit(repo / "merlin-oot.json", lambda m: m.update(accepts=list(accepts)))
    return repo


# ---- dispatch forms ---------------------------------------------------------------------------------


def test_form_names_follow_one_grammar():
    assert forms.parse_form("dispatch") == frozenset()
    assert forms.form_name(forms.parse_form("dispatch_batched_bias_relu_scale")) == "dispatch_batched_bias_relu_scale"
    for bad in ("matmul", "dispatch_scale_relu", "dispatch_relu_relu", "dispatch_shared_bias", "dispatch_fast"):
        with pytest.raises(forms.FormError):
            forms.parse_form(bad)


@pytest.mark.parametrize("form", ["dispatch", "dispatch_bias", "dispatch_relu_scale", "dispatch_bias_relu_scale",
                                  "dispatch_batched_bias_scale", "dispatch_shared", "dispatch_batched_shared"])
def test_drawn_programs_are_v1_and_mean_their_form(form):
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import verify
    from merlin.oot.grading.run import inputs_for, signature

    shape, extra = forms.draw_shape(random.Random(form), form, 12)
    text = forms.program(form, shape["m"], shape["k"], shape["n"], unit="gemmini", **extra)
    verify(ir.parse(text))
    assert [row["form"] for row in forms.forms_of(text)] == [form]
    params = signature(text)
    arguments = inputs_for(params, 7, 0)
    features = forms.parse_form(form)
    lefts = arguments[:2] if "shared" in features else arguments[:1]
    rhs = arguments[len(lefts)]
    for got, lhs in zip(forms.evaluate(text, arguments), lefts, strict=True):
        want = np.matmul(lhs.astype(np.int64), rhs.astype(np.int64))
        if "bias" in features:
            want = want + arguments[-1].astype(np.int64)
        want = want.astype(np.int32)  # within range for these sizes
        if "relu" in features:
            want = np.maximum(want, 0)
        if "scale" in features:
            scaled = want.astype(np.float32) * np.float32(extra["scale"])
            want = np.clip(np.round(scaled), -128, 127).astype(np.int8)
        assert got.dtype == want.dtype and np.array_equal(got, want)


# ---- the manifest -----------------------------------------------------------------------------------


GOOD = scaffold.manifest_for("gemmini", "xdsl", ["tile", "isa"], input=IFACE)


@pytest.mark.parametrize(("change", "message"), [
    (lambda m: m.update(accepts=["matmul"]), "not a dispatch form"),
    (lambda m: m.update(accepts=["dispatch_shared_scale"]), "bare products"),
    (lambda m: m.update(accepts=[]), "non-empty"),
    (lambda m: m.update(input="merlin.prepared", accepts=["dispatch"]), "program classes"),
    (lambda m: m.update(fusion={"x": 1}), "unknown keys"),
    (lambda m: m["global_opt"].update(knobs="k.json"), "fixed paths"),
    (lambda m: m["compiler"]["compile"].append("{recipe}"), "unknown placeholders"),
    (lambda m: m.update(families="systolic"), "families"),
])
def test_manifests_outside_the_hook_contract_are_refused(change, message):
    raw = copy.deepcopy(GOOD)
    change(raw)
    with pytest.raises(ManifestError, match=message):
        parse(raw)


def test_an_interface_manifest_defaults_to_the_bare_dispatch():
    raw = copy.deepcopy(GOOD)
    del raw["accepts"]
    assert parse(raw).accepts == ("dispatch",) and parse(GOOD).input == IFACE


# ---- check: every hook present and valid -------------------------------------------------------------


@pytest.mark.parametrize("flavor", ["xdsl", "cpp"])
@pytest.mark.parametrize("source", ["merlin.prepared", IFACE])
def test_a_scaffold_has_every_hook_and_they_are_valid(tmp_path, flavor, source):
    repo = tmp_path / "r"
    scaffold.create(repo, target="gemmini", flavor=flavor, levels=["tile", "isa"], input=source)
    assert set(_codes(repo)) == {"dialect"}  # only the unwritten dialects
    loaded = hooks.load(repo, load(repo))
    assert not loaded.problems and loaded.schemes and loaded.knob_values() == {}
    assert (loaded.plan is not None) == (source == IFACE)
    assert "{context}" in load(repo).compile


@pytest.mark.parametrize(("path", "change", "code", "message"), [
    ("global-opt/pipeline.json", lambda p: p["passes"].append({"name": "fold"}), "pipeline", "an entry is"),
    ("global-opt/pipeline.json", lambda p: p["passes"].append({"name": "fold", "module": "fold"}), "pipeline",
     "passes/fold.py is missing"),
    ("global-opt/pipeline.json", lambda p: p["passes"].append(
        {"name": "convert-input-to-gemmini-tile", "module": "x"}), "pipeline", "reuse conversion"),
    ("global-opt/heuristics/knobs.json", lambda k: k["knobs"].append(
        {"name": "tile", "type": "int", "default": 99, "max": 64, "facts": ["mesh rows"]}), "knobs",
     "outside its domain"),
    ("global-opt/heuristics/knobs.json", lambda k: k["knobs"].append(
        {"name": "tile", "type": "int", "default": 8, "facts": []}), "knobs", "facts must name"),
    ("global-opt/heuristics/knobs.json", lambda k: k["values"].update(tile=8), "knobs", "not declared"),
    ("global-opt/quantization/schemes.json", lambda s: s.pop("weight"), "quantization", "missing ['weight']"),
    ("global-opt/quantization/schemes.json", lambda s: s.update(accumulator_dtype="int32"), "quantization",
     "non-empty list"),
    ("global-opt/quantization/schemes.json", lambda s: s.update(observer=["minmax"]), "quantization", "unknown fields"),
    ("global-opt/plan.json", lambda p: p["transforms"].append({"pass": "fuse.everything"}), "plan", "a transform is"),
    ("global-opt/plan.json", lambda p: p["placement"].update(units=["rvv"]), "plan", "does not have"),
])
def test_invalid_hooks_are_errors(tmp_path, path, change, code, message):
    repo = _iface_compiler(tmp_path / "r")
    assert layout.check(repo).ok
    _edit(repo / path, change)
    found = _codes(repo)
    assert code in found and any(message in m for m in found[code]), found


def test_missing_hooks_are_errors_and_an_unused_plan_is_a_warning(tmp_path):
    repo = _iface_compiler(tmp_path / "r")
    for rel in (hooks.PLAN, hooks.SCHEMES, hooks.KNOBS):
        (repo / rel).unlink()
    assert {"plan", "quantization", "knobs"} <= set(_codes(repo))
    prepared = tmp_path / "p"
    scaffold.create(prepared, target="gemmini", flavor="xdsl", levels=["tile", "isa"])
    fill(prepared)
    _write(prepared / hooks.PLAN, {"schema": "merlin.plan"})
    report = layout.check(prepared)
    assert report.ok and any(f.code == "plan" for f in report.findings)


def _without_retained_inputs(tmp_path) -> Path:
    """The MX-Gemmini description without its stationary operand: no compute organization follows from it."""
    import shutil
    spec = shutil.copytree(DESIGNS / "mx_gemmini" / "spec" / "public", tmp_path / "spec")
    text = (spec / "sw.py").read_text()
    (spec / "sw.py").write_text(text[:text.index("'indexing'")] + text[text.index("'operand_storage'"):])
    return spec


def test_families_are_checked_against_the_design_traits(tmp_path):
    repo = _iface_compiler(tmp_path / "r")
    _edit(repo / "merlin-oot.json", lambda m: m.update(families=["systolic"]))
    assert layout.check(repo, design=DESIGNS / "gemmini" / "spec").ok
    assert layout.check(repo, design=DESIGNS / "mx_gemmini" / "spec").ok
    found = _codes(repo, design=_without_retained_inputs(tmp_path))
    assert "requires systolic" in found["families"][0]
    warned = layout.check(repo)
    assert warned.ok and any(f.code == "families" for f in warned.findings)
    _edit(repo / "merlin-oot.json", lambda m: m.update(families=["simt"]))
    assert "not a library family" in _codes(repo)["families"][0]


# ---- what the compile record must say --------------------------------------------------------------


def test_the_record_reports_global_passes_in_order_and_the_knobs_handed_over(tmp_path):
    repo = _iface_compiler(tmp_path / "r")
    for name in ("first", "second"):
        (repo / "global-opt" / "passes" / f"{name}.py").write_text("def run(text):\n    return text\n")
    _edit(repo / "global-opt/pipeline.json", lambda p: p.update(
        passes=[{"name": "first", "module": "first"}, {"name": "second", "module": "second"}]))
    _edit(repo / hooks.KNOBS, lambda k: k.update(
        knobs=[{"name": "tile", "type": "int", "default": 8, "min": 1, "max": 64, "facts": ["design: mesh rows"]}],
        values={"tile": 16}))
    assert layout.check(repo).ok
    loaded = hooks.load(repo, load(repo))
    good = {"passes": ["first", "second", "convert-input-to-gemmini-tile"], "knobs": {"tile": 16}}
    assert hooks.check_record(loaded, good) == ""
    assert "not reported" in hooks.check_record(loaded, {**good, "passes": ["first"]})
    assert "order" in hooks.check_record(loaded, {**good, "passes": ["second", "first"]})
    assert "handed the driver" in hooks.check_record(loaded, {**good, "knobs": {"tile": 8}})
    assert "must report knobs" in hooks.check_record(loaded, {"passes": good["passes"]})
    # The scaffold driver reads {context}, runs the passes and reports the knobs: the probe passes.
    result = probe.probe(repo, count=4, seed=3)
    assert result.passed, result.to_dict()


def test_the_context_carries_input_knobs_and_recipe(tmp_path):
    repo = _iface_compiler(tmp_path / "r")
    copy_to = tmp_path / "context.json"
    argv = ("{python}", "-c", "import shutil, sys; shutil.copy(sys.argv[1], sys.argv[2])", "{context}", str(copy_to))
    assert probe._run(argv, repo, {"bundle": str(FIXTURES / "int8")}, 60) == ""
    context = json.loads(copy_to.read_text())
    assert context["schema"] == hooks.CONTEXT_SCHEMA and context["input"] == IFACE and context["knobs"] == {}
    assert context["quantization"]["recipe"]["schema"] == "quant_recipe"
    assert len(context["quantization"]["sha256"]) == 64


# ---- the probe draws the declared forms -------------------------------------------------------------


def test_an_interface_compiler_is_probed_on_every_form_it_accepts(tmp_path):
    repo = _iface_compiler(tmp_path / "r", accepts=("dispatch", "dispatch_bias_relu_scale", "dispatch_batched"))
    assert layout.check(repo).ok
    result = probe.probe(repo, count=6, seed=11)
    assert result.passed, result.to_dict()
    assert {p["family"] for p in result.programs} == {"dispatch", "dispatch_bias_relu_scale", "dispatch_batched"}


def test_a_final_stage_that_keeps_interface_ops_fails(tmp_path):
    repo = _iface_compiler(tmp_path / "r")
    last = repo / "conversion" / "isa_to_llvm" / "__init__.py"
    last.write_text(last.read_text().replace("return '", "return '\"merlin_iface.matmul\"() : () -> ()\\n' + '", 1))
    result = probe.probe(repo, count=1, seed=1)
    assert not result.passed and "merlin_iface" in result.results[0].detail


# ---- quantization: recipes admitted or refused -------------------------------------------------------


def test_recipes_are_admitted_only_within_the_declared_schemes():
    schemes = scaffold.SCHEMES
    assert hooks.admit_recipe(schemes, hooks.recipe_of(FIXTURES / "int8")) == []
    assert hooks.admit_recipe(schemes, hooks.recipe_of(FIXTURES / "fp32")) == []  # no recipe, nothing to admit
    refused = hooks.admit_recipe(schemes, hooks.recipe_of(FIXTURES / "attention-int8"))
    assert any("families" in p for p in refused) and any("dynamic" in p for p in refused)
    narrow = copy.deepcopy(schemes)
    narrow["weight"]["granularity"] = ["tensor"]
    assert hooks.admit_recipe(narrow, hooks.recipe_of(FIXTURES / "int8")) == [
        "weight.granularity = 'channel'; this compiler consumes ['tensor']"]


def test_capture_policy_changes_are_refused_before_oot_admission(tmp_path):
    recipe = tmp_path / "recipe.json"
    fixture = FIXTURES / "int8"
    (tmp_path / "bundle.json").write_bytes((fixture / "bundle.json").read_bytes())
    recipe.write_bytes((fixture / "recipe.json").read_bytes())
    _edit(recipe, lambda r: r.update(why="A formatting and documentation edit."))
    assert hooks.recipe_of(tmp_path)["recipe"]["why"] == "A formatting and documentation edit."
    _edit(recipe, lambda r: r["framework_capture_policy"].update(calibration_count=1))
    with pytest.raises(hooks.HookRefusal, match="recorded hash"):
        hooks.recipe_of(tmp_path)


def test_capture_policy_numeric_overflow_is_refused(tmp_path):
    fixture = FIXTURES / "int8"
    (tmp_path / "bundle.json").write_bytes((fixture / "bundle.json").read_bytes())
    recipe = (fixture / "recipe.json").read_text()
    (tmp_path / "recipe.json").write_text(recipe.replace('"calibration_count": 8', '"calibration_count": 1e400'))
    with pytest.raises(hooks.HookRefusal) as refusal:
        hooks.recipe_of(tmp_path)
    assert refusal.value.problems == ["cannot read quantization recipe"]


# ---- lowering a model for a repository --------------------------------------------------------------


def test_lower_uses_the_repository_plan_and_admits_its_forms(tmp_path):
    from merlin.contracts import load_design

    gemmini = load_design(DESIGNS / "gemmini" / "spec")
    repo = _iface_compiler(tmp_path / "r", accepts=("dispatch",))
    record = hooks.lower(repo, FIXTURES / "int8", [gemmini], tmp_path / "out")
    assert record["schema"] == hooks.LOWERING_SCHEMA and record["quantization"]["admitted"]
    programs = record["programs"]
    assert all(row["check"] for row in programs.values())
    for name, row in programs.items():
        text = (tmp_path / "out" / name / "interface.mlir").read_text()
        assert row["refused"] == hooks.admit_forms(("dispatch",), text)
        assert json.loads((tmp_path / "out" / name / "context.json").read_text())["input"] == IFACE
    assert record["ok"] == (not any(row["refused"] for row in programs.values()))
    assert json.loads((tmp_path / "out" / "hooks.json").read_text()) == record
    # A repository that accepts no form the lowering produces gets every dispatch refused.
    _edit(repo / "merlin-oot.json", lambda m: m.update(accepts=["dispatch_batched_shared"]))
    refused = hooks.lower(repo, FIXTURES / "int8", [gemmini], tmp_path / "out2", check_level="none")
    assert not refused["ok"] and all(row["refused"] for row in refused["programs"].values() if row["forms"])
    # A recipe outside the schemes is refused before anything is lowered.
    _edit(repo / hooks.SCHEMES, lambda s: s["weight"].update(granularity=["tensor"]))
    with pytest.raises(hooks.HookRefusal, match="weight.granularity"):
        hooks.lower(repo, FIXTURES / "int8", [gemmini], tmp_path / "out3")


@pytest.mark.parametrize("malformed", ["path", "schema", "sha256", "container", "nul-path"])
def test_malformed_int8_recipe_reference(tmp_path, malformed):
    manifest = json.loads((FIXTURES / "int8" / "bundle.json").read_text())
    if malformed == "container":
        manifest["quantization"] = [manifest["quantization"]]
    elif malformed == "nul-path":
        manifest["quantization"]["recipe"]["path"] = "recipe\0.json"
    else:
        del manifest["quantization"]["recipe"][malformed]
    (tmp_path / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(hooks.HookRefusal) as refusal:
        hooks.recipe_of(tmp_path)
    assert refusal.value.problems == [
        "bundle requires a complete quantization recipe reference (path, schema, sha256)"]


def test_placed_compiler_can_replay_a_merlin_plan_without_a_candidate_side_channel(tmp_path):
    from merlin.contracts import load_design

    design = load_design(DESIGNS / "gemmini/spec")
    repo = _iface_compiler(tmp_path / "repo")
    bundle = FIXTURES / "int8"
    _write(repo / hooks.PLAN, {"schema": "merlin.plan", "placement": {"automatic": {}}})
    first = hooks.lower(repo, bundle, [design], tmp_path / "first")
    pin = tmp_path / "first/selected-plan.json"
    _write(repo / hooks.PLAN, {"schema": "merlin.plan", "placement": {"units": []}})
    replay = hooks.lower(repo, bundle, [design], tmp_path / "replay", selected_plan=pin)
    assert replay["programs"] == first["programs"]
    for name in first["programs"]:
        expected = tmp_path / "first" / name / "interface.mlir"
        folder = tmp_path / "replay" / name
        assert (folder / "interface.mlir").read_bytes() == expected.read_bytes()
        assert json.loads((folder / "context.json").read_text())["dispatch_candidates"] is None
    with pytest.raises(hooks.HookRefusal, match="pinned dispatch"):
        hooks.lower(repo, bundle, [design], tmp_path / "missing", selected_plan=repo / hooks.PLAN)
