"""The hooks between a repository and Merlin: forms, plan, pipeline, knobs, schemes, families, context, lower."""

import copy
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.assertions import raises
from oot_fixtures import fill

from merlin.oot.grading import probe
from merlin.oot.repository import forms, hooks, layout, scaffold
from merlin.oot.repository.manifest import PLACED, ManifestError, load, parse

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "frontend"
DESIGNS = ROOT / "examples" / "designs"

# The fixture compiler's first conversion, reading shapes from the signature of the placed program's entry.
PLACED_INPUT = """PASS = "convert-input-to-gemmini-tile"  # produces gemmini_tile


def convert(text: str) -> str:
    header = text.partition("function_type = ")[2].splitlines()[0]
    shape = ",".join(part.partition(">")[0] for part in header.split("tensor<")[1:])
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


def _placed_compiler(repo: Path, accepts=("dispatch", "dispatch_bias_relu_scale")) -> Path:
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"], input=PLACED)
    fill(repo)
    (repo / "conversion" / "input_to_tile" / "__init__.py").write_text(PLACED_INPUT)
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
                                  "dispatch_batched_bias_scale", "dispatch_shared", "dispatch_batched_shared",
                                  "dispatch_shared_scale", "dispatch_shared_relu_scale"])
def test_drawn_programs_are_placed_and_mean_their_form(form):
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement.outlined import verify
    from merlin.contracts import load_design
    from merlin.oot.grading.run import inputs_for, signature

    shape, extra = forms.draw_shape(random.Random(form), form, 12)
    design = load_design(DESIGNS / "gemmini" / "spec")
    text = forms.placed_program(form, shape["m"], shape["k"], shape["n"], design=design, **extra)
    verify(ir.parse(text), [design])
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


GOOD = scaffold.manifest_for("gemmini", "xdsl", ["tile", "isa"], input=PLACED)


@pytest.mark.parametrize(("change", "message"), [
    (lambda m: m.update(accepts=["matmul"]), "not a dispatch form"),
    (lambda m: m.update(accepts=["dispatch_shared_bias"]), "shared bias"),
    (lambda m: m.update(dispatch_schedules=["unknown"]), "dispatch_schedules"),
    (lambda m: m.update(input="merlin_iface"), "declare 'merlin.placed'"),
    (lambda m: m.update(accepts=[]), "non-empty"),
    (lambda m: m.update(input="merlin.prepared", accepts=["dispatch"]), "program classes"),
    (lambda m: m.update(fusion={"x": 1}), "unknown keys"),
    (lambda m: m.update(target_pipeline="global-opt/pipeline.json"), "target_pipeline"),
    (lambda m: m["compiler"]["compile"].append("{recipe}"), "unknown placeholders"),
    (lambda m: m.update(families="systolic"), "families"),
])
def test_manifests_outside_the_hook_contract_are_refused(change, message):
    raw = copy.deepcopy(GOOD)
    change(raw)
    with raises(ManifestError, contains=message):
        parse(raw)


def test_a_placed_manifest_defaults_to_the_bare_dispatch():
    raw = copy.deepcopy(GOOD)
    del raw["accepts"]
    assert parse(raw).accepts == ("dispatch",) and parse(GOOD).input == PLACED


def test_probe_applies_the_candidate_plan_to_prepared_families(tmp_path, monkeypatch):
    from merlin.agent.telemetry import phase_totals

    monkeypatch.setenv("MERLIN_EXECUTION_RECEIPTS", str(tmp_path / "private"))
    monkeypatch.setenv("MERLIN_PHASE_LOG", str(tmp_path / "phase-usage.jsonl"))
    repo = _placed_compiler(tmp_path / "r", accepts=("dispatch",))
    plan = repo / hooks.PLAN
    captures = []

    def compile_case(source, program, destination):
        from merlin.oot.grading.input import compile_case as compile_input
        from merlin.oot.repository.composition import resolve

        def invoke(command, repository, values, timeout, jail, env):
            captures.append([row["form"] for row in forms.forms_of(Path(values["input"]).read_text())])
            return "captured input"

        resolved = resolve(repo)
        return compile_input(invoke, resolved.manifest.compile, repo, resolved, program, source, destination, 10, None)

    program, = probe.draw(1, 11, kinds=("matmul_bias",))
    assert compile_case(tmp_path / "limited.mlir", program, tmp_path) == "captured input"
    _edit(repo / "merlin-oot.json", lambda m: m.update(accepts=["dispatch", "dispatch_bias"]))
    assert compile_case(tmp_path / "admitted.mlir", program, tmp_path) == "captured input"
    _edit(plan, lambda r: r["placement"].update(prefer="smallest"))
    assert compile_case(tmp_path / "smallest.mlir", program, tmp_path) == "captured input"
    assert compile_case(tmp_path / "again.mlir", program, tmp_path) == "captured input"
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    assert compile_case(tmp_path / "restricted.mlir", program, tmp_path) == "captured input"
    assert captures == [["dispatch"], ["dispatch_bias"], ["dispatch"], ["dispatch"], ["dispatch"]]
    assert phase_totals(tmp_path)["reuse"]["lower"] == {"hits": 1, "misses": 4}


def test_design_schemes_admit_explicit_epilogues_and_per_channel_weights():
    from merlin.contracts import load_design
    from merlin.contracts.numerics.recipes import recipe
    from merlin.oot.repository.scheme_contracts import design_schemes

    design = load_design(DESIGNS / "gemmini" / "spec")
    schemes = design_schemes(design)
    assert not hooks.admit_recipe(schemes, hooks.recipe_of(FIXTURES / "int8"))
    per_channel = recipe(design, "matmul", calibration_count=8, weight_scale_columns=1)
    assert not hooks.admit_recipe(schemes, per_channel)
    per_channel["weight"]["channels_per_scale"] = 2
    assert hooks.admit_recipe(schemes, per_channel)


# ---- check: every hook present and valid -------------------------------------------------------------


@pytest.mark.parametrize("flavor", ["xdsl", "cpp"])
@pytest.mark.parametrize("source", ["merlin.prepared", PLACED])
def test_a_scaffold_has_every_hook_and_they_are_valid(tmp_path, flavor, source):
    repo = tmp_path / "r"
    scaffold.create(repo, target="gemmini", flavor=flavor, levels=["tile", "isa"], input=source)
    assert set(_codes(repo)) == {"dialect"}  # only the unwritten dialects
    loaded = hooks.load(repo, load(repo))
    assert not loaded.problems and loaded.schemes and loaded.knob_values() == {}
    assert (loaded.plan is not None) == (source == PLACED)
    assert "{context}" in load(repo).compile


@pytest.mark.parametrize(("path", "change", "code", "message"), [
    ("dialect/transforms/pipeline.json", lambda p: p["passes"].append({"name": "fold"}), "pipeline", "an entry is"),
    ("dialect/transforms/pipeline.json", lambda p: p["passes"].append(
        {"name": "fold", "module": "fold", "after": "tile"}), "pipeline",
     "passes/fold.py is missing"),
    ("dialect/transforms/pipeline.json", lambda p: p["passes"].append(
        {"name": "convert-input-to-gemmini-tile", "module": "x", "after": "tile"}), "pipeline", "reuse conversion"),
    ("dialect/transforms/pipeline.json", lambda p: p["passes"].append(
        {"name": "fold", "module": "fold", "after": "input"}), "pipeline", "target dialect level"),
    ("dialect/transforms/pipeline.json", lambda p: p["passes"].append(
        {"name": "tile", "module": "tile", "transform": "tile.mlir", "after": "tile"}), "pipeline", "an entry is"),
    ("dialect/transforms/pipeline.json", lambda p: p["passes"].append(
        {"name": "tile", "transform": "../tile.mlir", "after": "tile"}), "pipeline", "one .mlir file"),
    ("dialect/transforms/pipeline.json", lambda p: p["passes"].append(
        {"name": "tile", "transform": "absent.mlir", "after": "tile"}), "pipeline", "missing local Transform"),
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
    repo = _placed_compiler(tmp_path / "r")
    assert layout.check(repo).ok
    _edit(repo / path, change)
    found = _codes(repo)
    assert code in found and any(message in m for m in found[code]), found


def test_missing_hooks_are_errors_and_an_unused_plan_is_a_warning(tmp_path):
    repo = _placed_compiler(tmp_path / "r")
    for rel in (hooks.PLAN, hooks.SCHEMES, hooks.KNOBS):
        (repo / rel).unlink()
    assert {"plan", "quantization", "knobs"} <= set(_codes(repo))
    prepared = tmp_path / "p"
    scaffold.create(prepared, target="gemmini", flavor="xdsl", levels=["tile", "isa"])
    fill(prepared)
    _write(prepared / hooks.PLAN, {"schema": "merlin.plan"})
    report = layout.check(prepared)
    assert report.ok and any(f.code == "plan" for f in report.findings)


def test_separate_pipeline_and_policy_use_the_same_compile_contract(tmp_path):
    repo = tmp_path / "r"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"], input=PLACED,
                    split_pipeline=True)
    manifest = load(repo)
    actual = hooks.load(repo, manifest)
    assert actual.problems == []
    combined = _placed_compiler(tmp_path / "combined")
    assert actual.plan == hooks.load(combined, load(combined)).plan

    _write(repo / hooks.PLAN, {"schema": "merlin.plan"})
    assert any(code == "plan" and "both" in message for code, message in hooks.load(repo, manifest).problems)
    (repo / hooks.PLAN).unlink()
    (repo / hooks.PLACEMENT_POLICY).unlink()
    assert any(code == "plan" and "missing" in message for code, message in hooks.load(repo, manifest).problems)


def test_native_image_stops_at_the_target_isa(tmp_path):
    from merlin.oot.repository.composition import resolve

    repo = _placed_compiler(tmp_path / "r")
    path = repo / "merlin-oot.json"
    raw = json.loads(path.read_text())
    raw["output"] = "device_image"
    raw["conversions"] = raw["conversions"][:-1]
    _write(path, raw)
    assert resolve(repo).levels == ["tile", "isa"]
    raw["host_compilation"] = "merlin"
    _write(path, raw)
    assert any("device-image ABI" in message for message in _codes(repo)["manifest"])


def _without_compute_bindings(tmp_path) -> Path:
    """Remove both the retained operand and the role of the stationary loop."""
    from merlin.contracts import load_design, write_design

    design = load_design(DESIGNS / "mx_gemmini" / "spec")
    projection = design.software["mappings"]["projection"]
    del projection["indexing"], projection["retained_inputs"]
    for mapping in design.software["mappings"].values():
        for stage in mapping["stages"]:
            if stage["role"] == "compute":
                stage["role"] = "matmul_command"
    return write_design(design, tmp_path / "spec")


def test_families_are_checked_against_the_design_traits(tmp_path):
    repo = _placed_compiler(tmp_path / "r")
    _edit(repo / "merlin-oot.json", lambda m: m.update(families=["systolic"]))
    assert layout.check(repo, design=DESIGNS / "gemmini" / "spec").ok
    # The traits admit the floating-point design; the family's integer formats do not.
    refused, = _codes(repo, design=DESIGNS / "mx_gemmini" / "spec")["families"]
    assert refused == ("family 'systolic' is ineligible for mx_gemmini: e2m1/e3m2/fp8 operands with bf16 "
                       "accumulation; the dense family needs signed integer i8/i16/i32")
    found = _codes(repo, design=_without_compute_bindings(tmp_path))
    assert "requires systolic" in found["families"][0]
    warned = layout.check(repo)
    assert warned.ok and any(f.code == "families" for f in warned.findings)
    _edit(repo / "merlin-oot.json", lambda m: m.update(families=["simt"]))
    assert "not a library family" in _codes(repo)["families"][0]


# ---- what the compile record must say --------------------------------------------------------------


def test_the_record_reports_passes_after_their_dialects_and_the_knobs_handed_over(tmp_path):
    repo = _placed_compiler(tmp_path / "r")
    for name, dialect in (("first", "tile"), ("second", "isa")):
        (repo / "dialect/transforms/passes" / f"{name}.py").write_text(
            f"def run(text):\n    assert 'gemmini_{dialect}.' in text\n    return text\n")
    _edit(repo / "dialect/transforms/pipeline.json", lambda p: p.update(passes=[
        {"name": "first", "module": "first", "after": "tile"},
        {"name": "second", "module": "second", "after": "isa"},
    ]))
    _edit(repo / hooks.KNOBS, lambda k: k.update(
        knobs=[{"name": "tile", "type": "int", "default": 8, "min": 1, "max": 64, "facts": ["design: mesh rows"]}],
        values={"tile": 16}))
    assert layout.check(repo).ok
    loaded = hooks.load(repo, load(repo))
    input_to_tile, tile_to_isa, isa_to_llvm = [step.pass_name for step in loaded.manifest.conversions]
    passes = [input_to_tile, "first", tile_to_isa, "second", isa_to_llvm]
    good = {"passes": passes, "knobs": {"tile": 16}}
    assert hooks.check_record(loaded, good) == ""
    assert hooks.check_record(loaded, {**good, "through": "tile", "passes": passes[:2]}) == ""
    assert "stages" in hooks.check_record(loaded, {**good, "passes": ["first"]})
    assert "order" in hooks.check_record(loaded, {**good, "passes": ["first", input_to_tile, *passes[2:]]})
    assert "handed the driver" in hooks.check_record(loaded, {**good, "knobs": {"tile": 8}})
    assert "must report knobs" in hooks.check_record(loaded, {"passes": good["passes"]})
    # The scaffold driver reads {context}, runs the passes and reports the knobs: the probe passes.
    result = probe.probe(repo, count=4, seed=3)
    assert result.passed, result.to_dict()


def test_oot_pipeline_runs_named_transform_on_native_payload(tmp_path):
    from merlin.common.digest import sha256_file
    from merlin.compiler.frontend import ir
    from merlin.contracts import load_design
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool

    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as exc:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {exc}")
    repo = _placed_compiler(tmp_path / "oot with spaces")
    path = repo / "conversion/input_to_tile/__init__.py"
    path.write_text(r"""
def convert(text):
    assert "func.func" in text
    return '''
    module {
    "gemmini_tile.op"() {shape = "12x16xi8,16x12xi8,12x12xi32"} : () -> ()
    func.func @copy(%in: tensor<12xi32>, %out: tensor<12xi32>)
        -> tensor<12xi32> {
      %r = linalg.generic {
        indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
        iterator_types = ["parallel"]
      } ins(%in : tensor<12xi32>) outs(%out : tensor<12xi32>) {
      ^bb0(%x: i32, %unused: i32):
        linalg.yield %x : i32
      } -> tensor<12xi32>
      return %r : tensor<12xi32>
    }
    }
    '''
""")
    sequence = repo / "dialect/transforms/passes/tile_copy.mlir"
    sequence.write_text("""
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %copy = transform.structured.match ops{["linalg.generic"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %tiled, %loop = transform.structured.tile_using_for %copy tile_sizes [5]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
""")
    _edit(repo / "dialect/transforms/pipeline.json", lambda p: p.update(passes=[
        {"name": "tile-copy", "transform": sequence.name, "after": "tile"},
    ]))
    assert layout.check(repo).ok
    source = tmp_path / "placed.mlir"
    source.write_text(forms.placed_program("dispatch", 12, 16, 12, design=load_design(DESIGNS / "gemmini" / "spec")))
    out = tmp_path / "compiled"
    probe.compile(repo, source, out)
    record = json.loads((out / "compile.json").read_text())
    assert record["passes"][1] == "tile-copy"
    tile = ir.parse_stage((out / record["stages"][0]["ir"]).read_text())
    assert {"scf.for", "gemmini_tile.op", "linalg.generic"} <= {ir.op_name(op) for op in tile.walk()}
    assert not any(ir.op_name(op).startswith("transform.") for op in tile.walk())
    pass_record, = json.loads((out / hooks.PASS_PROVENANCE).read_text())["target_reported"]

    assert pass_record["implementation"] == "mlir_transform"
    assert pass_record["source"] == "dialect/transforms/passes/tile_copy.mlir"
    assert pass_record["source_sha256"] == sha256_file(sequence)


def test_generated_device_image_driver_publishes_native_bytes_and_the_abi(tmp_path):
    """The driver runs without Merlin, whose source is hidden from an author's compiler."""
    from merlin.contracts import load_design
    from merlin.runtime.device_image import load_image

    design_path = DESIGNS / "atlas" / "spec"
    design = load_design(design_path)
    repo = tmp_path / "atlas-oot"
    scaffold.create(repo, target="atlas", flavor="xdsl", levels=["isa"], design=design_path,
                    input=PLACED, output="device_image", author_lowering=True, split_pipeline=True)
    assert layout.check(repo, design=design_path).ok
    assert not (repo / "conversion/isa_to_llvm").exists()
    driver = repo / "tools/compile.py"
    driver.write_text(driver.read_text().replace("import _repo", "sys.modules['merlin'] = None\nimport _repo"))
    conversion = repo / "conversion/input_to_isa/__init__.py"
    conversion.write_text("""
def convert(text):
    assert "func.func" in text
    return 'module {"atlas_isa.ECALL"() : () -> ()}'


def emit_image(machine, context):
    assert "atlas_isa.ECALL" in machine
    return (0x73).to_bytes(4, "little"), {"entry": "forward"}, {
        "mapping": "mxu1_matmul", "format": "raw-le32", "word_count": 1,
    }
""")
    source = tmp_path / "input.mlir"
    source.write_text(f"""module attributes {{merlin.units = {{atlas = "{design.sha256}"}}}} {{
      func.func @forward(%x: tensor<1xi8>) -> tensor<1xi8> {{
        func.return %x : tensor<1xi8>
      }}
    }}""")
    out = tmp_path / "compiled"
    record = probe.compile(repo, source, out, design=design_path)
    assert [stage["level"] for stage in record["stages"]] == ["isa"]
    assert record["device_image"]["path"] == "program.bin"
    image = load_image(out / "compile.json", design)
    assert image.code == b"\x73\0\0\0"
    assert image.abi == {"entry": "forward"}
    conversion.write_text(conversion.read_text().replace('"word_count": 1', '"word_count": 20'))
    with raises(RuntimeError, contains="word count differs"):
        probe.compile(repo, source, tmp_path / "invalid", design=design_path)
    context = tmp_path / "context.json"
    _write(context, {"schema": hooks.CONTEXT_SCHEMA})
    values = {"input": str(source), "out": str(tmp_path / "no-design"), "context": str(context)}
    assert "no design_digests of atlas" in probe._run(load(repo).compile, repo, values, 60)


def test_prepared_and_cached_compilation_join_the_two_pass_records(tmp_path):
    from merlin.compiler.frontend.bundle import open_bundle
    from merlin.compiler.frontend.prepare import prepare
    from merlin.compiler.pipeline import TRANSFORMS
    from merlin.contracts import load_design
    from merlin.oot.grading.input import compile_case
    from merlin.oot.repository.composition import resolve

    repo = _placed_compiler(tmp_path / "r")
    design_path = DESIGNS / "gemmini" / "spec"
    spec = load_design(design_path)
    transform = "layout.propagate"
    library = TRANSFORMS[transform]
    module, = library.implementation
    digests = library.source_record()["modules_sha256"]
    origin = {"entry": transform, "module": module, "sha256": digests[module],
              "checker": digests["merlin.compiler.pipeline"]}
    passes = repo / "dialect/transforms/passes"
    for name in ("adapt", "local"):
        (passes / f"{name}.py").write_text("def run(text):\n    return text\n")
    plan = repo / hooks.PLAN
    _edit(plan, lambda row: row.update(transforms=[{"pass": transform}]))
    pipeline = repo / "dialect/transforms/pipeline.json"
    _edit(pipeline, lambda row: row.update(passes=[
        {"name": "adapt", "module": "adapt", "after": "tile", "derived_from": origin},
        {"name": "local", "module": "local", "after": "isa"},
    ]))
    assert layout.check(repo).ok
    cached = tmp_path / "cached"
    hooks.lower(repo, FIXTURES / "fp32", [spec], cached)
    program = cached / "forward"
    source = program / "interface.mlir"
    built = tmp_path / "compile-cached"
    probe.compile(repo, source, built, design=design_path)
    receipt = json.loads((built / hooks.PASS_PROVENANCE).read_text())
    assert receipt["global"]["status"] == "matched" and receipt["global"]["source"] == "saved_lowering"
    shared, = receipt["global"]["passes"]
    assert shared["implementation"] == library.source_record() and shared["status"] == "applied"
    adapted, local = receipt["target_reported"]
    assert adapted["origin"] == "declared_derivative" and adapted["derived_from"] == origin
    assert adapted["source"] == "dialect/transforms/passes/adapt.py" and adapted["source_sha256"] != origin["sha256"]
    assert local["origin"] == "repository" and adapted["position"] < local["position"]
    assert receipt["lib_passes"] == [{"pass": "adapt", "entry": transform, "copy": "derivative",
                                      "origin": "declared_derivative", "checker": "merlin.compiler.pipeline:check",
                                      "checker_sha256": origin["checker"], "proof": "checked",
                                      "verdict": {"status": "not_run", "why": "the entry's checker judges in-process "
                                                                              "objects; rtl-checks --gate pass_results "
                                                                              "judges the pass by the results of the "
                                                                              "compiled program"}}]

    # A prepared grading case carries the in-process lowering evidence into the same receipt.
    bundle = open_bundle(FIXTURES / "fp32")
    (captured,) = prepare(bundle)
    staged = tmp_path / "compile-prepared"
    staged.mkdir()
    prepared = probe.Program(captured.name, captured.prepared_text, {}, "prepared", bundle=bundle,
                             captured=captured, design=design_path)
    composed = resolve(repo)
    assert not compile_case(probe._run, composed.manifest.compile, repo, composed, prepared,
                            staged / "source.mlir", staged, 30, None)
    graded = json.loads((staged / hooks.PASS_PROVENANCE).read_text())
    assert graded["global"]["source"] == "prepared_compilation"
    assert graded["global"]["passes"] == receipt["global"]["passes"]

    _edit(program / "lowering.json", lambda row: row["interface"].update(sha256="0" * 64))
    probe.compile(repo, source, built, design=design_path)
    mismatch = json.loads((built / hooks.PASS_PROVENANCE).read_text())
    assert mismatch["global"] == {"status": "input_mismatch", "passes": []}
    _edit(pipeline, lambda row: row["passes"][0]["derived_from"].update(sha256="0" * 64))
    assert "derived_from must pin" in _codes(repo)["pipeline"][0]


def test_a_copy_of_a_family_entry_is_declared_with_its_checker_pinned(tmp_path):
    from merlin.library import catalog, entry_sources
    from merlin.oot.repository.composition import resolve

    repo = _placed_compiler(tmp_path / "r")
    (repo / "dialect/transforms/passes/elide.py").write_text("def run(text):\n    return text\n")
    entry = catalog()["config.elide"]
    (module, sha256), = entry_sources(entry)[0].items()
    checker = entry_sources(entry)[1]["sha256"]
    pipeline = repo / "dialect/transforms/pipeline.json"
    declared = {"entry": "config.elide", "module": module, "sha256": sha256, "checker": checker}
    _edit(pipeline, lambda row: row.update(passes=[
        {"name": "elide", "module": "elide", "after": "tile", "derived_from": declared}]))
    assert layout.check(repo).ok
    loaded = hooks.load(repo, resolve(repo).manifest)
    record = hooks.pass_provenance(loaded, {"passes": ["elide"]}, None, None)
    assert loaded.passes[0].derived_from == declared
    assert record["lib_passes"] == [{"pass": "elide", "entry": "config.elide", "copy": "derivative",
                                     "origin": "declared_derivative", "checker": entry["checker"],
                                     "checker_sha256": checker, "proof": "lean:proved",
                                     "verdict": {"status": "not_run", "why": "no compile was checked"}}]

    for change, message in (({"checker": "0" * 64}, "pin the sha256 of config.elide's checker"),
                            ({"entry": "config.elid"}, "not a library catalog entry"),
                            ({"module": "merlin.compiler.pipeline"}, "current library implementation of config.elide")):
        _edit(pipeline, lambda row, change=change: row["passes"][0].update(derived_from={**declared, **change}))
        assert message in _codes(repo)["pipeline"][0]
    _edit(pipeline, lambda row: row["passes"][0].update(derived_from={**declared, "pass": "config.elide"}))
    assert "derived_from is {entry, module, sha256, checker}" in _codes(repo)["pipeline"][0]


def test_the_context_carries_input_knobs_and_recipe(tmp_path):
    repo = _placed_compiler(tmp_path / "r")
    copy_to = tmp_path / "context.json"
    argv = ("{python}", "-c", "import shutil, sys; shutil.copy(sys.argv[1], sys.argv[2])", "{context}", str(copy_to))
    assert probe._run(argv, repo, {"bundle": str(FIXTURES / "int8")}, 60) == ""
    context = json.loads(copy_to.read_text())
    assert context["schema"] == hooks.CONTEXT_SCHEMA and context["input"] == PLACED and context["knobs"] == {}
    assert context["quantization"]["recipe"]["schema"] == "quant_recipe"
    assert len(context["quantization"]["sha256"]) == 64


# ---- the probe draws the declared forms -------------------------------------------------------------


def test_a_placed_input_compiler_is_probed_on_every_form_it_accepts(tmp_path):
    repo = _placed_compiler(tmp_path / "r", accepts=("dispatch", "dispatch_bias_relu_scale", "dispatch_batched"))
    assert layout.check(repo).ok
    result = probe.probe(repo, count=6, seed=11)
    assert result.passed, result.to_dict()
    assert {p["family"] for p in result.programs} == {"dispatch", "dispatch_bias_relu_scale", "dispatch_batched"}


def test_a_final_stage_that_keeps_tensor_ops_fails(tmp_path):
    repo = _placed_compiler(tmp_path / "r")
    last = repo / "conversion" / "isa_to_llvm" / "__init__.py"
    last.write_text(last.read_text().replace("return '", "return '\"tensor.empty\"() : () -> ()\\n' + '", 1))
    result = probe.probe(repo, count=1, seed=1)
    assert not result.passed and "tensor.*" in result.results[0].detail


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
    with raises(hooks.HookRefusal, contains="recorded hash"):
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
    repo = _placed_compiler(tmp_path / "r", accepts=("dispatch",))
    record = hooks.lower(repo, FIXTURES / "int8", [gemmini], tmp_path / "out")
    assert record["schema"] == hooks.LOWERING_SCHEMA and record["quantization"]["admitted"]
    programs = record["programs"]
    assert all(row["check"] for row in programs.values())
    for name, row in programs.items():
        text = (tmp_path / "out" / name / "interface.mlir").read_text()
        assert row["refused"] == hooks.admit_forms(("dispatch",), text)
        assert json.loads((tmp_path / "out" / name / "context.json").read_text())["input"] == PLACED
    assert record["ok"] == (not any(row["refused"] for row in programs.values()))
    assert json.loads((tmp_path / "out" / "hooks.json").read_text()) == record
    # A repository with no matching form keeps those operations on the host.
    _edit(repo / "merlin-oot.json", lambda m: m.update(accepts=["dispatch_batched_shared"]))
    host = hooks.lower(repo, FIXTURES / "int8", [gemmini], tmp_path / "out2")
    assert host["ok"] and all(row["check"] and not row["forms"] for row in host["programs"].values())
    # A recipe outside the schemes is refused before anything is lowered.
    _edit(repo / hooks.SCHEMES, lambda s: s["weight"].update(granularity=["tensor"]))
    with raises(hooks.HookRefusal, contains="weight.granularity"):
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


# The fixture's tile stage, with one transfer of 112 bytes: Gemmini's mover takes 64 at most.
MOVING = """PASS = "convert-input-to-gemmini-tile"  # produces gemmini_tile

DMA = '''module {
  "gemmini_tile.op"() {shape = "%s"} : () -> ()
  func.func @load(%%host: memref<112xi8>) {
    %%tile = memref.alloc() : memref<112xi8, 1>
    %%tag = memref.alloc() : memref<1xi32>
    %%zero = arith.constant 0 : index
    %%row = arith.constant 112 : index
    "memref.dma_start"(%%host, %%zero, %%tile, %%zero, %%row, %%tag, %%zero)
        : (memref<112xi8>, index, memref<112xi8, 1>, index, index, memref<1xi32>, index) -> ()
    "memref.dma_wait"(%%tag, %%zero, %%row) : (memref<1xi32>, index, index) -> ()
    memref.dealloc %%tag : memref<1xi32>
    memref.dealloc %%tile : memref<112xi8, 1>
    return
  }
}
'''


def convert(text: str) -> str:
    header = text.partition("function_type = ")[2].splitlines()[0]
    return DMA % ",".join(part.partition(">")[0] for part in header.split("tensor<")[1:])
"""
SPLIT = """import os

from merlin.compiler.target.common.movement.rows import split_rows
from merlin.contracts import load_design


def run(text):
    return split_rows(text, load_design(os.environ["MERLIN_OOT_DESIGN"]))
"""


SHORTER = """import os
from dataclasses import replace

from merlin.compiler.target.common.movement import rows
from merlin.contracts import load_design


def run(text):
    machine = rows.resolve(load_design(os.environ["MERLIN_OOT_DESIGN"]))
    return rows.split_on(text, replace(machine, load=replace(machine.load, max_row_bytes=48)))
"""


def _splitting_compiler(tmp_path):
    """A compiler whose tile stage moves 112 bytes at once, with a pass derived from ``move.split_rows``."""
    from merlin.contracts import load_design
    from merlin.library import catalog, entry_sources

    repo = _placed_compiler(tmp_path / "r")
    (repo / "conversion/input_to_tile/__init__.py").write_text(MOVING)
    split = repo / "dialect/transforms/passes/split.py"
    split.write_text(SPLIT)
    modules, checker = entry_sources(catalog()["move.split_rows"])
    (module, sha256), = modules.items()
    origin = {"entry": "move.split_rows", "module": module, "sha256": sha256, "checker": checker["sha256"]}
    _edit(repo / "dialect/transforms/pipeline.json", lambda row: row.update(passes=[
        {"name": "split", "module": "split", "after": "tile", "derived_from": origin}]))
    design = DESIGNS / "gemmini" / "spec"
    hooks.lower(repo, FIXTURES / "int8", [load_design(design)], tmp_path / "lowered")
    return repo, split, next((tmp_path / "lowered").glob("*/interface.mlir")), design


@pytest.mark.skipif(shutil.which("codex") is None, reason="sandboxed compiles need the codex CLI")
def test_a_sandboxed_compile_can_call_the_library_the_optimized_profile_exposes(tmp_path):
    from merlin.agent.architect import LIBRARY_PACKAGES, merlin_source

    repo, _, source, design = _splitting_compiler(tmp_path)
    hidden = [path for path in merlin_source().iterdir() if path.name not in LIBRARY_PACKAGES]
    probe.compile(repo, source, tmp_path / "out", design=design, sandbox=True, deny=tuple(hidden))
    row, = json.loads((tmp_path / "out" / hooks.PASS_PROVENANCE).read_text())["lib_passes"]
    assert row["verdict"]["status"] == "accepted"


def test_merlin_judges_a_specialized_library_pass_with_its_own_checker(tmp_path):
    """An edited copy may plan as it likes; the pinned checker decides on the IR it produced."""
    repo, split, source, design = _splitting_compiler(tmp_path)

    def compile_with(body):
        split.write_text(body)
        probe.compile(repo, source, tmp_path / "out", design=design)
        row, = json.loads((tmp_path / "out" / hooks.PASS_PROVENANCE).read_text())["lib_passes"]
        return row["verdict"]

    verdict = compile_with(SPLIT)
    assert verdict["status"] == "accepted" and verdict["report"]["rows"] == 2
    verdict = compile_with(SHORTER)  # an edited plan, still legal
    assert verdict["status"] == "accepted" and verdict["report"]["rows"] == 3
    with raises(RuntimeError, contains="the checker of move.split_rows refuses it"):
        compile_with("def run(text):\n    return text\n")  # the 112-byte row is still there
    with raises(RuntimeError, contains="the checker of move.split_rows refuses it"):
        compile_with(SPLIT.replace('"]))', '"])).replace("64 : index", "32 : index")'))  # a gap

    driver = repo / "tools/compile.py"
    honest = driver.read_text()
    driver.write_text(honest.replace('record["pass_ir"] = pass_ir', "pass"))
    with raises(RuntimeError, contains="must record its IR in pass_ir"):
        compile_with(SPLIT)
    driver.write_text(honest.replace("write_text(ir_text)", "write_text(ir_text + '// other')"))
    with raises(RuntimeError, contains="is not the tile stage the compile returned"):
        compile_with(SPLIT)


def test_a_pass_can_be_left_out_of_a_repository(tmp_path):
    repo = _placed_compiler(tmp_path / "r")
    for name in ("one", "two"):
        (repo / f"dialect/transforms/passes/{name}.py").write_text("def run(text):\n    return text\n")
    _edit(repo / "dialect/transforms/pipeline.json", lambda row: row.update(
        passes=[{"name": name, "module": name, "after": "tile"} for name in ("one", "two")]))
    _edit(repo / hooks.PLAN, lambda row: row.update(transforms=[{"pass": "layout.propagate"}]))
    assert hooks.used_entries(repo) == {"layout.propagate"}
    with raises(ValueError, contains="the repository declares one, two, layout.propagate"):
        hooks.without_pass(repo, "three")
    hooks.without_pass(repo, "one")
    hooks.without_pass(repo, "layout.propagate")
    left = hooks.load(repo, load(repo))
    assert [p.name for p in left.passes] == ["two"] and not left.plan["transforms"] and not left.problems


def test_placed_probe_cannot_bypass_the_production_policy(tmp_path, monkeypatch):
    repo = _placed_compiler(tmp_path / "backend", accepts=("dispatch",))
    _edit(repo / hooks.PLAN, lambda plan: plan.update(placement={"sites": {"site0": "host"}}))
    monkeypatch.setenv("MERLIN_REQUIRE_REUSABLE_PLAN", "1")
    result = probe.probe(repo, count=1, seed=11)
    assert not result.passed
    assert "input-bound choices" in result.results[0].detail


@pytest.mark.parametrize("automatic", [[], {"case_id": 7}, {"fusion": {"site": "site0"}}])
def test_production_policy_rejects_undeclared_selectors(automatic):
    assert hooks.production_plan_problem({"placement": {"automatic": automatic}})


def test_library_pass_runs_between_llvm_conversion_and_emission(tmp_path):
    """Run the generated driver and check the exact text handed to the backend."""
    from merlin.contracts import load_design
    from tests.unit.compiler.target.test_regular_steps import reduction

    repo = _placed_compiler(tmp_path / "r")
    conversion = repo / "conversion/isa_to_llvm/__init__.py"
    header = conversion.read_text().splitlines()[0]
    conversion.write_text(f"""{header}

def convert(text):
    return {reduction(32, 8)!r}

def emit(text, out):
    (out / "emitted.mlir").write_text(text)
""")
    _edit(repo / "dialect/transforms/pipeline.json", lambda plan: plan.update(passes=[
        {"name": "regular", "library": "loops.regular_steps", "after": "llvm"}
    ]))
    assert layout.check(repo).ok
    source = tmp_path / "input.mlir"
    source.write_text(forms.placed_program("dispatch", 12, 16, 12, design=load_design(DESIGNS / "gemmini/spec")))
    out = tmp_path / "out"
    record = probe.compile(repo, source, out, design=DESIGNS / "gemmini/spec")
    assert record["passes"][-1] == "regular"
    emitted = (out / "emitted.mlir").read_text()
    assert "llvm.lshr" in emitted and "llvm.srem" not in emitted
    assert (out / record["stages"][-1]["ir"]).read_text() == emitted


def test_pass_packages_compose_in_declared_order_in_driver_and_verifier(tmp_path):
    repo = _placed_compiler(tmp_path / "r")
    pipeline = repo / "dialect/transforms/pipeline.json"
    original = pipeline.read_bytes()
    for name, order in (("finish", 10), ("start", 5)):
        path = pipeline.parent / "passes" / name
        path.mkdir()
        (path / "__init__.py").write_text("def run(text):\n    return text\n")
        (path / "pass.json").write_text(json.dumps(dict(name=name, after="tile", order=order)))
    assert layout.check(repo).ok
    loaded = hooks.load(repo, load(repo))
    assert hooks.staged_pass_names(loaded, "tile")[1:] == ["start", "finish"]
    result = probe.probe(repo, count=2, seed=3)
    assert result.passed, result.to_dict()
    hooks.without_pass(repo, "finish")
    assert pipeline.read_bytes() == original
    assert hooks.staged_pass_names(hooks.load(repo, load(repo)), "tile")[1:] == ["start"]
    manifest = path / "pass.json"
    other = path.parent / "finish/pass.json"
    other.write_bytes(manifest.read_bytes())
    assert not layout.check(repo).ok
    other.unlink()
    other.symlink_to(manifest)
    assert not layout.check(repo).ok
    other.unlink()
    for invalid in (dict(name="start", after="tile", order=True), dict(name="extra", after="unknown", order=1)):
        manifest.write_text(json.dumps(invalid))
        assert not layout.check(repo).ok


def test_local_conversion_rules_decline_and_compose_without_shared_edits(tmp_path):
    from merlin.contracts import load_design

    repo = _placed_compiler(tmp_path / "r")
    conversion = repo / "conversion/input_to_tile"
    original = (conversion / "__init__.py").read_bytes()
    rules = conversion / "rules"
    rules.mkdir()
    (rules / "first.py").write_text(
        "def try_convert(text, context):\n    context['scratch'] = 1\n    return None\n"
    )
    source = tmp_path / "input.mlir"
    source.write_text(forms.placed_program("dispatch", 12, 16, 12, design=load_design(DESIGNS / "gemmini/spec")))
    fallback = probe.compile(repo, source, tmp_path / "fallback")
    assert "conversion_rules" not in fallback
    (rules / "second.py").write_text(
        "from .. import convert\n"
        "def try_convert(text, context):\n"
        "    assert 'scratch' not in context\n"
        "    return convert(text)\n"
    )
    (rules / "third.py").write_text("raise AssertionError('must stop on success')\n")
    assert layout.check(repo).ok
    selected = probe.compile(repo, source, tmp_path / "alternative")
    assert list(selected["conversion_rules"].values()) == ["conversion/input_to_tile/rules/second.py"]
    assert selected["passes"] == fallback["passes"]
    assert (conversion / "__init__.py").read_bytes() == original
    (rules / "alias.py").symlink_to(rules / "second.py")
    assert not layout.check(repo).ok
