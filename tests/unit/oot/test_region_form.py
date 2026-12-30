import json
import random
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import builtin

from merlin.agent.config import ConfigError, load_config
from merlin.compiler.frontend import FrontendProgram
from merlin.compiler.interface import regions
from merlin.compiler.interface.regions import Access
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading import dispatch_commands, offload, probe, run
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import dispatch_checks, forms, hooks, layout, scaffold
from merlin.oot.repository.manifest import ManifestError, load, parse
from merlin.runtime.abi import Param
from merlin.runtime.device_image import _image_mappings
from merlin.verification import reference

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
GEMMINI = DESIGNS / "gemmini/spec"
EXPERIMENT = DESIGNS.parent / "experiments/gemmini/functional/run.json"


@pytest.fixture(scope="module")
def design():
    return load_design(GEMMINI)


@pytest.fixture(scope="module")
def starter(tmp_path_factory):
    oot = load_config(EXPERIMENT, run_dir=tmp_path_factory.mktemp("run")).oot
    repo = tmp_path_factory.mktemp("starter") / "repo"
    scaffold.create(repo, target=oot.target, flavor=oot.flavor, levels=list(oot.levels), design=GEMMINI,
                    input=oot.input, accepts=oot.accepts, author_lowering=oot.author_lowering)
    return repo


@pytest.fixture(scope="module")
def drawn(starter):
    return probe.draw(24, 3, kinds=("dispatch_region",), max_dim=40, unit="gemmini", manifest=load(starter),
                      design=GEMMINI)


def declared_exits(design):
    readouts = design.software["readout_bindings"]
    return {(name, exit) for name in design.software["region_mappings"] for exit in readouts.get(name, ("copy",))}


def without_regions(repo):
    raw = json.loads((repo / "merlin-oot.json").read_text())
    del raw["region_mappings"]
    raw["accepts"].remove("dispatch_region")
    return parse(raw)


def test_the_experiment_starter_lists_every_region_of_the_design(design, starter):
    manifest = load(starter)
    assert set(manifest.region_mappings) == set(design.software["region_mappings"])
    assert "dispatch_region" in manifest.accepts
    assert layout.check(starter, design=GEMMINI).manifest == manifest


def test_a_starter_for_a_design_without_regions_is_unchanged(tmp_path):
    scaffold.create(tmp_path / "repo", target="mx_gemmini", flavor="xdsl", levels=None, input="merlin.placed",
                    design=DESIGNS / "mx_gemmini/spec", author_lowering=True)
    raw = json.loads((tmp_path / "repo/merlin-oot.json").read_text())
    assert "region_mappings" not in raw and "dispatch_region" not in raw["accepts"]


def test_an_existing_manifest_receives_no_regions(drawn, starter):
    manifest = without_regions(starter)
    assert manifest.region_mappings == ()
    assert not any(forms.supports_region(manifest, {"kind": "region", "mapping": name})
                   for name in load(starter).region_mappings)
    assert forms.supports_region(manifest, {"mapping": "matmul", "parameters": {}})
    assert hooks.refused_dispatches(manifest, drawn[0].text)
    product = forms.placed_program("dispatch", 3, 4, 5, design=load_design(GEMMINI))
    assert not hooks.refused_dispatches(manifest, product)
    before, after = (probe.draw(4, 9, kinds=("dispatch", "dispatch_bias"), unit="gemmini", manifest=m, design=GEMMINI)
                     for m in (manifest, load(starter)))
    assert before == after


def test_a_manifest_receives_only_the_rows_it_lists(drawn, starter):
    raw = json.loads((starter / "merlin-oot.json").read_text())
    kept = raw["region_mappings"][0]
    raw["region_mappings"] = [kept]
    manifest = parse(raw)
    for program in drawn:
        row, = forms.forms_of(program.text)
        assert row["form"] == "dispatch_region"
        assert bool(hooks.refused_dispatches(manifest, program.text)) == (row["mapping"] != kept)


def test_a_prepared_program_reaches_the_compiler_as_a_region_only_when_listed(design, starter):
    source = """func.func @forward(%x: tensor<4x6xi8>) -> tensor<6x4xi8> {
      %e = tensor.empty() : tensor<6x4xi8>
      %y = linalg.transpose ins(%x : tensor<4x6xi8>) outs(%e : tensor<6x4xi8>) permutation = [1, 0]
      return %y : tensor<6x4xi8>
    }"""
    listed = load(starter)
    prepared, plan = FrontendProgram.from_prepared_ir("forward", source), hooks.load(starter, listed).plan
    for manifest in (listed, without_regions(starter)):
        placed = lower_prepared(prepared, [design], plan,
                                supports_region=lambda region, m=manifest: forms.supports_region(m, region))
        assert not hooks.refused_dispatches(manifest, placed.text)
        contracts = PlacedProgram(placed.text, design).contracts()
        assert [(row["mapping"], row["region"]) for row in contracts] == (
            [("transfer", [{"exit": "copy", "scale": None, "relu": False}])] if manifest is listed else [])


@pytest.mark.parametrize("change", [
    {"region_mappings": []},
    {"region_mappings": ["accumulate", "accumulate"]},
    {"region_mappings": "accumulate"},
    {"input": "merlin.prepared"},
])
def test_an_inconsistent_region_manifest_is_refused(starter, change):
    raw = json.loads((starter / "merlin-oot.json").read_text())
    raw.pop("host_compilation", None)
    with pytest.raises(ManifestError, match="region"):
        parse(raw | change)


def test_the_probe_draws_every_row_and_exit_below_at_and_beyond_a_tile(design, drawn):
    tile = design.software["mappings"]["matmul"]["tile"][0]
    sizes = {}
    for program in drawn:
        row, = PlacedProgram(program.text, design).contracts()
        exit, = {result["exit"] for result in row["region"]}
        largest = max(extent for param in run.signature(program.text) if param.output for extent in param.shape)
        sizes.setdefault((row["mapping"], exit), set()).add(largest)
    assert sizes == dict.fromkeys(declared_exits(design), {tile - 1, tile, 2 * tile + 1})


def test_every_region_tier_draws_each_row_exit_and_size(design, tmp_path):
    tiers = [t.argv for t in load_config(EXPERIMENT, run_dir=tmp_path).tiers if "dispatch_region" in t.argv]
    assert {"run", "offload"} <= {argv[3] for argv in tiers}
    tile = design.software["mappings"]["matmul"]["tile"][0]
    for argv in tiers:
        options = dict(zip(argv, argv[1:], strict=False))
        assert int(options["--count"]) >= 3 * len(declared_exits(design))
        assert int(options["--max-dim"]) > 2 * tile


def test_the_same_seed_draws_the_same_regions(drawn, starter):
    again = probe.draw(3, 3, kinds=("dispatch_region",), max_dim=40, unit="gemmini", manifest=load(starter),
                       design=GEMMINI)
    assert [p.text for p in again] == [p.text for p in drawn[:3]]


def test_the_compiler_receives_the_mapping_and_readout_of_each_region(design):
    accesses = [Access(0, ((1, 0), (0, 1)), (0, 0))]
    operand = builtin.TensorType(builtin.i8, (3, 5))
    body = regions.emit(design, (3, 5), (), accesses, [operand], exit="scaled", scale=0.25, relu=True)
    placed = PlacedProgram(forms.region_program(design, "accumulate", body), design)
    row, = json.loads(json.dumps(placed.contracts()))
    assert (row["mapping"], row["region"]) == ("accumulate", [{"exit": "scaled", "scale": 0.25, "relu": True}])
    assert row["command_proof"]


def test_a_region_call_binds_to_a_device_routine_and_has_no_command_proof_yet(design, drawn):
    source = drawn[0].text
    placed = PlacedProgram(source, design)
    placed.bind(0, "run_region")
    graph, symbols = placed.host_graph()
    assert symbols == {"0": "run_region"}
    dispatch_checks.verify_program(source, graph, symbols, device_symbols={"run_region"})
    contracts = {}
    assert list(dispatch_checks.requirements(source, contracts=contracts)) == [0]
    with pytest.raises(ValueError, match="region device execution requires a qualified"):
        dispatch_commands.verify(design, None, contracts[0], (), ())


def test_skipping_the_device_commands_changes_the_answer(drawn):
    for index, program in enumerate(drawn):
        params = run.signature(program.text)
        expected, = reference.evaluate(reference.parse(program.text),
                                       run.program_inputs(program, params, "gemmini", None, 3, index))
        unwritten = np.array(probe.UNWRITTEN).astype(expected.dtype)
        assert (expected == unwritten).mean() < offload.HOST_FRACTION


def test_a_region_is_graded_on_exact_values_over_the_full_integer_range(drawn):
    for index, program in enumerate(drawn):
        params = run.signature(program.text)
        inputs = run.program_inputs(program, params, "gemmini", None, 3, index)
        for param, value in zip(params, inputs, strict=False):
            if param.element == "i32" and value.size > 64:
                assert np.abs(value.astype(np.int64)).max() > 2**24
        assert program.exact_float
    out = Param("out", "f32", (2,), output=True)
    values = [np.array([1.0, 2.0], np.float32)]
    assert "out[i] != out_expected[i]" in run.harness("copy", [out], [], values, exact_float=True)
    assert "out[i] != out_expected[i]" not in run.harness("copy", [out], [], values)


def test_a_fill_that_matches_unwritten_memory_is_never_drawn(design, monkeypatch):
    unwritten, other = 0x5A, 7
    values = iter((unwritten, other))

    def draw(selected, name, exit, rng, max_dim):
        return regions.emit(selected, (max_dim, 2), (), (), (), constant=next(values)), {"rows": max_dim}

    monkeypatch.setattr(regions, "draw", draw)
    text, _ = probe._region(design, "transfer", "copy", random.Random(0), 40, 0)
    filled, = reference.evaluate(reference.parse(text), [])
    assert (filled == other).all()


def test_regions_come_from_the_design_not_the_run_configuration(tmp_path):
    raw = json.loads(EXPERIMENT.read_text())
    raw["oot"]["accepts"].append("dispatch_region")
    raw["task"]["paths"]["DESIGN"] = str(GEMMINI)
    raw["task"]["tool_inputs"] = {}
    for key in ("prompt_file", "instructions_file"):
        raw["task"][key] = str(EXPERIMENT.parent / raw["task"][key])
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str((EXPERIMENT.parent / tier.get("cwd", ".")).resolve())
    (tmp_path / "run.json").write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="derived from the design's region mappings"):
        load_config(tmp_path / "run.json")


def test_a_device_image_may_name_a_region_mapping(design):
    assert _image_mappings({"mappings": ["matmul", "transfer"]}, design) == ("matmul", "transfer")
