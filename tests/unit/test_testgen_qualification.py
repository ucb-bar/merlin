"""A captured call, a placement and an executed dispatch are different claims."""

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode
from merlin.testgen.qualification import panel
from merlin.testgen.qualification.dependencies import matrix_chains, setting_chains
from merlin.testgen.qualification.native import issue_cases
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy

ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / "tests/fixtures/frontend/fp32"


def test_register_probes_follow_renamed_stages_holds_and_capacity():
    design = load_design(ROOT / "examples/designs/atlas/spec")
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "quartz"
    isa, sw = design.isa, design.software
    modes = {row["id"]: row for row in isa["instructions"]}
    modes["VRELU"]["id"] = "CLAMP"
    sw["elementwise_mappings"]["relu"]["instruction"]["id"] = "CLAMP"
    holds = sw["timing"]["register_holds"]
    holds["CLAMP"] = holds.pop("VRELU")
    holds["CLAMP"]["destination"] = 15
    isa["state"]["mreg"]["count"] = 12
    sw["dataflow"]["edges"] = [["tree", "vpu"]]
    chains = list(matrix_chains(design, 0x10000, high=True))
    assert {mapping for mapping, _, _ in chains} == {"mxu1_matmul"}
    steps, = [steps for _, lane, steps in chains if lane == "relu"]
    assert ("CLAMP", {"source": 10, "destination": 8}) in [op for step in steps for op in step]
    # Count the scalar setup words in the actual image, independently of the scheduler.
    distances = []
    for edge, offset, image in issue_cases(design, steps):
        if edge not in (None, ("CLAMP", "VSTORE")):
            continue
        words = [decode(isa["instructions"], int(word)) for word in np.frombuffer(image, "<u4")]
        start = next(i for i, (name, _) in enumerate(words) if name == "CLAMP")
        stop = next(i for i, (name, _) in enumerate(words) if name == "VSTORE")
        cycles = stop - start + sum(f["cycles"] for n, f in words[start:stop] if n == "DELAY")
        distances.append((offset, cycles))
    assert sorted(distances) == [(-1, 14), (0, 15), (1, 16)]
    with pytest.raises(ValueError, match="no matching wait"):
        next(issue_cases(design, steps, omit_wait="CLAMP"))
    isa["state"]["mreg"]["count"] = 5
    with pytest.raises(ValueError, match="insufficient registers"):
        next(matrix_chains(design, 0x10000))
    sw["dataflow"]["edges"] = []
    assert not list(matrix_chains(design, 0x10000))
    assert not list(setting_chains(design, ("CLAMP", {}), previous=1, address=0))


def test_cached_programs_are_rescored_and_compared_to_other_splits(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    other = replace(design, **{key: {**getattr(design, key), "target": "other"}
                              for key in ("software", "numerics", "isa", "application", "configuration")})
    exact = panel.qualify(other, CAPTURE, tmp_path / "first")
    assert exact["checked_with_dispatch"] == 0
    assert exact["device_execution"] == "unmeasured"
    assert not exact["repeated_arguments"]
    monkeypatch.setattr(panel, "_build", lambda *args: pytest.fail("recompiled"))
    second = panel.qualify(other, CAPTURE, tmp_path / "second", tolerance=0.001, against=[CAPTURE])
    assert second["cache_key"] == exact["cache_key"]
    assert second["checked"] == 1 and second["checked_with_dispatch"] == 0
    assert set(second["repeated_arguments"]) == {"forward"}
    assert (tmp_path / "second/cases/0/forward/interface.mlir").is_file()
    changed = tmp_path / "changed"
    shutil.copytree(CAPTURE, changed)
    next(changed.glob("programs/*/model.mlir")).write_text("broken")
    with pytest.raises(ValueError, match="model.mlir"):
        panel.qualify(other, changed, tmp_path / "bad")


def test_comparison_counts_words_and_rejects_nonfinite_changes():
    actual = np.array([1., -0.], np.float32)
    expected = np.array([1., 0.], np.float32)
    row = {"rewrite": {"ok": True}, "interface_check": {"ok": True},
           "outputs": [panel.compare_output(actual, expected, FloatPolicy())]}
    assert row["outputs"][0]["different_words"] == 1
    assert not panel._passes(row, 0)
    assert panel._passes(row, 0.001)
    actual[1] = np.nan
    row["outputs"] = [panel.compare_output(actual, expected, FloatPolicy())]
    assert not panel._passes(row, 0.1)
    assert not panel._passes({"refusal": "no placement"}, 0.1)


def test_dependencies_use_data_flow_and_keep_conditional_branches_separate():
    branch = {"steps": [{"inputs": [], "unit": "device"}, {"inputs": [0]}],
              "values": [{"producer": [0, 0]}]}
    graph = {"steps": [{"inputs": []}, {"inputs": [], "unit": "device"}, {"inputs": [0, 0], "unit": "device"},
                       {"inputs": [], "branches": [branch, {"steps": []}]}],
             "values": [{"producer": [0, 0]}]}
    assert list(panel._edges(graph)) == [("host", "device"), ("device", "host")]


def test_bfloat_named_product_rounds_at_each_step_and_preserves_seed():
    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    module = reference.parse("""
    builtin.module {
      func.func @forward(%a: tensor<1x2xbf16>, %b: tensor<2x1xbf16>, %c: tensor<1x1xbf16>) -> tensor<1x1xbf16> {
        %r = linalg.matmul ins(%a, %b : tensor<1x2xbf16>, tensor<2x1xbf16>)
                           outs(%c : tensor<1x1xbf16>) -> tensor<1x1xbf16>
        func.return %r : tensor<1x1xbf16>
      }
    }""")
    # 256 + 1 rounds back to 256 at each step. A single FP32 sum would give 258.
    values = [np.ones((1, 2), bf16), np.ones((2, 1), bf16), np.array([[256]], bf16)]
    answer, = reference.evaluate(module, values)
    np.testing.assert_array_equal(answer, values[-1], strict=True)


def test_obligations_use_arithmetic_and_geometry_instead_of_storage():
    from merlin.testgen.qualification.probes import plan

    signed = plan(load_design(ROOT / "examples/designs/gemmini/spec"))
    assert "dot_33_16_34" in signed["cases"]
    assert {f"dot_16_{k}_16" for k in (1, 2, 4, 8, 16, 17, 32)} <= signed["cases"].keys()
    packed = plan(load_design(ROOT / "examples/designs/mx_gemmini/spec"))
    assert not any(row["op"] == "dot" for row in packed["cases"].values())
    assert "projection" in packed["missing"]
    design = load_design(ROOT / "examples/designs/atlas/spec")
    probes = plan(design)["cases"]
    assert probes["multiply_large_32_32"]["requested"] == ["scale"]
    assert "multiply_small_33_32" in probes


def test_operation_formats_come_from_the_contract_not_physical_storage():
    from merlin.testgen.qualification.operations import catalog
    from merlin.testgen.qualification.probes import plan as generate_plain

    design = load_design(ROOT / "examples/designs/mx_gemmini/spec")
    table = catalog(design)
    assert table["mappings"]["projection"]["geometry"] == (16, 32, 16)
    assert len({op["semantics_sha256"] for op in table["mappings"].values()}) == len(table["mappings"])
    assert table["forms"]["LOOP_WS.loop_ws"]["persistent_reads"] is None
    assert table["forms"]["MVIN.mvin"]["persistent_reads"]
    changed = replace(design, **{k: {**getattr(design, k), "target": "test_unit"}
                                 for k in ("software", "numerics", "isa", "application", "configuration")})
    renamed = catalog(changed)
    assert renamed["forms"] == table["forms"]
    assert renamed["mappings"] == table["mappings"]
    assert {name for case in generate_plain(changed)["cases"].values() for name in case["requested"]} == {
        "add", "subtract", "multiply", "maximum", "vpu_scalar"}


@pytest.mark.parametrize("name", ["gemmini", "mx_gemmini"])
def test_settings_survive_other_streams_and_require_a_writer(name):
    from merlin.testgen.qualification.state import generate, replay

    design = load_design(ROOT / f"examples/designs/{name}/spec")
    result = generate(design, seed=1, count=7)
    assert result == generate(design, seed=1, count=7)
    panel = result["memories"]["scratchpad"]
    assert len(panel["reads"]) == 13
    assert panel["reads"][0]["writers"] == [0]
    assert panel["reads"][0]["stride"] != panel["reads"][1]["stride"]
    with pytest.raises(ValueError, match="missing setting"):
        replay(design.isa, panel["stream"][1:])


def test_requests_do_not_credit_a_different_dispatch_or_a_failed_program(tmp_path):
    from merlin.testgen.qualification.admission import decisions

    design = load_design(ROOT / "examples/designs/gemmini/spec")
    rows = {"accepted": {"placements": {"a": 1}, "candidates": ["a", "b"],
                         "excluded_forms": {"c": ["dispatch_tile"]}},
            "refused": {"placements": {"a": 1}, "refusal": "mismatch"}}
    requested = {"accepted": ["a", "b", "c"], "refused": ["a"]}
    result = decisions(rows, {"accepted"}, requested, design=design, out=tmp_path)
    assert result["accepted"]["a"]["placed"]
    assert result["accepted"]["b"]["reason"].startswith("legal alternative")
    assert result["accepted"]["c"]["reason"].startswith("compiler excludes")
    assert result["refused"]["a"]["reason"] == "mismatch"
    requested["accepted"] = ["a", "a"]
    repeated = decisions(rows, {"accepted"}, requested, design=design, out=tmp_path)
    assert repeated["accepted"]["a"]["reason"].startswith("only 1 of 2")
    with pytest.raises(ValueError, match="exactly"):
        decisions(rows, set(), {}, design=design, out=tmp_path)


def test_independent_dependencies_do_not_make_a_chain():
    graph = {"steps": [{"inputs": [], "outputs": [0]}, {"inputs": [0], "outputs": [], "unit": "d"},
                       {"inputs": [], "outputs": [1], "unit": "d"}, {"inputs": [1], "outputs": []}],
             "values": [{"producer": [0, 0], "consumers": [[1, 0]]},
                        {"producer": [2, 0], "consumers": [[3, 0]]}]}
    assert list(panel._chains(graph)) == []


def test_frozen_probe_rejects_drift_before_invocation(tmp_path):
    from merlin.common.cache import tree_digest
    from merlin.testgen.qualification.frozen import check

    pin = tree_digest(tmp_path)
    (tmp_path / "changed").write_text("drift")
    with pytest.raises(ValueError, match="frozen"):
        check(ROOT / "examples/designs/gemmini/spec", tmp_path, pin, tmp_path / "out", count=1)


def test_cover_ranking_skips_numerical_refusals(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from merlin.testgen.qualification import covers

    search = {"selected": ["x"], "baseline": ["x"], "program_key": "p",
              "components": [{"baseline": "x", "sites": ["s"], "complete_for_candidates": True,
                              "options": {"x": [], "bad": [], "good": []}}],
              "alternatives": [{"id": "x", "unit": "d", "sites": ["s"]}]}

    def trial(single, designs, plan):
        option = plan["placement"]["automatic"]["covers"]["p"]["s"]
        return [SimpleNamespace(text=option, dispatch_search=search,
                                record={"check": {"final": {"ok": option == "good"}}})]

    monkeypatch.setattr(covers, "lower", trial)
    monkeypatch.setattr(covers, "forms_of", lambda text: [])
    before = SimpleNamespace(dispatch_search=search, text="before")
    result = covers.enumerate_covers(None, None, {"plan": {"placement": {"automatic": {}}}},
                                     before, None, 2, tmp_path)
    assert "refusal" in result["trials"][0]
    assert result["ranked_alternatives"] == [result["trials"][1]["interface_sha256"]]
    assert [p.read_text() for p in tmp_path.glob("*.mlir")] == ["good"]


@pytest.mark.parametrize("missing", [(slice(-8, None), slice(-16, None)), (-1, slice(None)), (slice(None), -1)])
def test_missing_region_can_pass_global_tolerance(missing):
    expected = np.ones((297, 305), np.float32)
    actual = expected.copy()
    actual[missing] = 0
    row = {"interface_check": {"ok": True}, "outputs": [panel.compare_output(actual, expected, FloatPolicy())]}
    assert panel._passes(row, 1 / 16)
    row["outputs"] = [panel.compare_output(actual, expected, FloatPolicy(), (8, 16))]
    assert not panel._passes(row, 1 / 16)
    assert row["outputs"][0]["tile"] == [8, 16]


def test_local_error_allows_small_roundoff_and_handles_tiny_results():
    for shape in ((), (7,), (3, 19, 5), (2, 0)):
        expected = np.ones(shape, np.float32)
        assert panel._tile_error(expected * 1.001, expected, (8, 16)) < 0.001


def test_zeroing_a_masked_operator_gives_no_coverage():
    torch = pytest.importorskip("torch")
    from merlin.testgen.qualification.probes import masked_steps

    class Clipped(torch.nn.Module):
        def forward(self, x, lower):
            return torch.maximum(x + 1, lower)

    x = torch.tensor([2.])
    assert list(masked_steps(Clipped(), (x, x + 2))) == ["add"]
    assert not list(masked_steps(Clipped(), (x, x - 1)))


def test_connected_draw_retries_reproducibly_and_refuses_masked_chains(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.workload")
    from merlin.testgen.qualification import probes

    params = {"cases": {"first": {"op": "chain", "shape": [16, 16, 16]},
                        "second": {"op": "add_chain", "shape": [4, 4]}}}
    first, second = probes.build(params, seed=11)
    check = probes.masked_steps
    assert not list(check(first.module, first.inputs))
    assert not list(check(second.module, second.inputs))
    for _ in range(2):
        retry = iter([["masked"], [], []])
        monkeypatch.setattr(probes, "masked_steps", lambda *_, retry=retry: next(retry))
        new, other = probes.build(params, seed=11)
        assert not torch.equal(new.inputs[0], first.inputs[0])
        assert torch.equal(other.inputs[0], second.inputs[0])
    monkeypatch.setattr(probes, "masked_steps", lambda *_: ["masked"])
    with pytest.raises(ValueError, match="after 16 draws"):
        probes.build(params, seed=11)


def test_schedule_and_mapping_must_coincide(tmp_path):
    from merlin.testgen.qualification.admission import decisions

    design = load_design(ROOT / "examples/designs/gemmini/spec")
    row = {
        "placements": {"matmul": 1},
        "dispatches": [
            {"unit": design.name, "mapping": "matmul", "form": "dispatch"},
            {"unit": design.name, "mapping": "another", "form": "dispatch", "schedule": "direct_convolution"},
        ],
    }
    result = decisions({"window": row}, {"window"}, {"window": ["matmul"]}, design=design, out=tmp_path,
                       required_schedules={"window": "direct_convolution"})
    assert not result["window"]["matmul"]["placed"]
