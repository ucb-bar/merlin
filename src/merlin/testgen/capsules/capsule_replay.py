"""Pytest entry point copied to an OOT's generated capsule suite."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from merlin.common.digest import sha256_file, sha256_text
from merlin.compiler.frontend import ir

ROOT = Path(__file__).parent
INDEX = json.loads((ROOT / "index.json").read_text())
QUANT = json.loads((ROOT / "quantization.json").read_text())


@pytest.mark.parametrize("case", INDEX["programs"], ids=lambda case: case["directory"])
def test_program_and_proof_coverage(case):
    folder = ROOT / case["directory"]
    program = folder / "program.mlir"
    assert sha256_file(program) == case["program_sha256"]
    if "export_sha256" in case:
        assert sha256_file(folder / "program.pt2") == case["export_sha256"]
    if "tensors_sha256" in case:
        assert sha256_file(folder / "tensors.npz") == case["tensors_sha256"]
    ir.parse(program.read_text()).verify()
    report = json.loads((folder / "candidates.json").read_text())
    assert report["design_sha256"] == INDEX["design_sha256"]
    links = json.loads((folder / "proof-index.json").read_text())
    expected = {(s, i) for s in ("regions", "partitions", "grouped_products", "rewrite_candidates", "conditional_candidates")
                for i in range(len(report.get(s, ())))}
    assert {(r["section"], r["index"]) for r in links} == expected
    assert len(links) == case["proof_links"]
    for link in links:
        record = INDEX["proofs"][link["proof"]]
        proof = ROOT / record["file"]
        assert proof.is_file() and sha256_file(folder / link["graph"]) == link["graph_sha256"]
        assert f"#print axioms {link['definition']}" in proof.read_text().splitlines()
        if record["status"] == "kernel_checked":
            assert link["definition"] in record["checked_definitions"]
    projections = case.get("projections", [])
    sections = ("conditional_row_plans", "conditional_tile_slices")
    assert {(p["section"], p["index"]) for p in projections} == {
        (section, i) for section in sections for i in range(len(report.get(section, ())))}
    for projection in projections:
        plan = report[projection["section"]][projection["index"]]
        dots = [report["conditional_candidates"][i] for i in projection["dot_indices"]]
        roots = plan["source_roots"] if "source_roots" in plan else [plan["source_root"]]
        assert [dot["root"] for dot in dots] == roots
        assert all(dot["mapping"] == plan["mapping"] for dot in dots)
        assert projection["requirements"] == plan["requirements"]
        assert ("packing_proof" in projection) == ("pack" in plan.get("alternatives", ()))
        if "packing_proof" in projection:
            record = INDEX["proofs"][projection["packing_proof"]]
            assert "#print axioms packedRows0" in (ROOT / record["file"]).read_text().splitlines()
        for name, digest in projection["files"].items():
            assert sha256_file(folder / name) == digest

@pytest.fixture(scope="module")
def replay_design():
    from merlin.contracts import load_design
    from merlin.contracts.authored import load_for_generation

    if spec := os.environ.get("MERLIN_DESIGN_SPEC"):
        design = load_for_generation(spec, os.environ.get("MERLIN_DESIGN_SPECIR_SOURCE"))
    else:
        design = load_design(ROOT / INDEX["design_snapshot"])
    assert design.sha256 == INDEX["design_sha256"]
    return design


@pytest.mark.parametrize("case", INDEX["programs"], ids=lambda case: case["directory"])
def test_fusion_and_dispatch_choices(case, replay_design):
    from merlin.compiler.discovery import discover

    folder = ROOT / case["directory"]
    report = discover(replay_design, (folder / "program.mlir").read_text())
    assert json.loads(json.dumps(report)) == json.loads((folder / "candidates.json").read_text())


@pytest.mark.skipif("family_profile" not in INDEX, reason="no selected application capture")
def test_workload_family_geometries(tmp_path):
    from merlin.oot.grading.families import workload_witnesses

    profile = json.loads((ROOT / INDEX["family_profile"]).read_text())
    assert profile["design_sha256"] == INDEX["design_sha256"]
    cases = [c for c in INDEX["programs"] if c["origin"]["kind"] == "workload_family"]
    witnesses = list(workload_witnesses(profile, tmp_path / "families"))
    assert len(cases) == len(witnesses)
    for (folder, origin), case in zip(witnesses, cases, strict=True):
        assert origin == case["origin"]
        assert sha256_file(folder / "program.mlir") == case["program_sha256"]


@pytest.mark.parametrize("digest", INDEX["proofs"])
def test_certificate(digest, tmp_path):
    from merlin.compiler.discovery.certificate import check_certificate

    record = INDEX["proofs"][digest]
    path = ROOT / record["file"]
    assert sha256_file(path) == digest == record["certificate_sha256"]
    if project := os.environ.get("MERLIN_LEAN_PROJECT"):
        local = tmp_path / path.name
        shutil.copyfile(path, local)
        checked = check_certificate(local, Path(project), os.environ.get("MERLIN_LAKE", "lake"))
        assert checked["status"] == "kernel_checked"


@pytest.mark.parametrize(("mapping", "grid"), [
    (name, grid) for name, m in QUANT["mappings"].items() for grid in m["grids"]
], ids=lambda item: item if isinstance(item, str) else item["format"])
def test_integer_quantizer_boundary(mapping, grid):
    a = -(1 << (grid["activation_bits"] - 1))
    w = (1 << (grid["weight_bits"] - 1)) - 1
    # The worst positive dot is attainable. Check the last safe length and
    # the first overflowing length using an independent arbitrary-precision calculation.
    product = a * -w
    length = grid["max_reduction_k"]
    widths = grid["widths"]
    sum_max = (1 << (min(widths["accumulator"], widths["result"]) - 1)) - 1
    assert product * length <= sum_max < product * (length + 1)
    np.testing.assert_array_equal(np.array([a, -w, w], dtype=np.int8).astype(np.int32), [a, -w, w])
    proof = INDEX["proofs"][INDEX["quantization_proof"]]
    assert f"#print axioms {grid['theorem']}" in (ROOT / proof["file"]).read_text().splitlines()


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "torchao"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_calibrated_program(case):
    from merlin.api import verify

    bundle = (ROOT / case["directory"]).parent / "bundle"
    assert sha256_file(bundle / "bundle.json") == case["origin"]["bundle_sha256"]
    assert verify(bundle)["ok"]


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "pytorch_convolution"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_padded_lowering(case):
    import torch

    from merlin.verification.reference import evaluate

    folder = ROOT / case["directory"]
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        args = [data["arg0"], data["arg1"]]
        eager = torch.export.load(folder / "program.pt2").module()(*(torch.from_numpy(a) for a in args))
        np.testing.assert_array_equal(eager.numpy(), data["out0"], strict=True)
        image = np.pad(args[0].astype(np.int32), [(0, 0), (0, 0), (1, 1), (1, 1)])
        windows = np.lib.stride_tricks.sliding_window_view(image, args[1].shape[-2:], axis=(-2, -1))
        spatial = np.einsum("ncyxij,fcij->nfyx", windows, args[1].astype(np.int32))
        np.testing.assert_array_equal(spatial, data["out0"], strict=True)
        actual, = evaluate(ir.parse((folder / "packed-0.mlir").read_text()), args)
        np.testing.assert_array_equal(actual, data["out0"], strict=True)

@pytest.mark.parametrize("step", [INDEX["finite_step"]] if INDEX.get("finite_step") else [])
def test_floating_step(step):
    from merlin.compiler.discovery.finite_certificate import check_finite_step

    path = ROOT / step["file"]
    assert sha256_file(path) == step["sha256"]
    if solver := os.environ.get("MERLIN_Z3"):
        assert check_finite_step(path, solver)["status"] == "unsat"

@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "torchao_float"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_captured_floating_words(case):
    from merlin.compiler.discovery.finite_certificate import finite_tile_certificate

    folder = ROOT / case["directory"]
    profile = json.loads((folder / "recipe.json").read_text())
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        proof = finite_tile_certificate(profile, data["lhs_fp8"], data["rhs_fp8"], data["result_bf16"])
        assert data["result_bf16"].size == case["origin"]["captured_words"]
    assert sha256_text(proof) == case["origin"]["captured_words_proof"]


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "declared_float_matmul"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_declared_floating_matmul(case):
    from merlin.testgen.matmul.floating import replay_declared

    folder = ROOT / case["directory"]
    assert sha256_file(folder / "test.json") == case["origin"]["test_sha256"]
    replay_declared(folder)


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "oot_quantization_section"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_provider_section(case, tmp_path, replay_design):
    from merlin.compiler.discovery import discover
    from merlin.testgen.quantization.section import replay_provider_section

    selected = os.environ.get("MERLIN_QUANTIZATION_OOT")
    roots = [Path(path) for path in selected.split(os.pathsep)] if selected else [ROOT.parents[1]]
    hook = Path("global-opt/quantization/capture.py")
    provider = next((p for p in roots if (p / hook).is_file()
                     and sha256_file(p / hook) == case["origin"]["capture_sha256"]), None)
    if provider is None:
        if selected:
            pytest.fail("MERLIN_QUANTIZATION_OOT does not contain the recorded capture provider")
        pytest.skip("set MERLIN_QUANTIZATION_OOT to the recorded capture provider")
    folder, captured = ROOT / case["directory"], tmp_path / "captured"
    replay_provider_section(replay_design, provider, folder, case["origin"], captured)
    report = discover(replay_design, (captured / "program.mlir").read_text())
    assert json.loads(json.dumps(report)) == json.loads((folder / "candidates.json").read_text())


@pytest.mark.parametrize(("case", "sample"), [
    pytest.param(case, sample, id=f"{case['directory']}/{sample['mapping']}")
    for case in INDEX["programs"] for sample in case.get("row_tiles", ()) if sample["status"] == "replayed"
])
def test_captured_row_tiles(case, sample):
    from merlin.testgen.quantization.row_tiles import replay_row_tiles

    folder = ROOT / case["directory"] / sample["directory"]
    assert sha256_file(folder / "program.mlir") == case["program_sha256"]
    assert sha256_file(folder / "tensors.npz") == sample["tensors_sha256"]
    assert replay_row_tiles(folder) == sample["checked_words"]


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if "rounding_boundary" in c["origin"]],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_ordered_rounding_boundary(case):
    from merlin.testgen.quantization.floating import replay

    folder = ROOT / case["directory"]
    boundary = case["origin"]["rounding_boundary"]
    assert sha256_file(folder / boundary["file"]) == boundary["sha256"]
    replay(folder, tensor_file=boundary["file"])


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "torchao_float_rows"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_captured_row_dispatches(case):
    from merlin.testgen.quantization.row_pair import replay_rows

    replay_rows(ROOT / case["directory"])


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "torchao_float_tail"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_logical_floating_tail(case):
    from merlin.testgen.quantization.tail import replay_tail

    replay_tail(ROOT / case["directory"])


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "workload_section"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_application_section(case):
    import torch

    from merlin.testgen.capture import reimport_program
    from merlin.verification.reference import evaluate

    folder, origin = ROOT / case["directory"], case["origin"]
    assert sha256_file(folder / "tensors.npz") == origin["tensors_sha256"]
    assert sha256_file(folder / "program.pt2") == origin["export_sha256"]
    with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
        inputs = [tensors["arg0"], tensors["arg1"]]
        args = tuple(torch.from_numpy(v) for v in inputs)
        exported, module = reimport_program(folder, args)
        actual = exported.module()(*args)
        np.testing.assert_array_equal(actual.numpy(), tensors["out0"], strict=True)
        recovered, = evaluate(module, inputs)
        np.testing.assert_array_equal(recovered, tensors["out0"], strict=True)


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "calibrated_exit"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_calibrated_exit(case):
    import torch
    from m2m.api import convert

    from merlin.verification.reference import evaluate

    folder = ROOT / case["directory"]
    from merlin.testgen.calibrated_thresholds import replay_thresholds

    assert sha256_file(folder / "thresholds.json") == case["origin"]["thresholds_sha256"]
    assert replay_thresholds(folder)["status"] == "equal_on_all_column_intervals"
    receipt = json.loads((folder / "calibration.json").read_text())
    assert sha256_file(folder / "calibration.json") == case["origin"]["calibration_sha256"]
    bundle = folder.parent / "bundle"
    assert receipt["source"]["bundle_sha256"] == sha256_file(bundle / "bundle.json") == case["origin"]["bundle_sha256"]
    assert receipt["source"]["recipe_sha256"] == sha256_file(bundle / "recipe.json")
    for name, digest in receipt["files"].items():
        assert sha256_file(folder / name) == digest
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        inputs = [data[f"arg{i}"] for i in range(3)]
        args = tuple(torch.from_numpy(a) for a in inputs)
        exported = torch.export.load(folder / "program.pt2")
        converted = convert(exported, args)
        assert not converted.opaque_calls
        converted.module.verify()
        lowered, = evaluate(converted.module, inputs)
        outlined, = evaluate(ir.parse((folder / "interface.mlir").read_text()), inputs)
        for result in (exported.module()(*args).numpy(), lowered, outlined):
            np.testing.assert_array_equal(result, data["out0"], strict=True)
