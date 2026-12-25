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
    for name, digest in case["origin"].get("pytorch", {}).items():
        assert sha256_file(folder / name) == digest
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
    if spec := os.environ.get("MERLIN_DESIGN_SPEC"):
        from merlin.compiler.discovery import discover
        from merlin.contracts.authored import load_for_generation

        # JSON normalizes tuples in the in-memory result.
        design = load_for_generation(spec, os.environ.get("MERLIN_DESIGN_SPECIR_SOURCE"))
        assert json.loads(json.dumps(discover(design, program.read_text()))) == report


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


@pytest.fixture(scope="module")
def design():
    from merlin.contracts.authored import load_for_generation

    if "MERLIN_DESIGN_SPEC" not in os.environ:
        pytest.skip("set MERLIN_DESIGN_SPEC to replay tile contracts")
    selected = load_for_generation(os.environ["MERLIN_DESIGN_SPEC"], os.environ.get("MERLIN_DESIGN_SPECIR_SOURCE"))
    assert selected.sha256 == INDEX["design_sha256"]
    return selected


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "virtual_tile"])
def test_row_packing(case, design, tmp_path):
    from merlin.testgen.eqsat.rows import tile_row_experiment

    folder = ROOT / case["directory"]
    replayed = tile_row_experiment(design, case["origin"]["mapping"], tmp_path, inputs=folder)
    assert json.loads(json.dumps(replayed)) == json.loads((folder / "execution.json").read_text())
    assert (tmp_path / "source.mlir").read_bytes() == (folder / "program.mlir").read_bytes()
    assert (tmp_path / "output.bin").read_bytes() == (folder / "output.bin").read_bytes()
    if "pytorch/source.pt2" in case["origin"].get("pytorch", {}):
        from merlin.contracts.dialects.virtual import virtual_tile_signatures
        from merlin.testgen.quantization.authored import capture_rows

        mapping = case["origin"]["mapping"]
        operands, expected = capture_rows(design, mapping, virtual_tile_signatures(design)[mapping],
                                          tmp_path / "pytorch", ROOT.parents[1])
        for name, arg in zip(("a0", "a1", "weight"), operands, strict=True):
            assert (folder / f"{name}.bin").read_bytes() == arg.tobytes()
        assert (tmp_path / "output.bin").read_bytes() == expected


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "instruction_product"])
def test_instruction_product(case, design, tmp_path):
    import torch

    from merlin.oot.repository.quantization import QuantizationProvider

    folder = ROOT / case["directory"]
    mapping = case["origin"]["mapping"]
    authored = case["origin"]["authored"]
    provider = os.environ.get("MERLIN_QUANTIZATION_PROVIDER")
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        # Recompute from the logical operands and register the recipe for PT2 execution.
        if authored:
            from merlin.testgen.quantization.authored import capture_reduction

            capture_reduction(design, mapping, tmp_path, ROOT.parents[1], data["lhs"], data["rhs"], provider=provider)
        else:
            if provider is None:
                pytest.skip("set MERLIN_QUANTIZATION_PROVIDER to the trusted numerical capture OOT")
            capture = QuantizationProvider(provider, design)
            capture.capture(mapping, data["lhs"], data["rhs"], tmp_path, full_reduction=True)
        for name in ("recipe.json", "program.mlir"):
            assert (folder / name).read_bytes() == (tmp_path / name).read_bytes()
        with np.load(tmp_path / "tensors.npz", allow_pickle=False) as fresh:
            assert set(fresh.files) == set(data.files)
            for name in fresh.files:
                np.testing.assert_array_equal(fresh[name], data[name], strict=True)
        if authored:
            deployed = torch.export.load(folder / "pytorch/program.pt2").module()
            value = deployed(torch.from_numpy(data["lhs"]), torch.from_numpy(data["rhs"]))
            np.testing.assert_array_equal(value.view(torch.uint16).numpy(), data["restored_bf16"], strict=True)
            return
        assert (folder / "quantizer.mlir").read_bytes() == (tmp_path / "quantizer.mlir").read_bytes()
        quantize = torch.export.load(folder / "quantizer.pt2").module()
        encoded = quantize(torch.from_numpy(data["lhs"]), torch.from_numpy(data["rhs"]))
        for key, operand in zip(("lhs_fp8", "rhs_fp8"), encoded, strict=True):
            np.testing.assert_array_equal(operand.view(torch.uint8).numpy(), data[key], strict=True)
        program = torch.export.load(folder / "program.pt2")
        args, kwargs = program.example_inputs
        actual = program.module()(*args, **kwargs)
        np.testing.assert_array_equal(actual.view(torch.uint16).numpy(), data["result_bf16"], strict=True)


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


@pytest.mark.parametrize("case", [c for c in INDEX["programs"] if c["origin"]["kind"] == "workload_section"],
                         ids=lambda c: c["directory"] if isinstance(c, dict) else None)
def test_application_section(case):
    import torch
    from m2m.api import convert

    from merlin.verification.reference import evaluate

    folder, origin = ROOT / case["directory"], case["origin"]
    assert sha256_file(folder / "tensors.npz") == origin["tensors_sha256"]
    assert sha256_file(folder / "program.pt2") == origin["export_sha256"]
    with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
        inputs = [tensors["arg0"], tensors["arg1"]]
        args = tuple(torch.from_numpy(v) for v in inputs)
        exported = torch.export.load(folder / "program.pt2")
        actual = exported.module()(*args)
        np.testing.assert_array_equal(actual.numpy(), tensors["out0"], strict=True)
        lowered = convert(exported, args)
        lowered.module.verify()
        assert not lowered.opaque_calls
        recovered, = evaluate(lowered.module, inputs)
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
