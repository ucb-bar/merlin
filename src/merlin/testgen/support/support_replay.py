"""Generated suite entry point. PyTorch replays work standalone. Set MERLIN_DESIGN_SPEC for matcher checks."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORT: dict = {}


def _verified(case):
    """Check all serialized inputs before loading a torch export or evaluating IR."""
    folder = ROOT / case["directory"]
    digests = case["artifacts"]
    required = {"program.pt2", "tensors.npz", "program.mlir", "candidates.json", "placement.json"}
    if "interface" in case:
        required.add("interface.mlir")
    if case.get("source") == "indexed":
        required.add("math.json")
    if case.get("source") == "mixed_product":
        required.update(f"operand-{i}.bin" for i in range(case["arguments"]))
    assert required <= digests.keys(), required - digests.keys()
    assert digests["program.mlir"] == case["mlir_sha256"]
    for name, expected in digests.items():
        assert Path(name).name == name
        with (folder / name).open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == expected, name
    if probe := case.get("register_probe"):
        _verified_image(folder, probe)
        for i, item in enumerate(case.get("register_handoffs", [])):
            if item["status"] == "predicted":
                assert item["directory"] == f"handoff-{i:03d}"
                _verified_image(folder / item["directory"], item["probe"])
    return folder


def _verified_image(folder, probe):
    assert probe["directory"] == "image"
    files = {"inputs.bin": probe["inputs_sha256"], "commands.json": probe["commands_sha256"]}
    for name, expected in files.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected
    for name, expected in probe["sha256"].items():
        assert Path(name).name == name
        assert hashlib.sha256((folder / "image" / name).read_bytes()).hexdigest() == expected


def test_signed_planes(case, design):
    from merlin.testgen.support.registry import window_calls
    from merlin.testgen.support.signed_planes import sample_window

    (_, window, call), = window_calls([case["overload"]])
    args, results, receipt = sample_window(design, case["mapping"], window, call.bias)
    assert case["signed_planes"] == receipt
    assert json.dumps(case["window"], sort_keys=True) == json.dumps(window.derive(design, case["mapping"]), sort_keys=True)
    assert not case.get("window_dispatches")
    if "directory" in case:
        with np.load(_verified(case) / "tensors.npz", allow_pickle=False) as tensors:
            _check(args, [tensors[f"arg{i}"] for i in range(case["arguments"])])
            _check(results, [tensors["out0"]])


def test_export(case):
    folder = _verified(case)
    with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
        args = [torch.from_numpy(tensors[f"arg{i}"]) for i in range(case["arguments"])]
        actual = torch.export.load(folder / "program.pt2").module()(*args)
        outputs = actual if isinstance(actual, tuple) else (actual,)
        assert len(outputs) == case["outputs"]
        for i, output in enumerate(outputs):
            _check((output.detach().numpy(),), (tensors[f"out{i}"],))


@pytest.fixture(scope="module")
def design():
    if "MERLIN_DESIGN_SPEC" not in os.environ:
        pytest.skip("set MERLIN_DESIGN_SPEC to replay the discovery rules")
    from merlin.contracts import load_design
    from merlin.contracts.numerics.identity import contracts

    selected = load_design(Path(os.environ["MERLIN_DESIGN_SPEC"]))
    assert selected.sha256 == REPORT["design_sha256"]
    assert contracts(selected) == REPORT["numerical_contracts"]
    return selected


def _check(actual, wanted):
    assert len(actual) == len(wanted)
    for result, expected in zip(actual, wanted, strict=True):
        np.testing.assert_array_equal(result, expected, strict=True)
        assert result.tobytes() == expected.tobytes()


def test_execution(case, design):
    from merlin.verification import reference

    path = _verified(case)
    with np.load(path / "tensors.npz", allow_pickle=False) as tensors:
        args = [tensors[f"arg{i}"] for i in range(case["arguments"])]
        wanted = [tensors[f"out{i}"] for i in range(case["outputs"])]
    if case.get("source") == "indexed":
        from merlin.contracts.kernels import kernels
        from merlin.testgen.support.indexed import equation_outputs

        catalog = {k.name: k for k in kernels(design)}
        kernel = catalog[case["mapping"]]
        if kernel.registers:
            from merlin.testgen.qualification.active_lanes import check_sample

            assert check_sample(design, kernel, tuple(args)) == case["register_sample"]
        value = equation_outputs(kernel, args)
        results = [value]
        if "consumer" in case:
            results.append(equation_outputs(catalog[case["consumer"]], (value,)))
        _check(results, wanted)
    if case.get("source") in {"mixed_product", "mixed_window"}:
        from merlin.contracts.dialects.virtual import (
            evaluate_virtual_tile,
            virtual_tile_signatures,
        )
        from merlin.contracts.numerics.identity import product_contract
        from merlin.testgen.support.mixed import product_sample

        mixed = json.loads((ROOT / REPORT["mixed_equivalence"]).read_text())
        name = case["mapping"]
        tile, = [row for row in mixed["rows"] if row["mapping"] == name]
        assert tile["semantics_sha256"] == case["semantics_sha256"]
        sig = virtual_tile_signatures(design)[name]
        product = case
        if case["source"] == "mixed_window":
            mapping, = [m for m in REPORT["mappings"] if m["mapping"] == name]
            assert case["product_case"] == mapping["source_cases"]["round_once"]
            product = REPORT["cases"][case["product_case"]]
            assert product["mapping"] == name and product["form"] == "round_once"
        sample = product_sample(design, sig, product_contract(design, name, sig), mixed["seed"], form=product["form"])
        assert evaluate_virtual_tile(design, name, *sample.packed) == sample.expected.tobytes()
        assert len(sample.packed) == len(args)
        origin = _verified(product)
        for i, packed in enumerate(sample.packed):
            assert (origin / f"operand-{i}.bin").read_bytes() == packed
        source = sample.source()
        if case["source"] == "mixed_window":
            image, filters, *residual = args
            # Unfold independently from the reshape used by the generator.
            kh, kw = filters.shape[2:]
            patches = torch.nn.functional.unfold(torch.from_numpy(image), (kh, kw), stride=(kh, kw))
            a, b = source.inputs[-2:]
            _check((patches[0].T.numpy(), filters.reshape(filters.shape[0], -1).T), (a, b))
            source, layout = source.windows()
            assert layout == case["patches"] and bool(residual) == layout["residual"]
        _check(args, source.inputs)
        _check(wanted, (source.accumulator, source.rounded))
        assert source.comparison == case["tile_comparison"]
        if sig.seeded and case["source"] == "mixed_product":
            from tempfile import TemporaryDirectory

            from merlin.testgen.qualification.application import register_program
            from merlin.testgen.support.lanes import register_handoffs
            from merlin.verification.command_stream import Abstained, Refuted

            lhs, rhs, initial = sample.packed
            with TemporaryDirectory() as tmp:
                try:
                    current = register_program(design, name, [(lhs, rhs)], sample.expected.tobytes(),
                                               Path(tmp), initial=initial)
                except (ValueError, Abstained, Refuted) as error:
                    assert case.get("probe_refusal") == str(error)
                    assert "register_probe" not in case and "register_handoffs" not in case
                else:
                    assert current == case.get("register_probe") and "probe_refusal" not in case
                    lanes = {}
                    if "lane_equivalence" in REPORT:
                        lanes = json.loads((ROOT / REPORT["lane_equivalence"]).read_text())
                    assert register_handoffs(design, name, sample, Path(tmp), lanes) == case["register_handoffs"]
    for name in ("program.mlir", "interface.mlir"):
        if name in case["artifacts"]:
            module = reference.parse((path / name).read_text())
            module.verify()
            _check(reference.evaluate(module, args), wanted)


def test_obligation(obligation, design):
    from merlin.compiler.discovery import discover
    from merlin.testgen.support import satisfies

    assert "case" in obligation, obligation
    case = REPORT["cases"][obligation["case"]]
    assert case["status"] in ("checked", "emitted"), case
    if "region" in case:
        from merlin.compiler.frontend import ir
        from merlin.testgen.support.search import classify_region

        _, record = classify_region(design, ir.parse((ROOT / case["directory"] / "program.mlir").read_text()))
        assert satisfies(dict(case, region=record), obligation), obligation
        return
    path = _verified(case)
    current = discover(design, (path / "program.mlir").read_text())
    assert current == json.loads((path / "candidates.json").read_text())
    if case.get("source") == "indexed":
        from merlin.testgen.support.matching import analyze

        math = analyze(torch.export.load(path / "program.pt2"), design)
        saved = json.loads((path / "math.json").read_text())
        for key in ("design_sha256", "source_equations", "matches", "equalities", "fusion_candidates", "extraction"):
            assert json.loads(json.dumps(math[key])) == saved[key]
        for evidence in (current["indexed_candidates"], math):
            assert evidence["complete"]
            if "consumer" in case:
                assert any(p["mappings"] == [case["mapping"], case["consumer"]]
                           for p in evidence["fusion_candidates"])
            else:
                assert case["mapping"] in {m["mapping"] for m in evidence["matches"]}
        return
    regions = [
        {"exit": r["exit"], "parameters": r["parameters"], "sites": r["original_sites"]}
        for r in current["regions"]
        if r["mapping"] == case["mapping"]
    ]
    groups = [{"exit": g["exit"], "parameters": g["parameters"], "sites": g["original_sites"]}
              for g in current.get("grouped_products", ()) if g["mapping"] == case["mapping"]]
    assert satisfies(dict(case, regions=regions, groups=groups), obligation), obligation


def _mixed_products(design):
    from merlin.testgen.support.mixed import qualify_mixed

    saved = json.loads((ROOT / REPORT["mixed_equivalence"]).read_text())
    current = qualify_mixed(design, seed=saved["seed"])
    assert json.loads(json.dumps(current)) == saved
    assert current["rows"] and all(row["status"] == "sampled" for row in current["rows"])
    for tile in current["rows"]:
        mapping, = [m for m in REPORT["mappings"] if m["mapping"] == tile["mapping"]]
        forms = {"round_once"}
        if tile["seeded"] and min(tile["logical_shapes"][0]) >= 3:
            forms.add("cancellation")
        window = REPORT["cases"][mapping["mixed_window_case"]]
        assert window["source"] == "mixed_window" and window["mapping"] == tile["mapping"]
        assert window["status"] == "checked" and window["product_case"] == mapping["source_cases"]["round_once"]
        assert set(mapping["source_cases"]) == forms
        for form in forms:
            case = REPORT["cases"][mapping["source_cases"][form]]
            assert case["source"] == "mixed_product" and case["mapping"] == tile["mapping"]
            assert case["status"] == "checked" and case["form"] == form, case


def _mask_evidence(design):
    from merlin.testgen.qualification.masks import qualify_masks

    saved = json.loads((ROOT / REPORT["warp_control"]).read_text())
    assert qualify_masks(design) == saved


def _memory_evidence(design):
    from merlin.testgen.qualification.warp_memory import qualify_accesses

    saved = json.loads((ROOT / REPORT["warp_memory"]).read_text())
    assert qualify_accesses(design) == saved


def _vector_evidence(design):
    from merlin.testgen.qualification.vectors import qualify_vectors

    saved = json.loads((ROOT / REPORT["vector_registers"]).read_text())
    assert qualify_vectors(design) == saved


def test_register_chains(design):
    from merlin.testgen.qualification.register_chains import qualify_chains

    expected = qualify_chains(design, {})
    assert ("register_chains" in REPORT) == bool(expected)
    if expected:
        assert REPORT["register_chains"] == "register_chains.json"
        assert expected == json.loads((ROOT / "register_chains.json").read_text())


def _register_evidence(design):
    from merlin.testgen.qualification.registers import qualify_registers

    saved = json.loads((ROOT / REPORT["lane_registers"]).read_text())
    assert qualify_registers(design) == saved


def _lane_evidence(design):
    from merlin.testgen.support.lanes import qualify_lanes

    saved = json.loads((ROOT / REPORT["lane_equivalence"]).read_text())
    assert json.loads(json.dumps(qualify_lanes(design))) == saved


def test_direct_files(row):
    folder = ROOT / row["directory"]
    assert folder.resolve().is_relative_to(ROOT.resolve())
    required = {"tensors.npz"}
    if row["status"] == "checked_mlir":
        required.add("program.mlir")
    assert set(row["artifacts"]) == required
    for name in required:
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == row["artifacts"][name]


def test_direct_equation(row, design):
    from merlin.contracts.kernels import kernels
    from merlin.testgen.qualification.indexed import evaluate
    from merlin.testgen.qualification.writeback import packet_rows, replay_updates

    k, = [k for k in kernels(design) if k.name == row["mapping"]]
    test_direct_files(row)
    folder = ROOT / row["directory"]
    with np.load(folder / "tensors.npz", allow_pickle=False) as arrays:
        if k.writeback:
            assert row["clear_field"] == k.writeback.clear and row["before_clear"] == k.writeback.before_clear
            visits = tuple(map(tuple, row["visits"]))
            order = k.program.order if k.program else (*range(1, len(k.inputs)), 0)
            args = [{visits[0][column]: arrays[f"arg{i}"]} for i, column in enumerate(order)]
            assert row["cases"]
            for case, fields in enumerate(row["cases"]):
                if k.program:
                    packet = arrays[f"packet{case}"].tobytes()
                    decoded, addresses = packet_rows(design, k, packet, arrays["image"].tobytes())
                    assert decoded == fields and tuple(addresses) == visits
                if row.get("packet_execution", {}).get("status") == "checked_cpu":
                    from merlin.contracts.isa.pipeline import Pipeline
                    from merlin.testgen.support.packet_probes import verify_stream

                    assert len(arrays[f"stream{case}"]) == row["packet_execution"]["packets"]
                    observed = verify_stream(design, Pipeline.read(design), k, arrays, case)
                    assert observed == row["packet_checks"][case]
                states, outputs = replay_updates(k, fields, visits, *args)
                _check([states[0], outputs[0]], [arrays[f"state{case}"], arrays[f"readout{case}"]])
        else:
            args = tuple(arrays[f"arg{i}"] for i in range(3))
            if k.equation.numerical_policy == "fp32_frm":
                for mode in range(5):
                    _check([evaluate(k.equation, args, rounding=mode)], [arrays[f"rm{mode}"]])
                return
            from merlin.compiler.discovery import discover
            from merlin.verification import reference

            text = (folder / "program.mlir").read_text()
            matches = discover(design, text)["indexed_candidates"]["matches"]
            assert any(match["mapping"] == k.name for match in matches)
            _check([evaluate(k.equation, args)], [arrays["out0"]])
            _check(reference.evaluate(reference.parse(text), list(args)), [arrays["out0"]])


def collect():
    """Bind a generated report to the standalone tests before pytest collects them."""
    REPORT.update(json.loads((ROOT / "support.json").read_text()))
    # PyTorch cannot run a case without an exact export.
    cases = [row for row in REPORT["cases"] if "directory" in row and "export_exact" in row]
    direct = [row for key in ("fused_equations", "stateful_equations")
              for row in REPORT.get(key, []) if "directory" in row]
    obligations = [o for mapping in REPORT["mappings"] for o in mapping["obligations"]]
    obligations.extend({"case": i} for i, row in enumerate(REPORT["cases"]) if row.get("source") == "indexed")
    mark = pytest.mark.parametrize
    mark("case", [r for r in REPORT["cases"] if "signed_planes" in r])(test_signed_planes)
    for test in (test_export, test_execution):
        mark("case", cases, ids=lambda c: c["overload"] + "-" + c["form"])(test)
    mark("obligation", obligations)(test_obligation)
    for test in (test_direct_files, test_direct_equation):
        mark("row", direct, ids=lambda r: r["mapping"])(test)
    optional = {
        "mixed_equivalence": ("test_mixed_products", _mixed_products),
        "warp_control": ("test_mask_evidence", _mask_evidence),
        "warp_memory": ("test_memory_evidence", _memory_evidence),
        "vector_registers": ("test_vector_evidence", _vector_evidence),
        "lane_registers": ("test_register_evidence", _register_evidence),
        "lane_equivalence": ("test_lane_evidence", _lane_evidence),
    }
    for key, (name, test) in optional.items():
        if key in REPORT:
            globals()[name] = test
    return cases, direct
