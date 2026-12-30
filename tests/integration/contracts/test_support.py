"""Discover ATen calls without using the application's case roster."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen.support import generate_support, satisfies
from tests.assertions import raises


def test_registry_search_and_design_obligations(tmp_path):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torch")
    spec = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    design = load_design(spec)
    # The capability search uses no names from the application case roster.
    design.application["matmuls"].clear()
    design.application.pop("reference_kernels", None)
    out = tmp_path / "discovery"
    report = generate_support(design, out)
    (mapping,) = report["mappings"]
    assert report["registry_overloads"] > len(report["binary_functional_schemas"]) > 0
    assert mapping["obligations"] and all(
        o["status"] == "satisfied" for o in mapping["obligations"]
    )
    tails = {o["geometry"]: report["cases"][o["case"]]["shape_mkn"]
             for o in mapping["obligations"] if o["form"] == "raw"}
    assert tails["m_tail"] == (17, 16, 16)
    assert tails["k_tail"] == (16, 18, 16)
    assert tails["n_tail"] == (16, 16, 19)
    assert set(mapping["unbound_readouts"]) == {"rectified", "requant_half_up", "shift_rne", "wrapped"}
    (floor,) = [o for o in mapping["obligations"] if o["form"] == "floor"]
    case = report["cases"][floor["case"]]
    space = json.loads((out / case["directory"] / "placement.json").read_text())
    assert any("math.floor" in op["body_ops"] and op["placement"] == "host_under_current_rules"
               for op in space["operations"])
    assert not floor["expect_match"] and satisfies(case, floor)
    assert not satisfies(dict(case, regions=[]), floor)
    raw_case = next(
        c for c in report["cases"] if c["form"] == "raw" and c.get("regions")
    )
    assert raw_case["source"] == "registry" and raw_case["mlir_exact"]
    assert (out / raw_case["directory"] / "program.pt2").is_file()
    family_cases = {c["overload"]: c for c in report["cases"] if c.get("source") == "operator_family"}
    for overload in ("aten.baddbmm.default", "aten.conv2d.default", "aten.conv2d.padding",
                     "aten.convolution.default", "aten.linalg_multi_dot.default"):
        row = family_cases[overload]
        assert row["interface_exact"] and row["interface"]["dispatches"] == {design.name: 1}
        assert (out / row["directory"] / "interface.mlir").is_file()
        assert overload in report["matched_overloads"]
    for rank in (1, 2, 3):
        for overload in ("default", "padding"):
            case = family_cases[f"aten.conv{rank}d.{overload}"]
            assert case["eager_exact"] and case["export_exact"]
            assert case["window"]["signed_dot"]["reduction_length"] == 3 * 3**rank
            assert case["golden_source"] == "design_reference"
    for name in ("aten.conv2d.default", "aten.conv2d.padding", "aten.convolution.default"):
        dispatch, = family_cases[name]["window_dispatches"]
        assert dispatch["mapping"] == mapping["mapping"] and dispatch["schedule"] == "direct_convolution"
    assert family_cases["aten.conv2d.default"]["interface"]["host_ops"] > 0
    assert family_cases["aten.linalg_multi_dot.default"]["interface"]["host_ops"] == 0
    for source, form in (("aten.dot.default", "dispatch"), ("aten.einsum.default", "dispatch_batched")):
        assert family_cases[source]["interface_exact"]
        product, = family_cases[source]["dispatches"]
        assert product["mapping"] == mapping["mapping"] and product["form"] == form
    assert (
        json.loads((out / "support.json").read_text())["design_sha256"] == design.sha256
    )
    with pytest.raises(FileExistsError):
        generate_support(design, out)

    without_readouts = deepcopy(design)
    without_readouts.software.pop("readout_bindings")
    without_readouts.software.pop("region_mappings")
    refused = generate_support(without_readouts, tmp_path / "gap")
    (gap,) = refused["mappings"]
    case = refused["cases"][gap["operator_family_cases"]["aten.conv2d.default"]]
    assert case["window"]["signed_dot"] and case["reason"] == "no_raw_readout_binding"
    assert gap["status"] == "no_generator_for_mapping" and not gap["obligations"]


def test_published_aten_source_and_cache_are_bound_to_the_same_export(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.api")
    from merlin.common.digest import write_pretty_json
    from merlin.oot.repository.aten_witnesses import publish_aten
    from merlin.testgen.workload.aten_source import load_declaration, write_declaration
    from merlin.testgen.workload.index import index_cases
    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Matmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.aten._int_mm.default(lhs, rhs)

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = tmp_path / "source"
    source.mkdir()
    model = Matmul()
    inputs = (torch.ones((2, 16), dtype=torch.int8), torch.ones((16, 8), dtype=torch.int8))
    golden = model(*inputs)
    export = torch.export.export(model, inputs)
    torch.export.save(export, source / "program.pt2")
    write_declaration(export, source / "program.py")

    destination = tmp_path / "numerical/registry"
    package_cases(design, destination, [("matmul", source, inputs, [golden.numpy()])])
    pair = (destination / "bundle/bundle.json", destination / "lowered/lowering.json")
    (row,) = index_cases(tmp_path, [pair])
    repository = tmp_path / "oot/gemmini"
    publish_aten(tmp_path, repository, design.name, [row])
    directory = repository / "tests/aten"
    (case,) = json.loads((directory / "index.json").read_text())["cases"]
    declaration = (directory / case["pytorch_source"]).resolve()
    interface = (directory / case["interface"]).resolve()
    assert declaration.is_relative_to(directory)
    assert interface == tmp_path / row["interface"]
    assert torch.equal(load_declaration(declaration)(*inputs)[0], golden)

    receipt = tmp_path / row["lowering"]
    record = json.loads(receipt.read_text())
    record["source"]["program.pt2"] = "0" * 64
    write_pretty_json(receipt, record)
    with raises(ValueError, contains="was not verified against its captured PyTorch case"):
        list(index_cases(tmp_path, [pair]))


def test_grouped_dilated_product_and_equation_refusal():
    import numpy as np
    torch = pytest.importorskip("torch")
    from merlin.testgen.support.windows import WindowProduct

    design = load_design("examples/designs/gemmini/spec")
    mapping, = design.software["mappings"]
    window = WindowProduct((2, 4, 5, 6), (6, 2, 2, 3), (2, 1), (1, 0), (2, 1), groups=2)
    assert window.mkn == (24, 12, 3)
    rng = np.random.default_rng(101)
    arrays = [rng.integers(-128, 128, size=s, dtype=np.int8) for s in (window.image, window.weights, (6,))]
    # This CPU build lacks dilated int32 convolution. All 12-product sums are exact in float64.
    expected = torch.nn.functional.conv2d(*(torch.from_numpy(a).double() for a in arrays), stride=window.stride,
                                          padding=window.padding, dilation=window.dilation, groups=window.groups)
    actual, = window.evaluate(design, mapping, *arrays)
    np.testing.assert_array_equal(actual.astype(np.float64), expected.numpy(), strict=True)
    with pytest.raises(ValueError, match="channel groups"):
        WindowProduct(window.image, window.weights, window.stride, window.padding, window.dilation, groups=3)

    # A label alone never establishes mathematical equivalence.
    operation = design.software["mappings"][mapping]
    design.software["mappings"]["arbitrary"] = operation
    assert window.derive(design, "arbitrary")["signed_dot"]
    too_deep = WindowProduct((1, 131072, 1), (1, 131072, 1), (1,), (0,), (1,))
    assert too_deep.derive(design, mapping)["signed_dot"] is None
    rule = design.numerics["reductions"][operation["reduction"]]
    design.numerics["functions"][rule["mac"]]["expression"][2][0] = "addi"
    assert window.derive(design, mapping)["signed_dot"] is None


@pytest.mark.parametrize(("name", "count", "counterexamples"), [("atlas", 2, 1), ("mx_gemmini", 3, 3)])
def test_source_products_share_the_packed_sample_and_replay_it(name, count, counterexamples, tmp_path):
    import runpy

    pytest.importorskip("torch")
    pytest.importorskip("m2m.api")
    from merlin.common.digest import sha256_file

    design = load_design(f"examples/designs/{name}/spec")
    root = tmp_path / "support"
    report = generate_support(design, root)
    tests = runpy.run_path(str(root / "tests/test_support.py"))
    tests["test_mixed_products"](design)
    windows = [r for r in report["cases"] if "window" in r]
    assert len(windows) == 8 * count
    for case in windows:
        assert case["direct_refusal"] and not case["window"]["signed_dot"]
        assert not case.get("window_dispatches")
        assert case["signed_planes"]["tiles"] > 0
    case = windows[0]
    tests["test_signed_planes"](case, design)
    with pytest.raises(AssertionError):
        tests["test_signed_planes"]({**case, "signed_planes": {}}, design)
    cases = [report["cases"][m["source_cases"]["round_once"]] for m in report["mappings"]]
    assert len(cases) == count
    assert all(m["status"] == "source_only" for m in report["mappings"])
    for case in cases:
        assert case["eager_exact"] and case["export_exact"] and case["mlir_exact"]
        assert not case["device_executed"] and not case["regions"]
        assert case["sites"][0]["overload"] == case["overload"]
        assert case["overload"] == ("aten.addmm.default" if case["arguments"] == 3 else "aten.mm.default")
        tests["test_export"](case)
        tests["test_execution"](case, design)
        if "register_probe" in case:
            item, = case["register_handoffs"]
            assert item["status"] == "predicted" and item["changed_words"] > 0
            assert item["edges"] and not item["device_executed"]
            original = case["register_probe"]
            probe = item["probe"]
            assert probe["inputs_sha256"] == original["inputs_sha256"]
            assert probe["sha256"]["serial-omitted.bin"] == original["sha256"]["serial.bin"]
            assert probe["sha256"]["omitted-expected.bin"] == original["sha256"]["expected.bin"]
            missing = dict(case)
            del missing["register_probe"]
            with pytest.raises(AssertionError):
                tests["test_execution"](missing, design)
            # Re-hashing an edited binary cannot make it a valid handoff.
            image = root / case["directory"] / item["directory"] / "image/serial.bin"
            raw = image.read_bytes()
            image.write_bytes(raw[:-4])
            wrong = deepcopy(case)
            wrong["register_handoffs"][0]["probe"]["sha256"][image.name] = sha256_file(image)
            with pytest.raises(AssertionError):
                tests["test_execution"](wrong, design)
            image.write_bytes(raw)
    assert sum(c["tile_comparison"]["verdict"] == "counterexample" for c in cases) == counterexamples

    for mapping in report["mappings"]:
        window = report["cases"][mapping["mixed_window_case"]]
        assert window["overload"] == "aten.conv2d.default" and window["source_regions"]
        assert window["tile_comparison"] == report["cases"][window["product_case"]]["tile_comparison"]
        assert not window["device_executed"]
        tests["test_export"](window)
        tests["test_execution"](window, design)
        wrong = {**window, "patches": {**window["patches"], "stride": [1, 1]}}
        with pytest.raises(AssertionError):
            tests["test_execution"](wrong, design)
        if "cancellation" in mapping["source_cases"]:
            edge = report["cases"][mapping["source_cases"]["cancellation"]]
            assert edge["source_dtype"] == "float64"
            assert edge["tile_comparison"]["verdict"] == "counterexample"
            tests["test_export"](edge)
            tests["test_execution"](edge, design)

    # Updating the manifest cannot make a different packed tensor agree with the original draw.
    case = cases[0]
    path = root / case["directory"] / "operand-0.bin"
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    case["artifacts"][path.name] = sha256_file(path)
    with pytest.raises(AssertionError):
        tests["test_execution"](case, design)
