"""Discover ATen calls without using the application's case roster."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design
from merlin.testgen.support import generate_support, satisfies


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
    assert set(mapping["unbound_readouts"]) == {"requant_half_up", "shift_rne"}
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
    # Where a bias is added to the product, the device does that with an operation of its own.
    for overload, dispatches in (("aten.baddbmm.default", 2), ("aten.conv2d.default", 2), ("aten.conv2d.padding", 1),
                                 ("aten.convolution.default", 1), ("aten.linalg_multi_dot.default", 1)):
        row = family_cases[overload]
        assert row["interface_exact"] and row["interface"]["dispatches"] == {design.name: dispatches}
        assert (out / row["directory"] / "interface.mlir").is_file()
        assert overload in report["matched_overloads"]
    assert family_cases["aten.conv2d.default"]["interface"]["host_ops"] > 0
    assert family_cases["aten.linalg_multi_dot.default"]["interface"]["host_ops"] == 0
    assert family_cases["aten.dot.default"]["interface_exact"]
    assert family_cases["aten.dot.default"]["interface"]["dispatches"] == {design.name: 1}
    assert family_cases["aten.einsum.default"]["interface_exact"]
    assert family_cases["aten.einsum.default"]["interface"]["dispatches"] == {design.name: 1}
    assert (
        json.loads((out / "support.json").read_text())["design_sha256"] == design.sha256
    )
    with pytest.raises(FileExistsError):
        generate_support(design, out)

    without_readouts = deepcopy(design)
    without_readouts.software.pop("readout_bindings")
    (gap,) = generate_support(without_readouts, tmp_path / "gap")["mappings"]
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
