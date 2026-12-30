"""Search ATen without using the application's case roster."""

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.testgen.support import generate_support, satisfies
from tests.assertions import raises


MATCHED = {
    "aten._int_mm.default": "matmul", "aten.matmul.default": "matmul", "aten.baddbmm.default": "matmul",
    "aten.addbmm.default": "matmul",
    **{f"aten.conv{rank}d.{overload}": "matmul" for rank in (1, 2) for overload in ("default", "padding")},
    "aten.convolution.default": "matmul", "aten.linalg_multi_dot.default": "matmul", "aten.dot.default": "matmul",
    "aten.permute.default": "transfer", "aten.full.default": "transfer", "aten.embedding.default": "transfer",
    "aten.sum.default": "accumulate", "aten.mean.dim": "accumulate", "aten.add.Tensor": "accumulate",
    "aten.mul.Scalar": "weighted", "aten.div.Scalar": "accumulate",
}
REFUSED = {
    "aten.exp.default": ("unmatched", "region_refused"),
    "aten.conv3d.default": ("unmatched", "frontend_opaque"), "aten.conv3d.padding": ("unmatched", "frontend_opaque"),
    "aten.square.default": ("unmatched", "region_refused:product_of_inputs"),
    "aten.any.default": ("unmatched", "result_type:bool"),
    "aten.rand_like.default": ("untried", "unsupported_tag:nondeterministic_seeded"),
    "aten.einsum.default": ("untried", "unfillable:str"),
    "aten.empty_like.default": ("unmatched", None),
}


@pytest.fixture(scope="module")
def design():
    pytest.importorskip("m2m.api")
    pytest.importorskip("torch")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    # The capability search uses no names from the application case roster.
    design.application["matmuls"].clear()
    design.application.pop("reference_kernels", None)
    return design


@pytest.fixture(scope="module")
def searched(design, tmp_path_factory):
    out = tmp_path_factory.mktemp("support") / "discovery"
    return out, generate_support(design, out, overloads=[*MATCHED, *REFUSED], jobs=4)


def test_the_admitted_cases_form_one_bundle_with_the_same_outputs(searched):
    from merlin.api import load_bundle, prepare

    out, report = searched
    cases = {row["directory"].rpartition("/")[2].replace("-", "_"): row for row in report["cases"]}
    programs = {program.name: program for program in prepare(load_bundle(out / "programs"))}
    assert programs.keys() == {name for name, row in cases.items() if row["frontend_refusal"] is None}
    assert any(row["source"] == "region" for name, row in cases.items() if name in programs)
    for name in programs:
        with (np.load(out / cases[name]["directory"] / "tensors.npz") as case,
              np.load(out / "programs" / name / "outputs.npz") as packed):
            for index, key in enumerate(packed.files):
                np.testing.assert_array_equal(packed[key], case[f"out{index}"], strict=True)


def test_every_overload_has_a_mapping_or_a_reason(searched):
    _, report = searched
    overloads = report["overloads"]
    assert report["registry_overloads"] > len(report["functional_schemas"]) > len(overloads)
    assert overloads.keys() == {*MATCHED, *REFUSED}
    assert report["matched_overloads"] == sorted(MATCHED)
    for name, mapping in MATCHED.items():
        assert mapping in {match["mapping"] for match in overloads[name]["matches"]}, overloads[name]
    for name, (status, reason) in REFUSED.items():
        assert overloads[name]["status"] == status and overloads[name]["reason"].startswith(reason or ""), overloads[name]


def test_the_kept_calls_round_and_overfill_each_store_and_running_sum(design, searched):
    out, report = searched
    rows = [row for row in report["cases"] if row["source"] in ("region", "operator_family")]
    factors = [scale for row in rows if row["overload"] == "aten.mul.Scalar" for scale in row["region"].get("scales", ())]
    assert any(math.frexp(factor)[0] != 0.5 for factor in factors)
    inputs, sums = [], []
    for row in rows:
        with np.load(out / row["directory"] / "tensors.npz") as tensors:
            inputs += [tensors[f"arg{i}"] for i in range(row["arguments"])]
            sums += [tensors[f"out{i}"] for i in range(row["outputs"]) if tensors[f"out{i}"].dtype == np.int32]

    def overfills(store, values):
        memory = design.memory(store)
        lines = [math.prod(v.shape[:-1]) * math.ceil(v.shape[-1] / memory["row_elements"]) for v in values if v.ndim]
        return max(lines) * memory["row_bytes"] > memory["bytes"]

    assert overfills("scratchpad", inputs) and overfills("accumulator", sums)
    (partial_sum,) = {rule["partial_sum"] for rule in design.numerics["reductions"].values()}
    limit = 1 << (design.numerics["formats"][partial_sum]["bits"] - 1)
    assert any(np.abs(value.astype(np.int64)).max() >= limit for value in sums)


def test_the_kept_calls_include_int64_float_and_empty_values(searched):
    out, report = searched
    seen = set()
    for row in report["cases"]:
        if row["source"] not in ("region", "operator_family"):
            continue
        with np.load(out / row["directory"] / "tensors.npz") as tensors:
            arrays = [tensors[f"arg{i}"] for i in range(row["arguments"])]
            seen |= {(row["overload"], row["form"], str(tensors[f"out{i}"].dtype)) for i in range(row["outputs"])}
            seen |= {(row["overload"], "empty") for a in arrays if not a.size}
    assert ("aten.sum.default", "raw", "int64") in seen and ("aten.sum.default", "empty") in seen
    assert {("aten.div.Scalar", form, "float32") for form in ("returned", "boundary")} <= seen


def test_each_kind_of_sum_reads_the_saturated_result_of_each_mapping_that_rescales(searched):
    out, report = searched
    chains = [row for row in report["cases"] if row["source"] == "chain"]
    kinds = {(row["mapping"], row["exit"]) for row in chains}
    assert {("matmul", "raw"), ("accumulate", "raw"), ("accumulate", "scaled")} <= kinds and not report["refused_chains"]
    products = {(row["mapping"], row["exit"]) for row in chains if row["call"].startswith("aten._int_mm.default")}
    assert products == kinds and len({row["call"].partition(" -> ")[0].partition("(")[0] for row in chains}) > 1
    packed = {program["name"] for program in json.loads((out / "programs/bundle.json").read_text())["programs"]}
    assert {row["directory"].rpartition("/")[2].replace("-", "_") for row in chains} <= packed


def test_no_program_of_a_mapped_call_is_marked_for_the_host(searched):
    out, report = searched
    marked = {row["directory"] for row in report["cases"] if "host_only" in row}
    assert marked and all(f"[{directory}]" in (out / "README.md").read_text() for directory in marked)
    assert {row["source"] for row in report["cases"] if row.get("directory") in marked} == {"refused"}
    programs = json.loads((out / "programs/bundle.json").read_text())["programs"]
    packed = {row["directory"].rpartition("/")[2].replace("-", "_") for row in report["cases"] if row.get("frontend_refusal", "") is None}
    assert {program["name"] for program in programs if "host_only" in program} == packed & {
        directory.rpartition("/")[2].replace("-", "_") for directory in marked}


def test_every_derived_obligation_is_satisfied(design, searched):
    out, report = searched
    assert [m["mapping"] for m in report["mappings"]] == ["matmul", "transfer", "accumulate", "weighted", "weighted_wide"]
    for mapping in report["mappings"]:
        assert mapping["obligations"] and all(o["status"] == "satisfied" for o in mapping["obligations"])
        assert {o["expect_match"] for o in mapping["obligations"]} == (
            {True} if mapping["mapping"] == "weighted_wide" else {True, False})
    matmul = report["mappings"][0]
    tails = {o["geometry"]: report["cases"][o["case"]]["shape_mkn"]
             for o in matmul["obligations"] if o["form"] == "raw"}
    assert tails["m_tail"] == (17, 16, 16)
    assert tails["k_tail"] == (16, 18, 16)
    assert tails["n_tail"] == (16, 16, 19)
    assert set(matmul["unbound_readouts"]) == {"rectified", "requant_half_up", "shift_rne", "wrapped"}
    (floor,) = [o for o in matmul["obligations"] if o["form"] == "floor"]
    case = report["cases"][floor["case"]]
    space = json.loads((out / case["directory"] / "placement.json").read_text())
    assert any("math.floor" in op["body_ops"] and op["placement"] == "host_under_current_rules"
               for op in space["operations"])
    assert not floor["expect_match"] and satisfies(case, floor)
    assert not satisfies(dict(case, regions=[]), floor)
    raw_case = next(c for c in report["cases"] if c["source"] == "registry" and c.get("regions"))
    assert raw_case["mlir_exact"]
    assert (out / raw_case["directory"] / "program.pt2").is_file()
    assert json.loads((out / "support.json").read_text())["design_sha256"] == design.sha256
    with pytest.raises(FileExistsError):
        generate_support(design, out)


def test_kept_calls_lower_or_decode_to_their_mapping(design, searched):
    out, report = searched
    kept = [case for case in report["cases"] if case["source"] in ("operator_family", "region")]
    assert kept and all(case["status"] == "checked" for case in kept)
    for case in kept:
        assert (out / case["directory"] / "program.pt2").is_file()
        if case["source"] == "operator_family":
            assert case["interface_exact"] and case["interface"]["dispatches"] == {design.name: 1}
            assert (out / case["directory"] / "interface.mlir").is_file()
        elif case["form"] == "raw":
            assert case["mapping"] in case["region"]["admitted"]
    families = {case["overload"]: case for case in kept if case["source"] == "operator_family"}
    assert "aten.baddbmm.default" in families and families["aten.conv2d.default"]["interface"]["host_ops"] > 0
    assert families["aten.dot.default"]["dispatches"][0]["form"] == "dispatch"


def test_each_convolution_has_a_window_proof_and_a_dispatch(design, searched):
    _, report = searched
    cases = report["mappings"][0]["operator_family_cases"]
    assert cases.keys() == {name for name in MATCHED if name.startswith("aten.conv")}
    for overload, index in cases.items():
        case = report["cases"][index]
        assert case["eager_exact"] and case["mlir_exact"] and case["golden_source"] == "design_reference"
        assert case["window"]["signed_dot"]["reduction_length"] == math.prod(case["window"]["weights"][1:])
        assert case["window_dispatches"][0]["mapping"] == "matmul"
    direct = {case["overload"] for case in report["cases"] if max(case.get("window", {}).get("stride", (1,))) > 1
              and any(dispatch.get("schedule") == "direct_convolution" for dispatch in case["window_dispatches"])}
    assert direct == {"aten.conv2d.default", "aten.conv2d.padding"}
    for overload in ("aten.conv3d.default", "aten.conv3d.padding"):
        volume = report["mappings"][0]["unproved_windows"][overload]
        assert volume["window"]["signed_dot"] and volume["reason"].startswith("frontend_opaque")
    products = [case["interface"]["host_ops"] for case in report["cases"] if case.get("overload") == "aten.linalg_multi_dot.default"
                and case["source"] == "operator_family" and {len(shape) for shape in case["input_shapes"]} == {2}]
    assert products and not any(products)


def test_a_general_convolution_with_a_stride_and_padding_is_a_direct_window(design, tmp_path):
    import torch
    from merlin.testgen.support.generate import _witness
    from merlin.testgen.support.registry import Call, Slot

    call = Call("aten.convolution.default", (Slot((1, 3, 9, 9)), Slot((4, 3, 3, 3)), None, (2, 2), (1, 1), (1, 1), False, (0, 0), 1))
    record = {"form": "raw", "mapping": "matmul", "exit": "raw", "past": []}
    case = _witness(tmp_path, design, (0, call, torch.int32, record))
    dispatch, = case["window_dispatches"]
    assert case["window"]["per_group_mkn"] == (25, 27, 4) and dispatch["schedule"] == "direct_convolution"


def test_an_einsum_of_two_matrices_reaches_the_matrix_unit(design, tmp_path):
    import torch
    from merlin.testgen.support.generate import capture_operator
    from merlin.testgen.support.registry import WidenedCall

    call = WidenedCall(lambda lhs, rhs: torch.ops.aten.einsum.default("mk,kn->mn", [lhs, rhs]))
    arrays = [np.random.default_rng(42).integers(-3, 4, size=shape, dtype=np.int8) for shape in ((17, 18), (18, 19))]
    row = {"overload": "aten.einsum.default", "source": "operator_family", "mapping": "matmul"}
    case = capture_operator(tmp_path, design, row, call, tuple(map(torch.from_numpy, arrays)), arrays, 0)
    product, = case["dispatches"]
    assert case["interface_exact"] and (product["mapping"], product["form"]) == ("matmul", "dispatch_batched")


def test_a_mapping_without_readouts_has_no_generator(design, tmp_path):
    without_readouts = deepcopy(design)
    without_readouts.software.pop("readout_bindings")
    without_readouts.software.pop("region_mappings")
    (gap,) = generate_support(without_readouts, tmp_path / "gap", overloads=["aten.conv2d.default"], jobs=2)["mappings"]
    assert gap["status"] == "no_generator_for_mapping" and not gap["obligations"]
    window = gap["unproved_windows"]["aten.conv2d.default"]
    assert window["window"]["signed_dot"] and window["reason"] == "no_raw_readout_binding"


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
