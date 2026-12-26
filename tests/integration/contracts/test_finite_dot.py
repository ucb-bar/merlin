from copy import deepcopy
from pathlib import Path

import pytest

from merlin.compiler.discovery.finite_dot import finite_dot_candidates, finite_dot_graph
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.testgen.quantization.floating import capture


def test_ordered_fp8_reference_observes_rounding_order():
    import numpy as np

    from merlin.verification.design_reference import ordered_fp8

    fp8 = pytest.importorskip("ml_dtypes").float8_e4m3fn
    lhs = np.array([[16, 16, 16]], dtype=fp8).view(np.uint8)
    rhs = np.array([[16, 16], [1/16, -16], [-16, 1/16]], dtype=fp8).view(np.uint8)
    # 256 + 1 is a tie, whereas 256 - 256 + 1 is exact.
    np.testing.assert_array_equal(ordered_fp8(lhs, rhs), np.array([[0, 1]], np.float32), strict=True)
    for code in (1, 0x78):
        lhs[0, 0] = code
        with pytest.raises(ValueError, match="finite normals"):
            ordered_fp8(lhs, rhs)


def test_vector_bias_truncates_only_after_binary32_addition():
    import numpy as np

    from merlin.verification.design_reference import bf16_bias

    # The first sum would round up under RNE. The second rounds to one in
    # FP32 before narrowing. Direct truncation of the exact sum would differ.
    values = np.array([[1., 1., -1., -0., 2**-126]], np.float32)
    bias = np.array([3/512, -2**-26, 1., -0., -2**-133], np.float32)
    expected = np.array([[0x3f80, 0x3f80, 0, 0x8000, 0x007f]], np.uint32)
    np.testing.assert_array_equal(bf16_bias(values, bias).view(np.uint32), expected << 16)
    with pytest.raises(ValueError, match="per output column"):
        bf16_bias(values, bias[:, None])


def test_raw_application_operands_cover_the_declared_domain():
    import numpy as np

    from merlin.contracts.numerics.recipes import ordered_matrix_recipe
    from merlin.testgen.quantization.floating import ordered_inputs

    pytest.importorskip("ml_dtypes")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    recipe = ordered_matrix_recipe(design, "mxu0_matmul")
    assert ordered_matrix_recipe(design, "mxu1_matmul") is None
    shape = (35, 67, 39)
    a, b = ordered_inputs(shape, recipe, 0)
    assert (a.shape, b.shape) == ((35, 67), (67, 39))
    for panel, repeat, other in zip((a, b), ordered_inputs(shape, recipe, 0),
                                    ordered_inputs(shape, recipe, 56), strict=True):
        np.testing.assert_array_equal(panel, repeat, strict=True)
        assert not np.array_equal(panel, other)
        assert set(panel.view(np.uint8).ravel()) == set(range(8, 120)) | set(range(136, 248))


@pytest.fixture(scope="module")
def products(tmp_path_factory):
    pytest.importorskip("m2m.api")
    pytest.importorskip("ml_dtypes")
    from merlin.testgen.support import generate_support

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    application, = design.application["matmuls"]
    application.update(m=33, k=34, n=35, seed=57)
    root = tmp_path_factory.mktemp("products") / "support"
    report = generate_support(design, root)
    assert all(o["status"] == "satisfied" for m in report["mappings"] for o in m["obligations"])
    return design, root, report["cases"]


def test_float_registry_replays_sources_before_precision_selection(products):
    import torch

    _, root, cases = products
    sources = [c for c in cases if c["form"] == "logical_fp32" and c["status"] == "checked"]
    assert {r["overload"] for r in sources} >= {
        "aten.mm.default", "aten.bmm.default", "aten.matmul.default", "aten.linalg_matmul.default",
    }
    assert {r["batched"] for r in sources if r["overload"] == "aten.matmul.default"} == {False, True}
    for row in sources:
        assert row["eager_exact"] and row["mlir_exact"] and not row["regions"]
        assert row["device_execution"] == "unverified"
        assert torch.export.load(root / row["directory"] / "program.pt2").graph


def test_ordered_application_regenerates_dispatches_from_the_design(products):
    import json

    import numpy as np

    from merlin.compiler.discovery import discover
    from merlin.testgen.quantization.floating import tiled_product
    from merlin.verification.design_reference import ordered_fp8

    original, root, cases = products
    design = deepcopy(original)
    application, = design.application["matmuls"]
    # This application crosses all three tile boundaries. A synthetic tail would duplicate it.
    case, = (c for c in cases if c["form"] == "ordered")
    assert case["geometry"] == application["name"] and case["seed"] == 57
    folder = root / case["directory"]
    text = (folder / "program.mlir").read_text()
    with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
        a, b, expected = tensors["arg0"], tensors["arg1"], tensors["out0"]
    np.testing.assert_array_equal(expected, ordered_fp8(a, b), strict=True)
    plan, = discover(design, text)["conditional_matrices"]
    assert plan["logical_mnk"] == [33, 35, 34]
    assert plan["blocks"] == [[1, 1], [1, 2], [2, 1]]
    alternatives = json.loads((folder / "dispatch-search.json").read_text())["alternatives"]
    requests = {tuple(q["block"]): (q["lhs_tiles"], q["rhs_tiles"], q["logical_bytes"])
                for row in alternatives if (q := row.get("operand_requests"))}
    assert requests == {(1, 1): (8, 8, 2 * (a.size + b.size)),
                        (1, 2): (4, 8, a.size + 2 * b.size), (2, 1): (8, 4, 2 * a.size + b.size)}
    for block in plan["blocks"]:
        np.testing.assert_array_equal(tiled_product(plan, block, a, b), expected, strict=True)
    with pytest.raises(ValueError, match="accumulator limits"):
        tiled_product(plan, [2, 2], a, b)
    first = ordered_fp8(a[:, :32], b[:32])
    last = ordered_fp8(a[:, 32:], b[32:])
    for wrong in (first, last, first + last, ordered_fp8(a, np.hstack((b[:, :32], b[:, :3])))):
        assert not np.array_equal(expected, wrong)
    assert "conditional_matrices" not in discover(design, text.replace('"arith.addf"', '"arith.subf"', 1))
    conversion = design.reduction_policy(application["mapping"])["conversion_contract"]
    readout = conversion.pop("bf16_readout")
    assert "conditional_matrices" not in discover(design, text)
    conversion["bf16_readout"] = readout
    design.software["memories"]["vmem"].update(banks=1, bytes=design.tile_storage("mxu0_matmul")["bytes"]["vmem"])
    assert discover(design, text)["conditional_matrices"][0]["blocks"] == [[1, 1]]
    stages = design.software["mappings"]["mxu0_matmul"]["stages"]
    continuation = next(s["instruction"] for s in stages if s["role"] == "next_product")
    op = next(op for op in design.isa["instructions"] if op["id"] == continuation)
    op["compiler_use"] = {"policy": "forbidden", "reason": "continuation unavailable"}
    assert "conditional_matrices" not in discover(design, text)


def test_shared_operands_follow_ssa_and_keep_each_observable_output(products):
    import json

    import numpy as np

    from merlin.compiler.discovery.virtual import virtual_regions
    from merlin.compiler.normalize.cse import eliminate_common
    from merlin.testgen.support.virtual_dispatch import replay
    from merlin.verification.design_reference import ordered_fp8

    design, root, cases = products
    forms = {c["form"]: c for c in cases}
    shared = forms["ordered_shared_lhs"]
    folder = root / shared["directory"]
    search = json.loads((folder / "dispatch-search.json").read_text())
    packs = [r for r in search["alternatives"] if r["signature"].get("parameters", {}).get("pack") == "lhs"]
    assert sorted(len(r["sites"]) for r in packs) == [2, 2, 3]
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        module = ir.parse((folder / "program.mlir").read_text())
        assert eliminate_common(ir.entry_function(module)) > 0
        module.verify()
        search, _, outputs = replay(design, ir.print_generic(module), [data[f"arg{i}"] for i in range(4)])
        assert any("pack" in r["signature"].get("parameters", {}) for r in search["alternatives"])
        for i in range(3):
            golden = data[f"out{i}"]
            np.testing.assert_array_equal(outputs[i], golden, strict=True)
            np.testing.assert_array_equal(ordered_fp8(data["arg0"], data[f"arg{i+1}"]), golden, strict=True)
            assert not np.array_equal(golden, data[f"out{(i+1) % 3}"])
    # Even byte-identical weights in separate SSA arguments do not justify sharing.
    case = forms["ordered_independent"]
    folder = root / case["directory"]
    module = ir.parse((folder / "program.mlir").read_text())
    with np.load(folder / "tensors.npz", allow_pickle=False) as data:
        args = [data["arg0"], data["arg1"], data["arg2"], data["arg1"]]
        assert not np.array_equal(ordered_fp8(args[2], args[3]), data["out1"])
        report = virtual_regions(design, module, args)
    assert sum("batch_products" not in r["parameters"] for r in report["regions"]) == 2
    assert any(r["parameters"].get("batch_products") == 2 for r in report["regions"])
    assert all("pack" not in r["parameters"] for r in report["regions"])
    assert any("identical SSA operand" in r["reason"] for r in report["refusals"])
    raw_sites = {s["overload"] for s in forms["ordered"]["sites"]}
    shared_sites = {s["overload"] for s in shared["sites"]}
    assert "aten.numpy_T.default" in raw_sites - shared_sites
    assert "aten.transpose.int" in shared_sites
    fanout = forms["ordered_fanout"]
    assert fanout["outputs"] == 3 and all(not p.get("epilogue") for p in fanout["matrices"])
    with np.load(root / fanout["directory"] / "tensors.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["out0"].view(np.uint32), data["out2"].astype(np.uint32) << 16)


@pytest.mark.parametrize(("relation", "bindings", "miswired"), [
    ("shared_rhs", ((0, 1), (2, 1)), ((2, 1), (0, 1))),
    ("independent", ((0, 1), (2, 3)), ((0, 1), (2, 1))),
])
def test_product_bindings_and_output_order(products, tmp_path, monkeypatch, relation, bindings, miswired):
    import numpy as np

    from merlin.testgen.quantization import floating
    from merlin.testgen.support.generate import _floating_obligation, satisfies
    from merlin.verification.design_reference import ordered_fp8

    design, root, cases = products
    case, = (c for c in cases if c["form"] == f"ordered_{relation}")
    assert [p["operand_bindings"] for p in case["matrices"]] == [[[a], [b]] for a, b in bindings]
    wrong_plans = [dict(plan, operand_bindings=[[a], [b]])
                   for plan, (a, b) in zip(case["matrices"], miswired, strict=True)]
    assert not satisfies(dict(case, matrices=wrong_plans), case)
    with np.load(root / case["directory"] / "tensors.npz", allow_pickle=False) as tensors:
        for i, (a, b) in enumerate(bindings):
            expected = ordered_fp8(tensors[f"arg{a}"], tensors[f"arg{b}"])
            np.testing.assert_array_equal(tensors[f"out{i}"].view(np.uint32), expected.view(np.uint32), strict=True)
        assert not np.array_equal(tensors["out0"], tensors["out1"])

    # Swap the shared-right returns or reuse the first weight in the second independent dot.
    def wrong_products(dot, form, operands):
        assert form == relation
        return tuple(dot(operands[a], operands[b]) for a, b in miswired)

    monkeypatch.setattr(floating, "products", wrong_products)
    rows = []
    obligation = _floating_obligation(tmp_path, design, rows, case["mapping"], case["geometry"],
                                      case["shape_mkn"], case["seed"], workload=relation)
    assert obligation["status"] == "unmet"
    assert rows[0]["status"] == "different_numerics"


def test_shared_left_packing_splits_unequal_output_widths():
    import numpy as np

    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert
    from merlin.contracts.numerics.recipes import ordered_matrix_recipe
    from merlin.testgen.quantization.floating import _model, ordered_inputs
    from merlin.testgen.support.virtual_dispatch import replay
    from merlin.verification.design_reference import ordered_fp8

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    mapping = design.application["matmuls"][0]["mapping"]
    recipe = ordered_matrix_recipe(design, mapping)
    a, b = ordered_inputs((3, 4, 2), recipe, 42)
    _, c = ordered_inputs((3, 4, 5), recipe, 57)
    inputs = [x.view(np.uint8) for x in (a, b, c)]
    args = tuple(torch.from_numpy(x).view(torch.float8_e4m3fn) for x in inputs)
    source = convert(torch.export.export(_model(recipe, raw=True, stages=("shared", "lhs")), args), args).mlir_text
    search, plan, _ = replay(design, source, inputs)
    choices = search["alternatives"]
    assert not any("batch_products" in r["signature"].get("parameters", {}) for r in choices)
    packed, = (r for r in choices if r["signature"].get("parameters", {}).get("pack") == "lhs")
    plan["placement"]["automatic"]["selections"][search["program_key"]] = [packed["id"]]
    _, _, outputs = replay(design, source, inputs, plan)
    for value, weight in zip(outputs, inputs[1:], strict=True):
        np.testing.assert_array_equal(value, ordered_fp8(inputs[0], weight), strict=True)


def test_declared_dispatch_is_required_when_synthetic_multi_panel_cases_are_inapplicable(tmp_path):
    pytest.importorskip("m2m")
    from merlin.testgen.support import generate_support

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "alternate"
    design.software.pop("vector_bindings")
    mappings = design.software["mappings"]
    mapping = mappings["projection"] = mappings.pop("mxu0_matmul")
    mapping["tile"] = [2, 3, 4]
    mapping["result"]["application"] = mapping["result"]["readout"]
    del mapping["result"]["conversion"]
    case, = design.application["matmuls"]
    case.update(mapping="projection", m=6, n=3, k=4)
    design.application["matmuls"].append(dict(case, name="requires_continuation", k=5))
    continuation, = (s["instruction"] for s in mapping["stages"] if s["role"] == "next_product")
    op = next(i for i in design.isa["instructions"] if i["id"] == continuation)
    op["compiler_use"] = {"policy": "forbidden", "reason": "no continuation"}
    design.validate()
    report = generate_support(design, tmp_path / "alternate")
    selected, = (r for r in report["mappings"] if r["mapping"] == "projection")
    assert {o["form"] for o in selected["obligations"]} == {
        "ordered", "ordered_shared_rhs", "ordered_shared_lhs", "ordered_independent", "ordered_batched"}
    unmet, = (o for o in selected["obligations"] if o["status"] != "satisfied")
    assert (unmet["application_case"], unmet["shape_mkn"], unmet["status"], unmet["reason"]) == (
        "requires_continuation", (6, 5, 3), "unmet", "missing dispatch")
    witness = report["cases"][unmet["case"]]
    assert witness["eager_exact"] and witness["mlir_exact"] and not witness["matrices"]
    assert {(o["form"], tuple(o["shape_mkn"])) for o in selected["inapplicable"]} == {
        ("ordered", (3, 6, 4))}
    batch, = (r for r in report["cases"] if r["form"] == "ordered_batched")
    assert batch["shape_mkn"] == (3, 3, 4)
    assert batch["exit"] == "bf16.raw"


def test_bf16_relu_clears_negative_zero_and_requires_the_lane(products):
    import numpy as np
    import torch

    from merlin.compiler.discovery import discover

    original, root, cases = products
    case, = (c for c in cases if c["form"] == "bf16_relu")
    folder = root / case["directory"]
    with np.load(folder / "tensors.npz") as tensors:
        x = torch.from_numpy(tensors["arg0"]).view(torch.bfloat16)
        golden = tensors["out0"].view(np.uint32)
    negative_zero = (x == 0) & torch.signbit(x)
    assert negative_zero.any() and torch.signbit(x.relu()[negative_zero]).all()
    assert set(golden.flat) == {0, 0x10000, 0x800000, 0x3f800000, 0x7f7f0000}
    source = (folder / "program.mlir").read_text()
    assert discover(original, source)["conditional_vectors"]
    assert "conditional_vectors" not in discover(original, source.replace('"arith.addf"', '"arith.subf"'))
    design = deepcopy(original)
    design.software.pop("vector_bindings")
    assert "conditional_vectors" not in discover(design, source)


def test_relu_dispatches_require_the_lane(products):
    import numpy as np

    from merlin.compiler.discovery import discover
    from merlin.testgen.quantization.floating import tiled_product

    original, root, cases = products
    activated = [c for c in cases if c["form"] == "ordered_relu"]
    assert sorted(c["geometry"] for c in activated) == ["tile", "two_panels"]
    design = deepcopy(original)
    lane = next(b for b in design.software.pop("vector_bindings") if b["operation"] == "relu")
    for case in activated:
        folder = root / case["directory"]
        module = ir.parse((folder / "program.mlir").read_text())
        assert "conditional_matrices" not in discover(design, module)
        plan, = discover(original, module)["conditional_matrices"]
        assert plan["instruction"] == lane["instruction"]
        assert set(plan["dispatches"]) == {"fused", "separate"}
        with np.load(folder / "tensors.npz") as tensors:
            a, b, golden = tensors["arg0"], tensors["arg1"], tensors["out0"]
        for dispatch in plan["dispatches"]:
            actual = tiled_product(plan, [1, 1], a, b, dispatch=dispatch)
            np.testing.assert_array_equal(actual.view(np.uint32), golden.view(np.uint32))


def test_bias_is_a_column_operand_in_aligned_register_planes(products):
    import numpy as np

    from merlin.compiler.discovery import discover
    from merlin.testgen.quantization.floating import bias_planes

    original, root, cases = products
    case, = (c for c in cases if c["form"] == "bf16_bias")
    folder = root / case["directory"]
    source = (folder / "program.mlir").read_text()
    lane, = discover(original, source)["conditional_vectors"]
    with np.load(folder / "tensors.npz") as tensors:
        bias = tensors["arg1"]
        output = tensors["out0"].view(np.uint32)
    assert list(output[0, 2:8]) == [0x3f800000, 0xbf800000, 0, 0x80000000, 0x007f0000, 0x3f800000]
    rows, columns = lane["tile"]
    planes = bias_planes(bias, rows, lane["columns_per_register"])
    assert planes.shape == (2, rows, columns // 2)
    np.testing.assert_array_equal(np.hstack(planes), np.broadcast_to(bias, (rows, columns)))
    with pytest.raises(ValueError, match="register rows"):
        bias_planes(bias[:-1], rows, lane["columns_per_register"])
    # A square tile permits the wrong axis without changing any tensor shape.
    for before, after in (("affine_map<(d0, d1) -> (d1)>", "affine_map<(d0, d1) -> (d0)>"),
                          ("-65536 : i32", "-131072 : i32")):
        assert "conditional_vectors" not in discover(original, source.replace(before, after, 1))


def test_bias_dispatch_cuts_require_add_and_a_dead_intermediate(products):
    from merlin.compiler.discovery import discover

    original, root, cases = products
    design = deepcopy(original)
    bindings = design.software["vector_bindings"]
    bindings.remove(next(b for b in bindings if b["operation"] == "add"))
    exits = [c for c in cases if c["form"].startswith("ordered_bias")]
    assert sorted((c["form"], c["geometry"]) for c in exits) == [
        ("ordered_bias", "tile"), ("ordered_bias_relu", "tail"),
        ("ordered_bias_relu", "tile"), ("ordered_bias_relu", "two_panels")]
    for case in exits:
        module = ir.parse((root / case["directory"] / "program.mlir").read_text())
        assert "conditional_matrices" not in discover(design, module)
        plan, = discover(original, module)["conditional_matrices"]
        cuts = {"fused", "separate"}
        if case["form"] == "ordered_bias_relu":
            cuts.update({"materialize_product", "materialize_bias"})
        assert set(plan["dispatches"]) == cuts and plan["status"] == "conditional"
        function = ir.entry_function(module)
        block = function.body.block
        index = plan["bias_op"] if "activation_op" in plan else plan["source_steps"][-1]
        observable = list(block.ops)[index]
        block.last_op.operands = (*block.last_op.operands, observable.results[0])
        function.update_function_type()
        module.verify()
        prefix, = discover(original, module)["conditional_matrices"]
        assert prefix.get("epilogue") == ("bias" if "activation_op" in plan else None)
        assert prefix.get("bias_op", prefix["source_steps"][-1]) == index


@pytest.mark.parametrize("form,geometry,move,column,wrong", [
    ("ordered_relu", "two_panels", "early_relu", 0, None),
    ("ordered_bias_relu", "two_panels", "repeat_bias", 0, 1.),
    ("ordered_bias_relu", "two_panels", "early_relu", 0, 1.5),
    ("ordered_bias_relu", "two_panels", "relu_before_bias", 1, .25),
    ("ordered_bias_relu", "tail", "early_relu", 0, 1.5),
    ("ordered_bias_relu", "tail", "repeat_bias", 0, 1.),
    ("ordered_subtract", "two_panels", "repeat_column", 0, -1.),
    ("ordered_scale", "two_panels", "repeat_column", 0, .25),
])
def test_vector_exit_must_follow_the_final_panel(products, form, geometry, move, column, wrong):
    import ml_dtypes
    import numpy as np

    from merlin.compiler.discovery import discover
    from merlin.verification.reference import evaluate

    design, root, cases = products
    case, = (c for c in cases if c["form"] == form and c["geometry"] == geometry)
    folder = root / case["directory"]
    module = ir.parse((folder / "program.mlir").read_text())
    plan, = discover(design, module)["conditional_matrices"]
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    final = plan["source_steps"][-1]
    partial = plan["source_steps"][plan["tile_mnk"][2] - 1]
    anchor = ops[final if move == "relu_before_bias" else partial]
    consumer, = anchor.results[0].uses
    if move in ("repeat_bias", "repeat_column"):
        stage = plan["epilogue"].split("_")[0]
        # Duplicate the captured column computation on the partial sum.
        replacements = {ops[final].results[0]: anchor.results[0]}
        for op in ops[final + 1:plan[f"{stage}_op"] + 1]:
            clone = op.clone(replacements)
            block.insert_op_after(clone, anchor)
            anchor = clone
    else:
        relu = ops[plan["activation_op"]]
        early = relu.clone()
        early.operands = (anchor.results[0], anchor.results[0])
        block.insert_op_after(early, anchor)
        anchor = early
        if move == "relu_before_bias":
            relu.results[0].replace_all_uses_with(relu.operands[0])
            block.erase_op(relu)
    consumer.operation.operands[consumer.index] = anchor.results[0]
    module.verify()
    assert "conditional_matrices" not in discover(design, module)
    with np.load(folder / "tensors.npz") as tensors:
        args = [tensors[key].view(ml_dtypes.float8_e4m3fn) for key in ("arg0", "arg1")]
        if "arg2" in tensors:
            args.append(tensors["arg2"].view(ml_dtypes.bfloat16))
        actual, = evaluate(module, args)
        expected = tensors["out0"][0, column]
        if wrong is None:
            assert actual[0, column] > expected == 0
        else:
            assert actual[0, column] == wrong != expected


def test_tail_epilogue_exposes_column_indexing_and_rounding(products):
    import ml_dtypes
    import numpy as np

    from merlin.compiler.discovery import discover
    from merlin.testgen.quantization.floating import tiled_product
    from merlin.verification.reference import evaluate

    design, root, cases = products
    case, = (c for c in cases if c["form"] == "ordered_bias_relu" and c["geometry"] == "tail")
    folder = root / case["directory"]
    source = (folder / "program.mlir").read_text()
    plan, = case["matrices"]
    tm, tn, tk = plan["tile_mnk"]
    with np.load(folder / "tensors.npz") as data:
        a, b, bias, golden = (data[key] for key in ("arg0", "arg1", "arg2", "out0"))
    assert a.shape == (tm + 1, tk + 2) and b.shape == (tk + 2, tn + 3) and golden.shape == (tm + 1, tn + 3)
    assert plan["blocks"] == [[1, 1], [1, 2], [2, 1]]
    with pytest.raises(ValueError, match="accumulator limits"):
        tiled_product(plan, [2, 2], a, b, bias, dispatch="fused")
    args = [a.view(ml_dtypes.float8_e4m3fn), b.view(ml_dtypes.float8_e4m3fn), bias.view(ml_dtypes.bfloat16)]
    # Restarting the broadcast vector in each output tile changes even the cropped corner.
    aliased, = evaluate(ir.parse(source), [*args[:2], args[2][np.arange(len(bias)) % tn]])
    np.testing.assert_array_equal(aliased[:, :tn], golden[:, :tn], strict=True)
    assert aliased[-1, tn] == .5 and golden[-1, tn] == 1.
    # With the high-half mask removed, narrowing the biased result rounds to nearest-even.
    rounded = ir.parse(source.replace("-65536 : i32", "-1 : i32"))
    assert "conditional_matrices" not in discover(design, rounded)
    actual, = evaluate(rounded, args)
    assert actual[0, 2] == 1 + 1/128 and golden[0, 2] == 1.


def test_generated_column_readouts_distinguish_rounding_and_operand_order(products):
    import numpy as np

    _, root, cases = products
    for form, expected in {
        "bf16_scale": [0x3f42, 0x3f44, 0x8000, 0, 0, 2, 0x8000, 0xbf80],
        "bf16_subtract": [0x3f00, 0xbfa0, 0x3f7e, 0xbf7e],
    }.items():
        case, = (c for c in cases if c["form"] == form)
        with np.load(root / case["directory"] / "tensors.npz") as tensors:
            assert list(tensors["out0"][0, :len(expected)].view(np.uint32) >> 16) == expected


BIAS_RELU_CUTS = {
    (("product", "bias", "relu"),), (("product",), ("bias", "relu")),
    (("product", "bias"), ("relu",)), (("product",), ("bias",), ("relu",)),
}


@pytest.mark.parametrize(("form", "geometry", "expected_cuts"), [
    ("ordered_bias_relu", "tile", BIAS_RELU_CUTS),
    ("ordered_bias_relu", "tail", BIAS_RELU_CUTS),
    ("ordered_scale", "two_panels", {(("product", "scale"),), (("product",), ("scale",))}),
    ("ordered_subtract", "two_panels", {(("product", "subtract"),), (("product",), ("subtract",))}),
])
def test_selected_virtual_dispatch_covers_and_replay(products, form, geometry, expected_cuts):
    import json

    import numpy as np

    from merlin.compiler.discovery import discover
    from merlin.compiler.pipeline import selected_plan
    from merlin.compiler.placement import PlacementError, place
    from merlin.compiler.placement.ordered_eqsat import chain_graph, paths
    from merlin.testgen.support.virtual_dispatch import replay

    design, root, cases = products
    case, = (c for c in cases if c["form"] == form and c["geometry"] == geometry)
    folder = root / case["directory"]
    source = (folder / "program.mlir").read_text()
    search = json.loads((folder / "dispatch-search.json").read_text())
    pin = json.loads((folder / "selected-plan.json").read_text())
    with np.load(folder / "tensors.npz") as tensors:
        inputs = [tensors[f"arg{i}"] for i in range(3)]
        golden = tensors["out0"].view(np.uint32)
    component, = search["components"]
    assert component["complete_for_candidates"] and len(component["sites"]) == max(map(len, expected_cuts))
    alternatives = {a["id"]: a for a in search["alternatives"]}
    graph = chain_graph(component["sites"], search["alternatives"])
    assert {frozenset(ids) for ids in paths(graph)} == {
        frozenset(ids) for ids in component["options"].values()
        if all(alternatives[i]["unit"] == design.name for i in ids)
    }
    assert len(component["egraph_proposal"]) == 1
    cuts = set()
    for ids in component["options"].values():
        request = selected_plan(pin, [dict(search, selected=ids)])
        checked, _, actual = replay(design, source, inputs, request)
        assert checked["status"] == "replayed" and checked["selected"] == ids
        np.testing.assert_array_equal(actual.view(np.uint32), golden, strict=True)
        rows = sorted((alternatives[i] for i in ids), key=lambda r: r["ops"][0])
        assert checked["virtual_regions_executed"] == sum(r["unit"] != "host" for r in rows)
        if all(r["unit"] == design.name for r in rows):
            params = [r["signature"]["parameters"] for r in rows]
            cuts.add((tuple(params[0]["block"]), tuple(tuple(p["stages"]) for p in params)))
    assert cuts == {(tuple(block), cut) for block in case["matrices"][0]["blocks"] for cut in expected_cuts}
    changed = deepcopy(design)
    lane = case["matrices"][0]["instruction"]
    changed.software["vector_bindings"] = [b for b in changed.software["vector_bindings"] if b["instruction"] != lane]
    assert "conditional_matrices" not in discover(changed, source)
    with pytest.raises(PlacementError, match="concrete inputs"):
        place(source, [design], pin["placement"])
    with pytest.raises(ValueError, match="capsule storage"):
        place(source, [design], pin["placement"], virtual_inputs=[*inputs[:2], inputs[2].view(np.int16)])
    bad = selected_plan(pin, [dict(search, selected=[search["selected"][0]] * 3)])
    with pytest.raises(PlacementError, match="overlapping"):
        replay(design, source, inputs, bad)
    inputs[0][0, 0] = 1  # A subnormal byte falls outside the virtual product contract.
    with pytest.raises(PlacementError, match="matching pinned program"):
        replay(design, source, inputs, pin)
    new = place(source, [design], {"execution": "virtual", "automatic": {}}, virtual_inputs=inputs)
    assert not new.regions and "finite normals" in new.search["refusals"][0]["reason"]


def test_ordered_scale_requires_a_finite_readout(products):
    import numpy as np

    from merlin.compiler.discovery.virtual import ordered_regions, virtual_regions

    design, root, cases = products
    case, = (c for c in cases if c["form"] == "ordered_scale" and c["geometry"] == "two_panels")
    folder = root / case["directory"]
    module = ir.parse((folder / "program.mlir").read_text())
    with np.load(folder / "tensors.npz") as tensors:
        a, b, scale = (np.full_like(tensors[f"arg{i}"], v) for i, v in enumerate((0x38, 0x38, 0x3f80)))
    scale[-1] = 0x7f7f
    for discover, args in ((virtual_regions, ()), (ordered_regions, ([case["mapping"]],))):
        b[:, -1] = 0x38
        report = discover(design, module, [a, b, scale], *args)
        assert "overflow" in report["refusals"][-1]["reason"]
        assert [r["parameters"]["stages"] for r in report["regions"]] == [["product"]]
        b[1:, -1] = 0  # The same scale is legal on a column whose product is one.
        report = discover(design, module, [a, b, scale], *args)
        assert {tuple(r["parameters"]["stages"]) for r in report["regions"]} == {
            ("product",), ("scale",), ("product", "scale"),
        }


@pytest.mark.parametrize(("restrict", "geometry"), [("add", "tile"), ("storage", "tile"), ("storage", "tail")])
def test_virtual_dispatch_retains_the_product_when_the_exit_is_unavailable(products, restrict, geometry):
    import numpy as np

    from merlin.compiler.placement import PlacementError
    from merlin.testgen.support.virtual_dispatch import replay

    original, root, cases = products
    design = deepcopy(original)
    case, = (c for c in cases if c["form"] == "ordered_bias_relu" and c["geometry"] == geometry)
    folder = root / case["directory"]
    source = (folder / "program.mlir").read_text()
    if restrict == "add":
        lane = next(b for b in design.software["vector_bindings"] if b["operation"] == "add")
        op = next(op for op in design.isa["instructions"] if op["id"] == lane["instruction"])
        op["compiler_use"] = {"policy": "forbidden", "reason": "vector addition unavailable"}
    else:
        mapping = case["mapping"]
        memory = design.software["mappings"][mapping]["operand_storage"]
        design.software["memories"][memory].update(banks=1, bytes=design.tile_storage(mapping)["bytes"][memory])
    with np.load(folder / "tensors.npz") as tensors:
        inputs = [tensors[f"arg{i}"] for i in range(3)]
        with pytest.raises(PlacementError, match="matching pinned program"):
            replay(design, source, inputs, folder / "selected-plan.json")
        search, _, actual = replay(design, source, inputs)
        np.testing.assert_array_equal(actual.view(np.uint32), tensors["out0"].view(np.uint32))
    assert search["refusals"]
    assert [r["signature"]["parameters"]["stages"] for r in search["alternatives"]
            if r["unit"] != "host"] == [["product"]]


def test_real_quantized_capture_recognition_and_refusals(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    mapping = "mxu0_matmul"
    report = capture(design, mapping, tmp_path / "capsule")
    assert report["checked_operand_bytes"] == 2048 and report["checked_result_words"] == 1024
    import numpy as np

    with np.load(tmp_path / "capsule/tensors.npz") as tensors:
        np.testing.assert_array_equal(tensors["result_bf16"][-1, -2:], [0, 0x3f80])
    text = (tmp_path / "capsule/program.mlir").read_text()
    module = ir.parse(text)
    candidate, = finite_dot_candidates(design, module)
    assert candidate["status"] == "conditional" and candidate["k"] == 32
    graph = finite_dot_graph(design, module, candidate)
    assert '"equivalence.class"' in graph and "merlin.requires" in graph
    assert ir.print_generic(module) == ir.print_generic(ir.parse(text))
    for before, after in (('"arith.addf"', '"arith.subf"'),
                          ("static_offsets = array<i64: 0, 1>", "static_offsets = array<i64: 0, 0>"),
                          ("<none>", "<reassoc>")):
        changed = text.replace(before, after)
        assert changed != text
        parsed = ir.parse(changed)
        parsed.verify()
        assert not finite_dot_candidates(design, parsed)
        with pytest.raises(ValueError, match="does not match"):
            finite_dot_graph(design, parsed, candidate)


@pytest.mark.parametrize(("geometry", "exit_name"), [
    ("tile", "bias_relu"), ("two_panels", "bias_relu"), ("tail", "bias_relu"),
    ("tile", "subtract"), ("tail", "scale"),
])
def test_ordered_placement_round_trips_all_device_cuts(tmp_path, geometry, exit_name):
    pytest.importorskip("m2m.api")
    import numpy as np
    from xdsl.dialects.builtin import StringAttr

    from merlin.compiler.interface import DISPATCH, MATMUL, InterfaceError, verify
    from merlin.compiler.interface.materialize import OutlineError, dispatch_chain
    from merlin.compiler.pipeline import lower, selected_plan
    from merlin.compiler.placement.ordered_eqsat import chain_graph, paths
    from merlin.testgen.support.generate import _probe
    from merlin.testgen.support.virtual_dispatch import ordered_covers
    from merlin.verification import reference

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    shape = {"tile": (32, 32, 32), "two_panels": (32, 64, 32), "tail": (33, 34, 35)}[geometry]
    bundle = tmp_path / "bundle"
    row = _probe(tmp_path, design, "mxu0_matmul", "ordered-fp8", False, shape, False,
                 f"ordered_{exit_name}", "fp32.raw", 0, bundle=bundle)
    assert row["status"] == "checked"
    with np.load(tmp_path / row["directory"] / "tensors.npz") as tensors:
        inputs = [tensors[f"arg{i}"] for i in range(3)]
        golden = tensors["out0"]
    cuts = set()
    interfaces = {}
    for search, _, module in ordered_covers(design, bundle, ["mxu0_matmul"]):
        interfaces[frozenset(search["selected"])] = ir.print_generic(module)
        checked = ir.parse(ir.print_generic(module))
        verify(checked, [design])
        block = ir.entry_function(checked).body.block
        args = [a.view(reference.storage_dtype(str(v.type.element_type)))
                for a, v in zip(inputs, block.args, strict=True)]
        actual, = reference.evaluate(checked, args)
        assert actual.tobytes() == golden.tobytes()
        dispatches = [op for op in block.ops if ir.op_name(op) == DISPATCH]
        assert len(dispatches) == len(search["selected"])
        operands, chain = dispatch_chain(design, dispatches)
        assert verify(chain, [design])["dispatches"] == {design.name: len(dispatches)}
        assert [v.type for v in operands] == [v.type for v in ir.entry_function(chain).body.block.args]
        result, = reference.evaluate(chain, [args[0], args[1].T, args[2]])
        assert result.astype(np.float32).tobytes() == golden.tobytes()
        if len(dispatches) > 1:
            with pytest.raises(OutlineError, match="adjacent"):
                dispatch_chain(design, dispatches[::-1])
            extra = dispatches[1].clone()
            with pytest.raises(OutlineError, match="private result"):
                dispatch_chain(design, dispatches)
            extra.erase()
        stages = []
        for dispatch in dispatches:
            body = list(dispatch.regions[0].block.ops)
            product = ("product",) if ir.op_name(body[0]) == MATMUL else ()
            stages.append(product + tuple(s.data for s in body[-2].attributes["epilogue"]))
        cuts.add(tuple(stages))
        dispatches[0].attributes["contract_sha256"] = StringAttr("0" * 64)
        with pytest.raises(InterfaceError, match="selected design"):
            verify(checked, [design])
    assert cuts == (BIAS_RELU_CUTS if exit_name == "bias_relu" else {
        (("product", exit_name),), (("product",), (exit_name,)),
    })
    component, = search["components"]
    assert component["complete_for_candidates"]
    if exit_name == "bias_relu":
        assert len(component["options"]) == 13
    assert len(component["egraph_proposal"]) == 1
    graph = chain_graph(component["sites"], search["alternatives"])
    assert {frozenset(path) for path in paths(graph)} == interfaces.keys()

    if geometry == "tile":
        # Force a different cut inside a two-option budget. Only a checked trial can select it.
        candidate = next(ids for ids in interfaces if len(ids) == len(exit_name.split("_")))
        assert candidate != set(search["baseline"])
        costs = {r["id"]: 1 if r["id"] in candidate else 10 for r in search["alternatives"] if r["unit"] != "host"}
        model = {"schema": "merlin.dispatch_serial_costs.v1", "region_cycles": costs, "evidence_sha256": "e" * 64}
        auto = {"cost_models": {search["program_key"]: model}, "limit": 2, "priority": "device_first"}
        plan = {"schema": "merlin.plan", "placement": {"execution": "ordered", "automatic": auto}}
        options = {design.name: ["mxu0_matmul"]}

        class Meter:
            budget, repeats = 1, 1

            def measure(self, bundle, program, units, text, *args):
                assert text in interfaces.values()
                return {"cycles": 2 if text == interfaces[candidate] else 30}

        result, = lower(bundle, [design], plan, ordered_mappings=options, dispatch_runner=Meter())
        study = result.dispatch_search
        assert study["status"] == "confirmed_on_runner" and set(study["selected"]) == candidate
        assert study["cost_search"]["upper_cycles"] == len(candidate)
        assert not study["components"][0]["complete_for_candidates"]
        replay, = lower(bundle, [design], selected_plan(plan, [study]), ordered_mappings=options)
        assert result.text == replay.text == interfaces[candidate]
        if exit_name == "bias_relu":
            fused = next(key for key, ids in component["options"].items() if ids == component["egraph_proposal"])
            model["terms"] = [{"components": [0], "entries": [{"options": [fused], "cycles": [2, 2]}]}]
            original, = lower(bundle, [design], plan, ordered_mappings=options)
            assert original.dispatch_search["cost_search"]["options"] == [fused]
            assert original.dispatch_search["cost_search"]["upper_cycles"] == 12


@pytest.mark.parametrize(("form", "count"), [
    ("shared_lhs", 3), ("shared_rhs", 2), ("independent", 2), ("batched", 2), ("fanout", 1),
])
def test_ordered_covers_keep_all_operands_and_observable_outputs(tmp_path, form, count):
    pytest.importorskip("m2m.api")
    import numpy as np

    from merlin.testgen.support.generate import _probe
    from merlin.testgen.support.virtual_dispatch import ordered_covers
    from merlin.verification import reference

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    bundle = tmp_path / "bundle"
    row = _probe(tmp_path, design, "mxu0_matmul", "ordered-fp8", False, (5, 3, 7), form == "batched",
                 f"ordered_{form}", "fp32.raw", 0, bundle=bundle)
    assert row["status"] == "checked"
    (search, _, module), = ordered_covers(design, bundle, ["mxu0_matmul"])
    assert len(search["selected"]) == len(search["components"]) == count
    with np.load(tmp_path / row["directory"] / "tensors.npz") as tensors:
        actual = reference.evaluate(module, [tensors[f"arg{i}"].view("float8_e4m3fn") for i in range(row["arguments"])])
        assert len(actual) == row["outputs"]
        for i, result in enumerate(actual):
            assert result.tobytes() == tensors[f"out{i}"].tobytes()


@pytest.mark.parametrize("mixed", [False, True])
def test_ordered_covers_combine_independent_readouts(tmp_path, mixed):
    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert
    from merlin.compiler.quantization.torchao import ordered_product
    from merlin.testgen.quantization.floating import floating_witness, write_capture
    from merlin.testgen.support.virtual_dispatch import ordered_covers
    from merlin.verification import reference

    class Pair(torch.nn.Module):
        def forward(self, a, b, x, y):
            left = ordered_product(a, b.T)
            return (left if mixed else left.relu()).float(), ordered_product(x, y.T).relu().float()

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    forms = ("ordered" if mixed else "ordered_relu", "ordered_relu")
    samples = [floating_witness(design, "mxu0_matmul", form, (3, 4, 5), i) for i, form in enumerate(forms)]
    args = tuple(torch.from_numpy(x).view(torch.float8_e4m3fn) for _, stored, _ in samples for x in stored)
    exported = torch.export.export(Pair(), args)
    expected = tuple(torch.from_numpy(y) for _, _, y in samples)
    write_capture(tmp_path, "pair", convert(exported, args), expected, export=exported)
    if mixed:
        # An unavailable ReLU on one result leaves both products eligible.
        design.software.pop("vector_bindings")
    else:
        with pytest.raises(ValueError, match="incomplete enumeration"):
            list(ordered_covers(design, tmp_path, ["mxu0_matmul"], limit=2))
    inputs = [x for arrays, _, _ in samples for x in arrays]
    counts = []
    for search, _, module in ordered_covers(design, tmp_path, ["mxu0_matmul"]):
        assert len(search["components"]) == 2
        counts.append(len(search["selected"]))
        actual = reference.evaluate(module, inputs)
        for value, golden in zip(actual, expected, strict=True):
            assert value.tobytes() == golden.numpy().tobytes()
    assert sorted(counts) == ([2] if mixed else [2, 3, 3, 4])


def test_shared_weight_bundle_comparison_and_replay(tmp_path):
    pytest.importorskip("m2m.contract_tile")

    from merlin.common.digest import write_pretty_json
    from merlin.compiler.interface.tiles import REUSE, reference_recipe
    from merlin.compiler.pipeline import lower, selected_plan
    from merlin.oot.grading.image_panel import (
        IMAGE_PANEL,
        check_split,
        load_panel,
        write_panel,
    )
    from merlin.testgen.quantization.floating import capture_shared_rhs

    class Meter:
        budget, repeats = 1, 3

        def __init__(self, cost):
            self.cost, self.samples = cost, []

        def measure(self, bundle, program, units, text, *args, tile_reuse):
            assert bool(tile_reuse) == (REUSE in ir.parse(text).attributes)
            self.samples.append(bool(tile_reuse))
            return {"cycles": self.cost if tile_reuse else 50}

    spec = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    design = load_design(spec)
    recipe = reference_recipe(design, "mxu0_matmul")
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    panels = []
    for i, cost in enumerate((50, 40)):
        bundle = tmp_path / str(i)
        capture_shared_rhs(design, "mxu0_matmul", bundle, seed=i)
        meter = Meter(cost)
        result, = lower(bundle, [design], plan, tile_recipe=recipe, dispatch_runner=meter)
        assert meter.samples == [False, True, True, False, False, True] * (i + 1)
        assert (REUSE in ir.parse(result.text).attributes) == (cost < 50)
        replay = selected_plan(plan, [result.dispatch_search])
        pinned, = lower(bundle, [design], replay, tile_recipe=recipe)
        assert pinned.text == result.text
        interface = bundle / "interface.mlir"
        interface.write_text(pinned.text)
        other, = lower(bundle, [design], plan, tile_recipe=recipe)
        baseline = bundle / "baseline.mlir"
        baseline.write_text(other.text)
        choice = bundle / "choice.json"
        write_pretty_json(choice, selected_plan(plan, [other.dispatch_search]))
        panels.append(bundle / "panel.json")
        write_panel(IMAGE_PANEL, spec, [("test", baseline, bundle, result.name, {"plan": choice})], panels[-1])
    check_split(*panels)
    with pytest.raises(ValueError, match="share a capture"):
        check_split(panels[0], panels[0])
    changed = bundle / "changed.json"
    record, _ = load_panel(panels[1])
    record["cases"]["test"]["useful_macs"] = 32 ** 3
    write_pretty_json(changed, record)
    with pytest.raises(ValueError, match="differ in required cases"):
        check_split(panels[0], changed)
    record["cases"]["test"]["useful_macs"] = True
    write_pretty_json(changed, record)
    with pytest.raises(ValueError, match="useful MACs"):
        load_panel(changed)
    changed.unlink()
    with pytest.raises(ValueError, match="differs from the selected placement"):
        write_panel(IMAGE_PANEL, spec, [("test", interface, bundle, result.name, {"plan": choice})], changed)
    write_pretty_json(choice, plan)
    with pytest.raises(ValueError, match="fully selected"):
        write_panel(IMAGE_PANEL, spec, [("test", baseline, bundle, result.name, {"plan": choice})], changed)
    write_pretty_json(choice, replay)
    write_panel(IMAGE_PANEL, spec, [("test", interface, bundle, result.name, {"plan": choice})], changed)
    with pytest.raises(ValueError, match="differ in required cases"):
        check_split(panels[0], changed)
    choice.write_text("changed")
    with pytest.raises(ValueError, match="input changed"):
        load_panel(panels[1])
