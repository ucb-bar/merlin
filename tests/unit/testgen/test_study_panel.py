import pytest

from merlin.testgen.workload.study_dataflow import attention_chains
from merlin.testgen.workload.study_geometry import attention_candidates, landmarks, matmul_geometry, operand_obligation, shape_probes
from merlin.testgen.workload.study_operators import attention_products, compact_geometry, convolution_options
from merlin.testgen.workload.study_panel import _cover, _shapes, dense_sweep
from merlin.testgen.workload.study_precision import choose_schedules, dense_holdout
from merlin.testgen.workload.study_timing import _raw_shared_shapes, _shared_witness_shapes, _witness_weight_boundary


def test_qualification_checks_need_the_held_out_panel(tmp_path):
    import argparse

    from merlin.testgen.workload import study_panel

    parser = argparse.ArgumentParser()
    study_panel.configure(parser)
    options = ["spec", "--facts", "facts", "--out", str(tmp_path / "study.json"), "--image-runner", "runner",
               "--check-panel", "public", "--emit-timing-witnesses", str(tmp_path / "dev"),
               "--qualification-check-panel", "held"]
    with pytest.raises(ValueError, match="--emit-performance"):
        study_panel.run(parser.parse_args(options))


def test_dense_holdout_avoids_visible_geometry_on_every_axis():
    from pathlib import Path

    from merlin.contracts import load_design

    design = load_design(Path(__file__).parents[3] / "examples/designs/gemmini/spec")
    mapping = next(iter(design.software["mappings"]))
    m, n, k = design.software["mappings"][mapping]["tile"]
    tile = (m, k, n)
    visible = (3 * tile[0] + 1, *tile[1:])
    report = {
        "functional_mapping_contracts": [{"mapping": mapping, "tile_mkn": tile}],
        "performance_candidates": {
            "seen": {"mapping": mapping, "shape_mkn": visible, "application_occurrences": 1},
        },
    }
    holdout = dense_holdout(design, report)
    cases = holdout["performance_candidates"]
    assert set(holdout["performance_cover"]["selected_cases"]) == set(cases)
    assert {(c["axis"], c["offset"]) for c in cases.values()} == {
        (axis, offset) for axis in "mkn" for offset in (-1, 1)
    }
    assert visible not in {tuple(c["shape_mkn"]) for c in cases.values()}


@pytest.mark.parametrize(("target", "mapping", "width"), [("gemmini", "matmul", 4), ("atlas", "mxu1_matmul", 2)])
def test_dense_sweep_keeps_two_axes_fixed_and_crosses_operand_capacity(target, mapping, width):
    from dataclasses import replace
    from pathlib import Path

    from merlin.contracts import load_design

    design = load_design(Path(__file__).parents[3] / "examples/designs" / target / "spec")
    views = ("software", "numerics", "configuration", "isa", "application")
    design = replace(design, **{name: dict(getattr(design, name), target="alternative") for name in views})
    spec = design.software["mappings"][mapping]
    m, n, k = spec["tile"]
    tile = (m, k, n)
    contract = {"mapping": mapping, "logical_tile_mkn": tile}
    if width == 4:
        contract["tile_mkn"] = tile
    report = {"design_sha256": design.sha256, "functional_mapping_contracts": [contract]}
    rows = dense_sweep(design, report)["performance_candidates"].values()
    center, = [row for row in rows if row["shape_mkn"] == tile]
    assert center["axes"] == ["m", "k", "n"]
    assert center["useful_macs"] == center["padded_macs"] == m * k * n
    assert center["padded_storage_bytes"]["accumulator"] == width * m * n
    assert all(sum(a != b for a, b in zip(tile, row["shape_mkn"], strict=True)) <= 1 for row in rows)
    capacity = design.memory(spec["operand_storage"])["bytes"]
    boundary = capacity // ((m + n) * k) * k
    depth = {row["shape_mkn"][1]: row["padded_storage_bytes"]["single_operands"] for row in rows if "k" in row["axes"]}
    assert depth[boundary - 1] == depth[boundary] <= capacity < depth[boundary + 1]
    with pytest.raises(ValueError, match="exact design"):
        dense_sweep(design, report | {"design_sha256": "stale"})


def test_boundary_candidates_use_padded_extents_and_buffer_occupancy():
    shapes = {label: shape for shape, label in _shapes((16, 64, 32), (16, 16, 16), 8192, 1024)}
    assert shapes["tile:k:above"] == (16, 17, 32)
    assert shapes["operand:1:k:at"] == (16, 160, 32)
    assert shapes["operand:1:k:above"] == (16, 161, 32)
    assert shapes["operand:2:k:at"] == (16, 80, 32)
    assert shapes["result:n:below"] == (16, 64, 63)
    assert shapes["result:n:above"] == (16, 64, 65)
    # A smaller memory changes the roster without a target-specific threshold.
    smaller = {label: shape for shape, label in _shapes((16, 64, 32), (16, 16, 16), 4096, 1024)}
    assert smaller["operand:1:k:at"] == shapes["operand:2:k:at"]


def test_shared_witnesses_vary_reduction_depth_and_output_capacity_separately():
    assert list(_shared_witness_shapes((16, 16, 16), 64)) == [
        ("reduction_tail", (16, 33, 16), 2, 1),
        ("capacity_tail", (15, 16, 16), 66, 2),
    ]
    assert list(_shared_witness_shapes((2, 4, 8), 2)) == [("reduction_tail", (2, 9, 8), 2, 1)]


def test_raw_shared_products_cross_row_and_column_boundaries_independently():
    contract = {"tile_mkn": (3, 5, 7), "readouts": {"scaled": {}}}
    assert not _raw_shared_shapes(contract, development=False)
    contract["readouts"]["raw"] = {}
    visible = _raw_shared_shapes(contract, development=True)
    measured = _raw_shared_shapes(contract, development=False)
    assert visible == ((4, 6, 7), (1, 5, 8))
    assert measured == ((6, 10, 7), (5, 11, 6), (3, 4, 14))
    assert set(visible).isdisjoint(measured)


def test_convolution_witness_keeps_application_reduction_and_crosses_rhs_capacity():
    case = {"input": [4, 256, 14, 14], "weight": [256, 256, 3, 3], "padding": [1, 1],
            "stride": [1, 1], "dilation": [1, 1], "groups": 1, "bias": None}
    witness = _witness_weight_boundary(case, (16, 16, 16), 16384)
    assert witness["input"] == [1, 256, 6, 6]
    assert witness["weight"] == [113, 256, 3, 3]
    assert _witness_weight_boundary(case, (16, 16, 16), 8192)["weight"][0] == 49
    assert _witness_weight_boundary(case, (16, 16, 16), 65536) is None


def test_panel_reports_uncovered_obligations_and_removes_redundant_choices():
    candidates = {
        "cheap": {"covers": {"tail"}, "cost": 1},
        "combined": {"covers": {"tail", "spill"}, "cost": 3},
        "expensive": {"covers": {"spill"}, "cost": 8},
    }
    assert _cover(candidates, {"tail", "spill", "missing"}) == {
        "selected": ["combined"], "uncovered": ["missing"],
    }


def test_captured_options_bind_schema_defaults_and_preserve_groups():
    pytest.importorskip("torch")
    signature = {"overload": "aten.conv2d.default",
                 "args": [{"shape": ["3", "24", "32", "27"]}, {"shape": ["48", "8", "3", "2"]}, "None"],
                 "kwargs": {"stride": ["2", "1"], "groups": "3", "dilation": ["2", "1"]}}
    options = convolution_options(signature)
    assert options["padding"] == [0, 0]
    assert options["bias"] is None
    assert compact_geometry(options, (16, 24, 15)) == [[2, 12, 7, 3], [15, 4, 3, 2]]


def test_attention_products_keep_prefill_decode_and_gqa_dimensions_distinct():
    signature = {"overload": "aten.scaled_dot_product_attention.default",
                 "args": [{"shape": [1, 8, 1, 64]}, {"shape": [1, 2, 512, 64]}, {"shape": [1, 2, 512, 32]}]}
    assert attention_products(signature) == {
        "qk_mkn": [1, 64, 512], "pv_mkn": [1, 512, 32], "batch_q": [1, 8], "batch_k": [1, 2], "batch_v": [1, 2],
    }


def test_full_operand_inventory_tracks_broadcast_output_and_absent_rules():
    def port(shape, stride):
        return {"shape": shape, "stride": stride, "dtype": "torch.float32", "layout": "torch.strided"}

    call = {"overload": "aten.add.Tensor", "args": [port([2, 1, 4], [4, 4, 1]), port([3, 4], [0, 1])],
            "kwargs": {}, "result": port([2, 3, 4], [12, 4, 1])}
    row = operand_obligation("site", call)
    assert [p["port"] for p in row["ports"]] == ["args[0]", "args[1]", "result"]
    assert row["ports"][1]["axes"][0]["broadcast_stride"]
    assert row["shape_relation"]["input_axes"] == [[0, 1, 2], [1, 2]]
    assert operand_obligation("site", {**call, "overload": "aten.index.Tensor"})["shape_inference_blocker"]
    assert matmul_geometry([3], [2, 3, 7]) == {"mkn": [1, 3, 7], "batch": (2,), "result": (2, 7)}
    assert matmul_geometry([0, 1, 3], [1, 3, 4])["result"] == (0, 1, 4)


def test_aten_shape_audit_replays_wrapped_scalars_views_and_multiple_results():
    pytest.importorskip("torch")
    describe = pytest.importorskip("m2m.coverage").signature
    from merlin.testgen.workload.shape_contracts import shape_contract

    def call(op, *args):
        return {"overload": str(op), "args": describe(args), "kwargs": {}, "result": describe(op(*args))}

    import torch

    source = torch.ones(5, 3).t()
    for signature in (call(torch.ops.aten.split.Tensor, source, 2, -1),
                      call(torch.ops.aten.mul.Tensor, source, 0.125)):
        result = shape_contract(signature)
        assert result["status"] == "matched" and result["stride_matches"]
    assert shape_contract(call(torch.ops.aten.split.Tensor, source, 2, -1))["result_ports"][2]["shape"] == ["3", "1"]
    signature = call(torch.ops.aten.index.Tensor, source, [source.bool()])
    signature["result"]["shape"] = ["u7"]
    result = shape_contract(signature)
    assert result["status"] == "matched" and result["shape_depends_on_data"]
    assert result["symbol_ranges"] == {"u0": ["0", "15"]}


def test_mapping_geometry_drives_every_axis_and_joint_narrow_cases():
    tile = (8, 32, 16)
    probes = {tag: shape for shape, tag in shape_probes((128, 256, 512), tile)}
    assert landmarks(8) == (1, 2, 4, 7, 8, 9, 15, 16, 17)
    assert probes["axis:k:33"] == (128, 33, 512)
    assert probes["joint:mn:last"] == (7, 256, 15)
    assert probes["joint:mkn:first"] == (1, 1, 1)


def test_schedule_rank_needs_exact_timing_on_the_same_engine():
    def run(engine, cycles, passed=True):
        return {"engine": engine, "timed_cycles": cycles, "passed": passed}

    case = {"name": "example", "shape_mkn": [1, 64, 17], "arms": {
        "stream": {"runs": [run("approx", 120), run("rtl", 80)]},
        "retain": {"runs": [run("approx", 100), run("rtl", 90)]},
        "unsafe": {"runs": [run("approx", 1, passed=False)]},
    }}
    approx, = choose_schedules([case], engine="approx", baseline="stream")
    rtl, = choose_schedules([case], engine="rtl", baseline="stream")
    assert approx["best_checked"] == ["retain"] and approx["baseline_regret"] == pytest.approx(0.2)
    assert rtl["best_checked"] == ["stream"] and rtl["baseline_regret"] == 0
    assert rtl["unchecked_arms"] == ["unsafe"]


def test_attention_context_sweep_resizes_keys_values_and_mask_together():
    product = {"mkn": [1, 64, 512], "value_width": 32, "batch_q": [1, 8], "batch_k": [1, 2], "batch_v": [1, 2],
               "mask": [1, 1, 1, 512]}
    case = next(row for row in attention_candidates(product, (16, 32, 16)) if row["axis"] == "context" and row["extent"] == 17)
    assert (case["q"], case["k"], case["v"], case["mask"]) == ([1, 8, 1, 64], [1, 2, 17, 64], [1, 2, 17, 32], [1, 1, 1, 17])
    assert case["qk_mkn"] == [1, 64, 17] and case["pv_mkn"] == [1, 17, 32]


def test_decomposed_attention_requires_a_softmax_dependency():
    def node(op, args, output):
        def value(name):
            return {"as_tensor": {"name": name}}

        return {"target": f"torch.ops.aten.{op}", "inputs": [value(name) for name in args], "outputs": [value(output)]}

    score = node("bmm.default", ["q", "key_t"], "score")
    normalize = node("softmax.int", ["score"], "prob")
    mix = node("bmm.default", ["prob", "value"], "mix")
    sites = [{"site": "score", "args": [{"shape": [8, 2, 16]}, {"shape": [8, 16, 64]}]},
             {"site": "mix", "args": [{"shape": [8, 2, 64]}, {"shape": [8, 64, 32]}]}]
    chain, = attention_chains([score, normalize, mix], sites)
    assert chain["mkn"] == [2, 16, 64] and chain["value_width"] == 32
    assert not attention_chains([score, node("relu.default", ["score"], "prob"), mix], sites)


@pytest.mark.parametrize(("tile", "capacity", "width"), [
    ((8, 8, 8), 32 * 1024, 32),
    ((16, 32, 8), 128 * 1024, 64),
])
def test_dense_stripes_cross_activation_residency(tile, capacity, width):
    from merlin.testgen.workload.study_geometry import stripe_probes

    cases = stripe_probes(tile, capacity, width)
    rows, depth, columns = zip(*cases, strict=True)
    assert rows == (1, tile[0], tile[0] + 1)
    assert len(set(columns)) == len(set(depth)) == 1
    for _, k, n in cases:
        assert k % tile[1] == n % tile[2] == 0
        assert k * (width + 2 * tile[0]) <= capacity < k * (n + tile[0])
    assert stripe_probes(tile, capacity // 2, width)[0][1] == depth[0] // 2
    assert not stripe_probes(tile, capacity, tile[2] - 1)
    assert not stripe_probes(tile, width * width, width)


def test_seeded_panel_uses_operand_and_result_capacity():
    from dataclasses import replace
    from types import SimpleNamespace

    from merlin.contracts.dialects.virtual import VirtualTileSignature
    from merlin.testgen.workload.study_geometry import seeded_probes

    stores = {"input": 72, "output": 32}
    mapping = {"operand_storage": "input", "result_storage": "output"}
    design = SimpleNamespace(software={"mappings": {"projection": mapping}},
                             tile_storage=lambda _: {"fits": True}, memory=lambda name: {"bytes": stores[name]})
    signature = VirtualTileSignature((2, 4, 3), True, "f8E4M3FN", "bf16", seeded=True)
    probes = seeded_probes(design, "projection", signature)
    assert probes == {"shared_rhs": (4, 3, 4), "reduction_tail": (3, 7, 3),
                      "operand_pressure": (2, 15, 4), "shared_lhs_pressure": (4, 21, 12)}
    stores["input"] *= 2
    assert seeded_probes(design, "projection", signature)["operand_pressure"] == (2, 27, 4)
    for other in (replace(signature, seeded=False), replace(signature, transposed=False),
                  replace(signature, element="i8"), replace(signature, result="f32")):
        assert not seeded_probes(design, "projection", other)


def test_seeded_windows_keep_k_and_merge_only_repeated_grids():
    from merlin.contracts.dialects.virtual import VirtualTileSignature
    from merlin.testgen.workload.study_panel import _seeded_cases

    signature = VirtualTileSignature((4, 8, 4), True, "f8E4M3FN", "bf16", seeded=True)
    phases = {("inference", tag): {"program": tag, "invocations": 2} for tag in ("a", "b", "c", "d")}
    precision = [{"mapping": "project", "mkn": shape,
                  "origins": [{"application": "inference", "phase": tag, "sites": ["p"]}]}
                 for tag, shape in (("a", (40, 9, 32)), ("a", (4, 10, 16)), ("b", (50, 9, 24)),
                                    ("c", (6, 10, 12)), ("d", (1, 1_000_000, 8)))]
    omitted = {}
    rows = list(_seeded_cases("project", signature, {"operand_pressure": (4, 24, 8)}, precision, phases, omitted))
    assert len(rows) == 3
    assert rows[1]["shape_mkn"] == (8, 9, 16)
    assert rows[1]["anchors"] == {(40, 9, 32), (50, 9, 24)}
    assert rows[1]["application_occurrences"] == 4
    assert rows[2]["shape_mkn"] == (6, 10, 12)
    assert rows[2]["grid_mkn"] == rows[1]["grid_mkn"]
    assert omitted == {"project:1x1000000x8": {"project:window:inference:d:witness"}}

    # The final partial K tile also occupies a full pair of operand strips.
    precision[0]["mkn"] = (40, 21, 32)
    rows = list(_seeded_cases("project", signature, {"operand_pressure": (4, 24, 8)}, precision, phases, {}))
    assert rows[1]["shape_mkn"] == (4, 21, 8)
